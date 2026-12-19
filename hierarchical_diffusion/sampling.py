"""Generate a score from masks: plan, structure, skeleton, melody, bass, then extra notes."""

import numpy as np
import torch

from hierarchical_diffusion.codebook import SIZES, unpack
from hierarchical_diffusion.models.polyphony import voicing_context
from hierarchical_diffusion.models.residual import context
from hierarchical_diffusion.models.stages import STAGES, anchors
from hierarchical_diffusion.settings import HOLD, LABELS, OFF, STEPS, TEMPOS


def gumbel(u):
    return -torch.log(-torch.log(u))


@torch.inference_mode()
def sample_plan(
    planner, seeds, composer, density=0, temperature=0.87, guidance=3.0, steps=24, initial=None
):
    """Unmask eight two-bar plans. Codes already present in `initial` stay fixed."""
    rng = [torch.Generator().manual_seed(int(seed) * 17 + 8) for seed in seeds]
    u = torch.stack([torch.rand(8, sum(SIZES), generator=g) for g in rng])
    noise = gumbel(u.clamp_min(1.0e-10))
    # Every field draws the step at which it is revealed.
    reveal = torch.stack([torch.randint(1, steps + 1, (8, 5), generator=g) for g in rng])
    codes = torch.full_like(reveal, -1) if initial is None else initial.clone()
    n = len(seeds)
    density = torch.full((n,), density)
    label = torch.full((n,), LABELS.index(composer))
    for k in range(steps, 0, -1):
        t = torch.full((n,), k / steps)
        logits = torch.cat(planner(codes, t, density, label), -1)
        neutral = torch.cat(planner(codes, t, density, torch.zeros_like(label)), -1)
        logits = neutral + guidance * (logits - neutral)
        for j, z in enumerate((logits / temperature + noise).split(SIZES, -1)):
            update = (reveal[:, :, j] == k) & (codes[:, :, j] < 0)
            codes[:, :, j] = torch.where(update, z.argmax(-1), codes[:, :, j])
    return codes.numpy()


class PlanLayout:
    """Fix what the plan decides: chords, melody rhythm and rests. The bass stays free."""

    def __init__(self, codes):
        chords, attacks = unpack(codes)
        self.chords = torch.from_numpy(chords)
        self.attacks = torch.from_numpy(attacks)[:, 0]  # melody only
        self.half_bars = self.attacks.reshape(-1, 32, 8)
        self.active = self.half_bars.any(-1)

    def initialize(self, stage, x):
        """Fill in the fields that are known before a stage starts."""
        if stage == "structure":
            upper = self.attacks.reshape(-1, 16, 16)
            count = upper.sum(-1)
            x[:, :, :2] = self.chords
            x[:, :, 3] = torch.bucketize(count, torch.tensor([4, 5, 7]), right=True)
            x[:, :, 4] = (~upper[:, :, -3:].any(-1)) & (count > 0)
        elif stage == "skeleton":
            x[:, :, 0][~self.active] = OFF
            x[:, :, 1][~self.active] = 0
        elif stage == "melody":
            grid = torch.where(self.attacks, -1, HOLD)
            silent = ~self.attacks.view(-1, 16, 16).any(-1)
            grid[:, ::16][silent] = OFF
            grid = grid.view(-1, 64, 4)
            x = torch.where(x >= 0, x, grid)  # keep the skeleton's anchor notes
        return x

    def restrict(self, stage, logits):
        """Rule out symbols that contradict the plan."""
        if stage == "skeleton":
            logits[:, :, OFF] = -torch.inf
            logits[:, :, OFF + 1 :].masked_fill_(~self.half_bars, -torch.inf)
        elif stage == "melody":
            logits.view(len(logits), 64, 4, 90)[:, :, :, OFF:] = -torch.inf
        return logits


class BridgeLayout(PlanLayout):
    """Keep both halves of a finished score visible while new bars are filled in between."""

    def __init__(self, score, codes, extra):
        super().__init__(codes)
        self.score = score
        self.extra = extra
        self.left, self.right = self.split(extra)

    @staticmethod
    def split(extra):
        """Bars of context before and after the new bars."""
        left = 2 * ((16 - extra) // 4)
        return left, 16 - extra - left

    @classmethod
    def masked_plan(cls, codes, extra):
        """Move the surrounding two-bar codes to the edges and mask the middle."""
        left, right = (n // 2 for n in cls.split(extra))
        codes = torch.as_tensor(codes)
        x = torch.full_like(codes, -1)
        x[:, :left] = codes[:, 4 - left : 4]
        x[:, -right:] = codes[:, 4 : 4 + right]
        return x

    def copy_context(self, x, source):
        per_bar = x.shape[1] // 16
        a, b = self.left * per_bar, self.right * per_bar
        x[:, :a] = torch.as_tensor(source[:, 8 * per_bar - a : 8 * per_bar])
        x[:, -b:] = torch.as_tensor(source[:, 8 * per_bar : 8 * per_bar + b])
        return x

    def initialize(self, stage, x):
        x = super().initialize(stage, x)
        duet = self.score["duet"]
        if stage == "melody":
            return self.copy_context(x, duet[:, 0].reshape(len(x), 64, 4))
        if stage == "bass":
            return self.copy_context(x, duet[:, 1, ::4, None])
        self.copy_context(x, self.score[stage])
        if stage == "structure":
            # Links that cross the new bars get longer. Drop those that leave the window.
            pos = torch.arange(16)
            link = x[:, :, -1]
            crosses = (pos >= 16 - self.right) & (pos - link < 16 - self.right)
            link.add_(crosses.long() * self.extra)
            link.masked_fill_(link > pos, 0)
        return x


def stage_noise(seeds, stage, steps):
    """Draw all randomness up front, so composers with the same seed share it."""
    n, sizes, *_ = STAGES[stage]
    index = list(STAGES).index(stage)
    rng = [torch.Generator().manual_seed(17 * int(seed) + index) for seed in seeds]
    reveal = torch.stack([torch.randint(1, steps + 1, (n, len(sizes)), generator=g) for g in rng])
    u = torch.stack([torch.rand((n, sum(sizes)), generator=g) for g in rng])
    return reveal, gumbel(u.clamp_min(1.0e-10))


def stage_logits(model, stage, x, t, data, composer):
    """Predict all fields of one stage under a composer label."""
    data = dict(data, composer=composer)
    if stage in model.prompts:
        data["prompt"] = model.prompts[stage][composer]
    logits = torch.cat(model.stages[stage](x, t, data), dim=-1)
    if stage in ("melody", "bass"):
        bass = stage == "bass"
        correction, _, _ = model.residual(context(x, data, bass), t, data, bass)
        logits = logits + correction.flatten(2)
    return logits


@torch.inference_mode()
def sample_score(model, seeds, composer, layout, steps=40, temperature=0.88, guidance=2.0):
    """Run the four stages in order. Each one starts masked and reads the finished ones."""
    b = len(seeds)
    composer = torch.full((b,), LABELS.index(composer))
    data = dict(labels=torch.zeros(b, dtype=torch.long))  # no requested phrase ending

    for stage in model.stages:
        reveal, noise = stage_noise(seeds, stage, steps)
        x = anchors(data["skeleton"]) if stage == "melody" else torch.full_like(reveal, -1)
        x = layout.initialize(stage, x)

        for step in range(steps, 0, -1):
            update = (x < 0) & (reveal == step)
            if not update.any():
                continue
            t = torch.full((b,), step / steps)
            logits = stage_logits(model, stage, x, t, data, composer)
            neutral = stage_logits(model, stage, x, t, data, torch.zeros_like(composer))
            logits = layout.restrict(stage, neutral + guidance * (logits - neutral))
            draws = (logits / temperature + noise).split(STAGES[stage][1], dim=-1)
            for j, z in enumerate(draws):
                if stage == "structure" and j == 5:
                    # A backwards link cannot point outside the clip.
                    bar = torch.arange(16)
                    z = z.masked_fill(bar > bar[:, None], -torch.inf)
                x[:, :, j] = torch.where(update[:, :, j], z.argmax(-1), x[:, :, j])

        if stage == "melody":
            data["duet"] = torch.full((b, 2, STEPS), HOLD, dtype=torch.long)
            data["duet"][:, 0] = x.reshape(b, STEPS)
        elif stage == "bass":
            data["duet"][:, 1, ::4] = x[:, :, 0]
        else:
            data[stage] = x
    return {name: data[name].numpy() for name in ("structure", "skeleton", "duet")}


def half_bar_chords(score):
    return score["structure"][:, :, :2].reshape(len(score["structure"]), 32)


def sample_duets(model, seeds, composer, bpm):
    """Return 30 seconds of melody and bass [batch, 2, steps] with their half-bar chords."""
    if bpm not in TEMPOS:
        raise ValueError(f"Choose a BPM from {TEMPOS}")
    codes = sample_plan(model.planner, seeds, composer)
    score = sample_score(model, seeds, composer, PlanLayout(codes))
    duet, chords = score["duet"], half_bar_chords(score)
    if bpm <= 128:
        # Slower clips need fewer bars, so keep the ending.
        return duet[:, :, -2 * bpm :], chords[:, -bpm // 4 :]

    # Faster clips need more bars. Diffuse them between the two eight-bar halves.
    extra = bpm // 8 - 16
    new_seeds = [seed + 1000003 for seed in seeds]
    known = BridgeLayout.masked_plan(codes, extra)
    bridge = BridgeLayout(
        score, sample_plan(model.planner, new_seeds, composer, initial=known), extra
    )
    fill = sample_score(model, new_seeds, composer, bridge)
    a, b = bridge.left, bridge.left + extra
    middle, middle_chords = fill["duet"][:, :, 16 * a : 16 * b], half_bar_chords(fill)
    return (
        np.concatenate([duet[:, :, :128], middle, duet[:, :, 128:]], 2),
        np.concatenate([chords[:, :16], middle_chords[:, 2 * a : 2 * b], chords[:, 16:]], 1),
    )


@torch.inference_mode()
def sample_voicings(net, duet, chords, composer, seed, temperature=0.95, guidance=1.4, steps=32):
    """Add up to two notes above or below the sounding bass on every eighth note."""
    x = torch.from_numpy(voicing_context(duet[None], chords[None]))
    rng = torch.Generator().manual_seed(17 * int(seed) + 9)
    n = x.size(1)
    low, top = x[0, :, 0], x[0, :, 2]
    # Added notes need a sounding bass, must fit the piano and stay below the melody.
    offsets = net.vocab[None, :, :2]
    pitches = low[:, None, None] + offsets
    fits = (low[:, None, None] < OFF) & (pitches >= 0) & (pitches < top[:, None, None])
    valid = ((offsets == 0) | fits).all(-1)
    u = torch.rand(n, len(net.vocab), generator=rng)
    noise = gumbel(u.clamp(1.0e-8, 1.0 - 1.0e-7))
    reveal = torch.randint(1, steps + 1, (n,), generator=rng)
    label = torch.tensor([0, LABELS.index(composer)])
    y = torch.full((n,), -1)
    for k in range(steps, 0, -1):
        mask = reveal == k
        if not mask.any():
            continue
        t = torch.full((2,), k / steps)
        neutral, conditional = net(y.expand(2, -1), t, x.expand(2, -1, -1), label)
        logits = neutral + guidance * (conditional - neutral)
        z = (logits / temperature + noise).masked_fill(~valid, -torch.inf)
        y[mask] = z[mask].argmax(1)
    return net.vocab[y].numpy(), low.numpy()
