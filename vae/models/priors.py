"""Autoregressive melody, phrase memory and accompaniment."""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from vae.settings import CODEBOOK_SIZE, LABELS, WINDOW_STEPS


def draw(logits, rng):
    """Use matching random noise across composer labels for paired listening."""
    n, width = logits.shape
    groups = len(LABELS)
    noise = torch.empty(n // groups, width, device=logits.device).exponential_(generator=rng)
    return (logits.float() - noise.log().repeat(groups, 1)).argmax(-1)


def objective(logits, target):
    return F.cross_entropy(logits.float(), target, reduction="sum", ignore_index=-100)


def conditional_top_p(logits, p):
    """Truncate the pitch distribution without changing the chance of a rest."""
    if p == 1:
        return logits
    raw = logits[:, 1:].float()
    z, ix = raw.sort(dim=-1, descending=True)
    prob = z.softmax(-1)
    drop = prob.cumsum(-1) - prob >= p
    limited = raw.masked_fill(drop.scatter(1, ix, drop), -torch.inf)
    limited = limited + (raw.logsumexp(-1, keepdim=True) - limited.logsumexp(-1, keepdim=True))
    return torch.cat((logits[:, :1].float(), limited), -1)


class MelodyGRU(nn.Module):
    def __init__(self, cfg, vocab):
        super().__init__()
        self.size = len(vocab)
        keys = torch.as_tensor(vocab, dtype=torch.long)
        self.register_buffer(
            "pairs", torch.stack((keys // CODEBOOK_SIZE, keys % CODEBOOK_SIZE), -1)
        )
        d, h, c = cfg["melody_dim"], cfg["melody_hidden"], cfg["composer_dim"]
        self.token = nn.Embedding(self.size + 2, d)  # input-only OOV and BOS
        self.position = nn.Embedding(WINDOW_STEPS, d)
        self.composer = nn.Embedding(len(LABELS), c)
        self.gru = nn.GRU(d + c, h, cfg["melody_layers"], batch_first=True)
        self.head = nn.Linear(h, self.size)

    def context(self, previous, labels, start=0, state=None):
        n = previous.size(1)
        x = self.token(previous) + self.position.weight[start : start + n]
        style = self.composer(labels)[:, None].expand(-1, n, -1)
        return self.gru(torch.cat((x, style), -1), state)


class AccompanimentGRU(nn.Module):
    """Predict the three accompaniment codes given melody, composer and previous codes."""

    def __init__(self, cfg, empty):
        super().__init__()
        self.register_buffer("empty", torch.as_tensor(empty, dtype=torch.long))
        d, c = cfg["code_dim"], cfg["composer_dim"]
        g, h, b = cfg["global_hidden"], cfg["local_hidden"], cfg["context_hidden"]
        self.melody = nn.Embedding(CODEBOOK_SIZE, d)
        self.context = nn.GRU(2 * d, b, batch_first=True, bidirectional=True)
        self.composer = nn.Embedding(len(LABELS), c)
        self.codes = nn.Embedding(CODEBOOK_SIZE + 1, d)
        self.global_gru = nn.GRU(3 * d + 2 * b + c, g, batch_first=True)
        self.initial = nn.Linear(g, h)
        self.slot = nn.Embedding(3, d)
        self.local = nn.GRU(2 * d, h, batch_first=True)
        self.head = nn.Linear(h, CODEBOOK_SIZE)

    def condition(self, mel, labels):
        x, _ = self.context(self.melody(mel).flatten(-2))
        style = self.composer(labels)[:, None].expand(-1, mel.size(1), -1)
        return torch.cat((x, style), -1)

    def history(self, prev, cond, state=None):
        return self.global_gru(torch.cat((self.codes(prev).flatten(-2), cond), -1), state)

    def forward(self, tokens, codes, labels):
        mel, acc = codes[:, :, :2], codes[:, :, 2:]
        cond = self.condition(mel, labels)
        prev = F.pad(acc[:, :-1], (0, 0, 1, 0), value=CODEBOOK_SIZE)
        ctx, _ = self.history(prev, cond)
        target = acc.flatten(0, 1)
        h0 = self.initial(ctx.flatten(0, 1)).tanh().unsqueeze(0)
        prev = self.codes(F.pad(target[:, :-1], (1, 0), value=CODEBOOK_SIZE))
        x = torch.cat((prev, self.slot.weight.expand_as(prev)), -1)
        z, _ = self.local(x, h0)
        return self.head(z.flatten(0, 1)), target.flatten()


def pitch_table(train):
    # Only the training split contributes to the token-to-key mapping.
    size = len(train.vocab)
    hist = np.zeros((size, 89), dtype=np.int64)
    for lo in range(0, len(train), 1024):
        sl = slice(lo, lo + 1024)
        pair = train.tokens[sl] * 89 + train.pitch[sl]
        hist += np.bincount(pair.ravel(), minlength=hist.size).reshape(hist.shape)
    table = hist.argmax(1)
    if table[0] or not table[1:].all() or not hist.sum(1).all():
        raise ValueError("Unexpected rest code or unused melody token")
    print(f"Train token-to-pitch agreement {hist.max(1).sum() / hist.sum():.5%}")
    return torch.as_tensor(np.r_[table, 0, 0], dtype=torch.long)  # OOV and BOS


class MelodyPrior(nn.Module):
    """Score melody tokens with a GRU and retrieve earlier five-note phrases."""

    def __init__(self, cfg, vocab, table):
        super().__init__()
        self.base = MelodyGRU(cfg, vocab)
        width = cfg["memory_dim"]
        self.register_buffer("pitch", table)
        self.register_buffer(
            "available", torch.bincount(table[1 : self.base.size], minlength=89).bool()
        )
        self.interval = nn.Embedding(177, width // 4)
        self.encode = nn.Sequential(nn.Linear(width + 4, width), nn.SiLU(), nn.Linear(width, width))
        self.gate = nn.Sequential(
            nn.Linear(self.base.gru.hidden_size, width), nn.SiLU(), nn.Linear(width, 3)
        )

    def phrases(self, previous):
        # Entry n holds the nth known attack. All grid positions refer to
        # counts in the shifted stream, so the current target is never read.
        p = self.pitch[previous]
        active = p.ne(0)
        count = active.cumsum(1)
        ix = count * active
        keys = p.new_zeros((len(p), p.size(1) + 1)).scatter_add_(1, ix, p)
        t = torch.arange(p.size(1), device=p.device)
        times = torch.zeros_like(keys).scatter_add_(1, ix, active * t)
        dp = keys.diff(dim=1, prepend=keys[:, :1])
        dt = times.diff(dim=1, prepend=times[:, :1])
        moves = F.pad(dp, (3, 0)).unfold(1, 4, 1)
        gaps = F.pad(dt, (3, 0)).unfold(1, 4, 1).clamp_min(0).float().log1p()
        emb = self.interval(moves + 88).flatten(-2)
        phrase = self.encode(torch.cat((emb, gaps), -1))
        return count, keys, phrase.float()

    def retrieve(self, previous, context):
        count, keys, phrase = self.phrases(previous)
        n = context.size(1)
        q = count[:, -n:]
        s = torch.arange(keys.size(1), device=keys.device)
        # Compute distances in FP32. For incremental sampling only three
        # successive query vectors are needed, even for a long history.
        inc = n == 1
        if inc:
            qi = (q + s.new_tensor([-2, -1, 0])).clamp_min(0)
            query = phrase[torch.arange(len(keys), device=keys.device)[:, None], qi]
        else:
            query = phrase
        with torch.autocast(device_type=keys.device.type, enabled=False):
            dist = query.square().sum(-1, keepdim=True) + phrase.square().sum(-1)[:, None]
            dist = (dist - 2 * torch.bmm(query, phrase.transpose(1, 2))).clamp_min(0)
            dist = dist / phrase.size(-1) ** 0.5
        # s is the last observed note of a historical match. For offset h,
        # the original five-note prefix ends at s-h. The source's full
        # eight notes must finish before the live prefix starts (s+8 <= q).
        scores = []
        logits = self.gate(context).float()
        cost = 0.0
        for h in range(3):
            if inc:
                part = dist[:, 2 - h : 3 - h].roll(h, dims=2)
            else:
                part = dist.roll((h, h), dims=(1, 2)) if h else dist
            cost = cost + part
            cur = cost if inc else cost.gather(1, q[:, :, None].expand(-1, -1, len(s)))
            valid = (s >= 5 + h) & (s + 8 <= q[:, :, None])
            # Average over possible sources so a longer history alone cannot
            # push the gate towards recall. Invalid pitches are dropped below.
            count_valid = (q - 12 - h).clamp_min(1).float().log().unsqueeze(-1)
            scores.append(
                (logits[:, :, h : h + 1] - cur - count_valid).masked_fill(~valid, -torch.inf)
            )
        # Allow each of the three continuations to compete with a no-recall
        # option. A proposed interval is anchored to the latest live pitch.
        delta = keys.diff(dim=1, append=keys[:, -1:])
        goal = keys.gather(1, q)[:, :, None] + delta[:, None, :]
        goal = torch.where((goal > 0) & (goal <= 88), goal, 0)
        possible = self.available[goal]
        score = torch.cat(scores, -1).masked_fill(~possible.repeat(1, 1, 3), -torch.inf)
        prob = F.pad(score, (1, 0)).softmax(-1)
        votes = prob[:, :, 1:].reshape(len(q), n, 3, -1).sum(2)
        mass = votes.new_zeros((len(q), n, 89)).scatter_add_(2, goal, votes)
        return prob[:, :, :1], mass

    def adjust(self, previous, context, raw):
        stay, mass = self.retrieve(previous, context)
        # Shift only conditional pitch mass, keeping P(rest) and P(token|pitch).
        raw = raw.float()
        idx = self.pitch[1 : self.base.size].expand_as(raw[:, :, 1:])
        orig = torch.zeros_like(mass).scatter_add_(2, idx, raw[:, :, 1:].softmax(-1))
        factor = stay + mass / orig.clamp_min(torch.finfo(torch.float32).tiny)
        change = factor.clamp_min(torch.finfo(torch.float32).tiny).log().gather(2, idx)
        return raw + F.pad(change, (1, 0))

    @torch.inference_mode()
    def sample(self, labels, seed, top_p=1.0):
        rng = torch.Generator(device=labels.device).manual_seed(seed)
        hist = labels.new_full((len(labels), WINDOW_STEPS + 1), self.base.size + 1)
        state = None
        for t in range(WINDOW_STEPS):
            ctx, state = self.base.context(hist[:, t : t + 1], labels, t, state)
            raw = self.base.head(ctx)
            pred = self.adjust(hist[:, : t + 1], ctx, raw) if t >= 13 else raw
            hist[:, t + 1] = draw(conditional_top_p(pred[:, 0], top_p), rng)
        return self.base.pairs[hist[:, 1:]]

    def forward(self, tokens, codes, labels):
        previous = F.pad(tokens[:, :-1], (1, 0), value=self.base.size + 1)
        context, _ = self.base.context(previous, labels)
        logits = self.adjust(previous, context, self.base.head(context))
        target = tokens.flatten()
        return logits.flatten(0, 1), target.masked_fill(target == self.base.size, -100)


def make_melody(cfg, train):
    torch.manual_seed(cfg["seed"])
    return MelodyPrior(cfg, train.vocab, pitch_table(train))
