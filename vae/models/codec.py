"""Two EMA codebooks, one label-conditioned piano decoder."""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from vae.runtime import DEVICE
from vae.settings import LABELS, STEPS

KEYS = 88
ROLES = ("melody", "accompaniment")


def pack(clips, labels, cfg, device=DEVICE):
    """Index 0 contains the highest attack. Lower keys have ascending ranks 1..N."""
    size = cfg["max_simultaneous"]
    buf = np.zeros((len(clips), STEPS, size, 2), dtype=np.int64)
    lengths = np.array([len(a) for a in clips])
    if lengths.sum():
        b = np.repeat(np.arange(len(clips)), lengths)
        t, p, d = np.concatenate(clips).astype(np.int64).T
        same = (b[1:] == b[:-1]) & (t[1:] == t[:-1])
        if (
            np.any(same & (p[1:] <= p[:-1]))
            or t.min() < 0
            or t.max() >= STEPS
            or p.min() < 21
            or p.max() > 108
            or d.min() < 1
            or d.max() > STEPS
        ):
            raise ValueError("Expected unique ascending keys per onset on the piano grid")
        start = np.flatnonzero(np.r_[True, ~same])
        counts = np.diff(np.r_[start, len(t)])
        if counts.max() > size:
            raise ValueError("Chord exceeds decoder capacity. No truncation is allowed.")
        rank = np.arange(len(t)) - np.repeat(start, counts) + 1
        rank[start + counts - 1] = 0
        buf[b, t, rank, 0] = p - 20
        buf[b, t, rank, 1] = d
    return (
        torch.as_tensor(buf, device=device),
        torch.as_tensor(np.asarray(labels), device=device, dtype=torch.long),
    )


def unroll(packed):
    """Return role-separated raw note lists before MIDI canonicalization."""
    a = packed.detach().cpu().numpy()

    def part(x):
        t, j = np.nonzero(x[..., 0])
        return np.column_stack((t, x[t, j, 0] + 20, x[t, j, 1])).astype(int)

    return {
        role: [part(x) for x in a[:, :, sl]]
        for role, sl in zip(ROLES, (slice(None, 1), slice(1, None)))
    }


def combine(parts):
    scores = []
    for a, b in zip(parts["melody"], parts["accompaniment"]):
        v = np.concatenate((a, b))
        scores.append(v[np.lexsort((v[:, 1], v[:, 0]))])
    return scores


class Dictionary(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        k, d = cfg["codes"], cfg["dim"]
        self.decay = cfg["ema_decay"]
        self.register_buffer("book", torch.zeros(k, d))
        self.register_buffer("sums", torch.zeros(k, d))
        self.register_buffer("mass", torch.ones(k))
        self.register_buffer("initialized", torch.tensor(False))

    @staticmethod
    def nearest(x, book):
        return (book.square().sum(1) - 2 * x @ book.T).argmin(-1)

    @torch.no_grad()
    def initialize(self, sample):
        if not len(sample):
            raise ValueError("No training events for dictionary initialization")
        k = len(self.book)
        sample = sample[torch.randperm(len(sample), device=sample.device)[: k * 16]]
        means = sample[torch.arange(k, device=sample.device) % len(sample)]
        for _ in range(8):
            choice = self.nearest(sample, means)
            count = means.new_zeros(k).index_add_(0, choice, means.new_ones(len(choice)))
            total = torch.zeros_like(means).index_add_(0, choice, sample)
            means = torch.where(count[:, None] > 0, total / count[:, None].clamp_min(1), means)
        self.book.copy_(means)
        self.sums.copy_(means)
        self.mass.fill_(1)
        self.initialized.fill_(True)

    @torch.no_grad()
    def update(self, x, ids, mask):
        weights = mask.float()
        counts = torch.zeros_like(self.mass).index_add_(0, ids, weights)
        total = torch.zeros_like(self.sums).index_add_(0, ids, x * weights[:, None])
        self.mass.lerp_(counts, 1 - self.decay)
        self.sums.lerp_(total, 1 - self.decay)
        # Replace dead entries using valid vectors only, outside the evaluation path.
        dead = self.mass < 0.01
        idx = torch.multinomial(weights, len(dead), replacement=True)
        self.sums.copy_(torch.where(dead[:, None], x[idx], self.sums))
        self.mass.masked_fill_(dead, 1)
        self.book.copy_(self.sums / self.mass[:, None])

    def forward(self, z, valid):
        with torch.autocast(z.device.type, enabled=False):
            z = z.float()
            x = z.detach().reshape(-1, z.size(-1))
            mask = valid.unsqueeze(-1).expand(z.shape[:-1]).reshape(-1)
            if self.training and not self.initialized:
                self.initialize(x[mask])
            ids = self.nearest(x, self.book)
            q = self.book[ids].view_as(z)
            if self.training:
                self.update(x, ids, mask)
            cost = ((z - q).square().mean((-1, -2)) * valid).sum() / valid.sum().clamp_min(1)
            discrete = z + (q - z).detach() if self.training else q
            return discrete, ids.view(z.shape[:-1]).masked_fill(~valid[..., None], -1), cost

    def lookup(self, ids):
        return self.book[ids.clamp_min(0)] * (ids >= 0)[..., None]


class Stream(nn.Module):
    def __init__(self, cfg, ranks, slots):
        super().__init__()
        d, w = cfg["dim"], cfg["width"]
        self.slots, self.ranks = slots, ranks
        self.pitch = nn.Embedding(KEYS + 1, d, padding_idx=0)
        self.duration = nn.Embedding(STEPS + 1, d, padding_idx=0)
        self.encoder = nn.Sequential(
            nn.Linear(2 * ranks * d, w), nn.LayerNorm(w), nn.GELU(), nn.Linear(w, slots * d)
        )
        self.norm = nn.LayerNorm(d)
        self.quantizer = Dictionary(cfg)
        self.decoder = nn.Sequential(nn.Linear(slots * d, w), nn.LayerNorm(w), nn.GELU())
        self.count = nn.Linear(w, ranks + 1)
        self.events = nn.Linear(w, ranks * (KEYS + STEPS))

    def encode(self, x):
        emb = torch.cat((self.pitch(x[..., 0]), self.duration(x[..., 1])), dim=-1).flatten(2)
        z = self.encoder(emb)
        if self.ranks == 1 and self.slots == 2:
            z = z + emb
        z = self.norm(z.unflatten(-1, (self.slots, -1)))
        # Silent time steps are genuine symbols in both dictionaries.
        valid = torch.ones(z.shape[:2], device=z.device, dtype=torch.bool)
        return self.quantizer(z, valid)

    def outputs(self, x):
        scores = self.events(x).unflatten(-1, (self.ranks, KEYS + STEPS))
        return self.count(x), *scores.split((KEYS, STEPS), dim=-1)


class PianoVQ(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        w = cfg["width"]
        self.melody = Stream(cfg, 1, cfg["melody_slots"])
        self.accompaniment = Stream(cfg, cfg["max_simultaneous"] - 1, cfg["accompaniment_slots"])
        self.register_buffer("styles", torch.eye(len(LABELS)), persistent=False)
        self.fusion = nn.Sequential(
            nn.Conv1d(2 * w + len(LABELS), w, 3, padding=1), nn.GELU(), nn.Conv1d(w, 2 * w, 1)
        )

    def encode(self, x):
        m, mi, mc = self.melody.encode(x[:, :, :1])
        a, ai, ac = self.accompaniment.encode(x[:, :, 1:])
        cost = (mc * m.size(2) + ac * a.size(2)) / (m.size(2) + a.size(2))
        return (m, a), (mi, ai), cost

    def logits(self, q, labels):
        m, a = q
        lead = self.melody.decoder(m.flatten(2))
        lower = self.accompaniment.decoder(a.flatten(2))
        style = self.styles[labels][:, None].expand(-1, lead.size(1), -1)
        features = torch.cat((lead, lower, style), dim=2)
        fm, fa = self.fusion(features.transpose(1, 2)).transpose(1, 2).chunk(2, dim=-1)
        return self.melody.outputs(lead + fm), self.accompaniment.outputs(lower + fa)

    def decode(self, codes, labels):
        # No reference notes, onset masks, target counts, or continuous skip paths.
        m, a = codes
        q = self.melody.quantizer.lookup(m), self.accompaniment.quantizer.lookup(a)
        return prediction(self.logits(q, labels))

    def forward(self, x, labels):
        q, codes, cost = self.encode(x)
        logits = self.logits(q, labels)
        ce = sum(symbol_loss(s, target) for s, target in zip(logits, (x[:, :, :1], x[:, :, 1:])))
        return ce, cost, codes


def symbol_loss(scores, target):
    counts, pitch, length = scores
    gold = target[..., 0].ne(0).sum(-1)
    loss = F.cross_entropy(counts.flatten(0, 1).float(), gold.flatten(), reduction="sum")
    for logits, values in ((pitch, target[..., 0]), (length, target[..., 1])):
        loss = loss + F.cross_entropy(
            logits.flatten(0, -2).float(), values.flatten() - 1, ignore_index=-1, reduction="sum"
        )
    return loss


def prediction(logits):
    results = []
    for count, pitch, length in logits:
        keys = torch.arange(pitch.size(2), device=pitch.device)
        active = keys < count.argmax(-1, keepdim=True)
        notes = torch.stack((pitch.argmax(-1) + 1, length.argmax(-1) + 1), dim=-1)
        results.append(notes * active[..., None])
    return torch.cat(results, dim=2)
