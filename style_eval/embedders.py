"""Clip embedders.

AriaEmbedder: the Aria embedding model (Bradshaw et al. 2025; loubb/aria-medium-embedding),
  trained to map slices of solo-piano performances with the same composition/performance
  attributes to nearby points. Inputs up to 2048 tokens; the embedding is read at the
  end-of-sequence token. Needs: pip install transformers git+https://github.com/EleutherAI/aria-utils.git
FeatureEmbedder: a small hand-made descriptor (pitch-class / register / interval / rhythm
  histograms). Weak, but needs nothing and serves as a sanity baseline and for tests.
"""
from __future__ import annotations

import numpy as np
from symusic import Score


class FeatureEmbedder:
    name = "features"

    def embed(self, midi_path) -> np.ndarray:
        s = Score(str(midi_path)).to("second")
        notes = sorted((n.time, n.duration, n.pitch, n.velocity) for t in s.tracks for n in t.notes)
        if not notes:
            return np.zeros(64, dtype=np.float32)
        on = np.array([n[0] for n in notes]); du = np.array([n[1] for n in notes])
        pi = np.array([n[2] for n in notes]); ve = np.array([n[3] for n in notes])
        span = max(on[-1] - on[0], 1e-3)
        f = []
        f += list(np.bincount(pi % 12, minlength=12) / len(pi))                       # pitch classes
        f += list(np.histogram(pi, bins=8, range=(21, 109))[0] / len(pi))             # register
        iv = np.diff(pi)
        f += list(np.histogram(np.clip(iv, -12, 12), bins=13, range=(-12.5, 12.5))[0] / max(1, len(iv)))
        ioi = np.diff(on); ioi = ioi[ioi > 0.01]
        f += list(np.histogram(np.log2(np.clip(ioi, 0.02, 4)), bins=8, range=(np.log2(0.02), 2))[0]
                  / max(1, len(ioi)))                                                 # rhythm
        f += list(np.histogram(np.log2(np.clip(du, 0.02, 8)), bins=8, range=(np.log2(0.02), 3))[0]
                  / len(du))                                                          # durations
        f += [len(pi) / span / 20, np.mean(ve) / 127, np.std(pi) / 24, (pi.max() - pi.min()) / 88]
        grid = np.arange(on[0], on[-1], 0.05)
        poly = [np.sum((on <= t) & (on + du > t)) for t in grid] if len(grid) else [1]
        f += [np.mean(poly) / 10, np.mean(np.array(poly) > 0)]
        v = np.zeros(64, dtype=np.float32); v[:len(f)] = f
        return v


class AriaEmbedder:
    name = "aria"
    MAX_LEN = 2048

    def __init__(self, device=None, repo="loubb/aria-medium-embedding"):
        import torch
        import transformers
        if int(transformers.__version__.split(".")[0]) >= 5:
            raise ImportError(
                f"transformers {transformers.__version__} is installed, but the Aria model code needs "
                "transformers 4.x (pip install 'transformers>=4.45,<5', then restart the Python session).")
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True).to(self.device).eval()
        self.tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
        self.eos = self.tok.eos_token_id

    def embed(self, midi_path) -> np.ndarray:
        torch = self.torch
        ids = self.tok.encode_from_file(str(midi_path), return_tensors="pt").input_ids
        if ids.size(1) > self.MAX_LEN:                     # model card: truncate, end with EOS
            ids = ids[:, :self.MAX_LEN].clone()
            ids[0, -1] = self.eos
        elif ids[0, -1].item() != self.eos:
            ids = torch.cat([ids, torch.tensor([[self.eos]])], dim=1)
        with torch.no_grad(), torch.autocast(self.device, enabled=self.device == "cuda"):
            out = self.model.forward(input_ids=ids.to(self.device))[0].squeeze(0)
        if out.dim() == 2:                                 # per-position output: take EOS
            out = out[-1]
        return out.float().cpu().numpy()


def make_embedder(name: str, **kw):
    if name == "aria":
        return AriaEmbedder(**kw)
    if name == "features":
        return FeatureEmbedder()
    raise ValueError(name)
