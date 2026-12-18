"""Load the trained networks and check that they belong together."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import torch

from hierarchical_diffusion.codebook import vocabulary_digest
from hierarchical_diffusion.models.adapters import ADAPTED, ComposerAdapter
from hierarchical_diffusion.models.planner import Planner
from hierarchical_diffusion.models.polyphony import PolyphonicBass
from hierarchical_diffusion.models.residual import Residual
from hierarchical_diffusion.models.stages import STAGES, PhraseDenoiser
from hierarchical_diffusion.settings import WEIGHTS


@dataclass
class Model:
    planner: Planner
    stages: dict  # structure, skeleton, melody and bass denoisers
    residual: Residual
    prompts: dict  # composer embeddings for the structure and skeleton stages
    polyphony: PolyphonicBass


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def save(path, state):
    """Replace the file only after the new one is complete."""
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def require(condition, name):
    # Each network is trained on top of frozen earlier ones and stores their SHA-256.
    if not condition:
        raise ValueError(
            f"{name} was trained with different earlier checkpoints. "
            "Retrain it, or restore the files it was trained with."
        )


def load_stages(folder):
    nets, hashes = {}, {}
    for stage in STAGES:
        path = folder / f"{stage}.pt"
        net = PhraseDenoiser(stage)
        net.load_state_dict(read(path)["model"])
        nets[stage] = net.requires_grad_(False).eval()
        hashes[stage] = digest(path)
    return nets, hashes


def load_residual(path, style=True):
    state = read(path)
    net = Residual()
    if style:
        net.enable_style()
    net.load_state_dict(state["model"])
    return net.eval(), state


def load_backbone(folder):
    """Load the frozen cascade with its residual network and composer prompts."""
    stages, hashes = load_stages(folder)
    residual, info = load_residual(folder / "residual.pt")
    prompts = read(folder / "composer_prompts.pt")
    require(info["bases"] == hashes, "residual.pt")
    require(prompts["bases"] == hashes, "composer_prompts.pt")
    require(prompts["parent"] == info["parent"], "residual.pt")
    return stages, residual.requires_grad_(False), prompts["tables"]


def load_model(folder=WEIGHTS):
    """Load everything that generation needs."""
    folder = Path(folder)
    stages, residual, prompts = load_backbone(folder)

    adapters = read(folder / "composer_adapters.pt")
    parents = {digest(folder / name) for name in ("residual.pt", "composer_prompts.pt")}
    require(set(adapters["parents"].values()) == parents, "composer_adapters.pt")
    for stage in ADAPTED:
        stages[stage] = ComposerAdapter(stages[stage])
        stages[stage].style.load_state_dict(adapters[stage])
        stages[stage].eval()

    state = read(folder / "planner.pt")
    require(state["vocabulary"] == vocabulary_digest(), "planner.pt")
    planner = Planner()
    planner.load_state_dict(state["model"])

    state = read(folder / "polyphonic_bass.pt")
    require(state["parent"] == digest(folder / "composer_adapters.pt"), "polyphonic_bass.pt")
    polyphony = PolyphonicBass(state["model"]["vocab"])
    polyphony.load_state_dict(state["model"])
    return Model(planner.eval(), stages, residual, prompts, polyphony.eval())
