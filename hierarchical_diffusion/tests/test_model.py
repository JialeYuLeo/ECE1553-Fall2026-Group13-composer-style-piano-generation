"""Run with `python -m unittest hierarchical_diffusion.tests.test_model`."""

import tempfile
import unittest
from pathlib import Path

import mido
import numpy as np
import torch

from hierarchical_diffusion.checkpoints import load_model
from hierarchical_diffusion.codebook import LOWER, UPPER, attack_table, unpack
from hierarchical_diffusion.generate import generate
from hierarchical_diffusion.midi import merge_notes
from hierarchical_diffusion.models.adapters import ADAPTED, ComposerAdapter
from hierarchical_diffusion.models.residual import Residual, context
from hierarchical_diffusion.models.stages import STAGES, PhraseDenoiser
from hierarchical_diffusion.sampling import PlanLayout, sample_plan, sample_score
from hierarchical_diffusion.settings import HOLD, OFF


def empty_score(batch):
    return dict(
        labels=torch.zeros(batch, dtype=torch.long),
        composer=torch.zeros(batch, dtype=torch.long),
        structure=torch.zeros(batch, 16, 6, dtype=torch.long),
        skeleton=torch.zeros(batch, 32, 2, dtype=torch.long),
        duet=torch.zeros(batch, 2, 256, dtype=torch.long),
    )


class TestNetworks(unittest.TestCase):
    def test_new_adapter_changes_nothing_and_freezes_the_base(self):
        for stage in ADAPTED:
            base = PhraseDenoiser(stage).eval()
            adapter = ComposerAdapter(base)
            data = dict(empty_score(2), composer=torch.tensor([0, 2]))
            x = torch.full((2, 64, len(STAGES[stage][1])), -1)
            expected = torch.stack(base(x, torch.ones(2), data), 2)
            out = torch.stack(adapter(x, torch.ones(2), data), 2)
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
            out.square().mean().backward()
            self.assertTrue(all(p.grad is None for p in base.parameters()))
            self.assertGreater(adapter.style.weight.grad[2].abs().sum().item(), 0)

    def test_networks_never_see_the_notes_they_predict(self):
        net = Residual().eval()
        for bass, stage in ((False, "melody"), (True, "bass")):
            base = PhraseDenoiser(stage).eval()
            data = empty_score(1)
            x, t = torch.full((1, 64, 1 if bass else 4), -1), torch.ones(1)

            def predict():
                correction, _, _ = net(context(x, data, bass), t, data, bass)
                return torch.stack(base(x, t, data), 2) + correction

            before = predict()
            data["duet"][:, int(bass)].random_(88)
            self.assertTrue(torch.equal(before, predict()))


class TestRepresentation(unittest.TestCase):
    def test_every_rhythm_fills_one_bar(self):
        for words in (UPPER, LOWER):
            self.assertEqual({sum(word) for word in words[1:]}, {8})
            self.assertEqual(attack_table(words).sum(1).tolist(), [len(word) for word in words])

    def test_melody_wins_when_two_parts_strike_the_same_key(self):
        duet = np.full((2, 16), HOLD)
        duet[0, 0], duet[1, 0] = 39, 27
        voicings = np.zeros((8, 3), int)
        voicings[0] = [12, 7, 2]  # key 39 again, and one new note
        rows = sorted(merge_notes(duet, voicings, np.full(8, 27)))
        self.assertEqual(rows, [(0, 480, 1, 55, 51), (0, 1920, 0, 60, 79), (0, 1920, 1, 48, 58)])


class TestReleasedWeights(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_model()

    def test_score_follows_the_plan(self):
        codes = sample_plan(self.model.planner, [1], "bach")
        score = sample_score(self.model, [1], "bach", PlanLayout(codes))
        chords, attacks = unpack(codes)
        np.testing.assert_array_equal(score["structure"][:, :, :2], chords)
        np.testing.assert_array_equal(score["duet"][:, 0] < OFF, attacks[:, 0])

    def test_clips_last_30_seconds_at_any_tempo(self):
        with tempfile.TemporaryDirectory() as folder:
            for bpm in (64, 128, 192):
                mid = mido.MidiFile(generate(self.model, "chopin", 7, bpm, Path(folder)))
                self.assertAlmostEqual(mid.length, 30, delta=0.0001)


if __name__ == "__main__":
    unittest.main()
