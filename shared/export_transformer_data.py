"""Export the legacy non-BPE REMI inputs expected by the Transformer branch."""

import json
from pathlib import Path

from miditok import REMI, TokenizerConfig
from symusic import Score

if __package__:
    from .data_loader import load_data
else:
    from data_loader import load_data


def export_transformer_data(project_root):
    """Write split manifests, REMI tokens, and the tokenizer for this checkout."""
    project_root = Path(project_root)
    frames = load_data(project_root / "data" / "maestro-v3.0.0")
    processed_dir = project_root / "data" / "processed"
    remi_dir = processed_dir / "remi"
    remi_dir.mkdir(parents=True, exist_ok=True)

    # Match the non-BPE settings from the legacy preprocessing notebook.
    piano_programs = list(range(8))
    tokenizer = REMI(TokenizerConfig(
        pitch_range=(21, 109),
        beat_res={(0, 4): 8, (4, 12): 4},
        use_velocities=True,
        num_velocities=32,
        use_note_duration_programs=piano_programs,
        use_tempos=True,
        num_tempos=32,
        tempo_range=(40, 250),
        use_time_signatures=True,
        time_signature_range={4: [2, 3, 4, 5, 6, 7], 8: [3, 5, 6, 7, 9, 12]},
        use_programs=True,
        programs=piano_programs,
        one_token_stream_for_programs=True,
    ))

    manifests = {}
    for split, frame in zip(("train", "validation", "test"), frames):
        remi_paths = []
        for row in frame.itertuples(index=False):
            # Keep the MIDI-relative name and year to avoid filename collisions.
            token_path = remi_dir / Path(row.midi_filename).with_suffix(".json")
            sequence = tokenizer.encode(Score(row.midi_path))
            if not sequence.ids or not any(token.startswith("Pitch_") for token in sequence.tokens):
                raise ValueError(f"No REMI pitch tokens in {row.midi_path}")
            token_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"ids": sequence.ids, "are_ids_encoded": sequence.are_ids_encoded}
            token_path.write_text(json.dumps(payload), encoding="utf-8")
            remi_paths.append(token_path.relative_to(project_root).as_posix())

        manifests[split] = frame.rename(columns={"canonical_composer": "composer"}).assign(
            remi_path=remi_paths,
            remi_valid=True,
        )

    tokenizer.save(remi_dir / "tokenizer.json")
    for split, manifest in manifests.items():
        manifest.to_csv(processed_dir / f"{split}.csv", index=False, encoding="utf-8-sig")
    return {split: len(manifest) for split, manifest in manifests.items()}


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    for split, count in export_transformer_data(project_root).items():
        print(f"{split}: {count} MIDI files exported")
