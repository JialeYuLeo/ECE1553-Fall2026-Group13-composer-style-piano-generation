"""Load MAESTRO v3.0.0 metadata using the official dataset splits."""

from pathlib import Path

import pandas as pd


def load_data(data_dir, composers=None):
    """Return train, validation, and test metadata for the selected composers."""
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"MAESTRO dataset directory not found: {data_dir}")

    metadata_path = data_dir / "maestro-v3.0.0.csv"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"MAESTRO metadata CSV not found: {metadata_path}")

    columns = ["canonical_composer", "canonical_title", "split", "midi_filename", "duration"]
    metadata = pd.read_csv(metadata_path)[columns]
    if composers is not None:
        if isinstance(composers, str):
            composers = [composers]
        metadata = metadata.loc[metadata["canonical_composer"].isin(composers)].copy()

    dataset_root = data_dir.resolve()
    metadata["midi_path"] = metadata["midi_filename"].map(
        lambda filename: str(dataset_root / filename)
    )

    train = metadata.loc[metadata["split"] == "train"].reset_index(drop=True)
    val = metadata.loc[metadata["split"] == "validation"].reset_index(drop=True)
    test = metadata.loc[metadata["split"] == "test"].reset_index(drop=True)
    return train, val, test
