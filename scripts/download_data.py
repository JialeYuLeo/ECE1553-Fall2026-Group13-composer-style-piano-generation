"""Download the MAESTRO v3 MIDI dataset for the project."""

from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

DATASET_URL = (
    "https://storage.googleapis.com/magentadata/datasets/"
    "maestro/v3.0.0/maestro-v3.0.0-midi.zip"
)
ARCHIVE = DATA_DIR / "maestro-v3.0.0-midi.zip"
METADATA = DATA_DIR / "maestro-v3.0.0" / "maestro-v3.0.0.csv"


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if METADATA.exists():
        print(f"MAESTRO metadata already exists: {METADATA}")
        return

    if not ARCHIVE.exists():
        temporary = ARCHIVE.with_suffix(".zip.part")
        print("Downloading MAESTRO v3 MIDI...")
        urlretrieve(DATASET_URL, temporary)
        temporary.replace(ARCHIVE)

    print("Extracting dataset...")
    with ZipFile(ARCHIVE) as archive:
        archive.extractall(DATA_DIR)

    if not METADATA.exists():
        raise FileNotFoundError(f"Dataset metadata not found: {METADATA}")

    print(f"Dataset ready: {METADATA}")


if __name__ == "__main__":
    main()