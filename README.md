# Run preprocessing

```sh
python -m pip install -r requirements.txt
jupyter notebook preprocessing.ipynb
```

Run all cells in [preprocessing.ipynb](./preprocessing.ipynb). The notebook downloads MAESTRO MIDI automatically when `AUTO_DOWNLOAD = True`. To download it manually, extract the [MIDI-only ZIP](https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-midi.zip) into `data/raw/`.

For each split, read `data/processed/train.csv`, `validation.csv`, or `test.csv` as an index. Load REMI token IDs from the JSON at `remi_path`, or load the piano roll with `np.load(pianoroll_path)` and read `velocities` or `onsets`. Both paths are relative to the repo root.

Run All uses the original splits and skips the reported composer/title groups that span splits. Set `EXCLUDE_CROSS_SPLIT_COMPOSITIONS = False` to stop instead.

## Official GnM baselines

The two official GnM baseline workflows (released checkpoint and MAESTRO fine-tune), with commands for the shared evaluation metrics, are documented in [gnm_baseline/README.md](./gnm_baseline/README.md). For a Google Colab workflow that writes 30-second MIDI samples into Google Drive, open [gnm_baseline/gnm_colab.ipynb](./gnm_baseline/gnm_colab.ipynb) in Colab.
