# Composer-conditioned piano generation

1. Download the official [MAESTRO v3.0.0 MIDI-only ZIP](https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-midi.zip) and extract it into `data/`. The CSV should be at `data/maestro-v3.0.0/maestro-v3.0.0.csv`, alongside the year folders containing the MIDI files.
2. From the project root, install the dependencies and open the notebook:

   ```sh
   python -m pip install -r requirements.txt
   jupyter notebook main.ipynb
   ```

Run both sections in [main.ipynb](./main.ipynb) to load the official splits and view the dataset overview. Git does not track the dataset or the empty model directories.

## Optional: export inputs for the Transformer branch

The existing Transformer reads split manifests and non-BPE REMI tokens, not the raw MAESTRO CSV. With the dataset and base dependencies installed, run these commands from this checkout's root:

```sh
python -m pip install miditok==3.1.0 "symusic>=0.6.0"
python -m shared.export_transformer_data
```

The export writes `train.csv`, `validation.csv`, `test.csv`, and `remi/` under `data/processed/`. Point the Transformer branch's `--data-root` at this checkout (the directory containing `data/`). For Colab, copy `data/processed/` into the Colab checkout or its data cache; the existing notebook's automatic preprocessing fallback still runs the old pipeline.

This export keeps every official split row. It does not apply the old notebook's cross-split composer/title exclusions. The shared loader and main notebook do not run tokenization.
