# Composer-conditioned piano generation

1. From the project root, install the dependencies and open the notebook:

   ```sh
   python -m pip install -r requirements.txt
   jupyter notebook main.ipynb
   ```

2. Run [main.ipynb](./main.ipynb) from top to bottom. Its first code cell downloads and extracts the official [MAESTRO v3.0.0 MIDI-only ZIP](https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-midi.zip) if the metadata CSV is missing. The remaining cells load the official splits and display the dataset overview.

Git does not track the dataset or the empty model directories.

## Optional: export inputs for the Transformer branch

The existing Transformer reads split manifests and non-BPE REMI tokens, not the raw MAESTRO CSV. With the dataset and base dependencies installed, install the export dependencies once:

```sh
python -m pip install miditok==3.1.0 "symusic>=0.6.0"
```

In [main.ipynb](./main.ipynb), set `EXPORT_TRANSFORMER = True` in the final cell and run it after the dataset is available. Leave it `False` to skip export. Alternatively, open [export_transformer_data.py](./shared/export_transformer_data.py) in VS Code and choose **Run Python File**.

The export writes `train.csv`, `validation.csv`, `test.csv`, and `remi/` under `data/processed/`. Point the Transformer branch's `--data-root` at this checkout (the directory containing `data/`). For Colab, copy `data/processed/` into the Colab checkout or its data cache; the existing notebook's automatic preprocessing fallback still runs the old pipeline.

This export keeps every official split row. It does not apply the old notebook's cross-split composer/title exclusions. The shared loader and main notebook do not run tokenization.
