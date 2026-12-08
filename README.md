# Composer-Style Piano Music Generation — v3

**ECE1553 Applied Deep Learning · Fall 2026 · Group 13**

The local v3 pipeline prepares MAESTRO and Aria-MIDI, trains style classifiers J and S,
pretrains P on Aria, fine-tunes B/C/D, and trains A/B0 from scratch. Evaluation writes
metrics, plots, and listening-test MIDI to the run directory.

## Run locally

1. Install the dependencies using the Python environment you plan to select
   as your notebook kernel. Windows with Python 3.10 and CUDA-enabled PyTorch
   is the tested setup, not a requirement to use Python 3.10 specifically.

   ```powershell
   python -m pip install -r requirements.txt
   ```

2. Open [ECE1553_composer_experiment_v3_local_auto.ipynb](./ECE1553_composer_experiment_v3_local_auto.ipynb)
   from the repository and select that environment as the kernel.
3. **Run All** displays the included completed run without training or downloading.
   To set up datasets, set `SETUP_DATA = True`: the setup cell checks local files
   and downloads only what is missing, independently of `TRAIN`. Set `TRAIN = True`
   to train or resume. Use `QUICK = True` for a shorter training run.

`ASSETS_ROOT` defaults to this checkout. Set it to another directory only if
your local data is stored elsewhere. Set `EXISTING_RUN` to view a
completed experiment. For a new run, keep the same `OUT_DIR` and settings to resume
from the last saved checkpoint, or choose another output directory to start over.

The included [completed run](./runs/v3_completed/) opens by default. Its
best model weights and results are separate from new training outputs. Set
`LOAD_MODEL` to a model name (for example, `"B"`) to load its weights into
`trained_model` without retraining. This is a completed-run snapshot, not an
optimizer checkpoint for resuming training.

## Layout

- [composer_gen/](./composer_gen/) — shared v3 implementation imported by the notebook.
- `data/` and `extra_data/` — MAESTRO and Aria caches. The data setup cell
  checks them (fresh Aria extraction requires `tar`); training builds token caches.
- `runs/` — checkpoints, report tables, plots, generated tokens, and MIDI.
- `exports/` — optional local copies of results.

Only the completed v3 snapshot is tracked. Datasets, caches, and new training outputs
are not tracked by Git. No prior experiment version is required.
