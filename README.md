# Composer-Style Piano Music Generation — v3

**ECE1553 Applied Deep Learning · Fall 2026 · Group 13**

The local v3 pipeline prepares MAESTRO and Aria-MIDI, trains style classifiers J and S,
pretrains P on Aria, fine-tunes B/C/D, and trains A/B0 from scratch. Evaluation writes
metrics, plots, and listening-test MIDI to the run directory.

## Run locally

1. Install the dependencies in your local Python environment. Python 3.10 on Windows
   with a CUDA-enabled PyTorch installation is the tested setup.

   ```powershell
   py -3.10 -m pip install -r requirements.txt
   ```

2. Open [ECE1553_composer_experiment_v3_local_auto.ipynb](./ECE1553_composer_experiment_v3_local_auto.ipynb)
   from the repository and select that environment as the kernel.
3. Run the notebook in order. With the default `TRAIN = False`, **Run All** opens
   saved results, if available, without downloading data or training. Set
   `TRAIN = True` to run the experiment. Use `QUICK = True` for a shorter run or
   leave it at `False` for the full schedule.

`ASSETS_ROOT` defaults to the sibling local experiment folder if its Aria cache
is present; otherwise it defaults to this checkout. Set `EXISTING_RUN` to view a
completed experiment. For a new run, keep the same `OUT_DIR` and settings to resume
from the last saved checkpoint, or choose another output directory to start over.

If `runs/v3_completed` is present, the notebook opens that run by default. Its
best model weights and results are separate from new training outputs. Set
`LOAD_MODEL` to a model name (for example, `"B"`) to load its weights into
`trained_model` without retraining. This is a completed-run snapshot, not an
optimizer checkpoint for resuming training.

## Layout

- [code_v3/](./code_v3/) — shared v3 implementation imported directly by the notebook.
- `data/` and `extra_data/` — MAESTRO and Aria caches. If absent, the training
  cells prepare them (fresh Aria extraction requires `tar`).
- `runs/` — checkpoints, report tables, plots, generated tokens, and MIDI.
- `exports/` — optional local copies of results.

Data and outputs are not tracked by Git. No prior experiment version is required.
