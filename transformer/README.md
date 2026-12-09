# Transformer

A decoder-only transformer over the shared REMI tokens, conditioned on composer. It reads the shared preprocessing output (`data/processed/`) and writes the shared output format: MIDI files plus a `manifest.csv`.

## What the model does

- **Composer label → prefix token.** A learned composer embedding sits in input slot 0.
- **Style adapters** (Generality-to-Mastery, 2025). After every 2nd block, `h ← h + MLP([h ; composer])`. They're zero-initialised, so training starts from the plain prefix model. Disable with `--adapter-every 0`, which reproduces v3 model B, as an ablation.
- **Classifier-free guidance.** The label is dropped to a null label 12% of the time in training (`--cfg-drop`). At sampling time, `logits = l_null + g·(l_cond − l_null)`.
- **Labels.** Bach, Beethoven, Chopin and Schubert, plus OTHER for every other composer and multi-composer arrangement. Liszt is held out entirely. Change these with `--composers`, `--holdout` and `--no-other`.
- **Sampling.** Training chunks start on a bar line, and composers are sampled equally often (`--no-balance` samples pieces by length instead).
- **Fixed-length generation.** `--bars N` stops each sample after exactly N bars. Pieces longer than the context use a sliding window.

| Preset | d_model | layers | heads | params |
|---|---|---|---|---|
| `tiny` | 192 | 4 | 6 | ~2M |
| `small` | 256 | 6 | 8 | ~5M (v3 size) |
| `base` | 384 | 8 | 6 | ~16M (default) |
| `large` | 512 | 12 | 8 | ~43M (GnM scale) |

Any other size: `--d-model`, `--n-layers`, `--n-heads` (d_model must divide by n_heads). The Colab notebook has a size-sweep cell that trains each preset for the same number of steps and tabulates parameters vs. best validation loss.

## Run on Colab

Open `transformer/colab_train.ipynb` in Colab and follow its setup cell. You edit and push locally; the notebook pulls your branch, caches the preprocessed data on Drive, trains (resuming after disconnects) and generates.

## Run locally

```sh
pip install -r requirements.txt torch
jupyter nbconvert --to notebook --execute preprocessing.ipynb   # once, creates data/processed
python -m transformer.train --data-root . --out runs/tf_small --preset small --max-steps 200   # quick check
python -m transformer.generate --ckpt runs/tf_small/best.pt --out generated/tf_small --n-per-composer 2 --bars 8
```

## Outputs

`--out` of `train`:
- `best.pt`: the best-validation weights, with the config and label map
- `state.pt`: the resume state
- `history.json`: validation loss, null-label loss, `label_gain` and per-composer loss at each evaluation
- `run.json`: the arguments, parameter count and piece counts per label

`label_gain` is the null-label loss minus the conditional loss. If it stays at about 0, the model is ignoring the composer label.

`--out` of `generate`:
- `midi/*.mid` and `tokens/*.json`
- `manifest.csv` with columns `sample_id, model, composer, label, guidance, seed, batch_row, bars, n_tokens, midi_path, tokens_path`
