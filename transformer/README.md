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
- `manifest.csv` with columns `sample_id, model, composer, label, guidance, seed, batch_row, bars, n_tokens, midi_path, tokens_path`, then `candidates, rank_by, label_llr_sum, label_llr_mean, label_llr_sum_median_candidates, prompt_split, prompt_source, prompt_start_bar, prompt_bars, copy_frac16, midi_full_path` (empty when the options below are off)

## Expressive preprocessing (optional)

`transformer/preprocess.py` builds a variant of the shared data with the same clean-up the GnM MAESTRO pipeline uses (`transformer/expressive.py`, ported from `gnm/sustain.py` and `gnm/retime.py`), then tokenizes it with the **shared tokenizer**, so the vocabulary and model are unchanged:

1. **Sustain pedal.** Notes last until the pedal lifts (MAESTRO stores the pedal as CC64, which REMI doesn't encode).
2. **Beat re-timing** (`--retime beats`, default). Each performance is beat-tracked (librosa) and rewritten so its beats are quarter notes, with an estimated 3/4 or 4/4 meter: REMI bars and positions become musical rather than clock slots of the nominal 120 BPM grid.
3. **Per-bar tempo** (`--tempo bar`, default). A tempo change at every bar start (REMI `Tempo_` tokens), so playback follows the performer's tempo bar by bar. `--tempo steady` flattens the piece to one tempo.

```sh
python -m transformer.preprocess --data-root . --out data/processed_expressive              # all three steps
python -m transformer.preprocess --data-root . --out data/processed_sustain --retime none   # sustain only
python -m transformer.train --data-root . --processed-dir data/processed_expressive --out runs/tf_base_expressive --preset base
```

It needs the raw MAESTRO MIDI in `data/raw` (the shared preprocessing downloads it) and `mido` + `librosa`. The output folder has the same layout as `data/processed` plus `prep_*` columns and `prep_info.json` (steps, failures, token-count change, meter counts, tempo spread). Checkpoints record `processed_dir`, and `generate.py` takes prompts from it.

**Trade-off.** On synthetic performances with rubato, the shared tokens keep note onsets within ~16 ms of the performance (apart from a uniform ~1% speed-up from REMI's tempo bins), while the re-timed tokens are ~60 ms off (median; ~140 ms at the 90th percentile): one tempo per bar plus REMI's 32 linear tempo bins smooth out rubato *within* a bar. Meter was found correctly for 36/36 synthetic pieces, but the beat tracker can lock onto twice the tempo (eighth notes as beats), which halves the bar length. Sustain alone doesn't change timing.

## Style options in `generate`

- `--prompt-bars N`: start each sample from N real bars of the requested composer, taken from `--prompt-split` (default `validation`: never trained on, and not in the style evaluator's reference). `midi/` holds only the `--bars` new bars, so scoring covers the generated part alone; `midi_full/` holds prompt + continuation. `copy_frac16` is the share of new 16-token windows that also occur in the source piece (near 1 = copying).
- `--candidates K`: sample K candidates per sample and keep the one with the highest label log-likelihood ratio, the sum over generated tokens of log p(x | composer) − log p(x | null). It comes from the CFG forward passes (no style evaluator involved); `--rank-by mean` divides by the token count. Costs K× generation.
- `label_llr_sum` is also recorded whenever g ≠ 1 (it's free then). With neither option and g = 1, outputs are identical to earlier versions of `generate.py`.

```sh
python -m transformer.generate --ckpt runs/tf_base/best.pt --out generated/tf_base_p4_k4 \
    --n-per-composer 20 --bars 16 --guidance 1 3 --prompt-bars 4 --candidates 4
```
