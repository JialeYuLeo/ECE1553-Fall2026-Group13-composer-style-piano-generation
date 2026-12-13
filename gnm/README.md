# GnM replication

A replication of **From Generality to Mastery** (Yao & Chen, AIMC 2025, [arXiv 2506.17497](https://arxiv.org/abs/2506.17497)). It's kept separate from `transformer/` and shares no code with it.

The authors released their code ([GitHub](https://github.com/AndyWeasley2004/Generality-to-Mastery), no license file) and their weights and data ([Hugging Face](https://huggingface.co/Itsuki-music/Generality_to_Mastery), Apache-2.0). This folder is **our own implementation**, written to match the released behaviour, so it loads the released checkpoints directly. None of the GitHub code is copied here. The weights and data are downloaded from Hugging Face at run time.

## Files

| File | What it does |
|---|---|
| `model.py` | The GnM decoder. Its parameter names and shapes equal the released `state_dict`, and it adds a KV cache for generation. |
| `vocab.py` | Loads the released `dictionary.pkl` and the event-file format. |
| `prepare.py` | MIDI → GnM events (extended REMI: composer, tempo class, bar, time signature, beat grid, pitch, duration). |
| `data.py` | Bar-aligned segments, balanced categories, ±3 semitone transposition, 97/3 split per category. |
| `train.py` | `--stage pretrain \| finetune \| scratch`, with the released hyperparameters as defaults. Resumable. |
| `generate.py` | The released sampling rules. `--bars N` gives fixed-length samples. Writes MIDI and `manifest.csv`. |
| `midi.py` | Events → MIDI (velocity 64, as released). |
| `sustain.py` | Applies the sustain pedal (MIDI CC 64) to note durations before GnM's converter runs. Used for MAESTRO; GnM's own converter ignores the pedal. |
| `retime.py` | Beat-tracked re-timing for performances: estimates the performer's beats, meter (3/4 or 4/4) and tempo, and rewrites notes onto those beats before GnM's converter (used for MAESTRO). |
| `compare_data.py` | Side-by-side statistics of two event datasets (density, chord size, share of onsets on the 8th/16th/triplet grid, smeared chords, durations, coverage, polyphony, register), e.g. converted MAESTRO vs GnM's fine-tuning data. |
| `maestro.py` | MAESTRO → GnM events from the team's shared manifests (same pieces, official splits, labels Bach / Beethoven / Chopin / Schubert / OTHER, Liszt held out). Extends the vocabulary with `Composer_Schubert`. |
| `colab_gnm_maestro.ipynb` | **Released generality weights → fine-tune on MAESTRO** (GnM stage 2), then fixed-length generation for the team comparison. |
| `colab_gnm_paper_data.ipynb` | **Is the problem MAESTRO or our code?** On GnM's own released data and weights: (0) their data round-tripped through our decoder, (1) the released Mastery model sampled with our generator, (2) our fine-tuning of the released generality model on their four-composer data. |
| `colab_gnm.ipynb` | The full replication **from random initialisation**: downloads only the released training data and vocabulary, pre-trains (generality), fine-tunes our own generality model (mastery), trains the scratch ablation, and generates. |

## Checked against the released code

The released code was used only as a test oracle, outside this repo.

- **Model:** identical parameter names and shapes. A released-format `state_dict` loads with `strict=True`. Logits match the reference implementation to about 5e-7, with and without the KV cache. 45.93M parameters with adapters (the paper says ~46M), 38.06M without.
- **MIDI → events:** identical events and bar indices on 24 test MIDIs. These cover pickup bars, 5/4, 6/8 → 12/8, 7/8, tempo changes, other resolutions and first time signatures that don't start at 0. Both skip out-of-range pitches.
- **Events → MIDI:** identical notes, tempo and time signatures on 20 generated sequences.
- **Training and generation:** pre-train → fine-tune (fresh adapters on generality weights) → resume, scratch training, and generation all ran end to end on synthetic data.

## Where the released code differs from the paper

We follow the code.

| Topic | Paper | Released code |
|---|---|---|
| Position encoding | relative (Shaw et al.) | absolute sinusoidal, added after the embedding |
| Adapter placement | "each decoder layer" (§3.2) / "five, after each even layer except the last" (§4.2) | 0-indexed layers 1, 3, 5, 7, 9, i.e. after the 2nd, 4th, 6th, 8th and 10th of 12 |
| Adapter shape | 2-layer MLP, GELU, residual | Linear 1024→1024, GELU, Linear 1024→512, plus the residual; normal init (not zero) |
| Adapter condition | composer embedding | the embedding of the first token (always the composer token), scaled by √512 and after dropout |
| Adapter gradient clip | 2.0 | 2.5 (main model 0.5) |
| Final LayerNorm | n/a | none: pre-LN blocks, then dropout, then an untied output layer with bias |
| Fine-tune composers | 4 | the scripts list 5, including Schumann. The released data and inference use 4. |
| Scratch ablation | "same hyperparameters as fine-tuning" | its config uses LR 1e-4, no adapters |
| Steps | pre-train ~120k, fine-tune ~28k | released checkpoints: generality epoch 120, mastery epoch 22, scratch epoch 42 (1 epoch = 1,000 segments per category) |
| Generality sampling temperature | 1.0 | the inference script uses 1.1 everywhere (we default to 1.0 for generality) |

The public `finetune_adapter.py` and `train_score.py` both pass an argument (`strong_augment`) that their own dataset class doesn't accept, so neither runs as-is. Our `train.py` doesn't have that problem.

## Run

The easiest way is Colab: open `gnm/colab_gnm.ipynb`. Every model starts from random initialisation; no released weights are used. Locally, with the released data unzipped:

```sh
# 1. generality: pre-train from random init
python -m gnm.train --stage pretrain --data <pretrain_score> --vocab dictionary.pkl --out runs/generality
# 2. mastery: fine-tune OUR generality model with adapters
python -m gnm.train --stage finetune --init runs/generality/best.pt --data <finetune events> \
    --vocab dictionary.pkl --out runs/mastery
# ablation: four composers only, random init
python -m gnm.train --stage scratch --data <finetune events> --vocab dictionary.pkl --out runs/scratch
python -m gnm.generate --weights runs/mastery/best.pt --vocab dictionary.pkl --out samples/mastery --n 5
```

The training log prints seconds per iteration and hours remaining. Stage 1 (released best: epoch 120, about 90k iterations of 4 × 2,400 tokens) is by far the longest.

Loading the released checkpoints still works (`load_weights` accepts their raw state_dicts), which is useful only as a reference for comparing our results with theirs.

## GnM on MAESTRO

`colab_gnm_maestro.ipynb` uses the released **generality** (stage-1) checkpoint and runs GnM's stage-2 recipe on MAESTRO:
- It adds the 5 adapters and uses LR 1e-5, with the other released fine-tuning settings.
- Labels are sampled equally, and validation is MAESTRO's official validation split.

**Composer tokens.** Bach, Beethoven and Chopin reuse the trained tokens. `Composer_Schubert` is new: it's appended after PAD, so every released ID keeps its meaning, and its embedding and output rows start as copies of `Composer_None`. OTHER uses `Composer_None`.

**Sustain pedal (our addition).** MAESTRO is recorded on pianos with pedal sensors, and pianists often lift a key while the pedal keeps it sounding. Without the pedal, GnM's converter cuts those notes at the key release, and the music sounds clipped. `sustain.py` first moves each note's end to where its sound actually stops:
- at the pedal release, if the key was released while the pedal was down;
- at the next strike of the same key, if that comes first.

The pedal messages are then dropped, so the vocabulary is unchanged and only the `Note_Duration` tokens get longer. On pedal-free MIDI the result is token-for-token identical to GnM's converter. The one exception is overlapping notes of the same pitch: GnM's converter silently drops the earlier one, while ours ends it at the re-strike. Use `--no-sustain` to reproduce the original behaviour.

**Beat-tracked re-timing (our addition).** After the pedal step, `retime.py` builds an onset-strength curve from the notes and runs a dynamic-programming beat tracker (librosa, Ellis 2007, tightness 40). It then picks the meter and downbeat with the strongest accent on bar starts, and rewrites the piece so each tracked beat is a quarter note at the median tempo.

On synthetic performances (4/4 and 3/4, 60–150 BPM, ±15% rubato, ~12 ms jitter):

| | Onsets on a 16th-note grid |
|---|---|
| Nominal 120 BPM grid (GnM's input before this step) | 36% |
| After beat-tracked re-timing | 90% |

The meter came out right in 93% of pieces. Failures are mostly tempo-octave errors (e.g. tracking at double speed), which keep notes on a grid. Rubato is flattened to a steady tempo, and downbeats are a heuristic. `labels.json` reports the tempo and meter distribution, and the share of notes hitting GnM's one-bar duration cap.

**Per-bar tempo tokens (our addition, `--bar-tempo`).** Beat tracking also gives each bar's local tempo. Instead of flattening it, `maestro.py` writes a `BarTempo_<bpm>` token after each bar's time signature (24 log-spaced bins, 40–200 BPM, ~7% apart). `midi.py` decodes those tokens into a tempo curve. The new vocabulary rows start as copies of the nearest released `Tempo_` class, and GnM's global tempo token is kept.

Timeline fidelity on synthetic performances (±15% rubato over ~4-bar swells), measured as the median distance between where a decoded note lands and where it was played:

| | Median timing error |
|---|---|
| One steady tempo | 147 ms |
| Per-bar tempo tokens | 34 ms |

Sequences without `BarTempo` tokens still decode exactly as the released converter does.

**Representation caveat.** MAESTRO is recorded performances, not scores. Notes are snapped to the files' nominal 120 BPM 4/4 grid, so bars aren't musical bars, and velocity is dropped. When comparing with models that generate velocity, either ignore velocity in the evaluation or state the difference.

## Not done yet

- **The released composer classifier** (their evaluator, `cls_head` checkpoint). The notebook only identifies it.
