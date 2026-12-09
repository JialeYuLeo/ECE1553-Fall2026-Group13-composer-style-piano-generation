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
| `colab_gnm.ipynb` | Downloads the release, checks the checkpoints, generates samples, and replicates fine-tuning. |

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

The easiest way is Colab: open `gnm/colab_gnm.ipynb`. Locally, with the release unzipped:

```sh
python -m gnm.generate --weights <mastery>.pt --vocab dictionary.pkl --out samples/mastery --n 5
python -m gnm.train --stage finetune --init <generality>.pt --data <finetune events> \
    --vocab dictionary.pkl --out runs/gnm_ft
python -m gnm.prepare --midi <folder per composer> --out <events> --composer-from-folder
```

## Not done yet

- **The released composer classifier** (their evaluator, `cls_head` checkpoint). The notebook only identifies it.
- **Applying GnM to MAESTRO** for the team comparison. Use `prepare.py` on MAESTRO MIDI, mapping composers to folders. Note that this representation drops velocity and keeps only 4 tempo classes.
