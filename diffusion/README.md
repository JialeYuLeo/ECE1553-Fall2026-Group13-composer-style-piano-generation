# MusicDiT-Small (diffusion/)

Composer-conditioned latent diffusion for 10.24 s expressive piano excerpts. It uses Huang et al.'s
pretrained piano-roll VAE (frozen) and trains a small `DiTRotary` (7.45 M parameters) on MAESTRO
v3.0.0, conditioned on four classes: Schubert, Beethoven, Chopin and OTHER.
The authoritative design is `MusicDiT_Small_Design_v2_final.md`. Deviations, hashes and gate
results are in [`NOTES.md`](NOTES.md).

This folder is self-contained. It has its own environment, config, tests and vendored upstream
code, and it never imports anything from the rest of the repository.

## Setup (macOS, Apple Silicon)

Run every command from the **repository root**.

```bash
brew install uv fluid-synth
uv venv diffusion/.venv --python 3.12
uv pip sync --python diffusion/.venv/bin/python diffusion/requirements.lock
alias dpy=diffusion/.venv/bin/python        # optional shorthand used below
dpy -m diffusion.cli env                    # versions, MPS availability, asset status
dpy -m diffusion.cli fetch                  # MAESTRO MIDI (58 MB), VAE epoch_14.ckpt (808 MB),
                                            # FluidR3_GM (148 MB), Huang's all_midi.csv; SHA256-checked
```

`requirements.in` lists the direct dependencies, and `requirements.lock` is the full pinned
resolution. Huang's modified `pretty_midi` is vendored and loaded only from
`vendor/rule_guided_music/`; stock `pretty_midi` is never installed.

## Pipeline

| Step | Command | Output |
|---|---|---|
| Data audit and window manifest | `dpy -m diffusion.cli preprocess` | `cache/data/{audit.md,audit.json,windows.csv.gz,composer_map.json}` |
| VAE extraction and phase-1 gates | `dpy -m diffusion.cli vae-check` | `assets/vae/epoch_14.vae_state_dict.pt`, `outputs/phase1/` (report + listening files) |
| Latent cache (resumable) | `dpy -m diffusion.cli cache` | `cache/latents/<cache_id>/` |
| Tiny-batch overfit gate | `dpy -m diffusion.cli overfit` | `outputs/phase2/overfit.json` |
| MPS benchmark | `dpy -m diffusion.cli benchmark` | `outputs/phase2/benchmark_mps_bs8.json` |
| Train (resumable) | `dpy -m diffusion.cli train` / `train --resume latest` | `runs/musicdit_small/` |
| Sample | `dpy -m diffusion.cli sample --composer 0 --seed 42 --sampler ddim50` | `outputs/samples/...` |
| Export samples for every composer | `dpy -m diffusion.cli export --seeds-per-composer 4` | `.../samples.jsonl` + MIDI/WAV |
| Render any MIDI | `dpy -m diffusion.cli render path.mid` | WAV next to it |
| Tests | `dpy -m diffusion.cli test` (extra args go to pytest) | |

Every command accepts `--config PATH` (default `diffusion/config.yaml`). Paths in the config
are relative to `diffusion/`.

### Training

- `train` runs on MPS in float32 and never falls back to the CPU silently. `PYTORCH_ENABLE_MPS_FALLBACK` is refused.
- It logs to `runs/<run>/metrics.{csv,jsonl}` every `log_every` steps.
- Every `val_every` steps it validates the EMA weights on the full validation split, using fixed noise and timesteps.
- `latest.pt` is written every `ckpt_every` steps, and `best.pt` whenever validation MSE reaches a new low.
- `--resume latest` restores raw and EMA weights, the optimizer, the step, the data-order position and the RNG state. A resumed run is bit-identical to an uninterrupted one; a test checks this on CPU.
- Starting a fresh run over an existing `latest.pt` is refused.
- **Progress snapshots.** At each step in `train.sample_at_steps` (10k, 25k, 50k, then every 50k), the run keeps a full checkpoint `step_XXXXXXX.pt`. It also writes EMA DDIM-50 samples from pure noise for every composer to `runs/<run>/samples/step_XXXXXXX/`.
  - Seeds (`sample_seeds`) are the same at every snapshot, so you can listen to the same noise improve.
  - The training RNG is saved before each snapshot and restored after, so snapshots don't change the run.

### Sampling

Sampling uses the EMA weights:
1. Start from per-sample CPU-seeded Gaussian noise.
2. Run DDIM-50 (`eta=0`, upstream `space_timesteps(1000,"ddim50")`) or the full 1000-step DDPM.
3. Decode with the checkpoint's own training-set latent scale.
4. Apply Huang's postprocessing to get MIDI.
5. Render with FluidSynth to a 44.1 kHz WAV.

The same seed gives the same starting noise for every composer, so the samples in an export
differ only by their label.
`samples.jsonl` rows hold the sample ID, composer name and ID, seed, sampler, step count,
checkpoint name/step/SHA256, the MIDI and WAV paths (relative to the jsonl file), the note count
and the WAV duration.

## Layout

```
diffusion/
  cli.py          all commands            upstream.py   single entry point to vendored code
  config.yaml     every setting           common.py     config, paths, device, hashing, JSON
  preprocess.py   MAESTRO audit, rolls    vae.py        frozen VAE, encode_clip / decode_clip
  render.py       roll -> MIDI -> WAV     checks.py     phase-1 gates
  dataset.py      latent cache, sampler   dit.py        MusicDiT adapter over upstream DiTRotary
  diffusion.py    schedule, DDPM, DDIM    train.py      training, validation, checkpoints, gates
  sample.py       generation + export     tests/        pytest suite (skips cleanly if assets missing)
  vendor/rule_guided_music/   Huang @ 8ab4fa7, verbatim except one documented patch (UPSTREAM.md)
  assets/ cache/ runs/ outputs/ .venv/   gitignored local artifacts
```

## Composer conditioning on Colab (A100)

Open `colab/composer_finetune.ipynb` in Colab (A100 runtime) and run it top to bottom. It clones this branch (paste a read-only GitHub token), downloads the data and Huang's DiT-XL, builds the latent cache, then trains and evaluates two methods:

- **full**: every weight of the XL model.
- **routed**: one LoRA adapter per composer.

Each run reports the diffusion-classifier accuracy and the judge gain on generated clips. Results and the cache are kept on Google Drive. Code: `finetune.py` (training), `quickeval.py` (evaluation), `xl.py` (methods). Earlier laptop results are in `RESULTS.md`.

## Licenses

- Huang's `rule-guided-music` and its taming-transformers, latent-diffusion, guided-diffusion and pretty-midi parts are MIT.
- `guided_diffusion/dit.py` carries Meta's DiT notice, so it is **CC BY-NC 4.0** (non-commercial). That covers the model code used here.
- The FluidR3_GM SoundFont is MIT.
- See `vendor/rule_guided_music/UPSTREAM.md` and `THIRD_PARTY_LICENSES/`.
