# MusicDiT-Small: implementation notes

A short log of pins, deviations from the spec (`MusicDiT_Small_Design_v2_final.md`) and gate
results. All numbers come from real runs on this machine (Apple Silicon, 48 GiB, macOS 15,
Python 3.12.15, torch 2.15.0, FluidSynth 2.6.3).

## Pins and hashes

| Item | Value |
|---|---|
| Upstream `yjhuangcd/rule-guided-music` | `8ab4fa72aad202af16c3ddf676615e52d3d85c63` (23 vendored files; per-file SHA256 in `vendor/rule_guided_music/UPSTREAM.md`) |
| VAE `epoch_14.ckpt` (HF `yjhuangcd/rule-guided-music`) | SHA256 `2499482047f2cd669b0a943c62f5f22cc2513921d669988a008b0c32b2572bbb`, 808,078,034 B; Lightning epoch=15, global_step=641,358 |
| Extracted VAE weights `epoch_14.vae_state_dict.pt` | SHA256 `de91623ddcae7977553ce3ab8812b4e6898fdd88dd5c42ea466e5a1c92a8c7b8` (248 tensors) |
| VAE config | upstream `taming-transformers/configs/pr/kl/f8-all-onset.yaml` |
| MAESTRO v3.0.0 MIDI zip | SHA256 `70470ee253295c8d2c71e6d9d4a815189e35c89624b76d22fce5a019d5dde12c` |
| Huang's `all_midi.csv` (overlap audit) | SHA256 `8224fa7707986984dbac12a3cdcdc97ab685f28730c1b5b7faf82a12df6f3a3c` |
| FluidR3_GM.sf2 (MIT, Frank Wen) | SHA256 `74594e8f4250680adf590507a306655a299935343583256f3b722c48a1bc1cb0` |
| Upstream-parity Python pins | timm 0.9.2, rotary-embedding-torch 0.3.2, mido 1.2.10 (full lock: `requirements.lock`) |

The DiT and classifier checkpoints were **not** downloaded.

## Upstream differences found, and what was done

1. **Upstream layout.** `taming/` and `pretty_midi/` sit at the upstream repo root, not under `guided_diffusion/`. Vendored verbatim with the same relative layout.
2. **VAE depends on Lightning and LPIPS.**
   - `AutoencoderKL` subclasses `pl.LightningModule`.
   - The **only** code patch: it now subclasses `nn.Module` and imports `instantiate_from_config` from `load_utils`. The patch is documented in `UPSTREAM.md`, with pre- and post-patch hashes.
   - The LPIPS loss is replaced by `torch.nn.Identity` at build time (training-only).
   - Parity with upstream `get_kl_input` was measured: max difference 0.0.
3. **Checkpoint unpickling.**
   - The Lightning checkpoint references `ModelCheckpoint`, `LambdaWarmUpCosineScheduler` and numpy scalar/dtype globals.
   - It is loaded with `weights_only=True`, plus inert stand-in classes for the two Lightning objects. **No full unpickle.**
   - Missing keys: 0. Unexpected keys: 34, all `loss.*` (LPIPS + logvar).
4. **Heavy import chains** (`midi_util.py` → matplotlib/music21; `dit.py`/`train_util.py` → distributed utils).
   - `upstream.py` parses those files with `ast` and runs only the named functions, byte-identical, with the original filename and line numbers.
   - Light modules are imported normally.
5. **Upstream DDIM uses `eta=1`** (`sample_rule.py`). The spec says `eta=0`, and **the spec wins**: deterministic DDIM, `clip_denoised=False`.
6. **No pedal release at clip end upstream.** Per the spec, `render.roll_to_midi` appends CC64=0 at 10.24 s when the pedal is still down. Notes already close at clip end upstream.
7. **Unconditional path.** Upstream `DiTRotary.forward` silently ignores `y=None`. The adapter in `dit.py` rejects a missing or out-of-range label instead.

## Representation decisions and known limitations

- **Channel-0 velocity sums.** Upstream `get_piano_roll` sums the velocities of overlapping same-pitch notes, so values above 127 occur.
  - They appear in 4 files: 40 frames in total, max 204, none above 255. That is 6 of 110,665 training windows.
  - They are kept, uint8 and unclipped, as upstream does; values above 255 are rejected.
- **Re-strike velocity is lost.** When the same pitch is re-struck while held, the roll keeps the first velocity. This is inherent to the representation.
- **A pedal held across a window start is not represented.** Channel 2 holds pedal-*change* events only, so a window that starts with the pedal down has no event for it. Measured pedal-state agreement on such a boundary window: 0.9346.
- **Events exactly at the end of the roll are dropped.** The roll length is `int(fs * end_time)`, so an event exactly at `end_time` has no frame. This is upstream behaviour, and a test covers it.
- **FluidSynth tail.**
  - FluidSynth adds its own ~2.9 s after the last MIDI event; measured on a 1 s note → 3.89 s WAV. The audible release has decayed by about 1.25 s after note-off.
  - So no extra tail sentinel is added, only a silent CC64=0 at 10.24 s, so that short clips still render their full length.
  - Measured WAV lengths for 10.24 s clips: 12.94–13.14 s.
- **VAE seams.** Mean absolute reconstruction error is about 3× higher at the 1.28 s segment seams than inside segments (0.00114 vs 0.00036). Note precision for seam-local notes drops to 0.5–0.78.

## Data facts that affect interpretation

- **Composer classes** are ranked by training hours (eligible means present in validation and test):
  - 0 Schubert (31.89 h)
  - 1 Beethoven (20.54 h)
  - 2 Chopin (19.90 h)
  - 3 OTHER, which includes Liszt (16.01 h), and 54 multi-composer performances under 27 names.
- **Schubert validation is tiny:** 4 performances, 0.307 h, 106 windows. Its per-class validation MSE is noisy, so use test for held-out checks.
- **VAE pretraining overlap (disclosed).**
  - Huang's `all_midi.csv` puts **all 137 MAESTRO validation performances in his VAE training split**. Our MAESTRO test performances are in his test split.
  - VAE reconstruction on validation is therefore optimistic. The phase-1 VAE gates used test performances.
  - This also means validation denoising MSE is measured on latents of pieces the VAE has seen.
- 5 composer/title pairs occur in more than one split; they are listed in `cache/data/audit.md`.

## Gate results

### Phase 1 (all PASS)

**Data audit**

| split | performances | hours | usable windows | background-only dropped | incomplete discarded |
|---|---|---|---|---|---|
| train | 962 | 159.24 | 110,665 | 35 | 1,921 |
| validation | 137 | 19.43 | 6,781 | 0 | 137 |
| test | 177 | 19.98 | 6,964 | 0 | 177 |

**VAE checkpoint**
- SHA256 matches. 248 tensors loaded strictly; 0 missing.
- 62,412,007 parameters, all frozen, in eval mode.

**MIDI round trip** (4 test performances, one per class)
- Frame-exact note F1: 0.9956–0.9986.
- Offsets exact: 0.9986–1.0. Velocities exact: 0.982–0.997. Pedal-state agreement: 0.991–0.996.
- Boundary window: notes are cut and closed correctly, and the pedal is released at clip end.

**VAE reconstruction** (4 test windows, B=4, MPS)
- Latents are finite: mean −0.051, std 0.888.
- Repeated encode: identical. Batched vs single: identical. `encode_clip` vs upstream: identical.
- Mean squared error (MSE) per channel: 3.3e-4 / 2.8e-4 / 0.0.
- Note F1 at tolerance 0: 0.956–0.996. Velocities exact only 16–28% (mean absolute error 1.3–3.4). Pedal agreement 1.0.
- All WAVs are non-silent.

**Orientation negative control**
- Swapped vs correct MSE: 0.03675 vs 0.00083, a ratio of **44.3×**.
- Note F1: 0.0 vs 0.972.

Listening files are in `outputs/phase1/listen/`.

### Phase 2 (all PASS)

**Latent cache** (`cache/latents/cd3f9d2998746d49/`, 7.6 GB including 3.8 GB of resumable shards)
- 556,572 unique 128-frame segments encoded on MPS in 5,850 s (95 segments/s).
- Windows are assembled from shared segments. A test confirms this equals `encode_clip` per window (atol 1e-5), and that cached rows match a fresh CPU encoding of their index entries (atol 2e-3, MPS vs CPU).
- Clips per split match the audit exactly: train 110,665, validation 6,781, test 6,964. Per-class counts are in `manifest.json`.
- Scale fitted on the training split only, as a float64 population std over 906,567,680 coordinates:
  - std **0.767974**, mean −0.0273;
  - scale **s = 1.302128**. Huang's upstream constant is 1.2465; it is not used.

**Model:** upstream `DiTRotary` Small, **7,447,584** trainable parameters.
- Output is exactly zero at init (AdaLN-Zero).
- Patch order equals Huang's `FlattenPatchify1D` and `unpatchify`.
- SDPA matches explicit attention (atol 1e-5); MPS matches CPU (atol 1e-4).

**Diffusion**
- Schedule, `q_sample`, DDPM-1000 and DDIM-50 match float64 reference loops.
- DDIM indices are 980, 960, …, 0, then the virtual clean index −1 (ᾱ = 1).
- The model receives original indices.
- Fixed seeds reproduce exactly. Samples don't depend on how they are batched: initial noise and DDPM step noise use per-sample CPU generators.

**Overfit gate** (`outputs/phase2/overfit.json`; MPS, fixed batch of 8 real latents, fixed timesteps and noise, 300 steps)
- Loss 0.99825 → **0.00123**. All 73 trainable tensors updated; all gradients finite.
- Conditioning gradients follow AdaLN-Zero:
  - step 1: only the final linear layer;
  - step 2: block modulation;
  - step 5: composer and timestep embeddings (6.3e-5 and 1.9e-4).

**MPS benchmark** (`outputs/phase2/benchmark_mps_bs8.json`; batch 8, float32, 20 warm-up + 200 steps, synchronized around each step)
- Median **37.96 ms per step** (p90 38.17 ms): 26.3 steps/s, 211 samples/s.
- MPS memory: 0.148 GiB allocated, 1.18 GiB reserved by the driver. All parameters on MPS.

**Smoke run** (`runs/smoke_mps/`, 200 steps through the `train` command on MPS; not training)
- 27 steps/s without per-step sync.
- Full EMA validation (6,781 windows) takes about 8 s. Each checkpoint is 119 MB.
- EMA validation MSE 0.939 at step 200, as expected: the EMA is still 0.999^200 ≈ 82% the zero-output initial weights.

**Sampling from that smoke checkpoint** (MPS)
- DDIM-50: 0.175 s per sample. DDPM-1000: 3.76 s per sample.
- Valid MIDI, WAV and `samples.jsonl` are produced.
- The latent std of about 126 matches the ε̂ ≈ 0 closed form `x_T/sqrt(ᾱ_980)`, so those MIDIs have 0 notes and the WAVs are silent. That is expected and **not quality evidence**.
- The same render path (saved-scale inversion → decode → MIDI → WAV) gives notes and non-silent audio on a real cached latent; a test covers this.

**Tests:** `python -m diffusion.cli test` → 58 passed.

### Phase 3: baseline training (complete; samples are not yet musical)

**Run** (`runs/musicdit_small/`; spec §7 settings, unchanged)
- 300,000 steps on MPS in **3.35 h** (26.3 steps/s).
- Progress snapshots added `step_XXXXXXX.pt` checkpoints at 10k, 25k, 50k, then every 50k, plus EMA DDIM-50 samples. The RNG is isolated, and a test confirms the training is identical with and without snapshots.
- EMA validation MSE: 0.1625 (10k) → 0.1360 (50k) → 0.1245 (100k) → 0.1189 (140k) → **0.1074 (300k, best)**. It was still decreasing at the end.
- Per-class validation at 300k: Schubert 0.0992, Beethoven 0.1068, Chopin 0.1008, OTHER 0.1094.
- Raw training MSE (10k-step block means) flattened near 0.12 from about 120k steps (constant LR).

**Snapshot note density** (mean notes per 10.24 s clip, 8 samples; real clips average about 106)

| Step | 10k | 25k | 50k | 100k | 150k | 200k | 250k | 300k |
|---|---|---|---|---|---|---|---|---|
| Mean notes | 8.6 | 4.2 | 5.6 | 20.0 | 16.0 | 10.9 | 11.1 | 21.5 |

**Export** (`outputs/samples/musicdit_small_step0300000_ddim50/`)
- Best checkpoint (300k), 4 seeds per composer, DDIM-50: 16 MIDI + WAV files and `samples.jsonl`.
- 0–43 notes per clip. Seed 3 gives 0 notes for 3 of the 4 composers.

**Sparsity diagnostics** (`outputs/diagnostics/sparsity/`, CPU, read-only on the checkpoints). Question: is it the model, the VAE or the MIDI conversion?
- **MIDI conversion: not the cause.**
  - Thresholds of −0.97 and −0.98 change nothing, because `uint8` conversion zeroes anything below −0.984 regardless.
  - The adaptive background rule only mattered at 10k.
  - Lowering the onset bar to 32 adds less than one note. The most permissive combination gives at most 14.8 notes.
- **VAE decoding: not the cause.** Real latents decode to 105.5 notes against 106.1 in the original MIDI, and the pre-threshold activation distributions match.
- **Diffusion model: the cause.**
  - Generated rolls have about 0.25% active velocity pixels **before** thresholding, against 2.4% for real clips.
  - Latent marginals are close (std 0.84–0.93), but neighbouring-position correlation is about half of real (time 0.05–0.09 vs 0.17; pitch 0.06–0.08 vs 0.16).
  - The average real latent decodes to silence.
- **Composer label has little effect.** Same-seed samples look nearly identical across all four labels.
- **DDPM-1000 is not better** than DDIM-50: 10.3 vs 5.6 notes at 50k, but 2.4 vs 12.6 at 75k.
- **Partial-noise restoration** (75k checkpoint, real latents):

  | Start timestep | 200 | 500 | 800 | 980 |
  |---|---|---|---|---|
  | Notes recovered | 89% | 35% | 18% | 17% |

  Local detail is learned; the global layout is not.
- **Validation MSE by noise band** (`outputs/diagnostics/val_by_noise/`; paired, 128 windows):
  - Low-noise bands (0–399) make up about 87% of the loss and were still improving 5–8% per 50k at 150k.
  - The 500–800 bands, where layout is decided, were improving only 0.5–0.8% per 50k.
  - At t ≥ 800, clean-latent error approaches its natural floor of about 1.

**Assessment**
- The pipeline is verified end to end. The failure looks like a capacity and data limitation, not a bug.
- Huang's code defines `DiTRotary_B_8` (129.7M parameters) and `DiTRotary_XL_8` (674.0M). His data list has 18,227 pieces (mostly MuseScore scores, plus POP909 and Pop1K7). The spec's Small model is 7.45M parameters, trained on 962 MAESTRO performances, on one laptop GPU.
- Which size and step count Huang actually trained is not verified offline (paper App. D.2).
- Possible next steps, all of which depart from the spec and need the user's decision:
  - fine-tune Huang's pretrained DiT (reverses the no-download rule);
  - a larger model of our own;
  - classifier-free guidance, min-SNR weighting and LR decay.

### Check: Huang's released DiT-XL with our sampler and decoder (2026-12-11, user-approved download)

**Checkpoint** (`assets/huang_dit/`, gitignored)
- File: `ema_0.9999_1200000.pt` from Hugging Face `yjhuangcd/rule-guided-music`, `trained_models/diffusion/`.
- Size 2,696,013,555 bytes; sha256 `96ce23edff262eee1f4090067fb7fefc69cfefa7b03f4931e10693b40ea86375`.
- Loaded with `weights_only=True`: 322 tensors, 673,971,626 parameters.

**What the checkpoint shapes tell us**
- `final_layer.linear` is (32, 1152), so the output is 4 channels: **`learn_sigma=False`**, matching upstream `script_util` defaults. The research report's claim of 8 output channels is wrong.
- The label table is (4, 1152): 3 dataset classes plus a classifier-free-guidance null row, so it was trained with label dropout.
- Upstream `DiTRotary_XL_8(input_size=(128,16), in_channels=4, num_classes=3, class_dropout_prob=0.1, learn_sigma=False)` loads it with `strict=True`.
- Huang's diffusion defaults match ours: linear betas, T=1000, ε-prediction. His scale (1.2465) is multiplicative like ours.

**Run** (scratch script; no repo code changed)
- Our `GaussianDiffusion` sampler and `render_latents` / `decode_clip`, unchanged. Label 0 (Maestro), latent scale 1.2465, no guidance, MPS float32.
- Seeds 0–7 for DDIM-50 (the same starting noise as our earlier samples), seeds 0–3 for DDPM-1000.
- Output: `outputs/huang_xl_check/{ddim50,ddpm1000}/` (MIDI + WAV) and `info.json`.

| Sampler | Time per sample (batch 8) | Notes per clip | Mean notes |
|---|---|---|---|
| DDIM-50 | 2.9 s | 193, 157, 106, 115, 28, 73, 23, 100 | 99.4 |
| DDPM-1000 | 59.1 s | 48, 136, 83, 102 | 92.2 |

For comparison: real clips average about 106 notes, and MusicDiT-Small at 300k averaged 21.5.

**Result:** note density is realistic. The VAE, latent layout, sampler and MIDI path work end to end with a well-trained DiT, which supports the capacity and compute explanation for the baseline's sparsity. Musical quality is for listening.

**Speed:** about 0.46 s per batch-8 forward pass of the XL model on MPS, so a training step is estimated at about 1.4 s.

### Composer conditioning of the XL: overnight run and reruns (2026-12-11)

Full write-up: `RESULTS.md`. Plan fixed beforehand: `results/preregistration.md`.

**Hashes** (all gitignored under `outputs/overnight/`)

| File | sha256 |
|---|---|
| `rung1_rows/checkpoint.pt` | `1575ed28777f029533667af4b749c3d2d5343ed28c4ec2a27fdc2e6ed87ea639` |
| `rung2_difffit/checkpoint.pt` | `524fdac1d6e9073f4059a5fe024fec80ce6fe0c2e885fc750fb81ad555cae295` |
| `rung11_rows/checkpoint.pt` (rung 1b) | `3c1c462d667cdfc8879f2661add8c406656236b7d4347e5fabb3c69f29b1fd1b` |
| `rung12_difffit/checkpoint.pt` (rung 2b) | `56e88fd67412a95850e16617fc4acb5787d2a39b45c967f63ad592cf0f2f8042` |
| `judge/judge_A.pt` | `2ff91ab5e9f99c6f81e4e53907043f8980eaa0a684c09e0e3fd466b7d1602826` |

**Gate results**
- Judge validity bar (real TEST, balanced accuracy ≥ 60%, every recall > 33.3%): **PASS**. 0.609; recalls 0.574 / 0.521 / 0.732. Single configuration, selected on validation (0.702).
- Regression check (new 7-row table and guidance path, w = 1, seeds 0–7): **PASS**, note counts identical to the earlier XL check.
- Diffusion-classifier positive control (Maestro vs Muscore vs Pop on real test windows): **PASS**, 298/300 Maestro.
- Test suite: 68 passed.

**Deviations** (details in `RESULTS.md` §7)
- Rung 2 got the same step count as rung 1 (772), not the same time.
- FD reference rows use train subsets, so they don't overlap the test columns.
- Rung 3 (LoRA) not run.
- Rungs 1b / 2b (learning rate 2e-5) are post-hoc.
- Test compositions excluded from judge train/val.
- matplotlib added to the requirements (plots only).

**Finding:** label rows at learning rate 1e-3 drift (0.25–0.29 from Maestro; own label fits training windows worse than Maestro). At 2e-5 they move 0.016–0.023 and fit better than Maestro, but carry no composer-specific signal measurable by the judge, FD or the diffusion classifier.

### Colab setup for full fine-tuning and routed LoRA (2026-12-11)

- **New methods** in `xl.py`:
  - `full`: every originally trainable weight; the rotary `freqs` stay frozen.
  - `routed`: one rank-16 LoRA per composer on `qkv` / `proj` / `fc1` / `fc2`, chosen from the label by a forward pre-hook; Maestro/null use none. 24.8M parameters.
- **Bug caught by the existing test:** training rotary `freqs` broke the second backward pass. Fixed by training only parameters created trainable.
- **Device:** `get_device("auto")` = CUDA if available, else MPS (never CPU). `vae.device` is now `auto`; the cache id does not include the device, so the local cache is unchanged.
- **Training on CUDA:** bf16 autocast for the forward pass; evaluation and sampling stay fp32, because ε-MSE gaps of about 1e-5 are below bf16 rounding.
- **Checkpoints** now hold the EMA weights only (nothing read the raw weights).
- **Config:** `xl_ckpt` added to the assets (URL verified: size 2,696,013,555, etag = our sha256).
- **Judge on Colab:** `judge_A.pt` copied to `results/`, so Colab uses the same validated judge.
- **Deliberately large learning rates** (user's choice): full 1e-4 (300-step warmup), routed 1e-3, label rows 1e-3; batch 64; guidance w = 1, 4, 8.
- **Smoke runs on MPS** (4 and 3 steps, 2 clips): training → checkpoint → diffusion classifier → generation → judge table all ran. Test suite: 73 passed.
