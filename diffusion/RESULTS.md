# Composer conditioning of Huang's DiT-XL: results

Branch `vae-cts-diffusion`, 2026-12-11. The plan was fixed before any result in [`results/preregistration.md`](results/preregistration.md); deviations are listed in §7. Every number below comes from `results/summary.json`, rebuilt by `python -m diffusion.report_xl A` from the repo root.

## Conclusion

- **The evaluation is valid.** The composer judge, trained on real clips only, passes the pre-registered bar on real test clips: 60.9% balanced accuracy, every recall above chance. The diffusion-as-classifier method passes its positive control (298/300).
- **Light fine-tuning of the frozen XL did not produce music the judge or the model can attribute to the requested composer.** No generated set beats the rung-0 Maestro baseline with a 95% interval above zero (36 sets across four runs). The model's own composer classification of real test clips is 33–37% (chance 33%).
- **The first runs (rungs 1 and 2) were mis-trained.** At learning rate 1e-3 the label rows drifted instead of learning: each composer's own label fitted its training clips *worse* than the Maestro label. They changed the music a lot, and the judge gave them small, consistently positive lifts (rung 1: 9 of 9 sets), but none is reliable on its own.
- **The post-hoc reruns (1b, 2b) fixed the training but found no composer signal.** At learning rate 2e-5 the composer rows fit real composer clips better than Maestro does (validation and test). But they barely differ from each other, so generated music hardly changes, and the judge sees nothing.
- **DiffFit shifts the general style, not the composer.** Its shared parameters (biases and scales) move every label's output toward real classical-composer statistics, whatever composer is requested.
- **The VAE is not the bottleneck.** The judge scores the same on VAE-reconstructed test clips (61.1%) as on the original MIDI (60.9%), so composer information survives Huang's VAE. The failure lies in how much composer information the conditioning path learns from about 12k training clips.

This is an honest negative result for light-touch conditioning, with a validated evaluation. It does not show composer conditioning is impossible with this model: longer training at a moderate learning rate, and label-specific capacity (for example LoRA on the adaLN modulation layers), are untested.

## Setup

**Model.** Huang et al.'s released DiT-XL (`ema_0.9999_1200000.pt`, sha256 `96ce23ed…86375`, 674M parameters, ε-prediction, `learn_sigma=False`).
- The label table was extended from [Maestro, Muscore, Pop, null] to **[Maestro, Muscore, Pop, Schubert, Beethoven, Chopin, null]**.
- The composer rows start as exact copies of the Maestro row, so before training every composer label equals Maestro.
- Null stays last: upstream `token_drop` maps dropped labels to index `num_classes` (6), so no hard-coded index needed patching (`xl.py`, `tests/test_xl.py`).

**Data.** Our cached MAESTRO latents (train split, stride 512), rescaled by 1.2465 / 1.302128 to Huang's latent scale. Batches are class-balanced over the three composers. DiffFit runs add 25% OTHER clips under the Maestro label (prior preservation) and 10% label dropout.

**Runs.** All four runs use batch 16 for 772 steps (12,352 clips, about a quarter of one pass over the composer windows), with an EMA warmup to 0.998 and EMA weights evaluated.

| Run | Trainable | Learning rates (rows / shared) | Train time | Checkpoint sha256 |
|---|---|---|---|---|
| Rung 0 | nothing (pretrained, Maestro label) | – | – | – |
| Rung 1: composer rows | 3 rows (3,456 values; 8,064 counted with the gradient-masked table) | 1e-3 / – | 50 min | `1575ed28…` |
| Rung 2: DiffFit | rows + all biases + per-block γ (562,464) | 1e-3 / 3e-4 | 80 min | `524fdac1…` |
| Rung 1b (post-hoc) | as rung 1 | 2e-5 / – | 62 min\* | `3c1c462d…` |
| Rung 2b (post-hoc) | as rung 2 | 2e-5 / 3e-5 | 78 min\* | `56e88fd6…` |
| Rung 3: LoRA | – | – | **not run** (time) | – |

\* 1b and 2b trained at the same time on one GPU. Full hashes are in `NOTES.md`.

**Sampling.** DDIM-50 with composer-vs-Maestro guidance `ε = ε_Maestro + w (ε_composer − ε_Maestro)`, w ∈ {1, 2, 4} (w = 1 is plain conditional). Seeds 1000–1063 for every set, so every composer clip has a same-seed rung-0 Maestro twin (paired design).

## 1. The judge: composer classifier on real clips only

- **Input:** binary onset rasters, 88 keys × 256 frames at 25 fps, built from note lists. Real and generated clips go through the same path.
- **Model:** 4-block CNN, width 32; pitch-shift augmentation ±2.
- **Splits:** by composition. Compositions that occur in the test set were excluded from judge training and validation; the test set itself is unchanged.
- **Selection:** one configuration (A) was trained. Its best validation balanced accuracy was 0.702 at step 2,500. It was evaluated on test once, as a frozen model; report rebuilds recompute the same numbers.

| Real TEST clips (3,548 windows) | Balanced accuracy | Recall Schubert | Recall Beethoven | Recall Chopin |
|---|---|---|---|---|
| Original MIDI | **0.609** | 0.574 [0.55, 0.60] | 0.521 [0.49, 0.55] | 0.732 [0.71, 0.76] |
| VAE-reconstructed | **0.611** | 0.583 [0.56, 0.61] | 0.521 [0.49, 0.55] | 0.729 [0.70, 0.75] |

**Bar (≥ 60% balanced accuracy, every recall > 33.3%): PASS, narrowly.** The ceiling matters for reading §3: even perfect Schubert clips would be called Schubert only about 57% of the time.

## 2. Rung 0 and the regression check

- **Regression check:** the new code path (7-row table, guidance wrapper at w = 1) reproduces the earlier recorded note counts for seeds 0–7 exactly: 193, 157, 106, 115, 28, 73, 23, 100.
- **Density guardrail:** rung-0 clips average 82.3 notes. Real test windows average 100.0 (original) and 101.1 (VAE-reconstructed).
- **Baseline mix:** the judge calls rung-0 Maestro clips 28% Schubert, 30% Beethoven, 42% Chopin. These are the baselines a composer label has to beat, not 33%.

## 3. Generated clips, judged

Averaged over w = 1, 2, 4 (192 clips per cell). "Lift" is the paired change in the judge's probability for the requested composer against the same-seed rung-0 clip.

| Run | Acc. Schubert (base 0.28) | Acc. Beethoven (base 0.30) | Acc. Chopin (base 0.42) | Mean lift | Sets with lift > 0 | Note overlap with rung 0, w=1 / w=4 | Notes per clip, w=1 / w=4 |
|---|---|---|---|---|---|---|---|
| Rung 1 | 0.34 | 0.32 | 0.48 | +0.051 | 9 / 9 | 0.67 / 0.36 | 78 / 66 |
| Rung 1b | 0.33 | 0.30 | 0.41 | +0.011 | 7 / 9 | 0.85 / 0.61 | 80 / 74 |
| Rung 2 | 0.32 | 0.36 | 0.41 | +0.032 | 7 / 9 | 0.44 / 0.34 | 83 / 82 |
| Rung 2b | 0.28 | 0.26 | 0.41 | −0.017 | 2 / 9 | 0.53 / 0.50 | 87 / 89 |

- **No set's 95% lift interval excludes zero.** The closest is rung 2 Beethoven at w = 4: +0.097 [−0.00, 0.19].
- **Rung 1's 9 of 9 positive lifts are suggestive but not independent:** all nine share the same rung-0 baseline clips.
- **Guidance mostly adds change, not composer:** raising w makes clips differ more from rung 0, and sparser in rung 1 (78 → 66 notes), without moving the judge.

![Judge accuracy vs guidance](results/plots/judge_acc_vs_w.png)
![Judge confusion matrices](results/plots/judge_confusion.png)

## 4. Fréchet distance matrices

The rows are generated sets plus a real-vs-real reference: 64-clip subsets of real *train* windows, averaged over 20 draws with a fixed seed. The columns are real test clips per composer. Each embedding is standardised, then PCA-16 fitted on real training clips. n = 64 per generated row. Lower means closer.

- **Judge features** separate real composers strongly (own composer 27–41, others 53–160).
  - **Rungs 1 and 2:** every label moved toward its own composer compared with rung 0, by up to 10 points. Chopin labels gave 13–16 against 19 for rung 0; Schubert at w = 4 gave 16–18 against 23.
  - **But not fully label-specific:** in rung 2 at w = 4, Schubert-labelled clips are closer to real Beethoven (19.0) than Beethoven-labelled clips are (20.1). The labels split into "Chopin" against "Schubert or Beethoven", mirroring the real data, where those two are closer to each other.
  - **Rung 1b:** changes of 0–2 points, i.e. none.
  - **Rung 2b:** every label drifts toward Chopin regardless of the requested composer.
- **Hand-made music features** barely separate composers even among real clips: every generated set is closest to Beethoven, rung 0 included. DiffFit (2, 2b) lowers distances to all three composers by about 1 point, whatever the label: a general shift toward classical-composer statistics.
- **Caveat:** single FD values from 64 clips have no error bars. The real reference rows moved by up to 6 points between random draws before the seed fix, so differences of 1–3 points are likely noise.

![FD, judge features](results/plots/fd_judge.png)
![FD, music features](results/plots/fd_music.png)

## 5. The diffusion model as its own classifier (real test clips)

100 real test windows per composer, 12 shared (timestep, noise) pairs per window. Prediction = the composer label with the lowest mean ε-MSE. Gaps are ε-MSE differences: negative means the true label fits better.

| Run | Balanced accuracy | Gap: true − other composers | Gap: true − Maestro |
|---|---|---|---|
| Positive control (rung 0: Maestro vs Muscore vs Pop) | Maestro chosen 298/300 | Maestro − Muscore −2.2e-3; Maestro − Pop −1.7e-3 | – |
| Rung 1 | 0.370 [0.31, 0.42] | −4.4e-6 [−1.3e-5, +3.2e-6] | **+3.8e-5** [+3.1e-5, +4.5e-5] |
| Rung 1b | 0.367 [0.31, 0.42] | −6.6e-7 [−1.4e-6, +8.1e-8] | **−7.4e-6** [−9.2e-6, −5.7e-6] |
| Rung 2 | 0.367 [0.31, 0.42] | −5.6e-6 [−1.4e-5, +2.5e-6] | **+4.8e-5** [+4.0e-5, +5.7e-5] |
| Rung 2b | 0.333 [0.28, 0.39] | −3.2e-7 [−1.1e-6, +4.8e-7] | +9.0e-7 [+2.2e-7, +1.6e-6] |

The same direction shows during training, in the validation check each run printed at the end: own label minus Maestro, 64 validation windows per composer, standard errors in brackets.

| Run | Schubert | Beethoven | Chopin |
|---|---|---|---|
| Rung 1 | +6.9e-5 (1.2e-5) | +3.6e-5 (1.4e-5) | +1.1e-5 (1.0e-5) |
| Rung 1b | −3.1e-6 (2.7e-6) | **−1.2e-5** (2.8e-6) | **−1.5e-5** (4.1e-6) |
| Rung 2 | +6.6e-5 (1.2e-5) | +7.2e-5 (1.5e-5) | +6.2e-5 (1.5e-5) |
| Rung 2b | +1.2e-6 (1.3e-6) | −5.4e-7 (9.4e-7) | +2.0e-6 (1.2e-6) |

**Size of the signal:** dataset-level label differences in the positive control are about 2e-3. Composer-level differences are 1e-6 to 1e-5, hundreds to thousands of times smaller.

![ε-MSE gap by timestep band](results/plots/dc_gap_by_t.png)

## 6. What broke and what was fixed

1. **Label-row learning rate 1e-3 was far too large** (from the research plan, following DiffFit's setting).
   - AdamW moves every parameter by about the learning rate per step, regardless of gradient size, and the row values have a typical size of 0.016.
   - After 772 steps the rows sat 0.25–0.29 from Maestro. That is as far as Maestro is from the null row (0.275), and comparable to Maestro → Pop (0.389).
   - Diagnosis: on *training* windows each composer's own label still fitted worse than Maestro (rung 1: +2.7e-5, +4.5e-5, +7.1e-6; rung 2: +5.7e-5, +7.7e-5, +2.9e-5; `results/train_delta_diagnostic.json`). That is drift, not overfitting.
   - Fix: post-hoc reruns 1b and 2b at 2e-5 (shared 3e-5). Their rows moved 0.016–0.023, and the own-label fit turned better than Maestro for 1b.
2. **EMA bias in short runs:** with decay 0.999 and about 1.5k steps, the weights would have stayed about 22% at their initial values. Fixed with an EMA warmup, `min(0.998, (1+step)/(10+step))`.
3. **`assert_no_hidden_fallback()` was called without its device argument.** Fixed.
4. **Launching from inside `diffusion/`** imported `diffusion.py` instead of the package. Every command now runs from the repo root.
5. **Judge composition-key bug:** wrong catalogue prefixes. Fixed with explicit (tag, pattern) pairs.
6. **Composition leakage:** some test compositions also appeared in judge train and validation (sibling works within an opus, plus a Beethoven work mislabelled as Chopin). Those performances were excluded from judge train and validation. The test set is unchanged.
7. **No scipy:** the Fréchet distance was reimplemented with numpy (`eigh`) and checked (self-distance 0; analytic case matched). matplotlib was added to `requirements.in` / `requirements.lock` for the plots.
8. **FD reference rows depended on the global random stream,** so they shifted whenever sets were added. They now use their own fixed seed.
9. **A shell loop** (zsh does not word-split `$var`) launched nothing on the first rerun attempt. The runs were relaunched explicitly; results are unaffected.
10. **Timeline:** the overnight queue finished at 07:31. The write-up and the post-hoc reruns (12:13–15:53) came later the same day.

## 7. Deviations from the pre-registration

- **Rung 2 budget:** the same *step count* as rung 1 (772) instead of the same *time*, because DiffFit steps are slower. Decided before any result.
- **FD reference rows:** subsets of real *train* windows instead of real *test* subsets. Test subsets would overlap the test columns. Decided when the report code was written, before any result.
- **Rung 3 (LoRA) was not run;** there was no time left. The code exists and is unit-tested.
- **Rungs 1b and 2b are post-hoc,** decided after seeing rungs 1 and 2. Rungs 1 and 2 remain the pre-registered results.
- **Added descriptive diagnostics:** paired lift, same-seed note overlap and judge agreement, bootstrap intervals for the diffusion classifier, the train-window diagnostic, and label-row distances.
- **Guardrail reference:** the measured real test windows average 100.0 notes, not the approximately 106 the pre-registration quoted.

## Samples

- **Random, not hand-picked:** the first four pre-registered seeds (1000–1003) of every generated set, 148 clips.
- **MIDI:** in [`results/random_samples/`](results/random_samples/) (`index.json` lists set, seed and note count).
- **WAV:** renders (316 MB) are in `outputs/overnight/random_samples/` and not committed; re-render with `python -m diffusion.evalxl samples`.

## Reproduce

From the repo root, with `diffusion/.venv`:

```
python -m diffusion.judge build && python -m diffusion.judge train --name A --steps 3000 --width 32 --pitch-shift 2
python -m diffusion.evalxl real
python -m diffusion.finetune rows --minutes 50 --out outputs/overnight/rung1_rows
python -m diffusion.finetune difffit --minutes 170 --max-steps 772 --out outputs/overnight/rung2_difffit
python -m diffusion.evalxl regress
python -m diffusion.evalxl gen --rung 0 --labels 0 --ws 1
python -m diffusion.evalxl gen --rung 1 --labels 3,4,5 --ws 1,2,4     # likewise rungs 2, 11 (1b), 12 (2b)
python -m diffusion.evalxl dc --rung 0 --labels 0,1,2 --name rung0_positive_control
python -m diffusion.evalxl dc --rung 1 --labels 3,4,5,0 --name rung1_rows   # likewise the other rungs
python -m diffusion.evalxl samples
python -m diffusion.report_xl A
```

Rungs 1b and 2b were trained with `finetune.run(method, 200, out, max_steps=772, lr_rows=2e-5, lr_shared=0 or 3e-5)`.

## Appendix: all tables (auto-generated, `results/tables.md`)

### Judge on real test clips (3-way, chance 33.3%)

| Input | n | Balanced acc | Recall Schubert | Recall Beethoven | Recall Chopin |
|---|---|---|---|---|---|
| Real MIDI (R1) | 3548 | **0.609** | 0.574 [0.55, 0.60] | 0.521 [0.49, 0.55] | 0.732 [0.71, 0.76] |
| VAE-reconstructed (R2) | 3548 | **0.611** | 0.583 [0.56, 0.61] | 0.521 [0.49, 0.55] | 0.729 [0.70, 0.75] |

### Judge on generated clips (64 seeds per set; paired lift vs rung-0 Maestro, same seeds)

| Set | Mean notes | Judge acc (requested) | 95% CI | Paired P(requested) lift | 95% CI | Predicted mix S/B/C | Same judge call as rung 0 | Note overlap with rung 0 |
|---|---|---|---|---|---|---|---|---|
| rung0|Maestro|w1 | 82.3 | – | – | – | – | 0.28/0.30/0.42 | – | – |
| rung1|Schubert|w1 | 77.5 | 0.312 | [0.21, 0.43] | +0.006 | [-0.06, 0.07] | 0.31/0.22/0.47 | 0.77 | 0.66 |
| rung1|Schubert|w2 | 72.7 | 0.344 | [0.24, 0.47] | +0.052 | [-0.03, 0.14] | 0.34/0.27/0.39 | 0.61 | 0.49 |
| rung1|Schubert|w4 | 64.3 | 0.359 | [0.25, 0.48] | +0.086 | [-0.02, 0.20] | 0.36/0.33/0.31 | 0.47 | 0.33 |
| rung1|Beethoven|w1 | 76.9 | 0.297 | [0.20, 0.42] | +0.037 | [-0.04, 0.11] | 0.28/0.30/0.42 | 0.72 | 0.66 |
| rung1|Beethoven|w2 | 71.1 | 0.344 | [0.24, 0.47] | +0.062 | [-0.03, 0.14] | 0.20/0.34/0.45 | 0.62 | 0.51 |
| rung1|Beethoven|w4 | 60.3 | 0.312 | [0.21, 0.43] | +0.054 | [-0.04, 0.15] | 0.28/0.31/0.41 | 0.53 | 0.33 |
| rung1|Chopin|w1 | 80.2 | 0.500 | [0.38, 0.62] | +0.062 | [-0.01, 0.14] | 0.30/0.20/0.50 | 0.72 | 0.71 |
| rung1|Chopin|w2 | 78.2 | 0.484 | [0.37, 0.60] | +0.039 | [-0.04, 0.13] | 0.27/0.25/0.48 | 0.70 | 0.56 |
| rung1|Chopin|w4 | 73.9 | 0.469 | [0.35, 0.59] | +0.066 | [-0.03, 0.16] | 0.27/0.27/0.47 | 0.59 | 0.42 |
| rung1b|Schubert|w1 | 80.0 | 0.312 | [0.21, 0.43] | +0.005 | [-0.04, 0.06] | 0.31/0.28/0.41 | 0.91 | 0.85 |
| rung1b|Schubert|w2 | 78.6 | 0.375 | [0.27, 0.50] | +0.060 | [-0.01, 0.13] | 0.38/0.23/0.39 | 0.73 | 0.76 |
| rung1b|Schubert|w4 | 73.3 | 0.312 | [0.21, 0.43] | +0.014 | [-0.06, 0.09] | 0.31/0.33/0.36 | 0.77 | 0.60 |
| rung1b|Beethoven|w1 | 80.5 | 0.328 | [0.23, 0.45] | +0.033 | [-0.01, 0.08] | 0.25/0.33/0.42 | 0.91 | 0.85 |
| rung1b|Beethoven|w2 | 78.1 | 0.266 | [0.17, 0.38] | +0.013 | [-0.04, 0.06] | 0.36/0.27/0.38 | 0.80 | 0.76 |
| rung1b|Beethoven|w4 | 74.6 | 0.297 | [0.20, 0.42] | +0.012 | [-0.06, 0.09] | 0.30/0.30/0.41 | 0.78 | 0.61 |
| rung1b|Chopin|w1 | 80.3 | 0.422 | [0.31, 0.54] | +0.002 | [-0.04, 0.04] | 0.28/0.30/0.42 | 0.89 | 0.86 |
| rung1b|Chopin|w2 | 78.5 | 0.375 | [0.27, 0.50] | -0.036 | [-0.10, 0.03] | 0.38/0.25/0.38 | 0.81 | 0.77 |
| rung1b|Chopin|w4 | 74.9 | 0.422 | [0.31, 0.54] | -0.003 | [-0.10, 0.09] | 0.28/0.30/0.42 | 0.73 | 0.62 |
| rung2|Schubert|w1 | 79.8 | 0.312 | [0.21, 0.43] | +0.041 | [-0.06, 0.14] | 0.31/0.22/0.47 | 0.61 | 0.44 |
| rung2|Schubert|w2 | 78.1 | 0.328 | [0.23, 0.45] | +0.033 | [-0.06, 0.14] | 0.33/0.31/0.36 | 0.61 | 0.41 |
| rung2|Schubert|w4 | 74.4 | 0.328 | [0.23, 0.45] | +0.056 | [-0.05, 0.16] | 0.33/0.33/0.34 | 0.58 | 0.35 |
| rung2|Beethoven|w1 | 82.5 | 0.312 | [0.21, 0.43] | +0.024 | [-0.06, 0.11] | 0.28/0.31/0.41 | 0.69 | 0.46 |
| rung2|Beethoven|w2 | 82.7 | 0.359 | [0.25, 0.48] | +0.053 | [-0.05, 0.14] | 0.27/0.36/0.38 | 0.61 | 0.43 |
| rung2|Beethoven|w4 | 82.1 | 0.406 | [0.29, 0.53] | +0.097 | [-0.01, 0.19] | 0.30/0.41/0.30 | 0.53 | 0.35 |
| rung2|Chopin|w1 | 86.3 | 0.391 | [0.28, 0.51] | -0.018 | [-0.11, 0.07] | 0.36/0.25/0.39 | 0.61 | 0.42 |
| rung2|Chopin|w2 | 87.8 | 0.438 | [0.32, 0.56] | +0.012 | [-0.08, 0.11] | 0.23/0.33/0.44 | 0.56 | 0.39 |
| rung2|Chopin|w4 | 90.8 | 0.406 | [0.29, 0.53] | -0.015 | [-0.13, 0.09] | 0.31/0.28/0.41 | 0.56 | 0.32 |
| rung2b|Schubert|w1 | 86.5 | 0.312 | [0.21, 0.43] | +0.037 | [-0.05, 0.13] | 0.31/0.25/0.44 | 0.66 | 0.53 |
| rung2b|Schubert|w2 | 87.0 | 0.266 | [0.17, 0.38] | +0.004 | [-0.08, 0.09] | 0.27/0.36/0.38 | 0.70 | 0.52 |
| rung2b|Schubert|w4 | 89.1 | 0.266 | [0.17, 0.38] | -0.010 | [-0.09, 0.08] | 0.27/0.27/0.47 | 0.72 | 0.49 |
| rung2b|Beethoven|w1 | 85.4 | 0.266 | [0.17, 0.38] | -0.031 | [-0.12, 0.06] | 0.31/0.27/0.42 | 0.66 | 0.54 |
| rung2b|Beethoven|w2 | 85.6 | 0.266 | [0.17, 0.38] | -0.039 | [-0.14, 0.05] | 0.34/0.27/0.39 | 0.66 | 0.53 |
| rung2b|Beethoven|w4 | 85.9 | 0.234 | [0.15, 0.35] | -0.042 | [-0.14, 0.05] | 0.38/0.23/0.39 | 0.66 | 0.52 |
| rung2b|Chopin|w1 | 87.5 | 0.438 | [0.32, 0.56] | -0.003 | [-0.08, 0.08] | 0.31/0.25/0.44 | 0.69 | 0.53 |
| rung2b|Chopin|w2 | 88.8 | 0.406 | [0.29, 0.53] | -0.039 | [-0.13, 0.05] | 0.27/0.33/0.41 | 0.69 | 0.51 |
| rung2b|Chopin|w4 | 92.2 | 0.391 | [0.28, 0.51] | -0.035 | [-0.12, 0.05] | 0.27/0.34/0.39 | 0.69 | 0.48 |

### Fréchet distance, music features (PCA-16, 72% variance); lower = closer

| Row set | vs real test Schubert | vs real test Beethoven | vs real test Chopin | Closest |
|---|---|---|---|---|
| real train Schubert (n=64, mean of 20) | 4.58 | 6.10 | 6.89 | Schubert |
| real train Beethoven (n=64, mean of 20) | 6.49 | 4.91 | 8.91 | Beethoven |
| real train Chopin (n=64, mean of 20) | 5.41 | 6.30 | 4.82 | Chopin |
| rung0 Maestro w1 | 5.92 | 4.55 | 5.45 | Beethoven |
| rung1 Schubert w1 | 6.02 | 4.86 | 5.25 | Beethoven |
| rung1 Schubert w2 | 5.99 | 4.90 | 5.32 | Beethoven |
| rung1 Schubert w4 | 6.33 | 5.42 | 6.07 | Beethoven |
| rung1 Beethoven w1 | 6.04 | 4.57 | 5.57 | Beethoven |
| rung1 Beethoven w2 | 5.88 | 4.55 | 5.41 | Beethoven |
| rung1 Beethoven w4 | 6.58 | 5.08 | 6.54 | Beethoven |
| rung1 Chopin w1 | 5.81 | 4.90 | 5.15 | Beethoven |
| rung1 Chopin w2 | 6.06 | 5.17 | 5.09 | Chopin |
| rung1 Chopin w4 | 6.13 | 5.19 | 5.52 | Beethoven |
| rung1b Schubert w1 | 5.85 | 4.51 | 5.16 | Beethoven |
| rung1b Schubert w2 | 6.11 | 4.80 | 5.19 | Beethoven |
| rung1b Schubert w4 | 6.31 | 4.50 | 5.40 | Beethoven |
| rung1b Beethoven w1 | 5.82 | 4.49 | 5.17 | Beethoven |
| rung1b Beethoven w2 | 6.15 | 4.75 | 5.36 | Beethoven |
| rung1b Beethoven w4 | 6.00 | 4.51 | 5.24 | Beethoven |
| rung1b Chopin w1 | 5.89 | 4.55 | 5.36 | Beethoven |
| rung1b Chopin w2 | 6.06 | 4.90 | 5.20 | Beethoven |
| rung1b Chopin w4 | 6.19 | 4.87 | 5.54 | Beethoven |
| rung2 Schubert w1 | 5.44 | 3.90 | 5.74 | Beethoven |
| rung2 Schubert w2 | 5.01 | 3.45 | 5.81 | Beethoven |
| rung2 Schubert w4 | 5.13 | 3.46 | 6.39 | Beethoven |
| rung2 Beethoven w1 | 5.16 | 3.65 | 5.36 | Beethoven |
| rung2 Beethoven w2 | 5.22 | 3.71 | 5.66 | Beethoven |
| rung2 Beethoven w4 | 5.68 | 3.81 | 5.87 | Beethoven |
| rung2 Chopin w1 | 5.32 | 3.70 | 5.61 | Beethoven |
| rung2 Chopin w2 | 5.69 | 3.85 | 5.62 | Beethoven |
| rung2 Chopin w4 | 6.01 | 3.97 | 6.08 | Beethoven |
| rung2b Schubert w1 | 4.92 | 3.47 | 5.05 | Beethoven |
| rung2b Schubert w2 | 5.12 | 3.61 | 5.23 | Beethoven |
| rung2b Schubert w4 | 5.07 | 3.69 | 5.21 | Beethoven |
| rung2b Beethoven w1 | 5.02 | 3.51 | 5.17 | Beethoven |
| rung2b Beethoven w2 | 5.08 | 3.47 | 5.23 | Beethoven |
| rung2b Beethoven w4 | 5.28 | 3.58 | 5.27 | Beethoven |
| rung2b Chopin w1 | 5.11 | 3.51 | 5.25 | Beethoven |
| rung2b Chopin w2 | 5.25 | 3.64 | 5.30 | Beethoven |
| rung2b Chopin w4 | 5.45 | 3.63 | 5.20 | Beethoven |

### Fréchet distance, judge features (PCA-16, 91% variance); lower = closer

| Row set | vs real test Schubert | vs real test Beethoven | vs real test Chopin | Closest |
|---|---|---|---|---|
| real train Schubert (n=64, mean of 20) | 26.62 | 53.15 | 102.89 | Schubert |
| real train Beethoven (n=64, mean of 20) | 84.60 | 40.79 | 152.47 | Beethoven |
| real train Chopin (n=64, mean of 20) | 131.17 | 160.13 | 35.03 | Chopin |
| rung0 Maestro w1 | 23.25 | 30.70 | 18.95 | Chopin |
| rung1 Schubert w1 | 21.49 | 28.40 | 21.01 | Chopin |
| rung1 Schubert w2 | 21.40 | 27.04 | 23.46 | Schubert |
| rung1 Schubert w4 | 18.06 | 23.67 | 34.02 | Schubert |
| rung1 Beethoven w1 | 20.20 | 26.43 | 20.52 | Schubert |
| rung1 Beethoven w2 | 24.00 | 28.61 | 23.11 | Chopin |
| rung1 Beethoven w4 | 26.12 | 30.91 | 28.80 | Schubert |
| rung1 Chopin w1 | 26.89 | 36.67 | 14.04 | Chopin |
| rung1 Chopin w2 | 25.09 | 32.82 | 16.38 | Chopin |
| rung1 Chopin w4 | 29.42 | 39.65 | 14.57 | Chopin |
| rung1b Schubert w1 | 22.36 | 29.68 | 19.52 | Chopin |
| rung1b Schubert w2 | 21.21 | 28.70 | 20.72 | Chopin |
| rung1b Schubert w4 | 21.85 | 28.56 | 21.36 | Chopin |
| rung1b Beethoven w1 | 21.75 | 29.52 | 19.19 | Chopin |
| rung1b Beethoven w2 | 21.81 | 29.26 | 20.82 | Chopin |
| rung1b Beethoven w4 | 23.32 | 31.48 | 19.68 | Chopin |
| rung1b Chopin w1 | 22.33 | 29.25 | 18.99 | Chopin |
| rung1b Chopin w2 | 22.57 | 30.64 | 19.24 | Chopin |
| rung1b Chopin w4 | 23.40 | 31.03 | 18.43 | Chopin |
| rung2 Schubert w1 | 20.29 | 29.32 | 18.85 | Chopin |
| rung2 Schubert w2 | 17.97 | 23.65 | 22.80 | Schubert |
| rung2 Schubert w4 | 15.66 | 18.98 | 26.55 | Schubert |
| rung2 Beethoven w1 | 19.27 | 25.87 | 19.66 | Schubert |
| rung2 Beethoven w2 | 19.44 | 24.31 | 20.00 | Schubert |
| rung2 Beethoven w4 | 16.47 | 20.05 | 24.56 | Schubert |
| rung2 Chopin w1 | 24.68 | 35.06 | 15.01 | Chopin |
| rung2 Chopin w2 | 26.49 | 34.97 | 13.21 | Chopin |
| rung2 Chopin w4 | 27.83 | 35.50 | 13.17 | Chopin |
| rung2b Schubert w1 | 22.44 | 31.24 | 17.13 | Chopin |
| rung2b Schubert w2 | 20.91 | 29.24 | 17.31 | Chopin |
| rung2b Schubert w4 | 22.75 | 31.58 | 14.94 | Chopin |
| rung2b Beethoven w1 | 22.34 | 31.21 | 17.04 | Chopin |
| rung2b Beethoven w2 | 22.92 | 32.00 | 16.26 | Chopin |
| rung2b Beethoven w4 | 22.63 | 31.85 | 17.90 | Chopin |
| rung2b Chopin w1 | 21.95 | 30.04 | 17.30 | Chopin |
| rung2b Chopin w2 | 21.11 | 28.47 | 17.72 | Chopin |
| rung2b Chopin w4 | 25.12 | 31.73 | 15.97 | Chopin |

### Diffusion model as its own classifier (300 real test windows, 12 shared (t, ε) pairs)

- **rung0_positive_control** (labels ['Maestro', 'Muscore', 'Pop']): predictions {'Maestro': 298, 'Muscore': 0, 'Pop': 2}; gap_Maestro_minus_Muscore -2.16e-03; gap_Maestro_minus_Pop -1.68e-03
- **rung1_rows** (labels ['Schubert', 'Beethoven', 'Chopin', 'Maestro']): balanced accuracy **0.370** [0.31, 0.42], recall Schubert 0.38, Beethoven 0.29, Chopin 0.44; ε-MSE gap true − other composers -4.39e-06 [-1.3e-05, +3.2e-06]; true − Maestro +3.82e-05 [+3.1e-05, +4.5e-05]; confusion [[38, 26, 36], [27, 29, 44], [30, 26, 44]]
- **rung1b_rows** (labels ['Schubert', 'Beethoven', 'Chopin', 'Maestro']): balanced accuracy **0.367** [0.31, 0.42], recall Schubert 0.32, Beethoven 0.39, Chopin 0.39; ε-MSE gap true − other composers -6.62e-07 [-1.4e-06, +8.1e-08]; true − Maestro -7.41e-06 [-9.2e-06, -5.7e-06]; confusion [[32, 29, 39], [28, 39, 33], [32, 29, 39]]
- **rung2_difffit** (labels ['Schubert', 'Beethoven', 'Chopin', 'Maestro']): balanced accuracy **0.367** [0.31, 0.42], recall Schubert 0.32, Beethoven 0.36, Chopin 0.42; ε-MSE gap true − other composers -5.63e-06 [-1.4e-05, +2.5e-06]; true − Maestro +4.82e-05 [+4.0e-05, +5.7e-05]; confusion [[32, 38, 30], [24, 36, 40], [30, 28, 42]]
- **rung2b_difffit** (labels ['Schubert', 'Beethoven', 'Chopin', 'Maestro']): balanced accuracy **0.333** [0.28, 0.39], recall Schubert 0.33, Beethoven 0.36, Chopin 0.31; ε-MSE gap true − other composers -3.20e-07 [-1.1e-06, +4.8e-07]; true − Maestro +8.99e-07 [+2.2e-07, +1.6e-06]; confusion [[33, 34, 33], [30, 36, 34], [29, 40, 31]]
