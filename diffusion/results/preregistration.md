# Pre-registration: composer conditioning of Huang's DiT-XL (written 2026-12-11 03:15, before any result)

Fixed before seeing any fine-tuning or judge result. Any later deviation is listed in `RESULTS.md`.

## Methods (rungs)
- **Rung 0:** pretrained XL, no training. Composer rows are exact copies of the Maestro row, so all labels give the same model.
- **Rung 1 (`rows`):** only composer rows 3–5 are trained. Batch 16, class-balanced over the three composers, LR 1e-3, 50-minute budget.
- **Rung 2 (`difffit`):** composer rows, all biases, and per-block DiffFit scales γ on attention and MLP outputs.
  - Batch 16: 75% class-balanced composers, 25% OTHER under the Maestro label (prior preservation).
  - 10% label dropout to null. LR 1e-3 for the rows, 3e-4 for the shared parameters.
  - Same time budget as rung 1.
- **Rung 3 (`lora`, rank 8):** only if time remains.
- **Data:** our cached latents, multiplied by 1.2465 / 1.302128.
- **EMA:** warmup schedule, max decay 0.998. EMA weights are evaluated.

## Sampling
- DDIM-50 (our unchanged sampler), with composer-vs-Maestro guidance `eps_M + w (eps_c − eps_M)`.
- **w ∈ {1, 2, 4}**, where w = 1 is plain conditional.
- **Seeds 1000–1063 (64 per label)**, shared across labels, rungs and w values (paired design).
- Rung 0 uses the same seeds under the Maestro label.
- **Random listening samples:** seeds 1000–1003 of every set, rendered to WAV. These are the first four seeds of the pre-registered list, not chosen by listening.

## Judge (composer classifier, real clips only)
- **Classes:** 3-way, Schubert / Beethoven / Chopin.
- **Input:** binary onset raster, 88 keys × 256 frames (40 ms), built from note lists. Real clips use MAESTRO MIDI notes; generated clips use the notes of our exported MIDI. No velocity, pedal or duration.
- **Splits:**
  - Train: official train performances, minus held-out compositions.
  - Validation: official validation plus those held-out train compositions, grouped by catalog number.
  - Test: official test windows (cache `test_index.csv`, eval stride 1024).
- **Model selection uses validation only.** Test is evaluated on the final selected model; every test evaluation is reported.
- **Validity bar on real TEST clips:** balanced accuracy ≥ 60% and every composer's recall > 33.3%. If the bar is not met, judge results on generated clips are reported as weak evidence.
- Also reported: accuracy on VAE-reconstructed test clips (decode → MIDI), to show how much the decoder alone costs.

## Metrics
1. **Judge on generated clips:** accuracy against the requested composer, 3×3 confusion matrix, and the predicted-class mix for rung-0 Maestro-label clips. 95% Wilson intervals.
2. **Fréchet distance matrix.**
   - Rows: generated sets (each composer at each rung and w, plus rung-0 Maestro), and a real-vs-real reference row of 64-clip real test subsets (averaged over 20 draws).
   - Columns: real test clips per composer.
   - Two embeddings, each standardised then PCA-16 fitted on real training clips: (a) hand-crafted musical features (pitch-class, register, interval and inter-onset histograms, density, polyphony, velocity), and (b) the judge's penultimate layer.
   - Equal n = 64 for every generated row.
3. **Diffusion model as classifier.**
   - 100 real test windows per composer (seeded random), 12 stratified (t, ε) pairs per window, shared across labels.
   - Prediction = argmin mean ε-MSE over the composer labels.
   - Reported: balanced accuracy, confusion matrix, and the mean ε-MSE gap (true label − other composers; true − Maestro).
   - Positive control on the pretrained model: Maestro vs Muscore vs Pop on the same windows.
4. **Guardrail:** notes per clip (real ≈ 106).

## Rules
- Test sets and windows are fixed by `test_index.csv` and never changed.
- No result is invented. A failed or skipped stage is reported as such.
