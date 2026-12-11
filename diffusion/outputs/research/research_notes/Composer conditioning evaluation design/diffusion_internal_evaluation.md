# Diffusion-internal and latent-space evaluation of composer conditioning

Scope: methods that use the conditional diffusion model itself (denoising error under different labels) or probes on its latent space or activations to test whether the composer label carries composer information. They complement an external composer classifier. Researched 2026-12-11.

Setting assumed throughout: Huang et al.'s DiTRotary_XL_8 (epsilon-prediction, linear betas 1e-4..0.02, T=1000). The label table is [Maestro, Muscore, Pop, null] plus new rows for Schubert, Beethoven and Chopin; OTHER stays on the Maestro row. Inputs are 4x128x16 latents. MAESTRO test windows: Schubert 1,267, Beethoven 1,168, Chopin 1,113 (3,548 total). Measured cost: about 0.46 s per batch-8 forward pass on an M4 Pro (MPS), which is about 17.4 forwards/s.

---

## Q1. Diffusion Classifier (Li et al. 2023; Clark & Jaini 2023): procedure, sample counts, variance reduction, accuracy, cost, and how it applies to 4 composer labels

### Takeaway
A class-conditional diffusion model can be turned into a classifier with no training. Noise each test input with a shared set of (t, eps) pairs, compute the epsilon-prediction error under every label, and pick the label with the lowest average error; this is an ELBO-based approximation to Bayes' rule, p(c|x) ∝ p(x|c). On ImageNet, a supervised class-conditional DiT-XL/2 used this way reached about 77.5% top-1, matching ResNet-101 and ViT-L/32 (77.7% and 77.9%), so the method is a serious classifier. With only 4 labels it is feasible here on a few hundred test clips per composer in about 2–3 hours of M4 Pro time.

### Cited Findings
**Procedure (Li et al., ICCV 2023):**
- Sample t and eps ~ N(0, I) for a test input x and form x_t = sqrt(abar_t)·x + sqrt(1−abar_t)·eps. Record ||eps − eps_theta(x_t, c_k)||² for every candidate condition c_k. — [Li et al. 2023, arXiv:2303.16203](https://arxiv.org/html/2303.16203)
- Class posterior (their Eq. 6): p_theta(c_i|x) = exp{−E_{t,eps}[||eps − eps_theta(x_t, c_i)||²]} / Σ_j exp{−E_{t,eps}[||eps − eps_theta(x_t, c_j)||²]}. It is estimated by Monte Carlo over N (t_i, eps_i) pairs (Eq. 7), and the prediction is the argmin of the mean error (Algorithm 1). — [Li et al.](https://arxiv.org/html/2303.16203)
- The uniformly weighted epsilon-prediction loss is used as the ELBO approximation (Eq. 4). — [Li et al.](https://arxiv.org/html/2303.16203)
- **Paired noise (Sec. 3.3):** one fixed set of (t_i, eps_i) is shared across all classes, so only the error *differences* between classes matter. — [Li et al.](https://arxiv.org/html/2303.16203)

**Sample counts and timesteps (Li et al.):**
- Algorithm 1 samples t uniformly from [1, 1000]. The supervised DiT setup uses **250 evaluations per class per image**. — [Li et al.](https://arxiv.org/html/2303.16203)
- With a single timestep per class, accuracy peaks at **intermediate noise (t ≈ 500)**. Repeatedly sampling a narrow band (e.g., 475/500/525) scales poorly, while spreading timesteps over the full range scales best. The text is not fully consistent on this: it says both that "evenly spaced timesteps is best" and that sampling "uniformly from the full range [1, 1000] scales best". — [Li et al.](https://arxiv.org/html/2303.16203)
- **Weighting:** deviating from uniform weighting "hurts accuracy". For DiT, uniform ℓ2 weighting beat the true variational-bound (VLB) weighting and the sum of the two (their Table 5). — [Li et al.](https://arxiv.org/html/2303.16203)
- ℓ1 error beat squared ℓ2 on about half of the zero-shot datasets (the authors call this "puzzling"), but it did not help supervised classification with DiT (Table 9). — [Li et al.](https://arxiv.org/html/2303.16203)

**Adaptive class pruning (Li et al., Algorithm 2, Table 6):**
- Evaluate a few samples for all classes, keep the best, then spend more samples on the survivors:
  - Pets: 25 then 250 evaluations, keeping 5 then 1 class (1,890 evaluations in total).
  - CIFAR-10: 50 then 500 evaluations (2,750 in total).
  - ImageNet: 50/100/500/1000 evaluations, keeping 500/50/10/1 classes (100,000 in total).
  — [Li et al.](https://arxiv.org/html/2303.16203)

**Accuracy vs dedicated classifiers (Li et al.):**
- **Supervised class-conditional DiT-XL/2 on ImageNet (Table 4):** 77.5% at 256² and 79.1% at 512², vs ResNet-101 77.7% and ViT-L/32 77.9%. The text says the method "outperforms ResNet-101 and ViT-L/32", but at 256² it is slightly below ViT-L/32. On ImageNet-A it scores 20.0 (256²) and 30.2 (512²). — [Li et al.](https://arxiv.org/html/2303.16203)
- **Zero-shot Stable Diffusion (Table 1), Diffusion Classifier / CLIP RN-50 / OpenCLIP ViT-H/14:** CIFAR-10 88.5/75.6/97.3; ImageNet 61.4/58.2/76.8; Pets 87.3/85.4/94.6. — [Li et al.](https://arxiv.org/html/2303.16203)
- **Cost (Table 7, RTX 3090, 512×512 SD):** 18–51 s per image on small-label datasets and **1,000 s per image on ImageNet**. Pruning to the top-20 CLIP classes brings ImageNet to 150 s. Inference time scales roughly linearly with the number of classes. — [Li et al.](https://arxiv.org/html/2303.16203)
- Venue: ICCV 2023 (supplement hosted by CVF). — [CVF supplemental](https://openaccess.thecvf.com/content/ICCV2023/supplemental/Li_Your_Diffusion_Model_ICCV_2023_supplemental.pdf)

**Clark & Jaini 2023 ("Text-to-Image Diffusion Models are Zero-Shot Classifiers"):**
- Procedure: sample t ~ U([0,1]), noise x once, denoise that **same** x_t under each class prompt, score each class by weighted reconstruction error w_t·||x − x̂||², and take the argmin. "We score all classes against this noised image instead of a single one." — [Clark & Jaini, arXiv:2303.15233v2](https://arxiv.org/html/2303.15233v2)
- Weighting: Imagen and SD were trained with the "simple" loss. The paper uses a hand-made w_t = exp(−7t), tuned on CIFAR-100 only (Appendix B says exp(−6t), an internal inconsistency). This puts more weight on low noise than SNR or VDM weighting, although "Imagen is an inaccurate classifier at very small noise levels". A learned 20-bucket weighting gave about +1% but uses labels. On Caltech101: Imagen 68.9 (heuristic) vs 56.1 (simple); SD 73.0 vs 71.4. — [Clark & Jaini](https://arxiv.org/html/2303.15233v2)
- **Variance reduction and cost:** shared noise gives "roughly 100x" sample efficiency, and pruning gives a further 8–10x, for "up to 1000x less compute than naïve scoring". It still "typically takes 10s of scores per class on average".
  - Pruning is successive elimination using a **paired t-test** (best-arm identification), with min_scores = 20, max_scores = 2000 and cutoff p-value 2e-3.
  - Evaluation sets were capped at 4,096 examples.
  — [Clark & Jaini](https://arxiv.org/html/2303.15233v2)
- Accuracy vs CLIP ViT-L/14, Imagen / SD / CLIP: CIFAR-10 96.6/72.1/94.7; ImageNet 62.7/61.9/63.4 (64²) or 75.1 (224²); CIFAR-100 84.3/45.3/68.6. — [Clark & Jaini](https://arxiv.org/html/2303.15233v2)
- Likelihood framing: diffusion models "do not produce exact likelihoods", so they use "a re-weighted version of the variational lower bound". Because the weighting is monotonic, the weighted loss "can still be viewed as a likelihood-based objective" (citing Kingma & Gao 2023). — [Clark & Jaini](https://arxiv.org/html/2303.15233v2)
- Venue: the arXiv page gives no venue (v2, 5 Sep 2023). It is commonly cited as NeurIPS 2023, but **I did not verify the venue in this session**. — [arXiv abs](https://arxiv.org/abs/2303.15233)

**2024–2026 follow-ups (efficiency and timestep choice):**
- Hierarchical Diffusion Classifier (arXiv 2411.12073, Nov 2024) prunes classes hierarchically to speed up inference with similar accuracy. **[from search snippet only]** — [arXiv:2411.12073](https://arxiv.org/html/2411.12073v2)
- Gaussian Diffusion Classifier (arXiv 2412.12594, Dec 2024) avoids repeated denoising passes by fitting Gaussians to pretrained features. It cites ~1,000 s per ImageNet image as the cost of earlier methods. **[from search snippet only]** — [arXiv:2412.12594](https://arxiv.org/pdf/2412.12594)
- "Diffusion Classifiers Understand Compositionality, but Conditions Apply" (arXiv 2505.17955, 2025):
  - Uniform timesteps or fixed weightings are typically used across all datasets.
  - At very late timesteps the model reacts strongly to the prompt but overwrites the image.
  - Low-shot timestep-weight tuning on 5% of target data "can significantly mitigate" SD3-m's drop.
  **[from search snippet only]** — [arXiv:2505.17955](https://arxiv.org/html/2505.17955v3)

### Inferences
- **Direct mapping to our model.** Our model is a supervised class-conditional DiT-XL with epsilon-prediction, the same family as Li et al.'s DiT-XL/2 experiment (Table 4), so their supervised protocol is the closest precedent: uniform-in-t, ℓ2 error, shared (t, eps) across labels.
- **Natural 4-way label set.** OTHER stays on the Maestro row during fine-tuning, so the candidates {Schubert, Beethoven, Chopin, Maestro} form a 4-way composer classifier over the test windows, with Maestro meaning "MAESTRO, non-target composer". Null should be scored too, but as a reference and not as a candidate.
- **What the accuracy means (likelihood-ratio view).** The argmin over labels approximates argmax_c log p_theta(x|c) under a uniform prior. Per clip, the difference in average error between two labels estimates a log-likelihood ratio (an ELBO difference, not an exact one). Above-chance held-out accuracy (> 25% for 4 balanced labels, > 33% for the 3 target composers) therefore shows that the model's label-conditional densities separate real unseen clips of different composers. In other words, the label embedding carries discriminative composer information as the model actually uses it. It does **not** show that sampling with that label (with or without CFG) produces recognisably composer-specific music. That remains the external classifier's job on generated samples.
- **Interpretation against a ceiling.** Compare the diffusion-classifier accuracy with the external classifier's accuracy on the *same* real 10.24 s test windows:
  - Similar accuracy means the label has absorbed roughly the composer information that is recoverable from 10 s clips.
  - Much lower accuracy means the conditioning is weak.
  - Accuracy at chance means the label is ignored. Expect this before fine-tuning, which makes it a useful sanity check: freshly initialised rows should give near-chance accuracy.
- **Control for generic MAESTRO adaptation.** Fine-tuning on MAESTRO lowers error under *every* label on MAESTRO clips. The informative contrast is therefore *correct composer label vs wrong composer labels* under shared noise, not the absolute MSE. A shuffled-label fine-tune, if affordable, is the cleanest control.
- **Per-label bias.** Labels trained on more data (Maestro/OTHER) may have systematically lower error. Report balanced accuracy and the confusion matrix. Optionally calibrate a per-label offset on a validation split (a held-out subset of the training latents), because the argmin rule has no class-prior term.
- **Pruning is of little value with 4 classes.** Pruning pays off with hundreds of classes. Paired-noise batching (all 4–5 labels for the same x_t in one batch) and Clark & Jaini-style paired-t-test early stopping per clip are the relevant savings.
- **Cost on our hardware** (from 0.46 s per batch of 8, about 17.4 forwards/s; assumes linear scaling with no other overhead):

  | Design | Forward passes | Time |
  |---|---|---|
  | All 3,548 composer test windows, K = 100 timesteps, 4 labels | 1.42M | ≈ 22.7 h (too slow) |
  | All 3,548 windows, K = 10, 4 labels | 142k | ≈ 2.3 h (noisy per clip, fine for aggregate accuracy) |
  | 200 windows per composer (600), K = 50, 4 labels | 120k | ≈ 1.9 h |
  | Same, adding null as a 5th label | 150k | ≈ 2.4 h |
  | Adding 200 OTHER windows (800 clips), K = 50, 4 labels | 160k | ≈ 2.6 h |

  Batch 8 = 2 clips × 4 labels sharing one x_t. Larger batches on 48 GB may improve throughput; not measured.
- **Sampling of test windows.** Windows from the same performance are highly correlated. Sample across many pieces, not many windows from a few pieces, and use a piece-level bootstrap for confidence intervals.

### Gaps
- I could not confirm from Li et al.'s text whether "evenly spaced" or "uniform random" timesteps is their final recommendation (the text gives both).
- I found no application of diffusion classifiers to symbolic music, audio latents or composer/style labels. All accuracy numbers come from images.
- Li et al. do not say how they handle DiT's learned-variance output channels. If DiTRotary outputs 8 channels (eps plus variance), only the 4 eps channels should be scored. **Unverified for Huang's model; check the code.**
- I did not verify Clark & Jaini's venue, or the details of the 2024–2025 follow-ups beyond search snippets.

---

## Q2. Per-class held-out denoising error / ELBO gap as a conditioning metric

### Takeaway
The same forward passes as the diffusion classifier give a more informative continuous metric: per-timestep paired MSE differences between labels on the same clip, integrated over log-SNR. Kong et al. show that unconditional-minus-conditional denoising error, integrated over log-SNR, is a pointwise mutual-information estimate i(x; y). So an "ELBO gap" of (null or Maestro) minus (composer label) on a composer's own held-out clips is a principled measure, in nats, of how much the label explains. It is not guaranteed to be a bound. Precedent exists in image–text work (pointwise MI and diffusion-classifier scores), but I found no music or composer precedent.

### Cited Findings
- **Likelihood from denoising error (Kong et al., Eq. 2):** −log p(x) = ½ ∫ E_eps[||eps − epŝ_α(x_α)||²] dα + const, where α is log-SNR and epŝ_α is the MMSE noise predictor. Solving the denoising *regression* problem is thus "equivalent to density modeling". — [Kong, Liu, Li, Yogatama, Ver Steeg, "Interpretable Diffusion via Information Decomposition", arXiv:2310.07972](https://arxiv.org/html/2310.07972v3)
- **Pointwise MI between data and condition (Eq. 5):**
  - Standard estimator: i^s(x; y) = ½ ∫ E[||eps − epŝ_α(x_α)||² − ||eps − epŝ_α(x_α|y)||²] dα. This is the log-likelihood ratio, but it has higher variance.
  - Orthogonal estimator: i^o(x; y) = ½ ∫ E[||epŝ_α(x_α) − epŝ_α(x_α|y)||²] dα. It has lower variance and "is always non-negative".
  - Both satisfy I(X; Y) = E[i(x; y)].
  — [Kong et al.](https://arxiv.org/html/2310.07972v3)
- **Practical estimation (Kong et al.):**
  - The α integral is evaluated by importance sampling from a truncated logistic, with α in −5..7 and [loc, scale, clip] = [1, 2, 3] for one task.
  - 100 SNR samples for the ARO benchmark; one analysis uses "50 samples under the same α".
  - Model: SD 2.1 at 512². "We cannot guarantee that the estimate is either an upper or lower bound."
  - Arxiv v3 is dated 18 May 2024; the venue was not shown on the page.
  — [Kong et al.](https://arxiv.org/html/2310.07972v3)
- **Precedent:** Kong et al. use the pointwise estimates to measure "the relationships between specific images and captions", compositional understanding and the effects of prompt interventions. They compare with DiffITM (Krojer et al. 2023), which scores image–text match by negative MMSE. — [Kong et al.](https://arxiv.org/html/2310.07972v3)
- **Diffusion-classifier link:** Li et al.'s posterior is a softmax over negative expected errors. Clark & Jaini explicitly use the (re-weighted) diffusion loss as a likelihood proxy. Both are per-class held-out denoising-error comparisons. — [Li et al.](https://arxiv.org/html/2303.16203); [Clark & Jaini](https://arxiv.org/html/2303.15233v2)
- **Which timesteps are informative (sources disagree):**
  - Li et al.: the best single timestep is mid-range (t ≈ 500 of 1000), and uniform-in-t weighting beat VLB weighting for DiT. — [Li et al.](https://arxiv.org/html/2303.16203)
  - Clark & Jaini: weight low noise more (exp(−7t)), but very small noise is inaccurate for Imagen. — [Clark & Jaini](https://arxiv.org/html/2303.15233v2)
  - The 2025 compositionality study: the best weighting is task-specific, and very late timesteps overwrite the input. — [arXiv:2505.17955](https://arxiv.org/html/2505.17955v3) **[snippet]**

### Inferences
**Recommended metric (per test clip x of composer k, shared (t, eps) across labels):**
- ΔMSE_t(k vs Maestro) = MSE_t(Maestro) − MSE_t(k): what the composer label adds beyond the dataset label.
- ΔMSE_t(k vs null) = MSE_t(null) − MSE_t(k): the total conditional information.
- ΔMSE_t(k vs j), for the other composers j: composer-specificity. This is the key contrast, because it cancels generic "MAESTRO-adaptation" gains.
- Report per-t curves (mean ± piece-bootstrap CI), plus an integrated scalar.
- On the **pretrained** model (before fine-tuning), ΔMSE(Maestro vs null) on MAESTRO test clips gives a reference scale: how much "this is MAESTRO" is worth. The composer gap can be expressed relative to it.

**Converting to nats.** For the linear schedule (betas 1e-4..0.02, T = 1000), I computed log-SNR(t) = log(abar_t / (1 − abar_t)):

| t | 1 | 100 | 300 | 500 | 700 | 1000 |
|---|---|---|---|---|---|---|
| log-SNR | ≈ +9.2 | +2.2 | −0.4 | −2.5 | −5.0 | −10.1 |

A Kong-style ELBO gap is ½ Σ_t Δα_t · E[Δ||eps − epŝ||²], with the squared norm summed over all 4·128·16 = 8,192 dimensions (multiply a per-element MSE by 8,192). Notes on the weighting:
- Under uniform-in-log-SNR weighting, t ∈ [1, 100] covers ~37% of the α range and t ∈ [600, 1000] ~34%. The true ELBO therefore weights the extremes much more than uniform-in-t (L_simple) does.
- Li et al. found uniform-in-t better for *classification*. So use uniform-in-t for the classifier and log-SNR weighting only when reporting nats.

**Reading the gap in nats.**
- The average ELBO gap (null minus correct label) over test clips estimates I(X; C) in nats. It can be compared with H(C) = ln 4 ≈ 1.39 nats for 4 balanced classes.
- Through Fano's inequality, low MI implies a minimum classification error.
- Because the estimate is not a guaranteed bound (Kong et al.), treat it as descriptive, not as a certified bound.

**Cheaper, lower-variance sensitivity check.** The mean ||epŝ(x_t, k) − epŝ(x_t, null)||² (Kong's i^o integrand) measures whether the label changes predictions at all. It is non-negative and lower-variance, but it cannot tell a *correct* composer effect from an arbitrary one. Use it only as a "label is not ignored" check alongside the paired-error contrasts.

**Choosing timesteps.** Measure per-t discriminability first: the per-t accuracy, or the mean/std of ΔMSE_t(correct − wrong), on ~100 clips over a coarse grid (t ∈ {50, 100, 200, …, 900}). Then choose the scoring range. Musical-style labels plausibly act at mid noise levels, as global structure resolves, but this is untested.

**Cost.** With 10 timesteps × 2 noise draws × 5 labels on 300 windows per composer (900 clips), this is 90,000 forwards ≈ 1.4 h. These are the same passes the diffusion classifier needs, so one run yields both the accuracy and the curves.

### Gaps
- I found no paper that reports a "conditional ELBO gap" or pointwise MI for class or style labels in music generation. The precedent is image–text (Kong et al.) and diffusion classifiers.
- I did not verify Kong et al.'s venue (possibly ICLR 2024), or whether they share noise between the conditional and unconditional terms.
- I did not fetch Kingma et al.'s VDM paper for the discrete-time ELBO weighting. The log-SNR conversion above uses Kong et al.'s continuous form and my own computation.

---

## Q3. Probes on representations (VAE latents, intermediate DiT activations); how much composer information a 10 s latent holds

### Takeaway
Linear probes on diffusion-model features are an established, cheap representation test. DDAE found that the best features come from mid-depth blocks at low noise; for DiT-XL these were blocks 12–13 of 28 at t ≈ 91–121 of 1000. Two probes give the upper bound for any latent-based method: a probe on raw VAE latents, and a symbolic classifier on the same 10.24 s piano rolls. The latent is a deterministic function of the roll, so it cannot hold more composer information than the roll (data-processing inequality). No published composer-ID accuracy exists for ~10 s clips; published figures are ~65% at 30 s (10 composers).

### Cited Findings
- DDAE (Xiang, Yang, Huang, Wang; ICCV 2023 Oral): diffusion models pre-trained for generation give linear-probe accuracies of 95.9% (CIFAR-10) and 50.0% (Tiny-ImageNet), "comparable to contrastive learning and masked autoencoders". — [DDAE, arXiv:2303.09769](https://arxiv.org/abs/2303.09769)
- **DDAE best layer and timestep (grid search, Table 9):**

  | Model / dataset | Best layer | Best timestep |
  |---|---|---|
  | DiT on CIFAR-10 | 12/28 | 121/1000 |
  | DiT on Tiny-ImageNet | 13/28 | 91/1000 |
  | DDPM on CIFAR-10 | 7/12 | 11/1000 |
  | DDPM on Tiny-ImageNet | 2/12 | 45/1000 |

  Layer depth and noise scale "jointly" form a concave function with a single maximum, and small noise levels work best. — [DDAE HTML](https://arxiv.org/html/2303.09769v2)
- **DDAE probe protocol:**
  - Noise the input at the chosen t, then global-average-pool the features.
  - Linear classifier with Adam, LR 1e-3, cosine decay, no extra normalisation; 30 epochs for DiT.
  - The grid search used 10-epoch probes per (layer, t).
  — [DDAE HTML](https://arxiv.org/html/2303.09769v2)
- **DDAE comparison numbers:** ImageNet-pretrained DiT-XL/2 (used unconditionally) scores 84.3% on CIFAR-10 and 66.3% on Tiny-ImageNet linear probe, vs MAE ViT-B/16 at 85.2% and 55.2%. The paper notes the DiT comparison is not strictly fair (different scale and supervision). — [DDAE HTML](https://arxiv.org/html/2303.09769v2)
- A-SelecT (Liu et al., arXiv 2603.25758, 25 Mar 2026) automatically selects the most informative timestep and transformer feature for using a DiT as a representation learner, avoiding exhaustive timestep search. The abstract gives no numbers. — [arXiv:2603.25758](https://arxiv.org/abs/2603.25758)
- **Composer information in short clips** (sources found by the sibling research note *evaluation_and_data.md*; not re-fetched here):
  - The best CRNN on GiantMIDI-Piano 30 s clips scores 0.648 (10 composers) and 0.385 (100 composers). Averaging over each piece raises these to 0.739 and 0.489. — [Kong et al. 2020, arXiv:2010.14805](https://arxiv.org/abs/2010.14805)
  - Accuracy rises with query length and levels off at around 50 s. — [Yang & Tsai, ISMIR 2021](https://archives.ismir.net/ismir2021/paper/000100.pdf)
  - The sibling note found no published accuracy at ~10 s.

### Inferences
**Three probes, cheapest first:**
1. **VAE-latent linear probe.**
   - Inputs: flattened 8,192-d latents, or latents mean-pooled over the time axis (check which of the 128 and 16 axes is time). Use logistic regression with an L2 penalty.
   - Train on training-split latents of Schubert/Beethoven/Chopin/OTHER, with class balancing. Test on the MAESTRO test windows.
   - Cost: seconds to minutes on CPU (scikit-learn); no forward passes needed.
   - A small MLP or CNN on clean latents gives a nonlinear version.
2. **Raw piano-roll classifier on the same 10.24 s windows** (or the external judge). The gap between (1) and (2) shows how much composer information the VAE discards.
3. **DiT-activation probe.**
   - Run the fine-tuned (or pretrained) DiT with the **null label** at one or a few low-to-mid t (DDAE suggests t ≈ 100 of 1000 for DiT). Hook blocks ~10–16 of 28 and mean-pool tokens to 1,152-d.
   - Cost: e.g. 20,000 training clips + 3,548 test windows at one t is 23.5k forwards ≈ 23 min. All layers come from the same pass; each extra timestep adds another ≈ 23 min.

**Leakage warning.** Never extract probe features with the composer label as input. adaLN conditioning injects the label into every block, so a probe would just decode the label. Use null (or Maestro for every clip).

**What the probes measure.**
- Probes measure separability in the *representation*, not whether the conditioning works. A high probe accuracy with a near-chance diffusion classifier would mean the information is present but the label embedding is not using it (under-trained or ignored conditioning).
- The diffusion-classifier accuracy from Q1 should be compared with the probe ceilings in (1) and (2).

**Expected ceiling.** Composer ID from 10.24 s is likely well below 65%, which is the 30 s, 10-class figure. For our 3 composers + OTHER, a real-data ceiling somewhere around 50–75% is plausible but **unverified**. Every latent-based number, including the diffusion classifier, should be read against the measured probe and judge accuracies on real test windows.

### Gaps
- I found no work probing symbolic-music diffusion models (or Huang et al.'s VAE latents) for composer or style information.
- I did not get A-SelecT's layer or timestep findings (abstract only).
- I did not verify which latent axis is time for 4x128x16. Huang et al.'s paper itself is inconsistent, stating "4×16×16" in the VAE section and "4×16×128" in the DiT section. — [Huang et al. appendix](https://arxiv.org/html/2402.14285v4)

---

## Q4. Noise-aware latent composer classifiers: accuracy vs noise level, guidance vs evaluation, and why guidance and evaluation classifiers should be separate

### Takeaway
Noise-aware (time-conditioned) classifiers are built for classifier guidance. Their accuracy falls as noise grows, and clean-trained classifiers collapse to chance early in the forward process. Huang et al. trained such classifiers on noisy latents only as a guidance baseline and evaluated rule adherence with exact rule functions on outputs, not classifiers. Ho & Salimans motivated classifier-free guidance partly by the worry that classifier guidance boosts classifier-based metrics "simply because it is adversarial against such classifiers". Any classifier used (or trained) for guidance should therefore not also be the judge. A noise-aware latent classifier evaluated at t = 0 on real test latents is still a useful nonlinear latent probe (Q3).

### Cited Findings
- **Huang et al. (ICML 2024 Oral):**
  - "For classifier guidance, we train a classifier on noisy latent and target pair for each rule." Appendix E: a DiT-S backbone with a class token and an MLP head; chord progression uses separate key and chord heads.
  - Accuracy by noise level is not reported. Chord accuracy hovers "around only 33%", and they "find it challenging to train neural network surrogate models to approximate non-differentiable rules".
  - Rule adherence was *evaluated* with exact rule losses on generated outputs (L2 for pitch histogram and note density; 0-1 for chords), not with the classifiers.
  — [Huang et al., arXiv:2402.14285](https://arxiv.org/html/2402.14285v4)
- **Huang et al. model and guidance details:** DiT-XL with hidden size 1152, rotary embeddings, linear noise schedule, 1.2M steps, CFG dropout 0.1. CFG ω = 0 for Maestro/Pop and 4 for Muscore. — [Huang et al. appendix](https://arxiv.org/html/2402.14285v4)
- **Ho & Salimans:** asked whether classifier guidance boosts FID and IS "simply because it is adversarial against such classifiers", which motivated the classifier-free alternative. Venue: NeurIPS 2021 workshop version; arXiv 2207.12598, Jul 2022. — [Ho & Salimans, arXiv:2207.12598](https://arxiv.org/pdf/2207.12598) (quote confirmed via search snippet; abstract page at [arXiv abs](https://arxiv.org/abs/2207.12598))
- **Dhariwal & Nichol 2021:** guidance classifiers are trained on data at every scheduled noise level, and training on noisy data tends to be unstable. **[survey snippet]** — [Design Fundamentals survey, arXiv:2306.04542](https://arxiv.org/pdf/2306.04542); original: [Dhariwal & Nichol, arXiv:2105.05233](https://arxiv.org/abs/2105.05233). From memory and **not verified in this session**: the ADM classifier is the UNet downsampling trunk with attention pooling at 8×8.
- **Accuracy vs noise:**
  - Vaeth et al. (Jul 2025): a clean-trained ("non-robust") classifier's accuracy "drops significantly with increasing noise levels", reaching random guessing "at less than 25% of the total diffusion steps" (CelebA, 64², T = 400). The text gives no exact numbers for their noise-trained classifier. — [Vaeth et al., arXiv:2507.00687](https://arxiv.org/html/2507.00687)
  - DiffAug: classifiers trained only on noisy inputs underfit relative to denoise-augmented ones (54.79 vs 57.16 in one reported CIFAR-10 setting). **[snippet; setting not verified]** — [DiffAug, arXiv:2306.09192](https://arxiv.org/pdf/2306.09192)
  - Plug-and-play guidance: an off-the-shelf ResNet-50 gives no meaningful guidance gradient, and noise-range "expert" classifiers modify fine (low noise) vs coarse (high noise) structure. **[snippet]** — [Go et al., arXiv:2212.05973](https://arxiv.org/pdf/2212.05973)

### Inferences
**Role of a noise-aware latent composer classifier:**
- (a) Classifier guidance, if the team adds it.
- (b) As an *evaluation* tool, only its clean-input (t ≈ 0) accuracy on real held-out latents, which is a nonlinear latent probe. Its accuracy-vs-t curve on real test latents also shows at which noise levels composer information disappears, a cross-check for the informative-t range in Q2.

**Do not use it as the main judge of generated samples:**
- If it (or a sibling trained on the same latents) is used for guidance, samples can be adversarially optimised against it (Ho & Salimans' concern).
- Even when it is not used for guidance, it shares the VAE encoder's blind spots and never sees decoded music.

**Separation rule for the report:**
- The guidance classifier and the evaluation judge should differ in training data split, input domain (latent vs decoded MIDI or piano roll), and architecture.
- The diffusion-classifier and ELBO-gap metrics are a third, independent view, because they use the generator's own conditional density on *real* data.
- No guidance classifier is in use while CFG alone is used. Keep it that way for the evaluation-critical runs, or report guided and unguided results separately.

### Gaps
- I found no published accuracy-vs-timestep table for Dhariwal & Nichol's ImageNet noisy classifier, or for Huang et al.'s noisy-latent classifiers.
- I found no music-specific study of classifier-guidance exploitation.
- I did not verify the DiffAug and plug-and-play details beyond search snippets.

---

## Q5. Practical cost on an M4 Pro (MPS, 48 GB)

### Takeaway
Everything except a full-test-set, many-timestep diffusion classifier fits in a few hours. One ~2–2.5 h run (about 600–900 test windows × 10–25 (t, eps) draws × 5 labels) gives both the 4-way diffusion-classifier accuracy and the per-label MSE/ELBO-gap curves. VAE-latent probes take minutes, and a one-timestep DiT-activation probe takes about 25 minutes of forward passes.

### Cited Findings
- Reference costs from the literature, all on GPUs: Li et al. report 18–51 s per image for 10–100-class datasets and 1,000 s per image for ImageNet on an RTX 3090 with SD at 512². Clark & Jaini say "10s of scores per class on average" even after pruning. — [Li et al.](https://arxiv.org/html/2303.16203); [Clark & Jaini](https://arxiv.org/html/2303.15233v2)
- DDAE probes need one feature extraction per image (fixed t) plus a cheap linear-classifier fit. — [DDAE](https://arxiv.org/html/2303.09769v2)

### Inferences
Estimates assume 17.4 forwards/s (8 / 0.46 s), linear scaling, no_grad and eval mode; I computed them myself and they are not measured.

| Experiment | Forward passes | Estimated time |
|---|---|---|
| Diffusion classifier, 600 windows (200 per composer), K = 50, 4 labels | 120k | ≈ 1.9 h |
| Same plus null label (ELBO gaps vs null) | 150k | ≈ 2.4 h |
| Same plus 200 OTHER windows, 4 labels | 160k | ≈ 2.6 h |
| All 3,548 windows, K = 10, 4 labels | 142k | ≈ 2.3 h |
| All 3,548 windows, K = 100, 4 labels | 1.42M | ≈ 22.7 h (overnight or more; not recommended) |
| Per-label MSE curves: 900 windows × 10 t × 2 eps × 5 labels | 90k | ≈ 1.4 h (same passes give classifier accuracy) |
| Pilot for timestep choice: 100 windows × 10 t × 2 eps × 5 labels | 10k | ≈ 10 min |
| DiT-activation probe: 20k train + 3.5k test at 1 t, null label | 23.5k | ≈ 23 min per timestep |
| VAE-latent linear probe (logistic regression) | 0 | seconds to minutes on CPU |

**Practical tips:**
- Batch the labels for the same x_t together (batch 8 = 2 clips × 4 labels) and fix the RNG seed per clip so every label sees identical (t, eps). Store per-(clip, t, label) MSE so any weighting (uniform-t, log-SNR ELBO, learned) can be applied afterwards without re-running.
- Run before and after fine-tuning, and after each method (embedding-only, DiffFit, LoRA). The *change* in correct-vs-wrong-label gaps is the conditioning effect. The pretrained model with freshly initialised composer rows should be near chance.
- Statistics: per-clip paired differences with a piece-level bootstrap. Report accuracy, balanced accuracy and the confusion matrix, and compare them with the external judge's confusion matrix on the same real windows (Beethoven is expected to be hardest, per the sibling note).

### Gaps
- Throughput at batch sizes above 8 on MPS, and whether fp16/bf16 autocast is stable for DiTRotary on MPS, were not measured. Either could shorten the estimates substantially.
- Whether the timing of 0.46 s per batch of 8 includes CFG-style doubled batches or the 8-channel learned-sigma output is not known to me.
