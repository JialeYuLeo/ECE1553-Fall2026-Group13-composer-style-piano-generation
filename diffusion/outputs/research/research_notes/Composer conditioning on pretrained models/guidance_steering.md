# Steering a frozen pretrained music diffusion model (Huang et al. DiTRotary_XL_8) toward a target composer: guidance, search, and light-training methods

Notes compiled 2026-12-11. "F" below means one forward pass of DiTRotary_XL_8 on one sample. Costs marked "estimate" are my own arithmetic, not measured. Repo facts come from the upstream code (yjhuangcd/rule-guided-music, master), fetched raw. Local project facts come from `diffusion/NOTES.md` and the vendored copy in `diffusion/vendor/rule_guided_music/`.

## Q1. Huang et al. SCG and classifier guidance: exact algorithm, candidates per step, guided steps, cost, results; can a composer classifier be the "rule"?

### Takeaway
SCG is a greedy best-of-n search over the stochastic part of each DDPM step. It draws n = 16 candidate x_{t-1} values, runs one extra DiT forward on each to get x̂0, decodes each with the VAE, scores it with the rule, and keeps the argmax. It runs from t = 750 down to 0 in DDPM-1000. On an A100 that costs about 49× unguided sampling, and stochastic DDIM-50 cuts the cost about 15× while keeping most of the gain. Any function of the decoded piano roll can serve as the rule, including a non-differentiable composer classifier, by registering it in `music_rules.py`/`rule_maps.py`. The paper reports no style, composer, or subjective-attribute guidance; its rules are pitch histogram, note density, and chord progression only.

### Cited Findings
**Algorithm (paper)**
- At each reverse step, SCG draws n candidates x_{t-1}^i = x̂_{t-1} + σ_t z^i with z^i ~ N(0, I). It estimates x̂0^i for each and keeps k = argmax_i −ℓ_y(x̂0^i). Only a forward evaluation of the rule is needed, so the rule can be non-differentiable or a black box. The chord rule calls an external chord-recognition API. — [Huang et al. 2024, arXiv 2402.14285](https://arxiv.org/html/2402.14285)
- Defaults: n = 16, applied from t = 750 to 0 in DDPM-1000, so the first 250 steps are unguided. The paper's reason: "the decoded piano rolls at the beginning are quite sparse", which makes candidate losses nearly identical and selection "ineffective for selecting the best directions". — [Huang et al. 2024](https://arxiv.org/html/2402.14285)
- Deterministic DDIM gives no candidate diversity, so SCG needs a stochastic sampler. The paper tests stochastic DDIM (η = 1) at 100, 50, and 25 steps. — [Huang et al. 2024](https://arxiv.org/html/2402.14285)

**Code details**
- `scg_sample()` expands the predicted mean to n copies and adds `g_coeff * noise`. It runs the DiT on all n×B candidates (one extra forward each) and converts eps to x̂0. It decodes x̂0 through the VAE (`_decode`) and computes `log_prob = -LOSS_DICT[rule](rule(x̂0), target)`, weighting each rule by an `scg` weight. It takes the argmax per batch item.
  - Commented-out code shows the authors also tried softmax-weighted noise averaging. Their note says it "need[s] to reweight to get unit var otherwise goes to empty rolls".
  - Source: [gaussian_diffusion.py](https://github.com/yjhuangcd/rule-guided-music/blob/master/guided_diffusion/gaussian_diffusion.py)
- The reference config `scg_classifier_all.yml` combines the two kinds of guidance:
  - Classifier guidance: `method: classifier_guidance`; functions `grad_nn_zt_mse`, `grad_nn_zt_mse`, `grad_nn_zt_chord`; `classifier_scales: [400, 10, 10]`; classifiers `DiTRotary-S/8-cls` (×2) and `DiTRotary-S/8-chord-cls`.
  - Schedule: `t_start: 750`, `t_end: 0`, `interval: 1`.
  - SCG: `num_samples: 16`, weights PH 40 / ND 1 / CP 1.
  - Sampler: `use_ddim: False`.
  - Source: [scg_classifier_all.yml](https://github.com/yjhuangcd/rule-guided-music/blob/master/scripts/configs/cond_table/all/scg_classifier_all.yml)
- The guidance classifiers are noise-aware latent classifiers. Every guidance function calls `classifier(x_in, t)` on the noisy latent z_t and returns `autograd.grad(log_prob, x_in) * classifier_scale`. A cross-entropy version (`grad_nn_zt_xentropy`) already exists, which is the form a categorical composer classifier needs. — [condition_functions.py](https://github.com/yjhuangcd/rule-guided-music/blob/master/guided_diffusion/condition_functions.py)
- Paper Appendix E describes the classifier: DiT-S architecture with a class token appended and an MLP head. — [Huang et al. 2024](https://arxiv.org/html/2402.14285)
  - In the vendored `dit.py`, `DiTRotary_S_8_classifier` is depth 12, hidden 384, patch 8.
  - `DiTRotary_XL_8` is depth 28, hidden 1152, patch 8. `FlattenPatchify1D` turns the 4×128×16 latent into 128·16/8 = 256 tokens.
  - Source: vendored `diffusion/vendor/rule_guided_music/guided_diffusion/dit.py` (byte-identical to upstream per `UPSTREAM.md`)
- Adding a rule takes three steps: write the function in `music_rule_guidance/music_rules.py`, register it in `FUNC_DICT` in `rule_maps.py`, and add a loss to `LOSS_DICT`. Then reference it in `target_rules`. — [rule-guided-music README](https://github.com/yjhuangcd/rule-guided-music)
- Class labels: 0 = Maestro, 1 = Muscore, 2 = Pop (`num_classes 3`). The README sampling flags include `--scale_factor 1.2465`. — [rule-guided-music README](https://github.com/yjhuangcd/rule-guided-music)

**Results (Table 3, individual rules; loss ↓ / OA ↑)**
- No guidance: PH 0.018 / 0.842, ND 2.486 / 0.830, CP 0.831 / 0.854.
- Classifier guidance: PH 0.005 / 0.855, ND 0.698 / 0.861, CP 0.723 / 0.850.
- DPS-NN: PH 0.001 / 0.849, ND 1.261 / 0.667, CP 0.414 / 0.839.
- DPS-Rule (gradient through the rule): PH 0.010 / 0.635.
- SCG: PH 0.003 / 0.867, ND 0.131 / 0.842, CP 0.273 / 0.851.
- Source: [Huang et al. 2024](https://arxiv.org/html/2402.14285)

**Composite rules (Table 4)**
- Classifier + SCG gives PH/ND/CP losses of 0.003 / 0.148 / 0.284 with OA 0.864. SCG alone gives 0.014 / 0.466 / 0.446 with OA 0.874.
- Combining the two is the best setting. — [Huang et al. 2024](https://arxiv.org/html/2402.14285)

**Cost and ablations (note-density rule; time is for 4 samples in a batch on NVIDIA A100-SXM4)**

| Method | n | Loss | OA | Time (s, 4 samples) |
|---|---|---|---|---|
| No guidance | – | 2.486 | 0.830 | 25.4 |
| Classifier | 1 | 0.698 | 0.861 | 47.8 |
| DPS-NN | 1 | 1.261 | 0.667 | 109.3 |
| SCG | 4 | 0.318 | – | 277.7 |
| SCG | 8 | 0.214 | – | 531.6 |
| SCG | 16 | 0.131 | – | 1242.6 |
| Classifier + SCG | 4 | 0.151 | – | 301.9 |
| Classifier + SCG | 16 | 0.064 | – | 1253.9 |

- Source: [Huang et al. 2024, Tables 5–6](https://arxiv.org/html/2402.14285)
- Guided-step variants (Table 6):
  - Every 2nd step: 0.365, 635 s.
  - Every 5th step: 0.632, 270 s.
  - Steps 750–400 only: 0.458, 595 s.
  - Steps 400–0 only: 1.297, 675 s. Late-only guidance is nearly useless.
  - Early stopping at 700: loss 1.950 and OA 0.737, which hurts.
  - sDDIM-100: 0.303, 164.3 s. sDDIM-50: 0.372, 81.9 s. sDDIM-25: 0.428, 40.7 s.
  - Source: [Huang et al. 2024](https://arxiv.org/html/2402.14285)
- The paper says Classifier + SCG at n = 4 performs about as well as SCG at n = 16 while being about 4× faster. — [Huang et al. 2024](https://arxiv.org/html/2402.14285)

**Model and limitations**
- Model: DiT-XL, hidden size 1152, rotary positions. Trained 1.2M steps at batch 256 with AdamW at learning rate 1e-4, linear noise schedule, and classifier-free dropout 0.1, with dataset labels. Individual-rule experiments use the Muscore label "unless otherwise specified". — [Huang et al. 2024](https://arxiv.org/html/2402.14285)
- Stated limitations:
  - The chord classifier's accuracy is "hovering around only 33%", which the authors say partly explains weaker classifier-guided results.
  - There is a controllability vs. OA trade-off, and more candidates cost more.
  - The paper has no discussion of style, composer, or subjective attributes beyond dataset labels.
  - Source: [Huang et al. 2024](https://arxiv.org/html/2402.14285)
- Listening test: 15 participants with musical experience rated rule alignment, creativity, coherence, and overall quality on 5-point scales. The paper says SCG "consistently outperforms the baselines in all dimensions"; the scores appear only in a figure. — [Huang et al. 2024](https://arxiv.org/html/2402.14285)
- Later work (TreeG, NeurIPS 2025) frames SCG (and SVDD) as "special cases of our TreeG-SC with an active set size of one". — [Guo et al., TreeG, arXiv 2502.11420](https://arxiv.org/html/2502.11420)

### Inferences
- **A composer classifier plugs straight into SCG.** Define `rule(x̂0_roll) → class logits` and `LOSS_DICT['composer'] = cross-entropy(logits, target)`. The rule sees the decoded 3×128×1024 piano roll (velocity, onset, pedal), so any clean-data piano-roll classifier works. A MIDI-token classifier also works, provided roll→MIDI→tokens can run batched on about 16 candidates per step. With n = 16 over 750 steps, the rule is called about 12,000 times per sample, so a slow CPU MIDI pipeline would dominate the runtime.
- **The main risk is the classifier, not the search.**
  - At t ≈ 750, x̂0 is blurry and sparse (Huang). A classifier trained only on clean real rolls may give noisy, uninformative rankings there, and early steps matter most: the 750–400 window beats 400–0 by far.
  - Mitigation: train or fine-tune the clean-roll classifier on decoded x̂0(x_t) predictions at t ∈ [0, 750], or on blurred and sparsified rolls. Then it matches what SCG actually feeds it.
- **Style is a global, weak, many-step signal.** Note density is a simple statistic that a 16-way per-step choice can push hard. Composer identity in 10 s of MAESTRO performance is subtle, so per-step gains will likely be smaller and noisier. This is unverified: no paper tests SCG on style (see Gaps).
- **Best-evidenced recipe to copy** is Huang's own best combination: (a) noise-aware latent composer classifier guidance plus (b) SCG with a clean classifier, at n = 4–8 using stochastic DDIM-50 or every-2nd-step DDPM.
  - (a) uses a `DiTRotary-S/8-cls`-style model on (z_t, t) with 4 classes, trained via `grad_nn_zt_xentropy`.
  - (b) n = 4 with classifier guidance ≈ n = 16 without (Table 5).
- **Implementation cautions for this project:**
  1. The pretrained model expects latents scaled by Huang's constant 1.2465. The project's cached latents were standardized with its own fitted s = 1.302128 (`diffusion/NOTES.md`). Any classifier trained on the cache for use with Huang's model must re-scale, or be trained on 1.2465-scaled latents.
  2. Use class label 0 (Maestro, performance MIDI) as the base condition. It matches the classifier's training domain, whereas Huang's rule experiments default to Muscore.
  3. The user context says "DiT_B_8_classifier, 129 MB". However, Huang's config uses `DiTRotary-S/8-cls`. 129 MB at fp32 ≈ 32M parameters, which fits S-size; B-size would be about 130M parameters and about 520 MB. Check which architecture the downloaded classifier files actually load into.
- **Per-sample laptop cost, scaled from Huang's A100 times** (estimate; assumes an Apple-silicon GPU is about 10–20× slower than an A100 for this model, which is unmeasured):
  - Unguided DDPM-1000: about 6.4 s/sample on A100 → about 1–2 min on the laptop.
  - SCG n = 16 DDPM-1000: about 311 s/sample on A100 → about 50–100 min on the laptop, so only a handful per overnight run.
  - SCG sDDIM-50: about 20 s/sample on A100 → about 3.5–7 min on the laptop.
  - Classifier + SCG n = 4 on DDPM: about 75 s/sample on A100 → about 12–25 min on the laptop.
  - In forward-pass units, SCG-DDPM n = 16 is about 1,000F + 750×16F ≈ 13,000F per sample, plus 12,000 VAE decodes. Batching the 16 candidates is efficient on MPS, because single-sample forwards of a 2.7 GB fp32 model are memory-bandwidth-bound.
  - Huang's A100 numbers imply that decoding and scoring, not the DiT, dominate SCG. Unguided DDPM-1000 takes about 6.4 ms per F per sample. SCG n = 16 takes about 311 s for about 13,000F, which is about 24 ms per F-equivalent, so VAE decodes plus rule evaluation cost about 3× the DiT forwards. A composer classifier on the decoded roll must therefore be fast and GPU-batched; a MIDI-conversion pipeline per candidate would be far slower still.
  - Cheap code-level savings, untested: the candidate's eps from `scg_sample` is recomputed in the next step's `p_mean_variance`, and caching it would save about 1F per guided step. Guidance every 2nd step halves the SCG cost at moderate loss (Table 6).

### Gaps
- Huang's paper has no style, composer, genre, or subjective-attribute guidance experiments. I found no paper applying SCG to composer style.
- The classifier guidance scale used in the paper's Table 3 runs, and the classifier training hyperparameters (steps, noise sampling), were not in the extracted text. The config shows scales of 400 (PH) and 10 (ND, CP).
- Whether Huang's sampling applies classifier-free guidance, and at what w: the paper does not state w for the main experiments. An appendix mentions a "Muscore guidance setting ω=4" whose context I could not verify.
- No measured MPS timing exists for DiTRotary_XL_8. A 5-minute benchmark (random-init XL_8, batch 1/4/16, fp32 vs fp16) would replace the 10–20× assumption.

## Q2. Noise-aware classifier guidance (Dhariwal & Nichol) vs training-free guidance on the predicted clean sample (Universal Guidance, DPS, FreeDoM, TFG): which works best with a clean-only classifier, and what are the failure modes?

### Takeaway
With a classifier trained only on clean data, training-free gradient guidance is markedly weaker than training-based guidance on label-type targets. TFG gets 52% CIFAR-10 label accuracy versus 85% training-based, and about 77% only with 4× recurrence cost. It is also prone to adversarial, off-manifold gradients. Huang's music results agree: DPS-style guidance lowered rule loss but damaged quality (OA 0.635–0.667 in some settings). The robust options are (a) training a small noise-aware latent composer classifier, which is cheap here, or (b) gradient-free selection (SCG, best-of-N) with the clean classifier. Training-free gradient guidance through the 674M DiT plus the VAE decoder is the most expensive and riskiest choice on a laptop.

### Cited Findings
- **Classifier guidance (Dhariwal & Nichol 2021)** is "a simple, compute-efficient method for trading off diversity for fidelity using gradients from a classifier". Headline ImageNet FIDs: 4.59 at 256² and 7.72 at 512². With guidance plus upsampling: 3.94 at 256² and 3.85 at 512². The guided model matches BigGAN-deep "with as few as 25 forward passes per sample". — [Dhariwal & Nichol, arXiv 2105.05233](https://arxiv.org/abs/2105.05233)
- **Universal Guidance (Bansal et al. 2023)** has three parts:
  - Forward guidance: ε̂ = ε_θ(z_t,t) + s(t)·∇_{z_t} ℓ(c, f(ẑ0)), where the loss is on the predicted clean sample.
  - Backward guidance: m gradient steps on Δ in x0 space.
  - Per-step self-recurrence: re-noise z_{t-1} to z_t and repeat k times. Time "scales linearly with the number of recurrence steps k".
  - Settings used for Stable Diffusion: k = 8 for CLIP and k = 6 for style guidance (s(t) = 6·√(1−α_t)), with up to k = 10 elsewhere.
  - Failure modes: without recurrence, images show "artifacts and strange behaviors". Raising s(t) causes "instability as the image moves off the manifold faster than the denoiser can correct it".
  - Source: [Bansal et al., arXiv 2302.07121](https://arxiv.org/html/2302.07121)
- **FreeDoM (Yu et al. 2023)** builds "time-independent energy functions" from off-the-shelf pretrained networks to guide sampling. It works in image and latent-code domains without training a time-dependent classifier. — [Yu et al., arXiv 2303.09833](https://arxiv.org/abs/2303.09833)
- **TFG (Ye et al. 2024, v2 Nov 2024)**
  - Unification: Theorem 3.2 shows DPS, LGD, FreeDoM, MPGD, and UGD are subspaces of one design space. Its hyperparameters are ρ (gradient w.r.t. x_t), μ (gradient w.r.t. x_{0|t}), γ̄ (Gaussian smoothing), N_recur, and N_iter.
  - Label guidance (accuracy / FID): CIFAR-10 — TFG 52.0 / 91.7, DPS 50.1 / 172, UGD 45.9 / 94.2, FreeDoM 34.8 / 135, MPGD 38.0 / 88.3, LGD 32.2 / 102. ImageNet — TFG 40.9 / 176, DPS 38.8 / 193.
  - Comparison: "the training-based method offers an 85% accuracy" on CIFAR-10.
  - Recurrence helps a lot: N_recur 1 → 2 → 4 gives 52.0 → 66.8 → 77.1% accuracy (FID 91.7 → 73.9), at "N_recur times cost".
  - Benchmark settings: T = 100 DDIM steps (η = 1).
  - The core difficulty is a predictor "trained solely on clean samples". Failure: samples "highly unnatural (when guidance is strong) or irrelevant to the label (when guidance is weak)".
  - Source: [Ye et al., arXiv 2409.15761](https://arxiv.org/html/2409.15761)
- **Shen et al. 2024** find training-free guidance "more susceptible to adversarial gradients" and slower to converge than classifier guidance.
  - "off-the-shelf time-independent classifiers are prone to generating adversarial gradients", and "adversarial gradient cannot be fully eliminated without training".
  - Theory: adding Gaussian noise makes a non-Lipschitz classifier Lipschitz (Prop. 3.2), which explains why noise-trained classifiers give smoother gradients.
  - Fixes: random augmentation (average gradients over |𝒯| = 10 differentiable augmentations), a Polyak step size (‖ε_θ‖/‖g_t‖²), and time travel (re-noising), for which they add theory.
  - Source: [Shen et al., arXiv 2403.12404](https://arxiv.org/html/2403.12404)
- **Music evidence (Huang)**
  - Gradient guidance via DPS through a learned surrogate (DPS-NN) lowered pitch-histogram loss to 0.001 but dropped note-density OA to 0.667, against 0.830 unguided and 0.842 for SCG.
  - DPS directly through a differentiable rule (DPS-Rule) gave PH OA 0.635.
  - DPS-NN cost 109 s vs 48 s for noise-aware classifier guidance (4 samples, A100).
  - Source: [Huang et al. 2024](https://arxiv.org/html/2402.14285)
- **Discrete-diffusion music exception:** Plasser et al.'s D3PM for symbolic music is "accessible to post-hoc classifier guidance". A search summary says its x0-parameterization lets it use an off-the-shelf classifier trained only on clean data. — [Plasser et al., IJCAI-23, arXiv 2305.09489](https://arxiv.org/abs/2305.09489)

### Inferences
- **Recommended primary path: train a noise-aware latent composer classifier.**
  - Copy Huang's `DiTRotary-S/8-cls`: depth 12, hidden 384, about 20–30M parameters. Inputs are (z_t, t) with z_t from q_sample on Huang-scaled latents; 4 classes; class-balanced loss.
  - The project already has 110,665 training clips cached as latents (`diffusion/NOTES.md`). The MusicDiT-Small (7.45M) trainer ran at 26 steps/s on MPS, so a 20–30M classifier for 50–100k steps is roughly a few hours (estimate).
  - Guidance cost per sample is DDIM-50 with CFG (about 100F) plus 50 small-classifier forward+backward passes, which add only a few percent. This makes it the cheapest guided option.
  - Main risk: composer separability in 10 s noisy latents is unknown, and at high t accuracy will approach chance. Huang's chord classifier reached only about 33% and gave weak guidance.
- **Training-free gradient guidance** (DPS/UG/FreeDoM/TFG with a clean piano-roll classifier) needs ∇_{z_t} of ℓ(classifier(VAE_decode(x̂0(z_t)))). That means backprop through 28 XL blocks plus the VAE decoder at every guided step: about 3F per step, ×k for recurrence. Estimate: DDIM-50 with k = 4 ≈ 600F-equivalent per sample, plus activation memory.
  - It also requires a differentiable classifier on rolls; MIDI-token classifiers are excluded.
  - The evidence above (TFG label accuracy, Shen's adversarial-gradient analysis, Huang's DPS quality drops) suggests it would mostly raise the guiding classifier's score through adversarial perturbations, not through composer-like structure.
  - If tried anyway, use TFG-style recurrence (N_recur 2–4) and Shen's augmentation averaging. For piano rolls, natural differentiable augmentations are small pitch transpositions and time shifts (my inference).
- **Evaluation hygiene (applies to every guidance method):** score outputs with a different classifier than the one used for steering. For example, steer with the latent classifier or an x̂0 classifier, and evaluate with an independently trained MIDI-level classifier. Otherwise adversarial or reward-hacked gains will look like style gains. Also report a quality proxy such as Huang's OA metrics or note density vs. real clips (real ≈ 106 notes per 10.24 s clip per `diffusion/NOTES.md`).
- **The "OTHER" class** is a heterogeneous union of composers, so steering toward it is ill-defined. Guidance is best evaluated on Schubert, Beethoven, and Chopin targets.

### Gaps
- I found no direct comparison of noise-aware classifier guidance vs training-free guidance for style-like or composer labels in music. The closest proxy is TFG's image label-guidance numbers.
- Dhariwal & Nichol's noisy-classifier training details and guidance-scale sweeps were not extracted beyond the abstract. That classifier guidance uses a time-dependent, noise-trained classifier is supported here by Shen et al.'s framing and Huang's `classifier(x_in, t)` code.
- FreeDoM's time-travel details and DPS hyperparameters were not fetched in full. DPS is characterized here only through Huang's DPS-NN/DPS-Rule baselines and TFG's unification.

## Q3. Other inference-time steering: latent steering vectors (Composer Vector), best-of-N / reward-guided search, SDEdit from a real excerpt, inpainting/continuation prompts, DiffCollage

### Takeaway
"Composer Vector" (Apr 2026) is activation steering of autoregressive ABC-notation language models (NotaGen, ChatMusician), not diffusion. It raised target-composer classifier probability in 84–97.5% of cases. No diffusion version is published; a DiT analogue is plausible and cheap but untested. Search-based methods (best-of-N, SCG, TreeG, FK steering) are the safest way to use a non-differentiable composer classifier, and TreeG beats SCG on Huang's own music benchmark. SDEdit and inpainting from real composer excerpts are already in Huang's code. They give the strongest stylistic prior at no extra cost, at the price of staying close to the source.

### Cited Findings
- **Composer Vector (Jiang, Yao, Huang, McAuley; arXiv 2604.03333, 3 Apr 2026)**
  - What it is: an inference-time method that steers the latent space "without retraining", with a continuous coefficient and multi-composer blending. — [arXiv abs](https://arxiv.org/abs/2604.03333)
  - Models: NotaGen and ChatMusician, both transformer LMs over ABC notation. No diffusion model was steered.
  - Vector construction: hidden states are read at one layer, chosen by linear-probe accuracy (layer 19 for NotaGen, layer 29 for ChatMusician). The vector is the mean final-token hidden state over a composer's corpus, not a mean difference.
  - Application: the vector is added as α·v to the residual stream, then the hidden state is renormalized to its original norm. Format tokens are excluded. α ∈ {0.1, 0.3, 0.5, 0.8}.
  - Data: ASAP scores converted to ABC, 11 composers. The evaluation composer classifier has 89.38% test accuracy.
  - Results (target-composer probability, baseline → steered):
    - NotaGen, Beethoven prompt → Debussy: 33.7 → 52.2%.
    - NotaGen, Mozart prompt → Bach: 5.9 → 14.0%.
    - ChatMusician, Beethoven prompt → Bach: 25.9 → 54.3%.
    - ChatMusician, Bach prompt → Schumann: 29.5 → 57.0%.
    - Steering raised the target probability in 97.5% (NotaGen) and 84.3% (ChatMusician) of cases.
    - Transfer between stylistically distant composers (Bach → Beethoven) gains less.
    - No perplexity, quality, or listening-test numbers are reported.
  - Code: [github.com/JiangXunyi/Composer-Vector](https://github.com/JiangXunyi/Composer-Vector).
  - Source: [arXiv 2604.03333 HTML](https://arxiv.org/html/2604.03333)
- **TreeG (NeurIPS 2025, arXiv 2502.11420)**
  - Method: generalizes SCG to tree search with active-set size A and branch-out K. TreeG-SD costs A·C_model + A·K·C_pred per step. Ranking-based selection beats resampling. For fixed A·K, performance "peaks when both values are moderate". Quality improves as inference compute grows.
  - Music setup: follows Huang et al. on their pretrained piano model, with K = 16 and SCG at n = 16.
  - Loss results (PH / ND / CP):
    - TreeG-SD: 0.0002 / 0.142 / 0.301.
    - SCG: 0.0036 / 0.134 / 0.347.
    - DPS: 0.0010 / 1.261 / 0.414.
    - TDS (4 particles): 0.0027 / 0.218 / 0.714.
    - SVDD: 0.0085 / 0.445 / 0.528.
  - OA is comparable across methods (about 0.86).
  - Source: [TreeG, arXiv 2502.11420](https://arxiv.org/html/2502.11420)
  - Music code was released 2025-12-02. — [UniTreeG repo](https://github.com/yukang123/UniTreeG)
- **FK steering (Singhal et al., arXiv 2501.06848, v5 Jul 2025):** runs parallel "particles" and resamples them at intermediate steps using potentials built from rewards on intermediate states. It needs no training and supports gradient-free control (shown for toxicity in text diffusion). A 0.8B model steered this way beat a 2.6B fine-tuned model on prompt fidelity in text-to-image. — [Singhal et al., arXiv 2501.06848](https://arxiv.org/abs/2501.06848)
- **SDEdit-style editing in Huang's model**
  - Method: add noise at a chosen level and run the reverse SDE with mask and replacement-based conditioning. Noise levels were 400 and 500 of 1000 for note density, and 500 for chord progression.
  - Note-density error: 35.62% at noise 400, 27.87% at 500.
  - Chroma similarity to the source: 0.9119 at 400, 0.8173 at 500 (MuseMorphose 0.9130).
  - Groove similarity: 0.8511 at 400, 0.7153 at 500.
  - The authors note the trade-off: more noise gives more control and less resemblance.
  - Code entry points: `scripts/edit.py` and `edit_table` configs; `edit_kwargs` limits decoding to the editable latent span `l_start:l_end`.
  - Sources: [Huang et al. 2024](https://arxiv.org/html/2402.14285); [README](https://github.com/yjhuangcd/rule-guided-music); [gaussian_diffusion.py](https://github.com/yjhuangcd/rule-guided-music/blob/master/guided_diffusion/gaussian_diffusion.py)
- **DiffCollage:** Huang trains on 1024-frame (10.24 s) rolls and uses DiffCollage to generate longer excerpts. The repo's `sampling.diff_collage` flag enables it, and `scg_sample` has a DiffCollage branch that selects candidates per sub-window. — [Huang et al. 2024](https://arxiv.org/html/2402.14285); [gaussian_diffusion.py](https://github.com/yjhuangcd/rule-guided-music/blob/master/guided_diffusion/gaussian_diffusion.py)
- **Inpainting for piano-roll diffusion (Polyffusion, ISMIR 2023):** "internal control" (infilling a partially specified piece) supports melody given accompaniment, accompaniment given melody, and arbitrary-segment inpainting. The authors report it outperforms Transformer and sampling-based baselines. — [Min et al., arXiv 2307.10304](https://arxiv.org/abs/2307.10304)
- **DITTO (ICML 2024 oral):** optimizes the initial noise latent of a frozen text-to-music diffusion model against any differentiable feature loss, using gradient checkpointing. Tasks include inpainting, outpainting, looping, intensity, melody, and structure. The authors report better controllability, quality, and efficiency than guidance- and training-based baselines (abstract only; no numbers extracted). — [Novack et al., arXiv 2401.12179](https://arxiv.org/abs/2401.12179)

### Inferences
- **Activation steering for DiT, a Composer Vector analogue (untested):**
  - Noise real composer-c latents to a few t values. Run the frozen XL DiT with label Maestro and record block-ℓ hidden states, averaged over tokens.
  - Form v_c = mean_c − mean_all, which follows the contrastive form; Composer Vector used the raw mean plus renormalization.
  - During sampling, add α·v_c at block ℓ for t in a mid-range, for example 750–200, mirroring SCG's useful window.
  - Cost: building vectors takes a few thousand F, about minutes. Sampling cost equals unguided DDIM-50.
  - Caveat: diffusion hidden states are per-token and per-timestep, unlike an LM's final-token state. A global composer direction may not exist or may mostly shift simple statistics like density and register. Choose the layer by linear-probe composer accuracy, as Composer Vector did.
- **A related cheap variant: conditioning-space steering.** DiT conditions every block through adaLN on c = t_emb + y_emb. Adding a learned or averaged offset to y_emb is the "embedding" form of steering. Q4's label-embedding training is the trained version of this idea.
- **Best-of-N with the clean composer classifier** is the simplest unbiased baseline. It keeps samples on-manifold and works with any MIDI-level classifier. Cost: N × (DDIM-50 with CFG) ≈ N·100F, so N = 16 ≈ 1,600F per kept sample.
  - It scales poorly when the target class is rare among unguided samples. If p(target) ≈ 0.25 under the base model, N = 8–16 is fine. Pushing to "very Chopin-like" needs exponentially more samples.
  - SCG, TreeG, and FK place the same budget at intermediate steps and are more sample-efficient, per TreeG's music results.
- **SDEdit from a real excerpt** (noise to t0 ≈ 300–500, then denoise, optionally with composer guidance):
  - From a composer-c excerpt, it yields variations that keep c's harmony and texture (chroma similarity 0.82–0.91), at the cost of 300–500F per sample on DDPM or about 15–25 DDIM steps.
  - From a composer-A excerpt with composer-B guidance, it is true style transfer. The evidence is only for rule targets.
  - Novelty must be measured, for example with a nearest-neighbour or overlap check against the training set.
- **Continuation or inpainting prompts:** fix the first 64 of 128 latent time-frames (5.12 s) to a real composer excerpt and generate the rest with replacement conditioning. Chain windows with DiffCollage for longer pieces.
  - Cost equals unconditional sampling per window.
  - This is likely the strongest "style" carrier available without training, because the model continues the prompt's key, texture, and register. Expect style carry-over to fade with distance from the prompt (unmeasured).
- **Consolidated per-sample cost (estimate; F = one XL forward; CFG doubles base-step cost)**

  | Method | Cost per sample |
  |---|---|
  | Unguided DDIM-50 | ≈50F (100F with CFG) |
  | Unguided DDPM-1000 | ≈1,000F (2,000F with CFG) |
  | Noise-aware latent classifier guidance, DDIM-50 | ≈100F + 50 small fwd/bwd |
  | Best-of-16, DDIM-50 | ≈1,600F |
  | SCG n = 16, sDDIM-50 | ≈50F + about 50×16F (Huang guides "all" steps) ≈ 850F + 800 VAE decodes |
  | SCG n = 16, DDPM-1000, t ≤ 750 | ≈13,000F + 12,000 decodes |
  | Classifier + SCG n = 4, DDPM-1000 | ≈4,000F + 3,000 decodes |
  | TFG/UG/DPS through XL + VAE, DDIM-50, k = 4 | ≈600F-equivalent plus backprop memory |
  | SDEdit from t0 = 500, DDPM | ≈500F |
  | Continuation | as unguided, per window |

  At an assumed 70–150 ms per F on an Apple-silicon GPU (fp32, batched), DDIM-50 with CFG ≈ 7–15 s/sample, sDDIM-50 SCG ≈ 1–2 min, and DDPM-1000 SCG n = 16 ≈ 15–35 min. Huang's A100 times scaled by 10–20× give somewhat larger numbers for SCG (Q1). Both need an MPS benchmark.

### Gaps
- No published activation-steering or "steering vector" result for diffusion transformers on music was found. Image-domain diffusion steering literature (h-space and similar) was not researched here.
- FK steering's particle counts and music applicability were not extracted, since only the abstract was read. No music FK-steering paper was found.
- No paper measured how much composer style survives in continuation or inpainting with a diffusion model, or style transfer by SDEdit on symbolic piano. The SDEdit evidence covers rule targets only.
- DiffCollage's own paper (Zhang et al., CVPR 2023) was not fetched; its use here is documented only via Huang.

## Q4. Light training with the generator frozen: new composer label embedding (textual-inversion analogue), small adapters, reward fine-tuning (DDPO, DRaFT, Diffusion-DPO) with a composer classifier as reward

### Takeaway
The cheapest training option fits the architecture well: learn 4 new 1152-d label embeddings (about 4.6k parameters) with the standard denoising loss on MAESTRO composer latents, all other weights frozen. Then sample with CFG against the null or Maestro embedding. The approach has close precedents (class/token inversion with frozen diffusion models), but no music result. DiffScaler warns that embedding-only tuning is insufficient when new classes differ sharply from the training classes. Bias/scale adapters (DiffFit, about 0.12% of parameters) are the next step up. Reward fine-tuning (DDPO, DRaFT, Diffusion-DPO) is the most expensive option and the most prone to reward hacking. It is likely impractical for a 674M model on a laptop overnight.

### Cited Findings
- **Embedding inversion with a frozen model.** Each of these is from search-result summaries, not full-text verification:
  - A 2026 few-shot class-incremental paper keeps a pretrained conditional latent diffusion model frozen and learns one "class inversion" embedding per class to condition generation. — [arXiv 2610.07008](https://arxiv.org/pdf/2610.07008)
  - "Training on Thin Air" learns condition vectors for a frozen diffusion model by optimizing the standard denoising objective. — [arXiv 2305.15316](https://arxiv.org/pdf/2305.15316)
  - Discriminative Class Tokens update only one added token embedding per class, guided by a pretrained classifier, with the diffusion model untouched. — [arXiv 2303.17155](https://arxiv.org/html/2303.17155v4)
  - DiffScaler freezes the original diffusion transformer and adds a few new parameters for new classes. It finds that training only the embedding matrices is insufficient when new classes differ sharply from the originals. — [arXiv 2404.09976](https://arxiv.org/pdf/2404.09976)
- **Textual Inversion** (Gal et al. 2022) is the original "learn one new embedding, model frozen" method for text-to-image. — [arXiv 2208.01618](https://arxiv.org/abs/2208.01618)
- **DiffFit (Xie et al. 2023):** fine-tunes only bias terms and newly added scaling factors in specific layers (about 0.12% of parameters). It trains about 2× faster than full fine-tuning and is competitive with it on 8 downstream datasets. It reaches FID 3.02 on ImageNet 512² after 25 epochs from a 256² checkpoint. — [Xie et al., arXiv 2304.06648](https://arxiv.org/abs/2304.06648)
- **DiT conditioning in Huang's model:** the `LabelEmbedder` "handles label dropout for classifier-free guidance", with 3 dataset classes plus a null class and 0.1 dropout. That is why CFG with a learned label is well-defined. — vendored `guided_diffusion/dit.py` (lines 75–86); [Huang et al. 2024](https://arxiv.org/html/2402.14285)
- **DDPO (Black et al., 2023):** casts denoising as a multi-step MDP and optimizes it with policy gradients. Rewards included compressibility, aesthetics, and VLM-judged prompt alignment. It outperforms reward-weighted likelihood methods. — [arXiv 2305.13301](https://arxiv.org/abs/2305.13301)
- **DRaFT (Clark et al., ICLR 2024):** backpropagates a differentiable reward through the whole sampling chain. DRaFT-K truncates to the last K steps, and DRaFT-LV lowers variance for K = 1. The authors report it outperforms RL-based approaches on Stable Diffusion 1.4 aesthetics. — [arXiv 2309.17400](https://arxiv.org/abs/2309.17400)
- **Diffusion-DPO (Wallace et al., Nov 2023):** a DPO objective derived from the ELBO. Trained on Pick-a-Pic (851K pairwise preferences) for SDXL-1.0, it beat base SDXL and SDXL plus refiner in human evaluation. An AI-feedback variant performed comparably to human preferences. — [arXiv 2311.12908](https://arxiv.org/abs/2311.12908)
- **FK steering vs fine-tuning:** fine-tuning approaches "require expensive training and are prone to mode collapse", whereas FK steering matched or beat a fine-tuned larger model with no training. — [Singhal et al., arXiv 2501.06848](https://arxiv.org/abs/2501.06848)

### Inferences
- **How to implement composer-embedding learning:**
  1. Load DiTRotary_XL_8 and freeze all weights.
  2. Add `E_comp ∈ R^{4×1152}`, initialized from the Maestro row, and feed y_emb = E_comp[c] in place of the dataset embedding.
  3. Train with the standard ε-MSE on 1.2465-scaled MAESTRO latents labelled by composer, using uniform timesteps and class-balanced sampling.
  4. Sample with ε = ε(null) + w·(ε(c) − ε(null)), or with the contrastive variant ε(Maestro) + w·(ε(c) − ε(Maestro)), which amplifies only the composer-specific difference (my suggestion; untested).
- **Cost estimate:** gradients must reach the embedding through all 28 blocks, but weight gradients are not needed. That is about 2–3F per sample per step, so batch 16 ≈ 32–48F ≈ 3–7 s/step on an Apple-silicon GPU. About 5,000 steps fits overnight.
  - Memory: about 2.7 GB of fp32 weights plus activations for batch 16 × 256 tokens × 28 blocks (several GB). Use gradient checkpointing or smaller batches on 16 GB machines.
  - Stored output: one 18 KB tensor.
- **Why this could work here:** MAESTRO is already one of the model's three training classes, so composer subsets are sub-modes of a distribution the model covers. That is the setting where embedding-only inversion is most plausible, the opposite of DiffScaler's "sharply different classes" failure case.
- **Why it might be weak:** a single adaLN conditioning vector can shift global statistics (density, register, dynamics), which is how dataset labels differ. Finer harmonic and idiomatic composer traits may need more capacity.
- **Next rungs of capacity:** DiffFit-style bias/scale tuning (about 0.8M parameters, 0.12% of 674M), or LoRA on attention and MLP. Both have the same per-step compute as embedding tuning, more overfitting risk on small per-composer subsets, and need a validation loss per composer.
- **Reward fine-tuning with a composer-classifier reward:**
  - DDPO needs thousands of on-policy DDIM trajectories with per-step log-probs (≈50–100F each, plus backward passes), which means tens to hundreds of thousands of F.
  - DRaFT needs a differentiable reward (a piano-roll classifier through the VAE decoder) and backprop through sampling. DRaFT-1 is the only plausibly affordable variant.
  - Diffusion-DPO would need many generated pairs ranked by the classifier (an AI-feedback analogue), plus reference-model forwards per step.
  - All three optimize directly against the classifier, so adversarial or reward-hacking gains are likely without a held-out evaluator and a KL or quality regularizer.
  - Verdict (inference): last priority on this hardware.

### Gaps
- I found no published result of learning a new class or label embedding for a frozen class-conditional DiT on music, and no measured gain for that approach on any music task.
- Cost and compute figures for DDPO, DRaFT, and Diffusion-DPO training were not extracted (abstract-level only), so the laptop-feasibility verdict is an inference.
- The DiffScaler, class-inversion, Thin-Air, and Discriminative-Class-Tokens claims are from search-result summaries, not full-text reads.

## Q5. Music-specific evidence for style or composer steering (symbolic or audio): what classifier-accuracy or fidelity gains were reported?

### Takeaway
Published music guidance results almost all target simple attributes (pitch histogram, note density, chords, intensity, melody), not composer style. The only composer-steering numbers found come from activation steering of ABC-notation LMs (Composer Vector) and from trained composer-conditional discrete diffusion (72.36% composer accuracy). I found no published result of guidance-based composer steering of a frozen diffusion model, so this project would be producing new evidence, and its claims should be framed carefully.

### Cited Findings
- **Composer Vector:** target-composer probability under an 11-way classifier (89.38% accurate) rose from 33.7 → 52.2%, 25.9 → 54.3%, and 29.5 → 57.0% in example settings. Steering improved the target probability in 97.5% (NotaGen) and 84.3% (ChatMusician) of cases. For Rachmaninoff, the probability at α = 0.8 is "more than twice" that at α = 0.1. Stylistically distant transfers gain less, and no quality metrics are reported. — [arXiv 2604.03333](https://arxiv.org/html/2604.03333)
- **Zhang, Fazekas & Saitis (arXiv 2310.14044, v2 Sep 2024):** a VQ-VAE plus discrete diffusion model, trained composer-conditional (not guidance on a frozen model). It reports "a high accuracy of 72.36%" for generating music in the target composer style. The abstract does not give the dataset or the evaluation protocol. — [arXiv 2310.14044](https://arxiv.org/abs/2310.14044)
- **Search summary:** composer-conditioned symbolic diffusion papers usually use classifier-free guidance trained into the model, because classifier guidance "necessitates training an additional classifier on noisy data". This is the position of the Fast Diffusion-GAN emotion paper and the Mamba-Diffusion paper. — [arXiv 2310.14040](https://arxiv.org/pdf/2310.14040); [arXiv 2505.03314](https://arxiv.org/pdf/2505.03314)
- **Rule and attribute guidance results on the same pretrained model** (Huang SCG; TreeG) are summarized in Q1 and Q3. All targets are pitch histogram, note density, and chord progression. — [Huang et al. 2024](https://arxiv.org/html/2402.14285); [TreeG](https://arxiv.org/html/2502.11420)
- **Audio-domain reward optimization:**
  - DRAGON (Bai, Casebeer, Sojoudi, Bryan; arXiv 2504.15217) fine-tunes a text-to-music diffusion model on 20 reward functions (aesthetics model, CLAP, Vendi, FAD). It reports a 60.95% human-voted music-quality win rate without human preference annotations. Its motivation: music preference pairs are "hard and expensive" to collect. — [arXiv 2504.15217](https://arxiv.org/html/2504.15217v2)
  - MR-FlowDPO applies multi-reward DPO to a flow-matching text-to-music model. — [arXiv 2512.10264](https://arxiv.org/pdf/2512.10264v2)
- **TFG audio tasks:** declipping (DTW 101% / FAD 0.172 vs DPS 633% / 3.60) and inpainting (36.3% / 0.06 vs FreeDoM 41.3% / 0.08). These are reconstruction tasks, not style. — [arXiv 2409.15761](https://arxiv.org/html/2409.15761)

### Inferences
- **Realistic expectation:** guidance and steering on a frozen model will likely give modest, classifier-measured shifts toward a composer, in the tens-of-percentage-points range seen for Composer Vector and TFG's label guidance. The cost is some quality loss as strength rises. Expect gains to be largest for pairs that differ in easy surface statistics; Chopin vs Beethoven may differ in texture, pedal, and register, all visible in piano rolls.
- **Report results as a curve, not a single number:** target-composer probability under a held-out evaluator against a quality proxy (OA or note-density realism, listening checks), as guidance strength or n varies. Include an unguided Maestro-label baseline and a real-data ceiling (the evaluator's accuracy on real 10 s clips).

### Gaps
- No primary source reports composer-classifier gains from classifier guidance, SCG, or training-free guidance on any music diffusion model, symbolic or audio. I searched for this specifically and found nothing.
- I did not find the clip-level (10 s) accuracy of composer classifiers on MAESTRO for these four classes. It bounds how strong any classifier-based steering signal can be, and it needs to be measured in-project.
- The 2024–2025 "Efficient Fine-Grained Guidance" symbolic diffusion paper (arXiv 2410.08435) appeared in search. It uses training-time classifier-free guidance for rhythm and harmony and was not examined further.
