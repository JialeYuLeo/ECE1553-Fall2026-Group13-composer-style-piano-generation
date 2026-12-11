# Evaluation protocol for composer-conditioned symbolic music generation (metrics, sample sizes, statistics, controls, presentation)

Scope note: the composer classifier ("judge") design is covered by another researcher. These notes cover the protocol around the judge. Research date: 2026-12-11. "Unverified" marks numbers taken from search snippets or summaries rather than full text read in this session.

## 1. How 2022-2026 conditional symbolic music papers evaluated control fidelity, quality and diversity

### Takeaway
No paper in this set combines all of the following: a judge whose accuracy on real data is reported, CIs or significance tests, a distribution metric and a memorization check. Edwards et al. (ISMIR 2026) comes closest on the judge side. It reports real-data classifier accuracy, a train-on-synthetic/test-on-real (CAS-style) score, a label-mismatch test and n-gram memorization checks. It still reports no CIs. Most papers use one classifier number plus a small listening test without statistics. That gap is easy for our project to fill.

### Cited Findings

**Summary table** (control = conditioning fidelity; n = generated samples used where stated)

| Paper (date) | Conditioning | Control-fidelity metric | Quality / distribution | Diversity / memorization | Sample counts | Stats / listening |
|---|---|---|---|---|---|---|
| Zhang et al., VQ discrete diffusion (arXiv Oct 2023, rev. Sep 2024; IEEE MLSP 2024) | Composer (Liszt, Chopin, Schubert; 300 MAESTRO compositions) | Classifier accuracy 72.36% | not verified this session | not verified | not verified | Real-data accuracy of the classifier not reported (prior finding) |
| Huang et al., SCG (ICML 2024) | Rules (pitch histogram, note density, chords) + CFG | Rule loss (L2 for PH/ND, 0-1 for CP) on 200 test-set targets per rule | OA on 7 mgeval features; GT ceiling 0.944 (MAESTRO) | "Matching score" vs training set (Table 8) | 400 x 10.24 s per method vs 400 test, repeated 5x; Table 8: 50 gen vs 2,000 train | 15 listeners, 12 clips, 5-point scales; no significance tests |
| FIGARO (arXiv Jan 2022; ICLR 2023) | Expert + learned descriptions | Instrument F1, chord F1, time-sig accuracy, note-density NRMSE, pitch/velocity/duration macro-OA | PPL; chroma and groove similarity | n/a | number of samples not reported | 691 participants, 7,569 pairwise comparisons, 90% normal-approx CIs, Wilcoxon signed-rank |
| MuseCoco (arXiv Jun 2023) | Text -> attributes | Attribute control accuracy, avg about 80.42% (unverified) | Subjective musicality | n/a | unverified | Listening test; participant count not found |
| EMOPIA (2021), EmoGen (2023), MusER (2023) | Emotion quadrant | Emotion classifier on generations (EmoGen: 1,000 samples, unverified) | Listening | n/a | 1,000 (EmoGen, unverified) | MusER: 20 participants, 4 real + 12 generated clips (unverified) |
| Whole-Song Cascaded Diffusion (ICLR 2024) | Phrase/structure, external chord/rhythm/texture | Rule-based and latent similarity for control efficacy | Inter-Phrase Latent Similarity | Degree of Copying (DoC) with negative and positive controls | 128 pieces per model | 57 participants, 5-point, 95% CIs via within-subject ANOVA |
| NotaGen (arXiv Feb 2025) | Period-composer-instrumentation | Label Accuracy (period and instrumentation) via M3 features + linear classifiers; Average CLaMP 2 Score (ACS) | PPL, bar alignment error | n/a | 112 prompts; about 100 pieces per prompt during DPO | A/B vs human pieces; 92 music-college participants; at least 35 responses per group; no significance tests |
| Composer Vector (NeurIPS 2025 workshop; arXiv Apr 2026) | Composer (11), steering coefficient alpha | CLaMP 3 linear probe (89.38% test accuracy on real, 11 classes); per-generation target-probability shift before vs after steering | None | None | 11 steered generations per prompt; alpha sweep 0-1 step 0.05 | No CIs, no seeds, no listening |
| Lehmkuhl et al., piano transformers (arXiv v2 Jan 2026) | Genre | n/a | PPL, FMD, KLD, OA | n/a | 1,000 samples (Moonbeam only) | 5 raters; Turing-like test on 50 excerpts; no statistics |
| Edwards, Maezawa, Dixon (arXiv 2 Oct 2026; ISMIR 2026) | 12 jazz pianists | Sliding-window pianist attribution; CAS-style synthetic-train/real-test; label-mismatch test | Teacher-forced PPL | 6-/10-gram overlap; max-Jaccard over 8 s windows | 175 validation prompts; 4,782 synthetic sequences for CAS | No CIs/tests; no listening study |

**Per-paper details**
- Zhang et al. report that their model "can generate symbolic music with target composer styles that meet the given conditions with a high accuracy of 72.36%". It was trained on 300 Liszt/Chopin/Schubert compositions from MAESTRO. — [arXiv 2310.14044](https://arxiv.org/html/2310.14044v2); MLSP 2024 record via [Crossref](https://api.crossref.org/works/10.1109%2FMLSP58920.2024.10734713)
- Huang et al. compute OA as "the average overlapping area (OA) between the intra-set and inter-set distribution of 7 musical attributes" (Used Pitch, IOI, Pitch Hist, Pitch Range, Velocity, Note Duration, Note Density). GT ceilings are 0.944 (Maestro), 0.945 (Muscore) and 0.957 (Pop). They call OA "a reasonable necessary condition" for quality, not a sufficient one. — [Huang et al. 2024](https://arxiv.org/html/2402.14285)
- Huang et al.: unconditional OA uses 400 generated 10.24 s segments per method against 400 random test samples, repeated 5 times. — [Huang et al. 2024](https://arxiv.org/html/2402.14285)
- Huang et al. CFG sweep (Appendix G.1, Table 10): w in {0,1,2,4}. For Maestro and Pop, "a guidance strength of ω=0 yielded the best results" by OA (Maestro 0.943 at w=0). For Muscore, w=4 was best (0.934). — [Huang et al. 2024](https://arxiv.org/html/2402.14285)
- Huang et al. Table 8 (copying): "randomly pick 50 generated samples for each method and 2000 samples from the training dataset, and identify the closest musical piece to a generated MIDI file". The match uses 4 features (pitch, velocity, note duration, note density) and reports the average matching score. Theirs is 0.6337±0.0185 with OA 0.943; baselines range 0.6273-0.6439. The authors note that despite the highest OA it has "the second lowest matching score". The exact matching formula and threshold were not given in the text read. — [Huang et al. 2024](https://arxiv.org/html/2402.14285)
- Huang et al. listening test (App. H): 15 participants with "substantial musical experience"; 4 samples x 3 methods = 12 clips of 10.24 s. Scales: rule alignment 5-point Likert, creativity /3 and coherence /4 (both normalized to 5), overall 1-5. No significance tests reported. — [Huang et al. 2024](https://arxiv.org/html/2402.14285)
- FIGARO description-fidelity metrics: instrument F1, chord F1, time-signature accuracy, bar-wise note-density NRMSE, and macro-OA for pitch, velocity and duration. Similarity uses chroma and groove cosine. Listening: "7569 comparisons by 691 unique participants", with pairwise preference over 20 s excerpts. Real-vs-generated pairs were included: FIGARO won 39.3% against real versus 33.2% for the next-best model. Reported with 90% normal-approximation CIs and a Wilcoxon signed-rank ranking. — [FIGARO arXiv 2201.10936](https://arxiv.org/html/2201.10936)
- MuseCoco reports average attribute control accuracy of about 80.42%. Its listening tests covered only subjective attributes because objective ones are computable (search summary; unverified). — [MuseCoco arXiv 2306.00110](https://arxiv.org/pdf/2306.00110)
- NotaGen uses ACS, defined as cosine similarity between each generated piece's CLaMP 2 feature and the prompt's average ground-truth feature. This is "its primary optimization target" for CLaMP-DPO. Label Accuracy uses M3 features with linear classifiers for period and instrumentation. Its A/B tests had "92 participants from music colleges" and "At least 35 valid responses ... for each test group". Outputs were paired against human compositions from the fine-tuning set. There are no CIs or significance tests. — [NotaGen arXiv 2502.18008](https://arxiv.org/html/2502.18008)
- Composer Vector uses a linear classifier on a CLaMP 3 encoder over 11 composers (70/10/20 split): "The test accuracy is 89.38% over 11 catagories". It reports that "97.5% of NotaGen probability difference is larger than 0" (84.3% for ChatMusician) after steering. It has no quality metric, no diversity metric, no CIs and no listening test. Table 2 has an internal inconsistency (236 vs 222 scores). — [Composer Vector arXiv 2604.03333](https://arxiv.org/html/2604.03333v1)
- Edwards et al. real-data judge accuracy: PiJAMA-12 test gives 95.8% chunk / 98.8% track; PiJAMA-30 gives 90.2% / 99.4%. — [Edwards et al. arXiv 2610.02918](https://arxiv.org/html/2610.02918)
- Edwards et al. attribution: at P=256 tokens, conditioned continuations get 70% agreement, versus 37% for the fine-tuned baseline without cross-attention and 25% for pretrained Aria. Chance is 8.3%. Per-artist agreement ranges from 96% to 29%. — [Edwards et al. 2026](https://arxiv.org/html/2610.02918)
- Edwards et al. CAS-style protocol: 4,782 synthetic sequences, conditioned on the true artist, train a classifier tested on real PiJAMA-12. The Aria classifier gets 87.1% chunk / 95.0% song, versus 95.8% / 98.8% when real-trained. A ResNet-50 gets 70.2% clips / 91.3% tracks synthetic-trained, versus 93.1% / 97.5% real-trained. — [Edwards et al. 2026](https://arxiv.org/html/2610.02918)
- Lehmkuhl et al. report PPL, FMD, KLD and OA. Their Turing-like test used 50 excerpts (25 human, 25 generated) and got 61.2% accuracy excluding "unsure". It had 5 Likert raters and no statistical tests. — [arXiv 2511.07268](https://arxiv.org/html/2511.07268v2)
- Polyffusion appears as a baseline in the Whole-Song DoC table (sim^rb 0.6117±0.1162, 128 pieces). — [Whole-Song arXiv 2405.09901](https://arxiv.org/html/2405.09901)

### Inferences
- The community baseline is "one classifier accuracy + small listening test, no CIs". A protocol that reports the judge's real-data confusion matrix, Wilson/bootstrap CIs, paired tests and a copying check would exceed every paper in the table on rigor.
- Edwards et al. 2026 is the closest template for our setting: a pretrained generator fine-tuned with identity conditioning, evaluated with (a) real-data judge accuracy, (b) conditioned vs unconditioned vs pretrained comparisons, (c) a CAS-style test, (d) a label-mismatch test and (e) n-gram memorization. We can copy that structure and add statistics.
- Huang et al.'s own Table 10 shows that OA on MAESTRO is best at w=0. Raising w to improve composer fidelity is therefore expected to cost OA, so the evaluation must show a trade-off curve, not one operating point.

### Gaps
- Zhang et al.'s exact sample count, classifier architecture and any quality metrics were not re-verified in the full text this session.
- MuseCoco, EmoGen and MusER numbers come from search summaries (unverified).
- Polyffusion's own evaluation protocol (OA, chord accuracy) was not fetched.
- No paper found evaluates composer conditioning with per-class FMD.

## 2. Classifier-based metrics: conditional accuracy, CAS, confusion, macro-F1, probability shift, label-swap/paired designs

### Takeaway
Use a family of judge-based metrics rather than one accuracy:
- conditional accuracy and macro-F1 with the confusion matrix, normalized by the judge's accuracy on real MAESTRO test windows;
- a paired probability shift between composer-labeled and Maestro-labeled (unconditional-guidance) generations from the same noise seed;
- a label-swap test (one seed, all 4 labels);
- CAS (train on generated, test on real), which catches mode-collapsed "stereotype" generations that a judge rewards.

Composer Vector (per-generation probability shift) and Edwards et al. (mismatch test, CAS) are music precedents for these.

### Cited Findings
- Classification Accuracy Score (Ravuri & Vinyals, May 2019) trains classifiers "only on synthetic images from class-conditional models" and evaluates them on real data. BigGAN-deep's "Top-1 and Top-5 accuracy decrease by 27.9% and 41.6%" relative to real-data training. IS and FID are "neither predictive of CAS nor useful when evaluating non-GAN models". CAS exposes classes the model fails to capture. — [Ravuri & Vinyals arXiv 1905.10887](https://arxiv.org/abs/1905.10887)
- Music precedent for CAS: Edwards et al. train on 4,782 synthetic sequences and test on real PiJAMA-12. They get 87.1% chunk-level versus 95.8% for real-trained, and 70.2% versus 93.1% for a ResNet-50 from scratch. — [Edwards et al. 2026](https://arxiv.org/html/2610.02918)
- Edwards et al. have no unconditioned-generation synthetic control and no wrong-label control for the CAS experiment. — [Edwards et al. 2026](https://arxiv.org/html/2610.02918)
- Paired probability-shift precedent: Composer Vector reports, per generation, the target-composer probability before vs after steering from the same prompt ("97.5% of NotaGen probability difference is larger than 0"). It uses no significance test. — [Composer Vector](https://arxiv.org/html/2604.03333v1)
- Label-mismatch (counterfactual) precedent: Edwards et al. run 148 pairs at P=512 where the prompt comes from one artist and the conditioning names another. Prompt-artist agreement falls from 40% to 27%, while conditioning-artist agreement rises from 15% to 24%; the two converge near token ~1500. — [Edwards et al. 2026](https://arxiv.org/html/2610.02918)
- Edwards et al. also ablate by zeroing the conditioning, which "tracks the fine-tuned baseline almost exactly". This is a null-conditioning control. — [Edwards et al. 2026](https://arxiv.org/html/2610.02918)
- Zhang et al. report 72.36% composer accuracy without the judge's real-data accuracy (prior finding; paper: [arXiv 2310.14044](https://arxiv.org/html/2310.14044v2)).
- NotaGen's Label Accuracy measures generated-output agreement with prompt labels using linear classifiers on M3 features. — [NotaGen](https://arxiv.org/html/2502.18008)

### Inferences
**Recommended judge-based metric set (per method x guidance scale):**
1. **Target accuracy and macro-F1 over 4 classes, plus the 4x4 confusion matrix** (rows = conditioning label, columns = judge prediction). Report the same matrix for real MAESTRO test windows (the "real ceiling"). Also report a "normalized fidelity" = generated accuracy / real-data accuracy, per class. Chance is 25% if balanced. OTHER is heterogeneous and likely to act as a sink class. Report per-class recall so that "everything predicted OTHER" is visible.
2. **Paired probability shift.** For each seed s, generate x(s, c) with label c and x(s, Maestro) with the Maestro/unconditional label at the same w and seed. Compute Delta = log p_judge(c | x(s,c)) - log p_judge(c | x(s, Maestro)). Report the median and the fraction > 0, and test with the Wilcoxon signed-rank test. This is the paired version of Composer Vector's statistic. Temperature-calibrate the judge on real validation data first so probabilities are meaningful (standard temperature scaling, Guo et al. 2017, [arXiv 1706.04599](https://arxiv.org/abs/1706.04599); not re-fetched this session).
3. **Label-swap test with shared noise.** For each seed, generate all 4 composer labels (plus the Maestro label). The 4x4 within-seed confusion isolates the effect of the label from the effect of the noise. A per-seed "all-4-correct" rate is a strict summary. If outputs for different labels from the same seed are near-identical (high CLaMP cosine or piano-roll overlap), conditioning is weak even if accuracy looks fine because of seed-specific luck.
4. **CAS.** Train a small fixed classifier (e.g., logistic regression on CLaMP 2 embeddings, or a small piano-roll CNN; keep it different from the judge) on N generated clips per class. Test on real MAESTRO test windows. Compare with the same classifier trained on N real train-split windows (CAS ceiling). Also add a control trained on Maestro-label (unconditioned) generations with random labels, which should land near chance. CAS is cheap here because it reuses the samples generated for (1).
- High judge accuracy with low CAS signals stereotyped or mode-collapsed composer outputs. High CAS with low judge accuracy may signal a judge-domain mismatch, such as generated-artifact sensitivity.

### Gaps
- No image-diffusion paper using a "same noise, swapped class label" paired evaluation was located this session. The music precedents are Composer Vector (same prompt, before/after steering) and Edwards et al. (mismatch test).
- No paper reporting calibrated-probability shifts for composer conditioning with statistical testing was found.

## 3. Distribution metrics for symbolic music: FMD (embeddings, tooling, Mac), per-class FMD, PRDC, kNN, MMD, mgeval OA/KL

### Takeaway
The official `frechet-music-distance` package runs on macOS. It supports CLaMP and CLaMP 2 (not CLaMP 3), MIDI and ABC, several covariance estimators, FMD-Inf extrapolation and per-song scores. FMD is strongly biased at small n, and the package's FMD-Inf default needs more than 500 test samples. At our feasible n of 200-500 per class, compare per-class FMD only at identical n with a real-vs-real noise floor, or use an unbiased MMD on the same embeddings. Precision/recall/density/coverage was demonstrated at 10k samples, so treat it as diagnostic at our scale.

### Cited Findings
- FMD fits Gaussians to CLaMP/CLaMP 2 embeddings of reference and test sets and computes the Fréchet distance. MIDI is converted to MTF for CLaMP 2. — [Retkowski et al., arXiv 2412.07948 (Dec 2024)](https://arxiv.org/html/2412.07948v2)
- FMD bias: estimators "all tended to overestimate the FMD for small sample sizes". MAESTRO random-sample FMD is 11.14 at n=100 vs 0.28 at n=1000; MidiCaps is 12.15 at n=1,000 vs 1.15 at n=10,000. Shrinkage was "the best performer". Velocity augmentation gave FMD ≈ 0 while pitch augmentation had a significant effect. The paper gives no minimum recommended n; its experiments use 1,000-10,000 generated samples. — [Retkowski et al.](https://arxiv.org/html/2412.07948v2)
- FMD limitations: "reliance on embedding models such as CLaMP2 introduces a dependency on the pretraining data and architecture". Graphical Lasso/MCD estimators hit numerical issues from near-singular covariances. — [Retkowski et al.](https://arxiv.org/html/2412.07948v2)
- FMD was also used per subset (genre subsets of MidiCaps at 10,000 samples) and per song (outlier detection). — [Retkowski et al.](https://arxiv.org/html/2412.07948v2)
- Tooling: `pip install frechet-music-distance`. The library "was tested on Linux and MacOS". Feature extractors: `clamp2` (default) and `clamp`. Estimators: `mle` (default), `bootstrap`, `oas`, `shrinkage`, `leodit_wolf`. CLI: `fmd score [--model {clamp2,clamp}] [--estimator ...] [--inf] [--steps STEPS] [--min_n MIN_N] reference test`. API: `metric.score(...)`, `metric.score_inf(..., steps=25, min_n=500)` (min_n "Must be smaller than the size of the test dataset"), and `metric.score_individual(...)` for per-song scores. — [frechet-music-distance GitHub](https://github.com/jryban/frechet-music-distance)
- The CLaMP 2 Hugging Face repo states it is no longer maintained and points to CLaMP 3. — [CLaMP 2 HF](https://huggingface.co/sander-wood/clamp2)
- CMMD (Jayasumana et al., Nov 2023 / CVPR 2024) argues FID "produces inconsistent results when varying the sample size", relies on "incorrect normality assumptions" and has "poor sample complexity". It proposes MMD with a Gaussian RBF kernel on CLIP embeddings, described as "sample efficient" and "an unbiased estimator". — [arXiv 2401.09603](https://arxiv.org/abs/2401.09603)
- Density and coverage (Naeem et al., ICML 2020) were proposed because earlier precision/recall "fail to detect the match between two identical distributions", are not robust to outliers and use arbitrary hyperparameters. — [arXiv 2002.09797](https://arxiv.org/abs/2002.09797)
- The official PRDC implementation defines precision/recall/density/coverage via k-NN balls around real samples. Its example uses `k=5` and 10,000 real and 10,000 fake samples. For two identical N(0,I) sets it gives precision 0.4772, recall 0.4705, density 1.0555 and coverage 0.9735, so precision/recall are far from 1 even for identical distributions. — [clovaai/generative-evaluation-prdc](https://github.com/clovaai/generative-evaluation-prdc)
- Improved precision/recall: Kynkäänniemi et al., NeurIPS 2019 (abstract not re-fetched this session). — [arXiv 1904.06991](https://arxiv.org/abs/1904.06991)
- Huang et al. OA protocol: 400 vs 400, repeated 5 times, GT ceiling 0.944. — [Huang et al. 2024](https://arxiv.org/html/2402.14285)
- Lehmkuhl et al. report FMD, KLD and OA together during training. — [arXiv 2511.07268](https://arxiv.org/html/2511.07268v2)

### Inferences
- **Per-class FMD at fixed n.** For each composer c, compute FMD(gen_c, real_test_c) at the same n for every method and w. Report a noise floor: FMD between two disjoint random halves of real_test_c at that n, plus FMD(real_train_c, real_test_c). With about 1,100-1,270 test windows per composer, n=300-500 per side is possible. Use the `shrinkage` estimator (best small-n performer in the FMD paper). Compare methods only at equal n; never compare against FMD numbers from other papers.
- **FMD-Inf** with default min_n=500 needs more than 500 generated samples per class. That costs about 3.3 h per configuration with CFG at 6 s per clip (see Q5). Reserve it for the final checkpoint of each method, or lower min_n and report the R² of the extrapolation.
- **Cross-class FMD/MMD matrix as a judge-free fidelity check.** Compute D(gen_c, real_c') for all c, c'. If conditioning works, the diagonal should be the row minimum. This gives a composer-fidelity signal independent of the trained judge. An unbiased MMD² (RBF kernel on CLaMP 2 embeddings, CMMD-style) is preferable at small n because it is unbiased and doesn't assume normality.
- **Velocity blind spot.** FMD/CLaMP 2 is insensitive to velocity, and our outputs carry velocity and pedal channels. Pair FMD with OA (which includes a velocity feature) and with explicit velocity/pedal statistics (Q4).
- **Unknown CLaMP 2 behaviour on 10.24 s clips.** CLaMP 2 was used on full pieces in the FMD paper. Sanity-check that CLaMP 2 embeddings separate the 4 composers on real 10.24 s test windows (e.g., the real-vs-real diagonal check above) before trusting FMD for composer-level comparisons.
- **PRDC** at n of a few hundred with k=5 will be noisy. Report density and coverage per class as diagnostics, with a real-vs-real baseline at the same n. Density about 1 and coverage about 0.97 are the identical-distribution reference values from the official example at 10k.

### Gaps
- No minimum sample size for stable FMD is stated in the FMD paper or README. It said convergence occurs above a threshold shown only in figures.
- The CPU/MPS speed of CLaMP 2 feature extraction on an M4 Pro was not found. It is "tested on MacOS" with no timing.
- Whether CLaMP 2's pretraining corpus includes MAESTRO performances, which would leak into FMD, was not determined.
- CLaMP 3 support in the FMD package: not mentioned in the README. Composer Vector used CLaMP 3 embeddings directly.

## 4. Quality and diversity guardrails, including memorization/copying checks

### Takeaway
Guardrails should cover three things: (a) per-class simple statistics compared with real per-class distributions (note density, polyphony, pitch range, pitch-class histogram, velocity, pedal, silence rate); (b) intra-class and within-seed diversity; and (c) a copying check against the fine-tuning set with both a negative control (held-out real windows) and a positive control (artificial copies). Three precedents exist: Whole-Song's DoC with copy-bots, Edwards et al.'s n-gram and max-Jaccard checks, and Huang et al.'s Table 8 matching score.

### Cited Findings
- Huang et al. Table 8 matching score: 50 generated vs 2,000 training samples, nearest piece by pitch, velocity, duration and note-density features. Theirs is 0.6337±0.0185; baselines are 0.6273-0.6439. — [Huang et al. 2024](https://arxiv.org/html/2402.14285)
- Whole-Song DoC: for each generated two-measure melody segment, S(x) is its max similarity to any training segment, with training segments transposed to all 12 keys. Rule-based similarity is 2·n_overlap/(n(x)+n(x')) over notes matching in onset and pitch class; latent similarity uses EC2-VAE codes. The negative control is the test set (88 pieces; sim^rb 0.6567±0.1141). Positive controls are Copy-bot 1 (direct segment copying; 0.7108±0.1159) and Copy-bot 2 (noised latent copies; 0.6888). The model scores 0.6530±0.1321. No threshold is used; comparison is against the control rows. — [Whole-Song arXiv 2405.09901](https://arxiv.org/html/2405.09901)
- Edwards et al. memorization: pitch/interval 6-gram overlap below 5% and 10-gram overlap at or below 1%. Mean max-Jaccard over 8 s windows is 0.20 for generations vs 0.32 for held-out real performances. — [Edwards et al. 2026](https://arxiv.org/html/2610.02918)
- Other 2025 work on music-model copying: "Why Do Music Models Plagiarize? A Motif-Centric Perspective" (NeurIPS 2025 workshop) scores motif-level plagiarism. PhraseVAE/PhraseLDM (arXiv 2512.11348) includes a memorization section on melody similarity to training data. Both are from search snippets and unverified. — [NeurIPS 2025 workshop](https://neurips.cc/virtual/2025/123788); [arXiv 2512.11348](https://arxiv.org/pdf/2512.11348)
- FIGARO uses bar-wise note-density NRMSE, macro-OA for pitch/velocity/duration, and chroma/groove similarity as attribute-level fidelity. — [FIGARO](https://arxiv.org/html/2201.10936)
- OA's 7 features (Used Pitch, IOI, Pitch Hist, Pitch Range, Velocity, Note Duration, Note Density) are the standard guardrail set in Huang et al. — [Huang et al. 2024](https://arxiv.org/html/2402.14285)

### Inferences
- **Per-class feature table.** For each class and method: note density (onsets/s), mean polyphony, pitch range, pitch-class histogram entropy, mean/SD velocity, fraction of frames with pedal down, and the rate of empty or near-silent clips. Compare each to the real test-split distribution for that composer via per-feature OA (Huang-style) with real-vs-real ceilings. A guidance scale that raises judge accuracy but pushes note density or the silence rate outside the real range is a failure.
- **Diversity.**
  - Intra-class: mean pairwise CLaMP 2 cosine distance among generated clips of class c, compared with real windows of c at the same n.
  - Coverage from PRDC (Q3).
  - Within-seed: similarity between x(s, c) for different c. Too high means weak conditioning; near zero is expected.
  - High w in CFG is expected to reduce diversity, per Ho & Salimans' "trade-off between sample quality and diversity" ([arXiv 2207.12598](https://arxiv.org/abs/2207.12598)). Plot intra-class diversity against w.
- **Copying check (needed for small-data fine-tuning such as LoRA/DiffFit on single composers).** For every generated clip, find the nearest fine-tuning-set window, using (i) onset-pitch(-class) note-overlap F1 with 12-key transposition, as in Whole-Song DoC, and (ii) CLaMP 2 cosine.
  - Negative control: the same score for held-out MAESTRO test windows of that composer vs the training set. This is the "natural similarity" level, since compositions do not cross splits.
  - Positive control: training windows with light perturbation (small time shift, velocity jitter), or decode(encode(training window)) through our VAE.
  - Report histograms plus the fraction above the 99th percentile of the negative control. 100-200 clips per class is enough for this check.
  - Run it at the highest w and for the method with the most trainable parameters, which carry the highest copying risk.

### Gaps
- Huang et al.'s exact matching-score formula was not visible in the text read.
- No established threshold for "copying" exists. All precedents compare against control distributions.

## 5. Statistics: sample sizes, CIs, paired tests, multiple comparisons, guidance-scale trade-off curves

### Takeaway
About 300 generated clips per composer (1,200 per configuration, about 1 h without CFG and about 2 h with CFG on the M4 Pro) gives roughly ±5-6 percentage-point 95% CIs on per-class accuracy and about ±3 pp on pooled 4-class accuracy. Shared seeds across methods and w turn comparisons into paired tests (McNemar on per-seed correctness; Wilcoxon on probability shifts) that need far fewer samples than unpaired tests. Holm correction should apply over a small pre-registered family of method comparisons. The w sweep should be shown as a curve with bootstrap CIs, not tested point by point.

### Cited Findings
- FIGARO reported win rates with 90% normal-approximation CIs and used the Wilcoxon signed-rank test, with p-values from <10^-7 to <10^-20. — [FIGARO](https://arxiv.org/html/2201.10936)
- Whole-Song reported 95% CIs from within-subject ANOVA for listening ratings. — [Whole-Song](https://arxiv.org/html/2405.09901)
- Huang et al. repeated OA evaluation 5 times (400 vs 400) and report ±. The text does not define ± as SD. — [Huang et al. 2024](https://arxiv.org/html/2402.14285)
- Composer Vector, NotaGen, Edwards et al. and Lehmkuhl et al. report no CIs or significance tests. — [Composer Vector](https://arxiv.org/html/2604.03333v1); [NotaGen](https://arxiv.org/html/2502.18008); [Edwards et al.](https://arxiv.org/html/2610.02918); [Lehmkuhl et al.](https://arxiv.org/html/2511.07268v2)
- MAESTRO v3 splits are built "so that the same composition, even if performed by multiple contestants, does not appear in multiple subsets". The test split has 177 performances (20.0 h); train has 962 (159.2 h). — [MAESTRO dataset page](https://magenta.tensorflow.org/datasets/maestro)
- Ho & Salimans describe guidance as trading "mode coverage and sample fidelity", that is, "a trade-off between sample quality and diversity". — [arXiv 2207.12598](https://arxiv.org/abs/2207.12598)
- Huang et al.'s w sweep {0,1,2,4} on MAESTRO gave the best OA at w=0. — [Huang et al. 2024](https://arxiv.org/html/2402.14285)
- Tooling (documentation pages, not fetched this session): Wilson intervals via [statsmodels proportion_confint](https://www.statsmodels.org/stable/generated/statsmodels.stats.proportion.proportion_confint.html); exact McNemar via [statsmodels mcnemar](https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html); Holm via [statsmodels multipletests](https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html); BCa bootstrap via [scipy.stats.bootstrap](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html); [scipy.stats.wilcoxon](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html). All are pure Python/NumPy and run on a Mac.

### Inferences

**CI widths (computed here with the Wilson 95% formula; my calculation, not from a source):**

| n per class | p=0.25 | p=0.50 | p=0.70 |
|---|---|---|---|
| 50 | ±11.7 pp | ±13.4 pp | ±12.3 pp |
| 100 | ±8.4 | ±9.6 | ±8.8 |
| 200 | ±6.0 | ±6.9 | ±6.3 |
| 300 | ±4.9 | ±5.6 | ±5.2 |
| 500 | ±3.8 | ±4.4 | ±4.0 |
| 1,000 | ±2.7 | ±3.1 | ±2.8 |

- Worst-case (p=0.5) n for a ±10 pp margin is 97, for ±5 pp it is 385, and for ±3 pp it is 1,068. Pooled over 4 classes, n=300 per class (1,200 total) gives about ±2.8 pp.
- These assume independent seeds. Generated clips from independent seeds are independent. **Real MAESTRO test windows are not.** About 1,100-1,270 windows per composer come from only a subset of the 177 test performances, so the real-data ceiling CI must use a cluster bootstrap that resamples performances (or compositions), not windows. Otherwise it will be far too narrow.

**Paired vs unpaired power (my calculation; normal approximation, alpha=0.05, power 0.8):**
- Unpaired detection of 60% vs 70% accuracy needs about 356 clips per arm; 60% vs 65% needs about 1,471.
- Paired McNemar with shared seeds depends on the discordant rates. If method B fixes 10% of A's errors and breaks 5% of A's successes (p10=0.10, p01=0.05), about 469 pairs (pooled over classes) suffice; for p10=0.08 and p01=0.03, about 343.
- Sharing seeds across methods and w is the single cheapest power gain. Fix a seed list (e.g., seeds 0..299 per class) and reuse it for every method, every w and every label.

**Sampling budget (2.9 s/clip without CFG, about 6 s with CFG):**
- 200/class x 4 classes: 0.64 h without CFG, 1.33 h with CFG.
- 300/class: 0.97 h without CFG, 2.0 h with CFG.
- 500/class: 1.6 h without CFG, 3.3 h with CFG.
- The label-swap design adds a Maestro-label generation per seed (+25%). CFG at a given w already computes the Maestro-label branch internally, but it is not a separate sample.

**Recommended statistics:**
1. **Accuracy and per-class recall:** Wilson 95% CI. **Macro-F1, FMD, MMD, OA:** percentile or BCa bootstrap over seeds (1,000-2,000 resamples). For real-data references, use a cluster bootstrap by performance.
2. **Method A vs B at a fixed w:** exact McNemar on per-seed correct/incorrect (pooled over classes, stratified per class as secondary). Report a paired bootstrap CI on the accuracy difference. For probability shifts and continuous per-clip scores, use the Wilcoxon signed-rank test on per-seed differences, or a paired permutation test.
3. **Multiple comparisons:** pre-register a small primary family, e.g., each ladder method vs the label-rows baseline at its chosen w (k ≤ 4-5 tests), and apply Holm. Everything else (other w values, per-class breakdowns, secondary metrics) is descriptive with CIs and is labeled exploratory.
4. **Selection vs reporting split.** Choose each method's w (and checkpoint) using a selection seed set, e.g., 100/class across w in {0, 1, 2, 3, 4}; 0.67 h per w with CFG. Report final numbers on a fresh, disjoint seed set (e.g., 300/class) at the chosen w only. Reusing the same samples for selection and reporting biases results optimistically.
5. **Trade-off presentation.** For each method, plot one curve over w, with fidelity (judge accuracy or macro-F1, normalized by the real ceiling) on y and quality (per-class FMD at fixed n, or 1 - OA) on x. Draw 95% CI error bars in both directions, and add horizontal lines for the real-data ceiling and the Maestro-label (null) floor. Add a second panel of intra-class diversity vs w. A method dominates if its curve lies up and to the left (Pareto front). Show the full 4x4 confusion matrix at the chosen w for each method, with the real-data matrix beside them.

#### Consolidated protocol sketch (synthesis; my recommendation)
- **Controls, evaluated with the same judge and metrics:**
  - R1, real ceiling: MAESTRO test windows, cluster-bootstrapped by performance.
  - R2, decoder ceiling: decode(encode(real test windows)) through our VAE. This is the best a latent model can reach and separates decoder artifacts from conditioning failure.
  - N1, null floor: Maestro-label (unconditional) generations at w=0 and at each w.
  - N2, pretrained model with label-swap, if applicable.
- **Per configuration (method x w):** shared seeds. All 4 composer labels plus the Maestro label per seed (label-swap). 100/class for w selection; 300/class (fresh seeds) for final reporting.
- **Metrics:**
  - Judge: accuracy, macro-F1, confusion matrix, normalized fidelity, paired Delta-log-prob shift.
  - CAS: train on generated, test on real.
  - Per-class FMD (CLaMP 2, shrinkage, fixed n) with a real-vs-real noise floor; cross-class distance matrix (unbiased MMD).
  - OA on the 7 mgeval features (Huang protocol for comparability: 400 vs 400, 5 repeats).
  - Guardrail feature table; intra-class diversity; copying histogram with negative and positive controls.
- **Tests:** Wilson and bootstrap CIs; exact McNemar and Wilcoxon on shared seeds; Holm over the pre-registered primary family.
- **Approximate cost per final configuration with CFG:** 300 x 5 labels x 6 s ≈ 2.5 h. The w-selection sweep costs 100 x 4 x 6 s x 5 values of w ≈ 3.3 h per method; it can drop to 3 values of w or 50/class (about ±13 pp CIs, adequate only for coarse selection).

### Gaps
- No symbolic-music paper reporting McNemar or paired-seed designs for conditioning fidelity was found. The recommendations are adapted from general classifier-comparison practice.
- How many distinct MAESTRO test performances each of Schubert, Beethoven and Chopin has (which sets the effective n of the real ceiling) was not checked. It should be computed from the metadata CSV.

## 6. Listening tests: composer identification designs, participant/item counts, real-clip controls, feasibility

### Takeaway
Comparable papers use anywhere from 5 raters (Lehmkuhl) or 15 (Huang) up to 57 (Whole-Song), 92 (NotaGen) and 691 (FIGARO, crowd-scale). Most use few items (12-50). Only FIGARO, with normal-approximation CIs and Wilcoxon tests, and Whole-Song, with ANOVA-based CIs, report statistics. For a student project, a feasible design is an online forced-choice composer-identification test. About 15-25 listeners would each hear about 24-32 clips of 10 s. Real MAESTRO test clips would be mixed in as the human-identifiability ceiling, and Maestro-label generations as the null. Results would be analyzed as accuracy relative to the real-clip accuracy, with participant-clustered CIs.

### Cited Findings
- Huang et al.: 15 experienced listeners, 12 clips of 10.24 s, 5-point scales, no significance tests. — [Huang et al. 2024](https://arxiv.org/html/2402.14285)
- Whole-Song: 57 participants, double-blind online survey, 3 samples per model per task, randomized order, 5-point ratings, 95% CIs via within-subject ANOVA. — [Whole-Song](https://arxiv.org/html/2405.09901)
- NotaGen: pairwise A/B (or "no preference") against human-composed pieces from the fine-tuning set, rendered as video. 92 music-college participants; at least 35 responses per test group. — [NotaGen](https://arxiv.org/html/2502.18008)
- FIGARO: 691 participants and 7,569 pairwise comparisons of 20 s excerpts, including real-vs-generated pairs (FIGARO 39.3% vs real). 90% CIs and Wilcoxon signed-rank. — [FIGARO](https://arxiv.org/html/2201.10936)
- Lehmkuhl et al.: Turing-like test with 50 excerpts (25 human, 25 generated; three options human / AI / unsure). 61.2% accuracy excluding unsure, 53.6% counting unsure as wrong. 5 Likert raters; no statistics. — [arXiv 2511.07268](https://arxiv.org/html/2511.07268v2)
- MusER: 20 participants, 4 real + 12 generated clips (search snippet; unverified). EmoGen: 16 samples per participant, mixing EMOPIA and generated clips (unverified). — [EMOPIA-related search results: MusER arXiv 2312.10307](https://arxiv.org/pdf/2312.10307); [EmoGen arXiv 2307.01229](https://arxiv.org/pdf/2307.01229)
- A composer-identification forced-choice precedent with MIDI piano renderings (Mozart vs Haydn quartets; non-peer-reviewed course project) exists. — [Stanford CCRMA project page](https://ccrma.stanford.edu/~jacobliu/254report/String_quartets_Mozart.html)
- Edwards et al. explicitly left a listening study as future work. — [Edwards et al. 2026](https://arxiv.org/html/2610.02918)

### Inferences
- **Recommended design: 4-AFC composer identification** (Schubert / Beethoven / Chopin / "none of these / other"), or 2-AFC pairs (e.g., Chopin vs Beethoven), which suits non-expert listeners better.
  - Each participant hears, in random order, real MAESTRO test clips (ceiling), clips from the best method at its chosen w, optionally a second method or w, and Maestro-label generations (null).
  - Use 10.24 s clips rendered with the same piano synth for both real and generated; real clips should come from MIDI, not audio, to avoid timbre cues.
  - Example: 6 clips per condition x 4 conditions = 24 trials, about 10-12 minutes.
- **Quality ratings:** a separate MUSHRA-like block, with a hidden real reference and a low anchor, scored 0-100. (ITU-R BS.1534 is the standard; not fetched this session: [ITU-R BS.1534](https://www.itu.int/rec/R-REC-BS.1534).) A simpler alternative is a 5-point MOS as in Huang et al.
- **ABX variant:** "Is X by the same composer as A or B?" with A and B real reference clips. This avoids requiring listeners to know composer names.
- **Power (my calculation):** 20 participants x 6 trials per condition = 120 trials. The Wilson half-width is about ±9 pp at p=0.5 before accounting for participant clustering. Analyze with a mixed-effects logistic regression (random intercepts for participant and clip), or with per-participant accuracy differences between conditions tested by Wilcoxon signed-rank. Report each generated condition's accuracy relative to the real-clip accuracy, because human composer identification on 10 s clips may itself be near chance for non-experts.
- **Ethics:** course projects with human participants may need instructor or ethics approval; check course rules (not researched).

### Gaps
- No peer-reviewed listening test specifically on composer identification of generated classical piano clips was found.
- Human composer-identification accuracy on 10 s MAESTRO clips is unknown. It should be measured in the pilot via the real-clip condition.

## 7. Pitfalls: guidance-classifier reward hacking, judges exploiting artifacts, test-set leakage

### Takeaway
Five risks follow:
- **Metric/optimizer overlap.** Evaluating with the classifier, or the embedding, that guided or selected the samples inflates scores. Ho & Salimans raise this for classifier guidance. NotaGen optimizes CLaMP 2 similarity and then reports a CLaMP 2-based metric. Kynkäänniemi et al. show FID can be lowered without improving quality.
- **Judge artifact exploitation.** This needs decoder-reconstruction and null-label controls.
- **Leakage between judge, generator and real-ceiling splits.**
- **Window correlation in real-data references.**
- **Model selection on the reporting samples.**

### Cited Findings
- Ho & Salimans: "classifier-guided diffusion sampling can be interpreted as attempting to confuse an image classifier" with "a gradient-based adversarial attack". They ask whether classifier guidance improves FID and IS "simply because it is adversarial against such classifiers". This motivated classifier-free guidance, "which avoids any classifier entirely". — [Ho & Salimans, arXiv 2207.12598 (Jul 2022)](https://ar5iv.labs.arxiv.org/html/2207.12598)
- Kynkäänniemi et al. (ICLR 2023): FID's feature space is "so close to the ImageNet classifications" that matching top-N class histograms "can reduce FID substantially -- without actually improving the quality of results". An ImageNet-pretrained FastGAN matched StyleGAN2 on FID but was worse in human evaluation. — [arXiv 2203.06026](https://arxiv.org/abs/2203.06026)
- NotaGen's ACS (CLaMP 2 cosine to ground-truth prompt features) is described as "its primary optimization target" (CLaMP-DPO), and is also a reported metric. — [NotaGen](https://arxiv.org/html/2502.18008)
- Li et al. (2024) argue that classifier-based emotion evaluation carries the classifier's bias into the evaluation, and propose FAD with several encoders (search snippet; not read in full). — [arXiv 2409.15545](https://arxiv.org/html/2409.15545v3)
- FMD's dependence on CLaMP 2's pretraining data and architecture is an acknowledged limitation. — [Retkowski et al.](https://arxiv.org/html/2412.07948v2)
- MAESTRO's suggested split keeps each composition within one subset (train/validation/test). — [MAESTRO](https://magenta.tensorflow.org/datasets/maestro)
- Edwards et al.'s per-artist agreement varies from 96% to 29%. Aggregate accuracy can hide classes where conditioning fails. — [Edwards et al. 2026](https://arxiv.org/html/2610.02918)

### Inferences
- **Never evaluate with the guidance or selection model.** Our CFG uses no classifier gradient, so the direct adversarial path is absent. It reappears if the team adds classifier guidance, best-of-n reranking by the judge, or judge-reward fine-tuning (DPO-style, as NotaGen does with CLaMP 2). In those cases, use a second, independently trained judge with a different architecture or features (e.g., CLaMP 2 linear probe vs a piano-roll CNN) for evaluation, and report both. Likewise, do not report FMD on CLaMP 2 if CLaMP 2 was used for selection.
- **Decoder-artifact control (R2 in Q5).** A judge trained on clean MAESTRO MIDI may label VAE-decoded outputs as OTHER, or as whichever class its artifacts resemble (pedal noise, velocity quantization, onset jitter). Running the judge on decode(encode(real test window)) measures this. Also consider training or calibrating the judge on VAE-reconstructed train-split windows so real and generated inputs share the same "decoder fingerprint".
- **Stereotype exploitation.** Generators can maximize judge accuracy by producing a narrow set of class-typical textures. Monitor CAS, intra-class diversity, PRDC coverage and the copying check alongside accuracy.
- **Leakage.**
  1. The judge must be trained only on MAESTRO train (and validation) windows. The real-ceiling and CAS test use only the test split, which the user reports is also the only split unseen by the pretrained DiT.
  2. Fine-tuning must also use only train and validation. Because compositions do not cross MAESTRO splits, test windows are a clean "unseen pieces" reference.
  3. Embedding models (CLaMP 2) and any pretrained judge backbone may have seen MAESTRO in pretraining (unknown). This inflates real-data references somewhat equally across methods but should be stated.
- **The OTHER class** is a heterogeneous mixture. Report per-class recall and macro-F1, and consider showing results on the 3 named composers separately.
- **Window length.** Evaluate the judge on 10.24 s windows identical in format to the outputs (100 Hz piano roll, then MIDI). A judge trained on longer contexts can fail on 10 s clips, and the real-ceiling number must use the same window length.

### Gaps
- No music paper was found that measures a judge's accuracy on VAE-reconstructed real data as a control. The recommendation is by analogy to the decoder bottleneck in latent diffusion.
- Whether CLaMP 2 or other candidate judge backbones were pretrained on MAESTRO could not be determined this session.
