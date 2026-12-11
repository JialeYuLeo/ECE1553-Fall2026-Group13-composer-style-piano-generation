# Evaluating composer-style fidelity, and MAESTRO data pitfalls for composer conditioning

Researched 2026-12-11. Numbers marked **[local]** were computed by me from the repo's copy of the MAESTRO v3.0.0 metadata (`diffusion/assets/maestro/maestro-v3.0.0/maestro-v3.0.0.csv`, 1,276 rows). They are exact for that file, but they have not been published anywhere. For these, the link points to the official dataset page. Numbers marked **[unverified]** came only from search-result snippets or non-peer-reviewed pages.

## Q1. Composer classification on MAESTRO and similar piano data: models, features, composer counts, clip lengths, accuracies

### Takeaway
Published symbolic composer classifiers reach about 60–65% (10 composers, 30 s clips), about 74–89% (9–13 composers, whole pieces or 60 s fragments), and about 89% (11 composers, scores). Accuracy rises clearly with query length and levels off at around 50 s. I found no paper that reports accuracy on ~10 s clips, so a 10.24 s judge should be expected to score clearly below these figures, and Beethoven is consistently the hardest composer to identify.

### Cited Findings
**Large-scale CRNN on transcribed MIDI (Kong, Choi, Wang 2020, ByteDance):**
- The model is a CNN/CRNN (CNN + biGRU) on 88-key piano rolls, with frame, onset and velocity rolls stacked as channels. It is trained on GiantMIDI-Piano (transcribed YouTube audio) using the top-10 and top-100 composers by number of works. Splits are 8:1:1 stratified, and each piece is cut into 30 s clips that inherit the piece label. — [Kong et al. 2020, arXiv:2010.14805](https://arxiv.org/abs/2010.14805)
- Best accuracy is 0.648 (10 composers) and 0.385 (100 composers) on 30 s clips. Averaging clip probabilities over each piece raises this to 0.739 and 0.489. That is about +9 to +10 points for whole-piece aggregation. — [Kong et al. 2020](https://arxiv.org/abs/2010.14805)
- Effect of inputs on 30 s clips, 10 composers, CRNN: frame only 0.619, onset only 0.601, frame+onset 0.613, frame+onset+velocity 0.648. A log-mel audio model scored 0.620. — [Kong et al. 2020](https://arxiv.org/abs/2010.14805)
- Velocity helped Liszt, Schubert, Mozart and Czerny, but adding velocity degraded J. S. Bach, Chopin, Beethoven, C. P. E. Bach and Handel. Scarlatti was above 0.82 for every system. Handel was mostly confused with J. S. Bach, and "Beethoven is often confused" with others. — [Kong et al. 2020](https://arxiv.org/abs/2010.14805)
- Per-class 30 s accuracies, frame+onset+velocity CRNN. These are read from the extracted table, and I aligned the columns to the confusion-matrix order (Scarlatti, Liszt, J. S. Bach, Schubert, Chopin, Mozart, C. P. E. Bach, Beethoven, Czerny, Handel): 0.829, 0.796, 0.831, 0.555, 0.597, 0.584, 0.705, **0.240 (Beethoven)**, 0.759, 0.588. **[column alignment inferred; check the PDF Table 1]** — [Kong et al. 2020](https://arxiv.org/abs/2010.14805)
- The authors note a confound: audio beat MIDI at 100 composers, "because there are several music pieces played by similar pianos in the training and testing set". The log-mel system "learns piano timbre information". — [Kong et al. 2020](https://arxiv.org/abs/2010.14805)

**MAESTRO-based symbolic classifiers:**
- Kim, Lee, Park, Lee, Choi (ISMIR 2020 LBD): ResNet on two-channel onset+frame MIDI. They used MAESTRO v2.0.0, filtered to 505 pieces by 13 composers, with a 7:3 train/test split. A piece is classified by majority vote over segments. F1 was 0.8333, and a "Binarized" variant (velocity removed) reached 0.8525 (+0.0192). — [Kim et al. 2020, arXiv:2010.00823](https://arxiv.org/abs/2010.00823) **[from abstract/snippet; I did not verify segment length or whether the split was piece-disjoint]**
- A non-peer-reviewed student project reports 0.772 ± 0.021 with LightGBM on hand-crafted features (6 composers, MAESTRO official split). Its piano-roll CNN memorised the training data. — [VivianSobers/composer-classification (GitHub)](https://github.com/VivianSobers/composer-classification) **[unverified, low-quality source]**
- A 2026 paper reports 86.5% ± 5.0% for 4-class composer recognition from *expressive performance* features (Random Forest, 591 MAESTRO performances, 5-fold CV). — [AUA 2026 paper](https://cse.aua.am/wp-content/uploads/2026/08/paper-1.pdf) **[snippet only; the CV may not be piece-disjoint]**

**Score-trained transfer to MAESTRO MIDI, with clip-length dependence (Yang & Tsai, ISMIR 2021):**
- They trained only on IMSLP sheet music, using "bootleg score" tokens with GPT-2/RoBERTa/AWD-LSTM/CNN, for 9 composers: Bach, Beethoven, Chopin, Haydn, Liszt, Mozart, Schubert, Schumann and Scriabin. The model was then applied with no fine-tuning to MAESTRO MIDI. The MIDI test set used one representative performance per piece, 5,000 class-balanced fragments per composer, and chance = 11%. — [Yang & Tsai, ISMIR 2021](https://archives.ismir.net/ismir2021/paper/000100.pdf)
- GPT-2 identified the composer of 60 s MIDI fragments 83% of the time on all pieces, and 76% on pieces never seen in any modality during training. That 6–8 point gap is "the benefit of having seen a piece before". The audio→AMT→MIDI route was 4–6 points lower. — [Yang & Tsai 2021](https://archives.ismir.net/ismir2021/paper/000100.pdf)
- "The query duration strongly affects model performance for shorter queries, but plateaus at a duration of about 50 seconds." — [Yang & Tsai 2021](https://archives.ismir.net/ismir2021/paper/000100.pdf)
- Musically informed augmentation mattered more than pretraining. Pitch shift ±4 staff positions helped most, followed by DropNote, DropHand and DropColumn at p = 0.3, plus test-time pitch-shift ensembling. In sheet-music fragment classification, augmentation took accuracy from 37.3% to 63.9%, IMSLP pretraining alone reached 57.5%, and both together reached 89.0%. For RoBERTa, full-page macro-F1 went from 0.44 to 0.93. — [Yang & Tsai 2021](https://archives.ismir.net/ismir2021/paper/000100.pdf)
- MAESTRO pieces per composer in their full / unseen-piece sets: Bach 101/27, Beethoven 87/21, Chopin 101/31, Haydn 29/13, Liszt 108/25, Mozart 36/12, Schubert 103/33, Schumann 32/8, Scriabin 25/1. — [Yang & Tsai 2021](https://archives.ismir.net/ismir2021/paper/000100.pdf)

**Pretrained embeddings and probes:**
- CLaMP 2 linear probe on Pianist8 (411 transcribed performance MIDIs, 8 composer styles): 0.8916 accuracy (MIDI). — [CLaMP 2, arXiv:2410.13267](https://arxiv.org/pdf/2410.13267) **[from search snippet]** Pianist8 is modern/popular piano (not MAESTRO repertoire), so this says little about Beethoven vs Schubert.
- CLaMP 3 (Feb 2025) unifies ABC, MIDI, audio and text. Its Hugging Face release ships a `train_cls.py` linear-classifier script for its features. — [CLaMP 3, arXiv:2502.10362](https://arxiv.org/abs/2502.10362); [HF sander-wood/clamp3](https://huggingface.co/sander-wood/clamp3)
- Composer Vector (UCSD, Apr 2026) trained a composer classifier on MIDI Text Format for 11 composers (70/10/20 split) and reached 89.38% test accuracy. It also ran logistic-regression linear probes on layer embeddings (75/25 stratified) to locate composer information. — [Jiang et al. 2026, arXiv:2604.03333](https://arxiv.org/abs/2604.03333)

### Inferences
- For a 10.24 s clip judge on Schubert/Beethoven/Chopin/OTHER, a realistic real-data ceiling is probably in the 50–75% range. This is extrapolated from 0.648 at 30 s with 10 classes and from the plateau at ~50 s; it is not a published number. The team must measure the judge's accuracy on **real held-out 10.24 s clips** and report it as the ceiling. Generated-sample accuracy is only interpretable relative to it.
- Beethoven is likely to be the weakest class: 0.24 per-class accuracy at 30 s in Kong (inferred alignment), and "often confused". A judge that misses real Beethoven will also miss generated Beethoven, and that is not a failure of the conditioning.
- Aggregating several clips per condition helps a lot: +9 to +10 points from piece-level averaging in Kong. Reporting both clip-level accuracy and accuracy aggregated over N generated clips per composer is cheap and more stable.
- Yang & Tsai's augmentation recipe (pitch shift, note/hand dropout) is directly reusable for a piano-roll judge. Their result that score-only training transfers to performance MIDI shows composer identity is recoverable without velocity or pedal.

### Gaps
- I found no published composer-classification accuracy at ~10 s clip length on MAESTRO. Yang & Tsai's Fig. 4 has per-duration bars, but I could not read the exact values from the text.
- I found no CLaMP 3 linear-probe numbers specifically for classical composer ID on MAESTRO.
- I did not verify the Kim et al. 2020 segment length or split protocol, nor the 2026 AUA paper's details.
- I did not fetch MidiBERT-Piano (arXiv:2107.05223) Pianist8 numbers.

## Q2. How generative papers measured composer or style fidelity, and how to avoid being fooled by texture, pedal and performance cues

### Takeaway
Most papers use one of four checks: (i) the accuracy of an external composer classifier on generated samples, (ii) distribution metrics such as overlapping area (OA) or Fréchet Music Distance (FMD) on CLaMP/CLaMP 2 embeddings, (iii) embedding similarity to composer prompts, or (iv) listening tests. None is sufficient alone. Classifier accuracy is rarely reported alongside the classifier's accuracy on real data, OA is composer-agnostic unless computed per class, and FMD is biased at small sample sizes.

### Cited Findings
**Classifier accuracy on generated samples:**
- Zhang, Tang, Saitis, Fazekas (QMUL; arXiv 2310.14044) trained a VQ-VAE (piano roll at 32 frames/s → 1,408 codebook indices) plus discrete diffusion on 300 MAESTRO performances (100 each by Liszt, Chopin and Schubert). They generated 200 samples per composer and scored them with a 1-D CNN (5 conv layers + dense) composer classifier: average **72.36%** (Schubert 82.80%). — [Zhang et al. 2023/2024, arXiv:2310.14044](https://arxiv.org/html/2310.14044v2)
- The same paper does **not** report the classifier's accuracy on real test data, segment length or splits. Its listening test (30 participants, 30% musicians, 100-point scales for Humanness, Harmony, Rhythm, Richness and Overall Preference) has no composer-identification question. — [Zhang et al.](https://arxiv.org/html/2310.14044v2)
- Composer Vector (Apr 2026) reports the classifier's *predicted probability* of the target composer before and after steering (NotaGen and ChatMusician, ABC). Steering raises it consistently, but most values stay well below 50%. NotaGen cells include 4.9→16.0 and 33.7→52.2. They also report CLAP and CLaMP text–music similarity to composer prompts. — [Jiang et al. 2026](https://arxiv.org/abs/2604.03333)

**Overlapping area (OA, mgeval / Yang & Lerch 2020):**
- Huang et al. (ICML 2024, the planned base model) report average OA "between the intra-set and inter-set distribution" over seven features: used pitch, IOI, pitch histogram, pitch range, velocity, note duration and note density. Their SCG model scores 0.943 on MAESTRO against a ground-truth ceiling of 0.944. — [Huang et al. 2024, arXiv:2402.14285](https://arxiv.org/html/2402.14285)
- Zhang et al. report OA over note density, pitch range, mean pitch, pitch variation, mean duration and duration variation with Gaussian approximations: their model 0.92, Music Transformer 0.78, VQ-Transformer 0.86. — [Zhang et al.](https://arxiv.org/html/2310.14044v2)
- Huang et al.'s representation: 3 channels (velocity piano roll 0–127, binary onset roll, **pedal roll**), 10 ms per column, VAE on 3×128×128 segments, diffusion on length-1024 rolls = **10.24 s**. They trained on MAESTRO (~200 h), Muscore (~700 h), Pop1k7 and Pop909 with dataset conditioning (0.1 dropout). Their listening test had 12 × 10.24 s samples rated on rule alignment, creativity, coherence and overall. — [Huang et al. 2024](https://arxiv.org/html/2402.14285)

**Fréchet Music Distance (FMD):**
- FMD (Retkowski, Stępniak, Modrzejewski; Dec 2024, rev. Jan 2025) fits Gaussians to CLaMP (ABC) or CLaMP 2 (ABC or MIDI) embeddings and computes the Fréchet distance. It is available as the `frechet-music-distance` PyPI package. — [FMD paper](https://arxiv.org/html/2412.07948v2); [PyPI](https://pypi.org/project/frechet-music-distance/)
- FMD has a strong sample-size bias. Random MAESTRO subsets scored against the full MAESTRO reference (1,276) gave 0.28 at n = 1,000, 1.62 at n = 500 and 11.14 at n = 100. All covariance estimators overestimate at small n, and shrinkage was best. — [FMD paper](https://arxiv.org/html/2412.07948v2)
- FMD is sensitive to pitch noise (σ = 5, p = 0.9 → 146.35) but insensitive to velocity noise (≈0). MAESTRO vs MidiCaps "Classical Piano" = 334.59. — [FMD paper](https://arxiv.org/html/2412.07948v2)
- The authors list these limitations: it depends on the embedding model's pretraining data, does not capture temporal or structural features, and needs listening validation. — [FMD paper](https://arxiv.org/html/2412.07948v2)

**Shortcut cues (texture, timbre, velocity, seen pieces):**
- An audio composer classifier exploited piano timbre shared between train and test. — [Kong et al. 2020](https://arxiv.org/abs/2010.14805)
- Removing velocity (binarising) *improved* MAESTRO composer F1 from 0.8333 to 0.8525. — [Kim et al. 2020](https://arxiv.org/abs/2010.00823)
- Having seen the same piece in training (in another modality) adds 6–8 points. — [Yang & Tsai 2021](https://archives.ismir.net/ismir2021/paper/000100.pdf)
- Expressive-performance features alone can give 86.5% on a 4-class composer task. — [AUA 2026](https://cse.aua.am/wp-content/uploads/2026/08/paper-1.pdf) **[unverified]**

### Inferences
Recommended evaluation protocol for this project (my synthesis):
1. **The judge's input should be score-like.** Feed it binarised onset/frame rolls with no velocity and no pedal channel (Kim et al.'s binarised variant did better). Run one ablation, judge with vs without velocity and pedal, to show the conditioning signal is not carried by dynamics or pedalling. FMD's insensitivity to velocity is a point in its favour here.
2. **Split the judge's data by composition.** Use MAESTRO's official split after the leak fixes in Q3. If possible, train the judge on data the generator never saw (e.g., ATEPP or GiantMIDI for the same composers) so the judge and generator do not share dataset biases.
3. **Report three numbers per class with confusion matrices:**
   - (a) judge accuracy on real held-out 10.24 s clips (ceiling);
   - (b) judge accuracy on composer-conditioned generations;
   - (c) the judge's class distribution on unconditioned or OTHER-conditioned generations (to expose bias towards a default class).

   A label-swap test with the same initial noise and seed under each composer label, measuring the shift in the judge's target probability, isolates the conditioning effect from sample quality.
4. **Compute FMD and OA per composer.** For generated-Chopin, compare against real-Chopin and against real-Beethoven/Schubert: the conditioning works if FMD(gen-c, real-c) < FMD(gen-c, real-c′). Compare FMD only at equal n (preferably ≥500 per class, given the bias). OA's ceiling on MAESTRO is around 0.94, so the useful signal is per-class differences, not absolute OA.
5. **Use a forced-choice listening test with real-excerpt controls.** Present 10.24 s excerpts and ask "which composer?" (3-AFC + "other"), mixing real and generated clips so human accuracy on real clips sets the ceiling. Neither Zhang et al. nor Huang et al. asked a style-identification question.
6. **Add a memorisation check.** Compare nearest-neighbour piano-roll or CLaMP embedding distance from generated clips to training clips. High judge accuracy can come from regurgitating heavily repeated training pieces (see Q3: one Beethoven work makes up 22% of Beethoven training hours).

### Gaps
- I found no study that validates composer-classifier accuracy on generated music against human composer-identification accuracy.
- I found no published per-composer FMD on MAESTRO.
- I found no source on human accuracy at identifying Schubert, Beethoven or Chopin from ~10 s excerpts.
- I did not read appendix H of Huang et al. (listening-test details).

## Q3. MAESTRO-specific data pitfalls for composer conditioning

### Takeaway
MAESTRO v3.0.0 is 198.65 h and 1,276 performances, with composer hours concentrated in Schubert, Beethoven, Chopin and Liszt. Its split guarantee ("the same composition … does not appear in multiple subsets") holds only approximately. There are at least 7 cross-split composition leaks, an outright composer mislabel, unnormalised titles, 27 multi-composer arrangement labels, and a Schubert validation split of only 0.31 h. The named classes are also dominated by a few repeatedly performed pieces, so a model can learn "D960/WoO 80" instead of "Schubert/Beethoven".

### Cited Findings
**Official statements:**
- Splits are made "so that the same composition, even if performed by multiple contestants, does not appear in multiple subsets".
- `canonical_composer`: "We have attempted to standardize on a single spelling".
- `canonical_title`: "Not guaranteed to be standardized".
- v3.0.0 has 1,276 performances and 198.7 h (train 962 / validation 137 / test 177) and is licensed CC BY-NC-SA 4.0.
- v3.0.0 removed recordings with string-quartet accompaniment and is not compatible with v2.0.0.

— [MAESTRO dataset page](https://magenta.tensorflow.org/datasets/maestro)

**CSV columns:** The CSV columns are canonical_composer, canonical_title, split, year, midi_filename, audio_filename and duration. There is **no performer field**. **[local]** — [MAESTRO](https://magenta.tensorflow.org/datasets/maestro)

**Hours per composer [local]** (total 198.65 h; train 159.24 / val 19.43 / test 19.98 h):

| canonical_composer | perfs | hours | % | distinct titles | train / val / test h |
|---|---|---|---|---|---|
| Franz Schubert | 186 | 35.82 | 18.0 | 96 | 31.89 / **0.31** / 3.63 |
| Ludwig van Beethoven | 146 | 26.92 | 13.6 | 95 | 20.54 / 3.03 / 3.35 |
| Frédéric Chopin | 201 | 26.22 | 13.2 | 107 | 19.90 / 3.13 / 3.19 |
| Franz Liszt | 131 | 20.27 | 10.2 | 91 | 16.01 / 2.12 / 2.13 |
| Robert Schumann | 49 | 15.72 | 7.9 | 31 | 12.39 / 2.19 / 1.14 |
| Johann Sebastian Bach | 145 | 13.77 | 6.9 | 93 | 11.15 / 1.28 / 1.33 |
| Johannes Brahms | 26 | 8.06 | 4.1 | 23 | 6.08 / 1.58 / 0.40 |
| Sergei Rachmaninoff | 59 | 6.66 | 3.4 | 50 | 4.22 / 1.73 / 0.71 |
| Claude Debussy | 45 | 5.97 | 3.0 | 41 | 4.94 / 0.00 / 1.04 |
| W. A. Mozart | 38 | 5.60 | 2.8 | 35 | 3.94 / 1.08 / 0.58 |
| Alexander Scriabin | 35 | 5.35 | 2.7 | 26 | 4.11 / 0.62 / 0.62 |
| Felix Mendelssohn | 28 | 4.85 | 2.4 | 8 | 4.45 / 0.22 / 0.18 |
| Joseph Haydn | 40 | 4.72 | 2.4 | 29 | 3.69 / 0.48 / 0.55 |
| Modest Mussorgsky | 6 | 3.17 | 1.6 | 2 | 3.17 / 0 / 0 |
| Domenico Scarlatti | 31 | 1.71 | 0.9 | 29 | 1.04 / 0 / 0.67 |

— **[local]** [MAESTRO](https://magenta.tensorflow.org/datasets/maestro). The validation split has only 4 Schubert performances.

**The project's 4-class scheme [local]** — [MAESTRO](https://magenta.tensorflow.org/datasets/maestro):
- OTHER is 54.6% of train hours (matching the ~55% of windows), 66.7% of validation and 49.1% of test.
- Median performance length is 7.15 min, which is about 42 non-overlapping 10.24 s windows from one performance, all highly correlated.

**Repertoire concentration [local]** (all in train) — [MAESTRO](https://magenta.tensorflow.org/datasets/maestro):
- Schubert's three late sonatas, D958 (19 performances, 4.75 h), D959 (10, 3.55 h) and D960 (23, 5.68 h), total 13.98 h. That is **43.8% of Schubert training hours**.
- Beethoven's 32 Variations in C minor WoO 80 has **26 performances, 4.59 h = 22.3% of Beethoven training hours**, spread over 5 title spellings, including the typo "Variaions".
- Liszt's Sonata in B minor S.178 has 11 performances, 4.05 h.
- For Chopin, the top 3 titles make up 23.0% of training hours (Scherzo 4: 11 performances; Ballade 1: 10).
- Mendelssohn has 4.85 h but only 8 titles. Mussorgsky has 3.17 h from 2 titles.

**Title normalisation [local]** — [MAESTRO](https://magenta.tensorflow.org/datasets/maestro):
- D960 appears under 8 different `canonical_title` strings and WoO 80 under 5.
- There are 856 distinct (composer, title) pairs, and 203 titles have ≥2 performances (max 18).

**Cross-split composition leaks [local]** — [MAESTRO](https://magenta.tensorflow.org/datasets/maestro):
- Exact title matching finds 5 compositions in more than one split.
- Catalog-number matching (BWV/D/K/Hob/Op/S/WoO) finds these genuine cases:
  - Scarlatti Sonata K.466 (train 2008 / test 2017)
  - Mozart Sonata K.280 (train / test)
  - Haydn Hob. XVI:41 (train / val)
  - Haydn Hob. XVI:24 (val / test)
  - Schumann Romances Op.28 (val / test)
  - "Franz Schubert / Franz Liszt" song transcriptions (train / test)
  - Schubert Moment Musical Op.94 No.3: original in validation, the Godowsky arrangement in train

  The Liszt S.139/S.244 and Chopin Op.10 hits are different numbers within a set, not leaks. The official no-overlap claim therefore does not strictly hold, but leakage is small (a few hours).

**Composer mislabel [local]** — [MAESTRO](https://magenta.tensorflow.org/datasets/maestro):
- A validation performance (2009, 23.7 min) has `canonical_composer = "Frédéric Chopin"` with the title "Variations and Fugue in E-flat Major, Op. 35, 'Eroica'". This is Beethoven's Eroica Variations, Op.35; a 2009 performance with the identical title is labelled Beethoven.
- Under the project's scheme this mislabel puts ~0.4 h of Beethoven into the Chopin validation class.

**Multi-composer labels [local]** — [MAESTRO](https://magenta.tensorflow.org/datasets/maestro):
- 27 `canonical_composer` strings contain "/" (54 performances, 5.47 h).
- Examples:
  - Franz Schubert / Franz Liszt: 10 performances, 0.69 h (train 0.43 / val 0.08 / test 0.18)
  - Franz Schubert / Leopold Godowsky: 1 performance
  - Bach / Busoni: 5 performances, 0.89 h
  - Bach / Liszt: 3 performances
  - Bach / Petri, Bach / Myra Hess
  - Tchaikovsky / Pletnev: 6 performances, 0.80 h
  - Wagner / Liszt, Paganini / Liszt, and others
- None involve Beethoven or Chopin. Exact-match labelling sends all of these into OTHER.

**Performance confound [local]** — [MAESTRO](https://magenta.tensorflow.org/datasets/maestro):
- Schubert hours vary from 1.2 to 7.5 h per competition year (2018: 7.5 h; 2008, 2015: 1.2 h), so composer is partly confounded with year and its cohort of performers.
- MAESTRO gives no performer IDs to control for this.
- Kong et al. say MAESTRO "includes 61 classical composers" (v2-era count). — [Kong et al. 2020](https://arxiv.org/abs/2010.14805)

### Inferences
**Concrete data recommendations:**
1. **Use the official split, then patch it.** Move the 7 leaked compositions so each sits in a single split (put both sides into train, or both into test). Relabel the "Chopin" Eroica Variations as Beethoven. Report this.
2. **Normalise titles by catalog number** before any per-piece grouping or deduplication.
3. **Exclude multi-composer arrangements** ("X / Y") from OTHER, or from the whole judge set. They mix one composer's material with another's texture (Schubert songs in Liszt's pianism) and blur both the OTHER bucket and the Schubert class.
4. **Fix Schubert validation.** It has 0.31 h, which is not enough for per-class model selection or checkpoint gating. Either evaluate on validation+test pooled per class, or build a custom piece-disjoint validation split with ≥2–3 h per named class.
5. **Cap per-composition contribution in training.** Sample per piece, not per window, or cap windows per composition (Yang & Tsai used one performance per piece). Otherwise "Schubert" ≈ 44% late sonatas and "Beethoven" ≈ 22% WoO 80. Check whether conditioned samples just reproduce these pieces.
6. **Treat performances, not windows, as the unit.** Report the number of compositions per class alongside window counts.

**Which composers are viable conditioning targets.** By train hours and distinct titles:
- **Well-supported:** Schubert (31.9 h/73 titles), Beethoven (20.5 h/62), Chopin (19.9 h/64), Liszt (16.0 h/57), Bach (11.2 h/68).
- **Marginal:** Schumann (12.4 h but 19 titles, 33% in top 3).
- **Too thin for a dedicated class:** everyone else (<6.1 h train).

**Choice of classes:**
- The current trio is the three largest classes, which is defensible.
- If the goal is to *show* that conditioning works, Bach and Liszt are the most stylistically separable and the most reliably classified (Kong: J. S. Bach ~0.83, Liszt ~0.80 vs Beethoven ~0.24 at 30 s, alignment inferred). Swapping Beethoven or Schubert for Bach or Liszt, or adding them, would make the judge evidence much stronger.
- Beethoven vs Schubert is the hardest pair for both humans and classifiers.

**OTHER class:** OTHER is a heterogeneous mixture (Liszt, Schumann, Bach, Brahms, …), not a style. Treat it as a "generic classical" bucket. Report judge results mainly on the three named classes plus a 4-way confusion matrix.

**The pretrained base model:**
- Huang et al. trained on all of MAESTRO (~1,200 pieces) plus Muscore. If the checkpoint saw MAESTRO validation/test pieces, a fine-tuned conditional model can partially recall test compositions, which could inflate judge and FMD results on the test split. I have not verified this; check their data loader.
- Huang et al.'s model also outputs a **pedal** channel and velocity, which is another reason to keep these out of the judge's input.

### Gaps
- MAESTRO metadata has no performer identity, so I could not quantify performer–composer confounding beyond year.
- I did not check whether Huang et al.'s pretraining used MAESTRO's split or all files.
- My catalog-number leak search is regex-based. It may miss leaks in titles without catalog numbers (e.g., "Dante Sonata", "Carnaval") and should be treated as a lower bound.
- I did not verify whether v3.0.0's splits differ from v2.0.0's for pieces kept in both.

## Q4. Supplementary data for composer conditioning: GiantMIDI-Piano, ATEPP, ASAP, Aria-MIDI, PDMX

### Takeaway
GiantMIDI-Piano (CC BY 4.0) and ATEPP (CC BY 4.0) are the most useful additions. GiantMIDI-Piano has a large composer-labelled transcribed set, and ATEPP has many pianists per movement for disentangling performer from composer. ASAP is mostly a re-annotation of MAESTRO performances, so it adds alignment and scores rather than new data, and it is a leakage risk. Aria-MIDI is huge but has non-commercial licensing and noisy, text-derived composer tags. PDMX is scores rather than performances, with user-supplied tags.

### Cited Findings
**GiantMIDI-Piano (ByteDance; arXiv 2020, TISMIR 2022):**
- Full set: 10,855 MIDI files by 2,786 composers. Curated subset ("constraining composer surnames" in YouTube titles): 7,236 files by 1,787 composers.
- Licence CC BY 4.0. Transcribed with the high-resolution piano transcription system.
- The repo was archived on 8 Apr 2025. The stable download requires agreeing to a disclaimer, and some audio is no longer downloadable.

— [GiantMIDI-Piano GitHub](https://github.com/bytedance/GiantMIDI-Piano); [arXiv:2010.07061](https://arxiv.org/abs/2010.07061); [TISMIR 2022 (DOAJ)](https://doaj.org/article/1753137902e448bbba168467f3d9f603)

- Top-10 composers by number of works: Scarlatti, Liszt, J. S. Bach, Schubert, Chopin, Mozart, C. P. E. Bach, Beethoven, Czerny, Handel. The 10-composer task has 31,127 training clips of 30 s (≈260 h); the 100-composer task has 101,417. — [Kong et al. 2020](https://arxiv.org/abs/2010.14805)
- Total hours and per-composer hours were not given on the pages I read. A total of ~1,237 h is often quoted. **[unverified]**

**ATEPP (QMUL, ISMIR 2022):**
- v1.2: 11,674 performances, ~1,000 h, 1,595 movements, 25 composers, 49 pianists. Many movements are played by multiple pianists. About half have MusicXML scores.
- Licence CC BY 4.0, with a disclaimer.
- Caveats:
  - all MIDI is automatically transcribed;
  - 1,264 recordings are flagged low quality and 1,436 have background noise (filtering is recommended);
  - 220 performances had wrong composition labels, now corrected.
- The same group (Zhang/Tang/Fazekas) wrote the VQ-diffusion composer paper.

— [ATEPP GitHub](https://github.com/BetsyTang/ATEPP)

**ASAP (Foscarin et al., ISMIR 2020):**
- 222 scores (the README also says 236), 1,067 performance MIDIs, >92 h, 15–16 composers.
- Licence CC BY-NC-SA 4.0.
- Audio and performances are obtained from **MAESTRO v2.0.0**.
- MIDI performances per composer: Chopin 289, Beethoven 271, Bach 169, Liszt 121, Schubert 62, Haydn 44, Schumann 28, Ravel 22, Mozart 16.

— [ASAP GitHub](https://github.com/fosfrancesco/asap-dataset); per-composer table also reproduced in [Jiang et al. 2026](https://arxiv.org/abs/2604.03333)

**Aria-MIDI (Bradshaw & Colton, ICLR 2025):**
- 1,186,253 files and 100,629 h of transcribed solo piano; 800,973 files and 66,650 h after compositional deduplication.
- Metadata tags (composer, genre, performer, opus/piece identifiers) were extracted from text associated with each audio file and "may vary in accuracy". 23,283 unique (composer, opus, piece) triples were used for deduplication.
- Licence CC BY-NC-SA 4.0 per the Hugging Face card, with a separate disclaimer.

— [Aria-MIDI arXiv:2504.15071](https://arxiv.org/abs/2504.15071); [HF dataset card](https://huggingface.co/datasets/loubb/aria-midi)

**PDMX (NeurIPS 2024 D&B):**
- 254,077 public-domain/CC0 MusicXML scores scraped from MuseScore, released under CC-BY.
- Metadata includes user tags such as composer and genre, plus ratings.
- 31,221 files (12.29%) have licence conflicts; the recommended no-conflict subset has 222,856.
- It is not piano-specific and has no performance timing or velocity.

— [PDMX arXiv:2409.10831](https://arxiv.org/abs/2409.10831); [Zenodo v9](https://zenodo.org/records/15571083)

**Licence comparison:** MAESTRO is CC BY-NC-SA 4.0. — [MAESTRO](https://magenta.tensorflow.org/datasets/maestro)

### Inferences
- **Best use of GiantMIDI-Piano:** train or validate an *independent* judge, or augment the named classes. Schubert, Chopin, Liszt, Bach and Beethoven are all top-10 in GiantMIDI-Piano. Use the curated surname-matched subset and split by work. The transcription style (YouTube audio → AMT) differs from MAESTRO's Disklavier MIDI. A judge trained only on GiantMIDI and evaluated on MAESTRO-conditioned generations is therefore less likely to share MAESTRO-specific shortcuts, at the cost of a domain gap that should be measured on real MAESTRO clips.
- **Best use of ATEPP:** the same movements are played by up to 49 pianists, so it is the natural set for testing whether the judge keys on composition or on performer. Train on some pianists, test on others for the same composers. Hold out entire movements when the question is composition style.
- **ASAP:** do not treat it as extra training data. Its performances are MAESTRO v2.0.0 recordings, so map them to MAESTRO files and respect MAESTRO's splits. Its value is score alignment (e.g., beat-quantised "score-like" judge inputs).
- **Aria-MIDI and GiantMIDI may overlap with MAESTRO.** Both are transcribed from public recordings, and some could be the same Piano-e-Competition performances. Deduplicate against MAESTRO test pieces (by catalog number and by audio/MIDI fingerprint) before using them to train a judge. This is speculative; I found no source quantifying the overlap.
- Aria-MIDI's and PDMX's composer tags are noisy, so they need filtering (e.g., agreement between the composer tag and opus/catalog number) before serving as labels.

### Gaps
- I did not obtain per-composer hours for GiantMIDI-Piano, ATEPP or Aria-MIDI; the ATEPP composer list was not shown on the README page I read.
- I found no measurement of GiantMIDI-Piano or ATEPP composer-label accuracy, or of overlap between GiantMIDI, Aria-MIDI and MAESTRO.
- PDMX's exact current licence wording should be checked on the latest Zenodo record.
