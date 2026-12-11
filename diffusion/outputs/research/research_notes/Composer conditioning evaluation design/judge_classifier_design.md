# Designing a composer-classifier "judge" for 10.24 s piano clips (Schubert / Beethoven / Chopin / OTHER)

Research date: 2026-12-11. Scope: what one student can build and train on an Apple M4 Pro laptop (48 GB, PyTorch MPS) in about a day, to score composer-conditioned samples from the fine-tuned Huang et al. DiT-XL. The prior findings in the brief (Kong 2020, Yang & Tsai 2021, Kim 2020, "Aria 96.3%") are built on, not re-derived. One of them is corrected below: the 96.3% Aria figure comes from a fine-tuned model, not from an embedding probe.

Conventions: "[UNVERIFIED]" marks numbers taken from search snippets or not checked against full text. "Inference" marks my own reasoning or estimates, which no source states.

---

## Q1. Which classifier families have evidence for composer/style classification of short symbolic piano excerpts, and what is practical (weights, licence, input format, size, MPS)?

### Takeaway
Two families are worth building: (a) a small CNN/ResNet trained from scratch on binarized piano rolls, which has the strongest MAESTRO-specific evidence (13 composers, 20 s excerpts, composition-level split, F1 0.83 to 0.93); and (b) a linear probe on frozen EleutherAI Aria embeddings (Apache-2.0, about 650M params, MIDI input), which reports the best frozen-embedding composer results (90.5% on a 10-class task). The same paper's 96.3% comes from full fine-tuning, and both numbers are for whole files, not 10 s clips. CLaMP 2/3 and M3 are weaker or harder to use on this task. MidiBERT-Piano's "composer" task (Pianist8) actually labels pop/jazz/new-age artists, and MusicBERT has no composer task, so neither should be a first choice.

### Cited Findings
**Piano-roll CNN / ResNet (from scratch)**
- Foscarin et al. (ISMIR 2022) retrained Kim et al.'s composer classifier, a ResNet-50 on 88 x 400 piano rolls at a 50 ms step (20 s excerpts). Data: MAESTRO v2.0.0, 13 composers (Bach, Scarlatti, Haydn, Mozart, Beethoven, Schubert, Chopin, Schumann, Liszt, Brahms, Debussy, Scriabin, Rachmaninoff), 667 pieces, 90 random 20 s excerpts per piece. The split was random at piece level (462 train / 205 validation pieces). They report F1 0.93 and accuracy 0.93, against 0.83 in the original paper, and attribute the gap to a preprocessing bug that lowered roll resolution in the original code. They dropped Kim et al.'s onset channel because it did not improve performance. Training: SGD with momentum 0.9, lr 0.01, cosine annealing, L2 1e-4. — [Foscarin et al. 2022, ar5iv](https://ar5iv.labs.arxiv.org/html/2208.12485); [arXiv abs](https://arxiv.org/abs/2208.12485)
- Kim et al. (2020): 13 MAESTRO composers, 20 s segments (400 bins). F1 rose from 0.5713 with 5 segments per piece to 0.7196 with 10 and 0.8333 with 90 (onset channel). This ablation varies the number of training segments, not their length. — [Kim et al. 2020](https://arxiv.org/pdf/2010.00823) (numbers via search snippet [UNVERIFIED in full text])
- Zhang et al. (ISMIR 2023) compared matrix (piano roll), sequence (tokens) and graph inputs for composer classification under a piece-specific split. On ASAP performances (10 composers, 60 s windows) the best matrix model reached 0.625, graph 0.607 and sequence (REMI) 0.530. Transformers did not improve beyond 4.3M parameters, and a reduced ResNet-8 matched larger ResNets with less than half the parameters. — [Zhang et al. 2023, ar5iv](https://ar5iv.labs.arxiv.org/html/2309.02567)
- Kong et al. (2020): CRNN on piano, onset and velocity rolls; 10-composer accuracy 0.648 on 30 s clips and 0.739 per piece (GiantMIDI-Piano). The abstract gives no 10 s results and does not mention pitch-shift augmentation. — [Kong et al. 2020](https://arxiv.org/abs/2010.14805)
- Cheston et al. (2025), on jazz *performer* ID rather than composer: ResNet-50 on 88 x 3000 velocity-valued rolls at 100 fps (30 s clips) reached 0.944 track-level accuracy with augmentation. A multi-input ResNet-18 scored 0.767 per clip and 0.913 per track. — [Cheston et al. 2025](https://arxiv.org/html/2504.05009v2)
- Zhang, Fazekas & Saitis (VQ-diffusion composer-style generation; arXiv 2310.14044, v2 Sept 2024; the PDF header names IEEE MLSP 2024) used a 1D CNN judge (5 conv layers + 1 dense) on 3 MAESTRO composers (Liszt, Chopin, Schubert). They report 72.36% "style control accuracy" on 200 generated samples per composer, but give **no accuracy for the judge on real held-out data**. — [Zhang et al. 2023/2024](https://arxiv.org/html/2310.14044)

**Pretrained symbolic embeddings + linear probe / fine-tune**
- **Aria** (Bradshaw, Fan, Spangher, Biderman, Colton; ISMIR 2025). About 650M parameters, pretrained on about 60k hours of transcribed solo piano, then contrastively fine-tuned (SimCLR/SimCSE-style) on slices of 100 to 650 notes (about 300 to 2,000 tokens). A slice's embedding is the EOS-token hidden state projected to 512-d. File embeddings average the slice embeddings. — [Aria paper (arXiv HTML)](https://arxiv.org/html/2506.23869v1)
- Aria probe results (accuracy / macro-F1 %, file-level), on Aria-MIDI-derived tasks:
  - Composer (10 classes): MERT 69.60, M3 71.90, CLaMP 3 84.50, **AriaEmb linear probe 90.50 / 90.49**, **AriaFt (fine-tuned) 96.30 / 96.32**.
  - Musical period (4 classes): CLaMP 3 80.60, AriaEmb 84.70.
  - Pianist8: M3 81.93, CLaMP 3 80.72, AriaEmb 91.57.
  - Probe training: linear classifier, lr 3e-4 linearly decayed, 10/20/50 epochs, best reported. No clip-length ablation and no statement about short durations. — [Aria paper](https://arxiv.org/html/2506.23869v1)
- Aria abstract: frozen contrastive representations give state-of-the-art linear-probe results, and fine-tuning "often needs only a few hundred labeled examples". — [arXiv abs 2506.23869](https://arxiv.org/abs/2506.23869)
- Aria availability:
  - The repo states models and MIDI tooling are Apache-2.0. The checkpoint is `loubb/aria-medium-embedding` on Hugging Face. API: `TransformerEMB`, `get_global_embedding_from_midi(..., device="cpu")`.
  - Backends: the README lists CUDA and an MLX demo for Apple Silicon. **MPS is not mentioned.** The architecture is based on LLaMA 3.2 (1B). — [EleutherAI/aria GitHub](https://github.com/EleutherAI/aria)
  - The model card reportedly supports sequences up to 2048 tokens and takes the embedding from the EOS token [UNVERIFIED: search snippet of the card]. — [HF model card](https://huggingface.co/loubb/aria-medium-embedding)
- **CLaMP 3 / CLaMP 2 / M3**:
  - The symbolic encoder is M3: 12 layers, hidden size 768; MIDI enters as MIDI Text Format (MTF). — [CLaMP 3 paper](https://arxiv.org/html/2502.10362v3)
  - Linear-probe results on Pianist8 (MIDI), accuracy: M3 0.9157, CLaMP 2 0.8916, CLaMP 3 (c2sa) 0.8675, CLaMP 3 (saas) 0.7952. — [CLaMP 3 paper](https://arxiv.org/html/2502.10362v3)
  - Conflict: the Aria paper gives CLaMP 3 80.72 on Pianist8, against 86.75 in the CLaMP 3 paper. The protocol or variant presumably differs. — [Aria paper](https://arxiv.org/html/2506.23869v1) vs [CLaMP 3 paper](https://arxiv.org/html/2502.10362v3)
  - The repo is MIT. Steps: `batch_midi2mtf.py --m3_compatible`, then `extract_clamp3.py --get_global`, which gives a (1, 768) vector. Use the "C2" weights for symbolic input. **Performance MIDI is limited to 512 MIDI messages.** Install instructions assume CUDA (`pytorch-cuda=11.8`), with no CPU/MPS guidance. — [sanderwood/clamp3 GitHub](https://github.com/sanderwood/clamp3)
- **MidiBERT-Piano** (Chou et al., arXiv 2107.05223; journal version JCMS 2024):
  - Pianist8 accuracy is 78.57% at best (8 classes), about 15 to 18 points above a Bi-LSTM-Attn baseline.
  - Pianist8 contains 411 YouTube-transcribed pieces by 8 artists (e.g., Richard Clayderman, Yiruma, Herbie Hancock, Ludovico Einaudi), so the labels are artist/style, not classical composer.
  - The repo is MIT-licensed. — [MidiBERT arXiv](https://arxiv.org/pdf/2107.05223); [Pianist8 Zenodo](https://zenodo.org/record/5089279); [wazenmai/MIDI-BERT](https://github.com/wazenmai/MIDI-BERT)
- **MusicBERT** (Zeng et al. 2021):
  - Tasks: melody completion, accompaniment suggestion, genre (TOP-MAGD, 13 classes; F1 0.784 base) and style (MASD, 25 classes; F1 0.645 base). **No composer task.**
  - OctupleMIDI tokens include velocity and tempo. Fine-tuning crops inputs to 1,000 tokens. — [MusicBERT ar5iv](https://ar5iv.labs.arxiv.org/html/2106.05630)

### Inferences
- The prior-findings line "Aria embeddings reported 96.3%" should be corrected. 96.3% is the **fine-tuned** Aria model (AriaFt). The frozen-embedding linear probe scores 90.5%. Both are 10-class, **file-level** results (slice embeddings averaged over a whole file), so neither speaks to a single 10 s clip.
- Aria's contrastive training slices (100 to 650 notes) roughly match what a 10.24 s piano clip contains (estimate: about 50 to 250 notes, depending on texture). Aria is the only candidate trained explicitly on segment-level inputs of about this size, which makes it the best-matched embedding (Inference).
- CLaMP 3's 512-message MTF limit could be exceeded by 10 s MAESTRO clips with dense sustain-pedal CC messages. Stripping or thinning CC64 would be needed. Its CUDA-centric install also adds friction on a Mac (Inference).
- MidiBERT and MusicBERT are poor first choices: neither has a classical-composer benchmark, MusicBERT needs fairseq tooling, and Pianist8 numbers say nothing about Schubert vs Beethoven (Inference).
- Practical MPS status:
  - A from-scratch CNN runs natively on MPS.
  - Aria is plain PyTorch (LLaMA-style), so MPS will probably work, but this is untested by its authors. The fallback is CPU, which is slow but workable for about 10^4 clips.
  - CLaMP 3 likely runs on CPU/MPS after editing device strings. All three are unverified on MPS.

### Gaps
- No source reports composer accuracy of any of these models at about 10 s clip level. All embedding results are file-level.
- I could not confirm the exact Aria-embedding token limit (2048 comes from a search snippet of the HF card) or measure MPS throughput.
- I did not find a released checkpoint for Kong et al.'s CRNN or Kim et al.'s ResNet (no repo link on the abstract pages).
- CLaMP 3's `classification/train_cls.py` inputs were not documented on the repo front page.

---

## Q2. Input representation and shortcut avoidance (velocity/pedal, performance cues, VAE artifacts, train/test domain mismatch)

### Takeaway
Use binarized onset + frame (note-on) rolls as the default judge input, and drop velocity and pedal. The evidence is consistent that performance features add nothing for composer ID and may hurt, and here they are exactly the channels where VAE decoding and performer/recording cues live. Train (or at least calibrate and validate) the judge on VAE-reconstructed real windows, so that real and generated inputs share the decoder's fingerprint. The image-forensics literature shows that every sample passing through the same decoder carries the same artifacts, and that mismatched real/fake training sets teach classifiers spurious cues.

### Cited Findings
- Zhang et al. (ISMIR 2023): adding "advanced" performance features (velocity, pedals) slightly lowered composer accuracy on ASAP performances. Matrix: 0.625 to 0.618. Graph: 0.607 to 0.598. Sequence: 0.530 to 0.513. The authors describe timing and dynamics as more relevant to *performer* identification. — [Zhang et al. 2023](https://ar5iv.labs.arxiv.org/html/2309.02567)
- Kim et al. 2020: MAESTRO F1 0.83 to 0.85 with velocity removed (prior finding in the brief). Foscarin et al. later dropped the onset channel with no loss; their classifier used a single note-presence roll. — [Foscarin et al. 2022](https://ar5iv.labs.arxiv.org/html/2208.12485)
- Foscarin et al.'s concept analysis found plausible cues (alberti bass for Mozart, counterpoint for Bach) but also counterintuitive ones (alberti bass positive for Bach and Brahms), which they attribute to confounds. The unsupervised explainer surfaced fast upper-register parallel/broken thirds, sixths and octaves as a Chopin cue. The authors caution that there is no proof the model understands concepts as a listener would. — [Foscarin et al. 2022](https://ar5iv.labs.arxiv.org/html/2208.12485)
- **Aligned datasets / decoder fingerprints** (Sundara Rajan, Ojha, Schloesser, Lee; ICLR 2025):
  - "Since all kinds of generated images always pass through the decoder, they must share the same fingerprints."
  - They build the fake class by passing real images through **only the LDM autoencoder**, with no diffusion. This makes real and fake sets match in content, size and format, and pushes the detector to rely on decoder artifacts.
  - Mismatched sets let detectors latch onto resolution or resizing artifacts. Example: for Ojha-LDM, downsampling real images moved real accuracy from 54.16 to 83.58 and SD-fake accuracy from 69.56 to 29.83.
  - A detector trained only on VAE-reconstructed OpenGL shader images still detected SD fakes at 99.75%, which shows the signal is the decoder, not the content. — [Sundara Rajan et al. 2025](https://arxiv.org/html/2410.11835v3); [ICLR 2025 poster](https://iclr.cc/virtual/2025/poster/28964)
- Follow-up work argues pixel-level alignment alone is not enough and proposes distribution-level alignment. "Stay-Positive" argues that any feature a detector associates with the *real* class can be spurious. — [arXiv 2505.14359](https://arxiv.org/html/2505.14359v1); [Stay-Positive](https://arxiv.org/pdf/2502.07778) (search summary [UNVERIFIED in full text])
- GAN-test (Shmelkov et al., ECCV 2018) is defined as the accuracy of a classifier trained on real data and evaluated on generated data, interpreted as a precision/quality measure. This is exactly the judge protocol. — [Shmelkov et al. 2018](https://arxiv.org/abs/1807.09499)
- Calibration and accuracy degrade under dataset shift. Post-hoc temperature scaling works on i.i.d. test data but often worsens calibration on shifted data, and models become "confidently wrong". — [Ovadia et al., NeurIPS 2019](https://arxiv.org/abs/1906.02530); [Google Research blog](https://research.google/blog/can-you-trust-your-models-uncertainty/)

### Inferences
- **Recommended Judge-A input:** 2 channels (onset, frame), each binarized, 88 pitches (A0 to C8; the 128-pitch roll cropped), time downsampled from 100 Hz to 25 to 50 Hz. That gives 88 x 256 to 88 x 512 per 10.24 s clip. Derive both channels from the exported MIDI or from the thresholded roll, using **identical code for real and generated clips** (Inference).
- Why drop velocity and pedal here specifically (Inference):
  - MAESTRO has no performer field, and velocity/pedal statistics vary by competition year, piano and performer. Train-set composer pieces are often played by a few performers, so a judge could learn "this performer's dynamics = Schubert".
  - The VAE's velocity and pedal channels are the continuous-valued outputs most likely to show decoding artifacts such as smoothed velocities or pedal blur.
  - Removing them closes two shortcuts at once, and the evidence above says it costs little or no accuracy.
- **Domain alignment recipe** (Inference, transferring the image-forensics logic to rolls):
  1. Encode, then decode, every real training/validation/test window with the same Huang VAE.
  2. Post-process the reconstruction exactly as generated samples are post-processed (thresholds, MIDI export).
  3. Train Judge-A on a mix of raw and reconstructed real windows (e.g., 50/50, as augmentation), or on reconstructed only.
  4. Validate and calibrate on **reconstructed** test windows.
  5. Report accuracy on raw test vs reconstructed test. A large gap means the judge is sensitive to decoder artifacts, and generated-sample scores would be biased.
- Add a cheap diagnostic (Inference): train a tiny "real-reconstructed vs generated" detector on the judge's input representation. If it is near-perfect on binarized onset/frame rolls, generated samples differ from reconstructions in ways the composer judge may also pick up. Then inspect judge confusion on generated samples for collapse toward one class (often OTHER, the largest).
- Because Ovadia et al. show calibration breaks under shift, temperature fitted on raw real validation clips should not be trusted on generated clips. Fitting it on reconstructed validation clips narrows, but does not remove, the shift (Inference).

### Gaps
- I found no music-specific study of evaluation classifiers under the real-to-generated shift (symbolic or roll-based), and none that trains on VAE-reconstructed music. The recommendation transfers image-forensics evidence by analogy.
- No source quantifies how much MAESTRO velocity/pedal encode performer or recording year as opposed to composer.

---

## Q3. Training recipe: splits, imbalance, augmentation, epochs/time on a laptop, calibration

### Takeaway
The single biggest credibility factor is a composition-disjoint split. On ASAP, leaking compositions across splits inflated composer accuracy by about 30 points (about 0.60 to about 0.90). The MAESTRO official split is nearly composition-disjoint, so use it and drop the 7 crossing compositions and the mislabeled file from the judge's test set. Handle imbalance and within-class piece dominance with balanced or capped sampling, and report macro-F1, per-class recall and a confusion matrix. Use mild augmentation (±2 to 3 semitone transposition, ±10% time stretch, note dropout), then temperature-scale and check reliability on held-out reconstructed windows. A small CNN should train in roughly 1 to 2 hours on the M4 Pro (estimate).

### Cited Findings
- **Album effect / piece leakage:** under a non-piece-specific split, average accuracy was about 90% (93% in the appendix). That is about 30 points higher than under piece-specific splits on ASAP performances. The authors argue many studies overlook this leakage and call for piece-aware splits. — [Zhang et al. 2023](https://ar5iv.labs.arxiv.org/html/2309.02567); [ISMIR 2023 poster](https://ismir2023program.ismir.net/static/posters/54.pdf)
- Cheston et al. explicitly did not stratify by composition or album: "we do not stratify our splits on either a composition- or album-level". This is the kind of protocol to avoid. — [Cheston et al. 2025](https://arxiv.org/html/2504.05009v2)
- Foscarin et al. split MAESTRO randomly at piece level (462/205) and drew excerpts across all performances of a piece. — [Foscarin et al. 2022](https://ar5iv.labs.arxiv.org/html/2208.12485)
- Augmentation used in symbolic piano style/performer ID: transposition up to ±6 semitones, time scaling 0.8 to 1.2x, velocity perturbation ±12, variable hop, each applied with p = 0.5. — [Cheston et al. 2025](https://arxiv.org/html/2504.05009v2). Yang & Tsai 2021 found pitch-shift and note-dropout helpful for composer ID (prior finding in the brief).
- Zhang et al. 2023 used no transposition or other augmentation. They trained with early stopping (60-epoch breakpoint) on one A5000 GPU. ASAP composer convergence took about 143 epochs (matrix), about 132 (sequence) and about 262 (graph). Their data was small (ASAP: 1,067 performances). — [Zhang et al. 2023](https://ar5iv.labs.arxiv.org/html/2309.02567)
- Temperature scaling: a single scalar T fitted on a held-out set by NLL. It does not change argmax predictions and corrects the overconfidence of modern networks. — [Guo et al., ICML 2017](https://arxiv.org/abs/1706.04599) (standard reference; not re-fetched this session)
- Deep ensembles were the most robust uncertainty method under shift, and "a relatively small ensemble size (e.g., 5) is sufficient". — [Ovadia et al. 2019](https://arxiv.org/abs/1906.02530); [blog](https://research.google/blog/can-you-trust-your-models-uncertainty/)
- Aria probe training settings: lr 3e-4 linearly decayed, 10/20/50 epochs. — [Aria paper](https://arxiv.org/html/2506.23869v1)

### Inferences
**Splits** (Inference)
- Judge train: MAESTRO train split. Judge validation/calibration: validation split. Judge test: test split, minus the 7 cross-split compositions and the mislabeled piece.
- Group windows by composition (canonical_title normalized; group movements of the same opus) and assert that no group crosses splits.
- Check one leakage: Huang's VAE/DiT saw train and validation. That does not leak *labels* into the judge, but generated samples may reproduce training passages (see Q4).

**Imbalance and dominance** (Inference)
- Class balance: use a class-balanced sampler (equal expected windows per class per epoch), *or* class-weighted CE. Not both, or minority classes get double weight.
- Within-class dominance: cap or reweight windows per composition (e.g., weight ∝ 1/√(windows in that composition)). Otherwise D958 to D960 (43.8% of Schubert hours) and WoO 80 (22.3% of Beethoven) become "the" class prototypes.
- Report on the test split: macro-F1, balanced accuracy, per-class recall, 4x4 confusion matrix, and per-composition accuracy. The last one exposes a judge that only recognizes specific pieces.

**OTHER class** (Inference)
- Consider training on fine-grained labels: Schubert, Beethoven, Chopin plus the main OTHER composers (e.g., Bach, Mozart, Haydn, Schumann, Liszt, Brahms, Debussy, Rachmaninoff, Scriabin, Scarlatti), with a residual "misc" class. Then sum probabilities into OTHER at inference.
- This gives the network coherent classes to learn instead of one heterogeneous blob, and yields interpretable confusions (e.g., Beethoven to Mozart/Haydn).
- Validate that 4-way accuracy from the collapsed head is at least as good as a direct 4-way head.

**Augmentation** (Inference)
- Random 10.24 s crops with jittered start (random hop) inside long windows.
- Transposition: ±2 to 3 semitones, rejecting shifts that push notes off the keyboard. Small shifts preserve texture; large ones change register, which is itself a cue (e.g., Foscarin's upper-register Chopin pattern). Key choice is only a weak composer cue.
- Time stretch 0.9 to 1.1x. Note dropout 5 to 10%. Apply each with p of about 0.5.
- Do **not** augment velocity, since it is not an input.
- Augmentation is regularization only. Generated samples are not transposed, so no invariance is needed at test time.

**Model and cost** (Inference; estimates, not measured)
- Model: small ResNet (ResNet-8/18-width, about 1 to 4M params; Zhang et al. found little gain beyond this size).
- Optimizer: AdamW lr 1e-3 or SGD 0.01 cosine, batch 128 to 256, 20 to 40 epochs over about 110k windows with early stopping on validation macro-F1.
- Memory: precomputed binarized rolls as a uint8 memmap are about 110k x 2 x 88 x 256 B ≈ 5 GB (≈10 GB at 512 frames), which fits in unified memory.
- Speed: on M4 Pro MPS a few-M-param CNN on 88 x 256 inputs plausibly processes several thousand samples/s, so 1 to 3 min/epoch and about 1 to 2 h total. Measure with a 1-minute throughput run before committing.
- Ensemble: 5 seeds (about 5 to 10 h total, overnight) is affordable and helps calibration under shift (Ovadia).
- VAE reconstruction of the training set costs extra time. If too slow, reconstruct a balanced subset (e.g., 30k windows) plus all validation/test windows.

**Calibration protocol** (Inference)
- Fit T on reconstructed validation windows.
- Report ECE (15 bins) and reliability diagrams on raw test and reconstructed test.
- For label-swap tests, use log-probability differences such as log P(target | x_cond=A) − log P(target | x_cond=B), averaged over many samples with bootstrap CIs. These are less sensitive to residual miscalibration than thresholded probabilities.

### Gaps
- No measured MPS throughput for this exact setup. Timings above are estimates.
- No source tests transposition safety for *classical composer* ID directly. Yang & Tsai (prior) found pitch shift helpful but the range they used was not re-checked here.
- MAESTRO composition grouping (movements and opus numbers) has no standard canonical mapping. Teams must build their own.

---

## Q4. Two independent judges? How do papers separate guidance classifiers from evaluation classifiers?

### Takeaway
Yes: build two judges that differ in input and inductive bias, and never use either for training-time guidance, checkpoint selection or CFG tuning while reporting it as the evaluation metric. Judge-A is a from-scratch CNN on binarized rolls. Judge-B is a linear probe on frozen Aria embeddings of exported MIDI. If one judge is used for model selection, report the other as the held-out metric. The literature shows guided generations are dominated by the guiding classifier's behavior, and published music judges often report no real-data accuracy, so agreement between two independent, real-validated judges is the credibility bar.

### Cited Findings
- Classifier-guided generations are "dominated by the behavior of the classifier that provides guidance". Guidance pushes samples away from decision boundaries and can yield arbitrarily low-quality samples if the classifier misleads. — [Zhao & Schwing 2025, arXiv 2503.10638](https://arxiv.org/html/2503.10638v3) (from search summary [UNVERIFIED in full text])
- Classifier guidance requires a separately trained classifier. Classifier-free guidance removes it by jointly training conditional and unconditional models. — [Ho & Salimans 2022](https://arxiv.org/pdf/2207.12598)
- In the closest music precedent (VQ-diffusion composer styles), conditioning is via AdaLN, and the CNN classifier is used only for evaluation, not guidance. However, the paper does not report that classifier's accuracy on real held-out data, so "72.36%" is agreement with an unvalidated judge. — [Zhang, Fazekas & Saitis](https://arxiv.org/html/2310.14044)
- GAN-test (real-trained classifier on generated samples) is a precision-style measure. GAN-train (train on generated, test on real) is a recall/diversity-style measure, and the two are complementary. — [Shmelkov et al. 2018](https://arxiv.org/abs/1807.09499)
- Aria's contrastive objective treats slices of the same piece as positives (random slices of pieces). — [Aria paper](https://arxiv.org/html/2506.23869v1)

### Inferences
**Why two judges** (Inference)
- Judge-A (roll CNN) and Judge-B (Aria probe) see different inputs: a binarized roll vs a MIDI token stream with timing quantized by Aria's tokenizer. They also have different priors: from-scratch on MAESTRO vs pretrained on about 60k h.
- A generator artifact that fools one is unlikely to fool both the same way.
- Report both, plus their agreement on generated samples (Cohen's κ) next to their agreement on real test windows. Agreement on generated samples much lower than on real ones is a red flag for exploitation or domain shift.

**Train Judge-B on MIDI exported the same way for real and generated clips** (Inference)
- Real windows go through roll, then the same MIDI export, so that both judges see identically processed inputs.
- Give Judge-B no velocity, or constant velocity, to mirror Judge-A.

**Memorization confound** (Inference)
- Aria's contrastive training encodes piece identity, and Judge-A is trained on the same train-split pieces the generator saw.
- If the generator regurgitates training passages (e.g., D960), both judges will classify them confidently, which inflates "composer accuracy".
- Mitigation:
  - Add a nearest-neighbour/plagiarism check against train windows (e.g., max onset-roll IoU or Aria-embedding cosine) and report judge accuracy on generated samples above and below a memorization threshold.
  - Optionally add a **generator-disjoint judge**: an Aria probe trained only on test-split compositions with composition-grouped cross-validation (about 1.1k to 1.3k windows per named composer plus OTHER test windows). The Aria abstract says a few hundred labels can suffice. This judge cannot have memorized the generator's training pieces.

**Rule**
- Neither judge's gradients are ever used, so no guidance.
- If the team tunes CFG scale or the training stopping point by judge score, tune on Judge-A on a validation set of generated samples and report final numbers on fresh samples with Judge-B (and Judge-A).
- Also report GAN-train-style or diversity metrics so a judge-pleasing but mode-collapsed generator is caught.

**Teammate's judge** (Inference)
- Treat it as a third, independent judge if its architecture and inputs differ.
- If it is a roll CNN, our most useful contribution is Judge-B (Aria probe) plus the shared evaluation protocol: VAE-reconstructed calibration, composition-disjoint test and the memorization check.

**Recommended build** (synthesis of the above; Inference)
1. **Shared preprocessing:**
   - Real windows from MAESTRO, cut with the generator's exact windowing.
   - VAE encode/decode copies of each, then identical post-processing and MIDI export for real, reconstructed and generated clips.
   - Composition-disjoint official split, cleaned (7 crossing compositions and the mislabel removed from test).
2. **Judge-A:** 2-channel binarized onset/frame roll, 88 x 256, small ResNet, balanced plus per-composition-capped sampling, fine-grained composer head collapsed to 4 classes, mild augmentation, trained on raw and reconstructed real windows, 5-seed ensemble, temperature-scaled on reconstructed validation windows.
3. **Judge-B:** frozen `aria-medium-embedding` (EOS → 512-d) on exported MIDI, logistic-regression or linear probe, class-balanced, temperature-scaled. Optional generator-disjoint variant trained only on test-split compositions with grouped CV.
4. **Report** on the real test split (raw and reconstructed) for both judges:
   - per-clip accuracy, macro-F1, confusion matrix, ECE;
   - then the same metrics on generated samples, plus κ between judges and the memorization split.

### Gaps
- I found no music-generation paper that uses two independent composer judges or reports judge-agreement analysis, so there is no direct precedent.
- The Zhao & Schwing statements come from a search summary and were not checked in the full text.
- Huang et al.'s own evaluation protocol was not re-examined here.

---

## Q5. Expected 4-class accuracy at about 10 s (OTHER heterogeneous), and whether piece-level aggregation is appropriate for generated samples

### Takeaway
No published number exists for 10 s composer clips. Bracketing from comparable results, a composition-disjoint 4-class judge on 10.24 s MAESTRO windows plausibly reaches about 0.6 to 0.8 per-clip macro-F1 (estimate, unverified; must be measured). Report per-clip accuracy for generated samples and normalize by the judge's per-clip accuracy on real (reconstructed) test windows. Do not use piece-level aggregation, because generated clips are independent draws with no "piece". Comparable literature numbers that aggregate over a piece are inflated relative to per-clip accuracy.

### Cited Findings
- Composition-disjoint, longer clips:
  - MAESTRO 13 composers, 20 s excerpts, piece-level split: F1 0.83 (Kim et al.), 0.93 after retraining (Foscarin et al.). — [Foscarin et al. 2022](https://ar5iv.labs.arxiv.org/html/2208.12485)
  - ASAP 10 composers, 60 s, piece-specific split: about 0.62 (best roll and graph models). The same data with leakage scores about 0.90. — [Zhang et al. 2023](https://ar5iv.labs.arxiv.org/html/2309.02567)
  - GiantMIDI 10 composers: 0.648 per 30 s clip vs 0.739 per piece. — [Kong et al. 2020](https://arxiv.org/abs/2010.14805)
- Aggregation inflates scores relative to clips:
  - Jazz performer ID: 0.767 per clip vs 0.913 per track. Track-level averages class probabilities across a recording's clips. — [Cheston et al. 2025](https://arxiv.org/html/2504.05009v2)
  - Aria composer results average slice embeddings over whole files. — [Aria paper](https://arxiv.org/html/2506.23869v1)
- No search found a study using about 10 s MIDI segments for composer ID on MAESTRO. — search on 2026-12-11; consistent with the brief's prior finding.
- Yang & Tsai 2021 accuracy plateaus near 50 s (prior finding). 10 s is therefore well below the plateau.

### Inferences
**Accuracy estimate** (Inference; flagged as unverified)
- Factors raising accuracy:
  - 4 classes, against 10 to 13 in the references.
  - MAESTRO size: about 110k training windows.
  - Distinctive Chopin textures.
- Factors lowering it:
  - 10 s carries less context than 20 to 60 s.
  - OTHER is a heterogeneous open class containing the composers most confusable with Beethoven (Mozart, Haydn) and with Chopin (Liszt, Schumann).
  - Beethoven was the hardest class in Kong et al.
  - Test-split pieces differ from train, and the Schubert training set is dominated by three sonatas.
- Starting from the 20 s, 13-class MAESTRO results (0.83 to 0.93), the estimate is about 0.6 to 0.8 per-clip macro-F1 for Judge-A, with Beethoven and OTHER lowest. An Aria probe may land in a similar or slightly higher range. These are guesses to be replaced by measurement.
- Chance is 0.25 for balanced macro metrics. Always report the confusion matrix, because a judge that maps everything ambiguous to OTHER can look acceptable on accuracy but not on per-class recall.

**How to use the number** (Inference)
- The real-test per-clip accuracy is the **ceiling**. A generator whose samples get 0.55 conditional accuracy under a judge with 0.70 real accuracy is at about 79% of the ceiling.
- Report both, per class, with bootstrap CIs. Generate at least 200 to 500 samples per class: binomial SE at p = 0.6 with n = 300 is about ±0.03.

**Aggregation** (Inference)
- Generated 10.24 s clips are i.i.d. draws given a label. Report per-clip accuracy and macro-F1, plus distribution-level summaries per conditioning class (mean P(target), fraction predicted as target).
- "Piece-level" accuracy is inappropriate: no piece exists, and averaging would hide variance.
- If a long-form generator later stitches clips into pieces, piece-level aggregation becomes meaningful, but must be compared against real piece-level numbers computed the same way.

### Gaps
- No direct published number for 10 s, 4-class composer ID with an OTHER class. The 0.6 to 0.8 range is an estimate and must be replaced by the team's own measurement.
- No published study of how VAE reconstruction lowers composer-judge accuracy on rolls. The raw vs reconstructed gap must be measured.
- Yang & Tsai's accuracy-vs-length curve values at about 10 s were not retrieved here, so the shape of the drop below 20 s is unknown.
