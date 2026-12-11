# Fine-tuning Huang et al.'s pretrained dataset-conditioned DiT into a composer-conditioned DiT

Scope: how to add composer labels (Schubert, Beethoven, Chopin, OTHER) to the released `ema_0.9999_1200000.pt` DiTRotary_XL_8 (674M parameters, AdaLN-Zero, 3 dataset labels plus a CFG null token) by fine-tuning on MAESTRO v3 latents, on one Apple Silicon laptop (PyTorch MPS, float32), in hours to one overnight run. Notes compiled 2026-12-11.

A note on sources: "computed locally" means the number was obtained by building `DiTRotary_XL_8(input_size=(128,16), in_channels=4, num_classes=3, learn_sigma=True)` from the project's vendored copy of Huang's `guided_diffusion/dit.py` on PyTorch's `meta` device (no weights loaded). The upstream file is at https://github.com/yjhuangcd/rule-guided-music/blob/master/guided_diffusion/dit.py.

## Q1. How do practitioners add new classes or new conditioning to a pretrained class-conditional DiT/LDM, and which options have DiT-specific evidence?

### Takeaway
The best DiT-specific evidence is DiffFit (Xie et al. 2023). It fine-tunes only the biases, the label embedding and new per-block scale factors (0.12% of DiT-XL/2), and matches or beats full fine-tuning on 8 new-class datasets. In the same benchmark, LoRA (rank 8/16) did very badly. For Huang's model, the easiest options are to add composer rows to the label table, or to add a zero-initialised composer embedding to c. Both keep the pretrained Maestro/Muscore/Pop rows and the null row unchanged. Two code details in Huang's repo matter here: the null row is at index `num_classes`, and the resume path does a strict state-dict load.

### Cited Findings
**Huang et al. code: how conditioning and resume work**
- The released model is class-conditional on dataset: `class_label` 0 = Maestro (classical performance), 1 = Muscore (classical sheet music), 2 = Pop, trained with `--class_cond True --num_classes 3`. The README's launch command is `mpiexec -n 8 python scripts/train_dit.py ... --model DiTRotary_XL_8 --image_size 128 16 --in_channels 4 --batch_size 32 ...`, and it says to "aim for an effective batch size of 256" — [Huang et al. repo README](https://github.com/yjhuangcd/rule-guided-music)
- `scripts/train_dit.py` defaults: `lr=1e-4`, `weight_decay=0.0`, `lr_anneal_steps=0`, `ema_rate="0.9999"`, `microbatch=-1`, `use_fp16=False`, `resume_checkpoint=""`, `num_classes=0  # 0 is unconditional`. The script has no pretrained-init, fine-tune or freeze flag. The README calls the flag `--resume`, but the script's argument is `resume_checkpoint` — [train_dit.py](https://github.com/yjhuangcd/rule-guided-music/blob/master/scripts/train_dit.py)
- On resume, `TrainLoop` calls `self.model.load_state_dict(dist_util.load_state_dict(resume_checkpoint, ...))`, which is a strict load by default. It parses the step number from the filename and then looks for an EMA file and `opt{step:06}.pt` beside the checkpoint. Only the EMA weights are released, so AdamW moments would start fresh. The optimiser is `AdamW(master_params, lr, weight_decay)` — [guided_diffusion/train_util.py](https://github.com/yjhuangcd/rule-guided-music/blob/master/guided_diffusion/train_util.py)
- `LabelEmbedder` builds `nn.Embedding(num_classes + use_cfg_embedding, hidden_size)`. Label dropout replaces a dropped label with index `self.num_classes`, so the CFG null row is the last row. For the released model the table is (4, 1152): rows 0–2 are the datasets and row 3 is null (computed locally). `DiTRotary` uses `class_dropout_prob=0.1` by default — [dit.py](https://github.com/yjhuangcd/rule-guided-music/blob/master/guided_diffusion/dit.py)
- The `DiT`/`DiTRotary` constructors in Huang's code have the default `num_classes=9,  # cluster composers into 9 groups`. This suggests the authors at least set up composer-cluster conditioning, but the repo releases no results or checkpoints for it — [dit.py](https://github.com/yjhuangcd/rule-guided-music/blob/master/guided_diffusion/dit.py)
- AdaLN-Zero: each block's `adaLN_modulation` (SiLU + Linear(1152 → 6×1152)) produces shift/scale/gate for attention and MLP from c = t_emb + y_emb. The last linear layer is zero-initialised at pretraining — [dit.py](https://github.com/yjhuangcd/rule-guided-music/blob/master/guided_diffusion/dit.py)
- Parameter breakdown of DiTRotary_XL_8, computed locally:
  - total 674,008,018
  - adaLN_modulation layers 225.8M (33.5%)
  - MLPs 299.1M (44.4%)
  - attention 148.8M (22.1%)
  - timestep embedder 1.62M
  - label table 4,608
  - all biases 0.49M (0.07%)
  - LayerNorms have no affine parameters (0 norm parameters)

  Source: [dit.py](https://github.com/yjhuangcd/rule-guided-music/blob/master/guided_diffusion/dit.py)

**DiffFit (Xie et al., arXiv 2304.06648, Apr 2023, tech report; Huawei Noah's Ark)**
- What it trains: bias terms, normalisation layers, the class (label) embedding, and new learnable scale factors γ (initialised to 1.0) on the attention and FFN outputs. Everything else stays frozen. The best placement puts γ in the first 14 blocks plus the QKV-linear and final layers. Adding γ to the patch and time embeddings gave no noticeable gain — [DiffFit, ar5iv](https://ar5iv.labs.arxiv.org/html/2304.06648)
- Size and cost: 0.83M trainable parameters (0.12% of 673.8M) for DiT-XL/2. Training time is 0.49× that of full fine-tuning (about 2× faster) — [DiffFit](https://ar5iv.labs.arxiv.org/html/2304.06648)
- Average FID over 8 new-class datasets (Food101, SUN397, DF20M, Caltech101, CUB, ArtBench-10, Flowers, Cars), each fine-tuned from ImageNet DiT-XL/2:

  | Method | Average FID |
  |---|---|
  | DiffFit | 15.39 |
  | Full fine-tuning | 16.59 |
  | BitFit (biases only, 0.61M) | 16.82 |
  | Adapter (sequential) | 18.70 |
  | Adapter (parallel) | 20.17 |
  | VPT-Deep | 26.80 |
  | LoRA r=8 (1.15M) | 81.25 |
  | LoRA r=16 | 81.31 |

  On ArtBench-10 (style/artwork, the largest distribution shift), DiffFit scored 20.87 and full fine-tuning 25.31 — [DiffFit](https://ar5iv.labs.arxiv.org/html/2304.06648)
- Training recipe: 24K iterations at batch 256 on 8 V100s. Learning rate is a constant 1e-4 for full fine-tuning and 10× higher for the parameter-efficient methods. Evaluation uses CFG 1.5 and 50 sampling steps — [DiffFit](https://ar5iv.labs.arxiv.org/html/2304.06648)
- Resolution transfer: going from 256 to 512 took 30K iterations at batch 1024 and about 51 V100-days (against 950 GPU-days of pretraining) and reached FID 3.02. The paper says label-embedding fine-tuning was not needed there because "the label does not change" — [DiffFit](https://ar5iv.labs.arxiv.org/html/2304.06648)
- The paper does not say explicitly whether the class table is re-initialised or resized for the new label sets — [DiffFit](https://ar5iv.labs.arxiv.org/html/2304.06648)

**PixArt-α (Chen et al., arXiv 2310.00426, ICLR 2024)**
- PixArt-α starts from an ImageNet class-conditional DiT ("we boost our model from an ImageNet-pretrained model"). That stage cost 88 V100-days.
- It says the adaLN linear projections "account for a substantial proportion (27%) of the parameters" and replaces them with adaLN-single (833M → 611M parameters; GPU memory 29 GB → 23 GB).
- To "load the original class-condition model's parameters directly", the layer-specific embeddings "are initialized to values that yield the same S(i) as the DiT without c for a selected t" (t=500). In other words, the class branch was re-parameterised away, not extended.

  Source: [PixArt-α HTML v3](https://arxiv.org/html/2310.00426v3)

**LoRA as a conditioning mechanism (Choi et al., TMLR 09/2024, arXiv 2405.03958)**
- On EDM/CIFAR-10 (a U-Net, not a DiT), LoRA conditioning on attention layers "significantly outperforms adaLN conditioning".
- ClassLoRA fine-tunes a pretrained unconditional model into a class-conditional one with one LoRA basis per class.

  Source: [Simple Drop-in LoRA Conditioning, arXiv 2405.03958](https://arxiv.org/pdf/2405.03958)

**Adding new control branches to pretrained music diffusion models**
- Music ControlNet (Wu et al., IEEE TASLP, May 2024) fine-tunes a pretrained spectrogram diffusion model with an adaptor branch that takes melody, dynamics and rhythm controls — [arXiv 2311.07069](https://arxiv.org/pdf/2311.07069)
- MuseControlLite (2025) fine-tunes the pretrained Stable Audio Open DiT with 85M trainable parameters, against 572M for a ControlNet branch — [arXiv 2506.18729](https://arxiv.org/html/2506.18729v2)
- LiLAC (ISMIR 2025) argues that ControlNet's trainable half-model copy is costly and proposes a lighter latent ControlNet — [arXiv 2506.11476](https://arxiv.org/html/2506.11476v1)

**Learned-token (textual-inversion-like) and few-parameter style learning**
- StyleDrop (Sohn et al., arXiv 2306.00983, Jun 2023) learns a style by fine-tuning under 1% of the parameters of the Muse model, "even when the user supplies only a single image". It improves results with iterative feedback training — [arXiv 2306.00983](https://arxiv.org/abs/2306.00983)
- Li et al. (AAAI 2024) learn a "time-varying textual inversion" embedding from mel spectrograms for music style transfer with a pretrained diffusion model. Results are qualitative only — [arXiv 2402.13763](https://arxiv.org/abs/2402.13763)
- Custom Diffusion trains only the cross-attention K/V projections. The diffusers script trains `to_k`/`to_v` by default, and `to_q` is optional. It uses about 4–5 example images plus optional real-image regularisation — [diffusers Custom Diffusion docs](https://huggingface.co/docs/diffusers/training/custom_diffusion)
- Adapting this to Huang's DiT: it has no cross-attention, so the only conditioning pathway is c → adaLN. A "learned token" therefore means a new label-table row — [dit.py](https://github.com/yjhuangcd/rule-guided-music/blob/master/guided_diffusion/dit.py)

**Zero-initialised conditioning for fine-tuning a style-conditioned model from an unconditioned checkpoint**
- HCDMG++ (Information, 2026) uses zero-initialised conditioning layers so that it can fine-tune from an existing checkpoint. Its backbone is autoregressive, not diffusion. Seen as a search snippet only — [doi 10.3390/info17060568](https://doi.org/10.3390/info17060568)

### Inferences
**Concrete strategies for Huang's model, with trainable-parameter counts computed locally**

| Strategy | What is trained | Trainable parameters |
|---|---|---|
| (a) Label rows only ("learned token") | New composer rows in the label table | K × 1,152; 4 composer rows = 4,608 |
| (b) Separate composer embedding | `nn.Embedding(K+1, 1152)` added to c, zero-initialised | about 5.8K |
| (c) DiffFit | Biases (0.49M) + label rows + γ in 14 blocks | about 0.5–0.6M |
| (d) adaLN modulation only | 28 adaLN linears (+ final layer) | 225.8M (33.5%) |
| (e) LoRA on attention + MLP linears | Low-rank adapters | r=4: 2.06M; r=8: 4.13M; r=16: 8.26M; r=32: 16.5M |
| (f) Full fine-tuning | Everything | 674.0M |

Notes on each:
- **(a) Label rows only.** It works by extending the label table and freezing everything else. Initialise the new rows as copies of the Maestro row (row 0), with tiny noise to break symmetry. At step 0 the composer-conditioned model is then exactly the Maestro-conditioned model. Training only moves the rows apart, and backprop still passes through the whole network.
- **(b) Separate composer embedding.** c = t_emb + y_emb(Maestro) + z_comp(composer), with z zero-initialised. This keeps the dataset label at Maestro and needs no index surgery. It allows composer dropout to a composer-null row that is separate from the dataset-null row.
- **(c) DiffFit.** No norm parameters exist here, because the LayerNorms have no affine weights. This config has the strongest DiT-specific evidence (Table 1 above).
- **(d) adaLN modulation only.** This is the natural "conditioning-only" subset, but it is not lightweight: it is a third of the model. LoRA on the adaLN linears is a cheaper variant.
- **(e) LoRA on attention + MLP.** In DiffFit's DiT benchmark, LoRA was the worst method by far. Treat it as riskier for DiT than in U-Net/SD practice, although DiffFit's LoRA configuration may explain part of the gap.
- **(f) Full fine-tuning.** Highest capacity, but forgetting, overfitting and memory are all worst here; see Q2 and Q4.
- **ControlNet-style branches** copy half the model (about 300M trainable). They are meant for dense, time-varying controls. They are overkill for a 4-way class label and do not fit an overnight Mac budget.

**Index-surgery pitfall when extending the table.** The null token sits at `self.num_classes`. Naively setting `num_classes=7` and loading the (4,1152) table fails the strict load. If you pad instead, the old null row (index 3) becomes a "real" class while index 7 becomes an untrained null. The correct surgery is: new table = [Maestro, Muscore, Pop, composer rows..., old null row copied to the last index]. Alternatively, subclass `LabelEmbedder` so the null index stays fixed.

**The "OTHER" class (~55% of windows) can simply be the existing Maestro row (label 0).** It already represents mixed-composer classical performance. Then only 3 composer rows are new, and the large OTHER set acts as built-in prior preservation for the Maestro label.

**This task is "split an existing class into sub-classes", not "learn a new domain".** MAESTRO is already in Huang's pretraining data under label 0. So the data needs and forgetting risk should be far smaller than in DiffFit's ImageNet → Food101 transfers. This favours the low-capacity options (a)–(c) first.

**Code-level differences between the base model and the fine-tune.** Pretraining used fixed hyperparameters (lr 1e-4, no weight decay, EMA 0.9999). For a short fine-tune, an EMA rate of 0.9999 averages over about 10K steps, which is longer than many Mac runs. Use a faster EMA (for example 0.999) or evaluate the raw weights.

### Gaps
- No paper found that extends a DiT's label table with sub-classes of an existing class and compares row-init strategies (copy of the parent class vs random vs mean). The "copy the Maestro row" recipe is reasoned from the AdaLN-Zero/zero-init principle, not measured.
- No DiT-specific study found that compares embedding-only, adaLN-only and LoRA for adding classes. The closest is DiffFit's Table 1, which covers new datasets, not sub-classes.
- DiffFit does not state its label-table handling. Its 0.83M count would be consistent with a resized table: 0.61M BitFit plus about 0.12M for 101 classes plus γ. That is my arithmetic, not a stated fact.
- The LoRA configuration behind DiffFit's FID-81 result (which linears, scaling, learning rate) was not checked in detail, so the reason LoRA failed there is unknown.

## Q2. Trainable parameters, data and steps needed to learn a new class/style; few-shot/small-data adaptation; avoiding forgetting

### Takeaway
DiT-scale evidence: DiffFit used about 24K steps at batch 256 (about 6M samples) per new-class dataset. A 659M symbolic-music transformer fine-tuned on 57 h of 12 jazz pianists needed 15 epochs (about 18 GPU-hours) and still showed bias toward the most-represented artist. Image personalisation (DreamBooth, StyleDrop, Custom Diffusion) works from 1–5 examples with tiny parameter budgets, but few-shot fine-tuning (n ≤ 10) is consistently reported to overfit and lose diversity. Prior-preservation or regularisation data is the standard defence.

### Cited Findings
**Data and step budgets**
- DiffFit per-dataset budget: 24K iterations × batch 256 on 8 V100s, with a 10× higher learning rate for the parameter-efficient methods — [DiffFit](https://ar5iv.labs.arxiv.org/html/2304.06648)
- Huang pretraining budget, for scale: 1.2M steps at batch 256, about 307M samples (from the user brief and the [README](https://github.com/yjhuangcd/rule-guided-music) "effective batch size of 256").

**Learning Jazz Pianist Style with Cross-Attention Conditioning (arXiv 2610.02918, Oct 2026)**
- Setup:
  - Base model: Aria medium, a 659M-parameter symbolic piano transformer, similar in size to Huang's DiT.
  - Data: PiJAMA-12, 779 songs (about 57 h) by 12 pianists, with 28–187 songs per artist.
  - Training: 15 epochs, AdamW, peak learning rate 5e-6, batch 32, fp16, about 18 h on one RTX 6000.
  - Conditioning: per-artist embeddings fed to gated cross-attention (gate initialised to 0.1) in the last 8 of 16 layers, adding 78M parameters (12%).
- Results:
  - Perplexity: pretrained 11.41, fine-tuned 6.96, fine-tuned + conditioning 6.82.
  - Style-classifier agreement of generations: pretrained 25%, plain fine-tune 37%, conditioned 70%.
  - An ablation with the cross-attention architecture but no conditioning signal tracked the plain fine-tune, so the gain comes from the conditioning signal, not the extra parameters.
- Imbalance and memorisation:
  - Per-artist agreement ranged from 96% to 29% and was not explained by data volume: an artist with 69 sequences reached 96%, while one with about twice as many reached 49%.
  - Errors concentrated on the most-represented pianist, which the authors suggest may be class-frequency bias.
  - Memorisation check: generations were less similar to training data than held-out real performances were.

  Source: [arXiv 2610.02918](https://arxiv.org/html/2610.02918v1)

**Small-dataset music LoRA practice (anecdotal, community tooling)**
- Stable Audio LoRAs: about 10K steps gives a usable LoRA that is "still varied ... not yet memorising". Recommended data is 30+ minutes of one coherent style — [dada-bots/underfit](https://github.com/dada-bots/underfit); [Pinokio page](https://beta.pinokio.co/posts/01kv14gjzsjjmf2t95j24k948p)
- Stability states a Stable Audio 3 LoRA is about 50–200 MB, loads on top of an unmodified base checkpoint, and needs a CUDA GPU to train — [Stability explainer](https://stability.ai/explainers/can-i-self-host-stable-audio-30-and-fine-tune-it-on-my-own-library)

**Image personalisation**
- DreamBooth (Ruiz et al., CVPR 2023): "just a few images of a subject", a unique identifier, and "a new autogenous class-specific prior preservation loss" — [arXiv 2208.12242](https://arxiv.org/abs/2208.12242). A secondary description gives 3–5 images and 100–200 generated class images for the prior set — [search snippet, arXiv 2606.06624](https://arxiv.org/pdf/2606.06624)
- StyleDrop: under 1% of parameters, a single style image — [arXiv 2306.00983](https://arxiv.org/abs/2306.00983)
- Custom Diffusion: K/V cross-attention only, about 4–5 images, optional real-image regularisation set — [diffusers docs](https://huggingface.co/docs/diffusers/training/custom_diffusion)

**Few-shot adaptation and forgetting** (these four come from search snippets; the papers were not read in full)
- DDPM-PA (Zhu et al., arXiv 2211.03264) was the first study of few-shot DDPM domain adaptation and uses pairwise-similarity regularisation — [arXiv 2211.03264](https://arxiv.org/abs/2211.03264v3)
- Uni-DAD: naive fine-tuning "easily leads to overfitting and diversity degradation in few-shot regimes (n≤10)" — [arXiv 2511.18281](https://arxiv.org/html/2511.18281v3)
- Diff-Tuning (arXiv 2406.00773, 2024) describes a "chain of forgetting": transfer keeps low-level denoising skills but forgets high-level domain-specific characteristics — [arXiv 2406.00773](https://arxiv.org/html/2406.00773v1)
- A study of open-world forgetting finds forgetting occurs even when adaptation uses only a handful of images — [arXiv 2410.14159](https://arxiv.org/pdf/2410.14159)

**Naive fine-tuning for new controls in symbolic music**
- MuseBarControl (arXiv 2407.04331, 2024): naive fine-tuning of a pretrained symbolic generator for new bar-level controls responds poorly to them. The authors add an auxiliary pre-training task and a counterfactual loss. Seen as a search snippet only — [arXiv 2407.04331](https://arxiv.org/pdf/2407.04331)

### Inferences
**Data available to this project**
- MAESTRO v3 (about 200 h) gives about 70K non-overlapping 10.24 s windows (200 × 3600 / 10.24).
- With OTHER ≈ 55%, the three named composers share about 31K windows, unevenly.
- That is thousands to tens of thousands of windows per class: orders of magnitude more than DreamBooth/StyleDrop few-shot settings, and comparable per class to DiffFit's smaller datasets.
- The binding constraint is therefore not window count but the number of distinct performances/pieces per composer. Windows from one performance are highly correlated. This is where overfitting ("memorising a few performances") arises.
- Remedy: split train/validation by piece, not by window, and monitor memorisation as the jazz paper did (nearest-neighbour similarity, generated vs held-out).

**Budget comparison.** An overnight Mac run (see Q4) is roughly 0.1–0.3M samples. That is about 2–5% of DiffFit's per-dataset budget and about 0.05–0.1% of Huang's pretraining. This favours:
- the low-capacity methods (label rows, DiffFit/BitFit), which DiffFit trains at a 10× higher learning rate (1e-3);
- warm-starting composer rows from the Maestro row, so no step is spent re-learning "classical piano".

**Forgetting defences that fit this setup**
1. Keep the OTHER windows in training under the Maestro label. This is real-data prior preservation, as in Custom Diffusion's regularisation set.
2. Keep 10% label dropout to the pretrained null row.
3. Prefer methods that leave base weights untouched (label rows, DiffFit-style deltas, LoRA). The original model can then always be recovered.
4. Avoid full fine-tuning at a high learning rate. If doing full fine-tuning, use the jazz paper's very low peak learning rate (5e-6) as a reference point.

Generating DreamBooth-style prior samples for Muscore/Pop on the Mac would be expensive: a 674M model with DDIM-50 plus VAE decode. It is also likely unnecessary if Muscore/Pop generation is not a project goal.

**Class imbalance (OTHER 55%).** The jazz paper's finding that errors cluster on the most-represented class suggests class-balanced sampling or loss re-weighting of composer windows. Also evaluate composer-classifier agreement per class, not just in aggregate.

### Gaps
- No published fine-tune of a diffusion model for composer conditioning on MAESTRO was found, nor any data-vs-accuracy curve for symbolic diffusion style learning.
- The "Composer Style-Specific Symbolic Music Generation using Vector Quantized Discrete Diffusion Models" paper was seen only as a ResearchGate listing. It appears to train from scratch, and its data and results were not verified — [ResearchGate](https://www.researchgate.net/publication/385548550_Composer_Style-Specific_Symbolic_Music_Generation_using_Vector_Quantized_Discrete_Diffusion_Models)
- Unknown which MAESTRO split Huang et al. trained on. If they used all of MAESTRO, the project's held-out pieces may have been seen in pretraining. This matters for any memorisation or "generalisation" claim.
- The DreamBooth primary abstract does not give the 3–5 image count or the 100–200 prior-image count. Those come from a secondary source.

## Q3. Keeping classifier-free guidance working after fine-tuning

### Takeaway
Keep training with the same 10% label dropout to the same pretrained null row, and never re-index it. Use one of these guidance forms:
- standard composer-vs-null guidance;
- composer-vs-Maestro guidance, which amplifies only what distinguishes a composer from generic MAESTRO;
- a two-term combination of the two.

Huang's code has a CFG quirk to check: the base `DiT.forward_with_cfg` guides only the first 3 latent channels.

### Cited Findings
- Label dropout in Huang's DiT: `token_drop` replaces labels with index `num_classes` with probability `dropout_prob` (default 0.1) during training. `force_drop_ids` lets the sampler request the null embedding explicitly — [dit.py](https://github.com/yjhuangcd/rule-guided-music/blob/master/guided_diffusion/dit.py)
- `DiT.forward_with_cfg` runs a batched conditional/unconditional pass and computes `uncond_eps + cfg_scale * (cond_eps - uncond_eps)`. It applies this to `model_out[:, :3]` only. The code comment says: "For exact reproducibility reasons, we apply classifier-free guidance on only three channels by default. The standard approach to cfg applies it to all channels." `DiTRotary` (the class behind `DiTRotary_XL_8`) does not define its own `forward_with_cfg`, so guidance is implemented by the caller — [dit.py](https://github.com/yjhuangcd/rule-guided-music/blob/master/guided_diffusion/dit.py)
- Huang's README describes only classifier guidance and SCG (stochastic control guidance) at sampling time. It does not document the label-dropout/CFG settings used in pretraining — [Huang et al. README](https://github.com/yjhuangcd/rule-guided-music)
- DiffFit evaluates its fine-tuned DiTs with CFG scale 1.5. That is, CFG keeps working after bias/embedding-only fine-tuning in which the null embedding is part of the trained label table — [DiffFit](https://ar5iv.labs.arxiv.org/html/2304.06648)

### Inferences
**Guidance options.** With ε(·) the model output and w the guidance weight:
1. Composer vs null: ε_null + w·(ε_comp − ε_null). This is standard. It amplifies "classical piano + composer" relative to the unconditional mix of MAESTRO/MuseScore/Pop.
2. Composer vs Maestro: ε_Maestro + w·(ε_comp − ε_Maestro). This amplifies only the composer-specific direction, so it is better for style strength at fixed "performance-ness". It needs the Maestro row to stay meaningful, which is one more reason to keep OTHER mapped to row 0.
3. Two-term: ε_null + w₁·(ε_Maestro − ε_null) + w₂·(ε_comp − ε_Maestro). Here w₁ controls realism/density and w₂ controls composer strength. It costs 3 forward passes per step.

These are standard compositional-guidance algebra. No source specific to this model was found that tests them.

**Separate composer embedding** (option (b) in Q1). Use two independent dropouts: dataset → dataset-null row, and composer → composer-null row (zero vector). Then (ε_{Maestro, comp} − ε_{Maestro, ∅comp}) cleanly isolates composer guidance.

**Pitfalls**
- Do not change `class_dropout_prob` to 0 during fine-tuning. The null row then never receives gradient while the shared weights drift, and CFG quality degrades. This is reasoned from how CFG works, not a measured result.
- Do not let the null index move when the table grows (see Q1).
- Check that the project's sampler guides all 4 latent channels. The upstream DiT guides only 3 "for reproducibility". For a 4-channel music latent, the 4th channel would be left unguided.
- Sparse or "unmelodious" output can also come from too low or too high a guidance scale. Sweep w (for example 1–5) on the fine-tuned model before concluding anything about the fine-tune.

### Gaps
- Huang's released checkpoint's actual CFG null-row quality and best guidance scale for unconditional vs Maestro sampling were not found in the paper or README excerpts read here.
- No source found that tests "guide against a parent class" (option 2) for DiT sub-class fine-tunes. The idea comes from composable/negative-prompt guidance practice, which I did not verify here.

## Q4. Feasibility of fine-tuning the 674M DiT on Apple Silicon MPS (memory, throughput, precision)

### Takeaway
Memory: full fine-tuning in float32 with AdamW plus EMA needs about 13.5 GB of static state plus about 1 GB of activations per sample at sequence length 256. That needs a 32 GB+ Mac, or gradient checkpointing and dropping EMA on smaller machines. Parameter-efficient options (label rows, DiffFit, LoRA) need about 3 GB of static state plus activations, which fits 16–24 GB with checkpointing. Throughput is unknown until measured. Compute arithmetic suggests on the order of 1–2 s per batch-8 step, so an overnight run gives roughly 15–40K steps (an estimate, not a benchmark). Community reports show diffusion-model LoRA training works on MPS in fp32, and that fp16 can NaN and bf16 support depends on the PyTorch version.

### Cited Findings
**Model and code**
- Model size is 674,008,018 parameters (computed locally). The adaLN linears (225.8M) act on the per-sample vector c, not per token — [dit.py](https://github.com/yjhuangcd/rule-guided-music/blob/master/guided_diffusion/dit.py)
- Huang's DiT code has no gradient-checkpointing hook in `dit.py`: a grep for "checkpoint" returned nothing. The training script's `use_fp16` defaults to False — [dit.py](https://github.com/yjhuangcd/rule-guided-music/blob/master/guided_diffusion/dit.py); [train_dit.py](https://github.com/yjhuangcd/rule-guided-music/blob/master/scripts/train_dit.py)

**Throughput and memory reports on Macs** (single-user reports, not controlled benchmarks)
- Qwen-Image LoRA (diffusers script) on an M3 Ultra (256 GB) in fp32: about 4.5 s/step on a 3-image smoke test and about 11 s/step on 237 images. fp16 produced NaN losses, so fp32 was required — [diffusers Discussion #13170](https://github.com/huggingface/diffusers/discussions/13170); [author blog](https://christinasouch.com/blog/qwen-image-lora-training-on-apple-silicon-it-works-and-heres-how)
- Anima LoRA on an M1 Max (64 GB): about 21 s/step. Torch 2.6.0 crashed on an MPS SDPA bug that was fixed in 2.7.1 — [lilting.ch report](https://lilting.ch/en/articles/anima-lora-training-mac-m1-max-mps)
- kohya_ss SD LoRA on an M1 Pro (16 GB): about 45 s/step at 512×512, batch 1. SDXL at 1024 ran out of MPS memory — [kohya_ss issue #1248](https://github.com/bmaltais/kohya_ss/issues/1248)
- FLUX.2-dev LoRA via ai-toolkit on MPS: out of memory on step 1 with about 155.7 GiB allocated. The reporter concluded gradient checkpointing plus quantisation are required — [ostris/ai-toolkit #871](https://github.com/ostris/ai-toolkit/issues/871)
- mflux-lora (MLX, not PyTorch) lists 32 GB unified memory minimum and 48 GB recommended for FLUX.2 LoRA, with q8 weights and gradient checkpointing — [mflux-lora PyPI](https://pypi.org/project/mflux-lora/0.1.0/)

**Precision support on MPS**
- Hugging Face transformers docs say Trainer auto-selects MPS and that bf16 and fp16 mixed precision work. They recommend `PYTORCH_ENABLE_MPS_FALLBACK=1` for ops not implemented on MPS — [HF transformers apple_silicon.md](https://github.com/huggingface/transformers/blob/main/docs/source/en/apple_silicon.md)
- On the other side, an older PyTorch issue reports "BFloat16 is not supported on MPS" on macOS 15.1.1 (Intel/AMD Macs) — [pytorch#141864](https://github.com/pytorch/pytorch/issues/141864)
- An unverified community guide claims bf16 on MPS can be up to 10× slower than fp16 — [kokoro-coreml guide](https://github.com/mattmireles/kokoro-coreml/blob/main/README/Guides/apple-silicon/pytorch-mps.md)
- PyTorch 2.15 (Hugging Face blog, 20 Oct 2026) adds FP8 (`float8_e4m3fn`) tensors and `scaled_mm` on MPS. It fixes MPS math SDPA batch/head broadcasting and reports memory and speed gains for inference workloads. It gives no training or bf16-autocast benchmarks — [HF blog: MPS in PyTorch 2.15](https://huggingface.co/blog/mps-pytorch-2-15)

**Size-matched reference point**
- A 659M symbolic transformer was fully fine-tuned (plus 78M new parameters) on 57 h of MIDI in about 18 h on one RTX 6000 in fp16 — [arXiv 2610.02918](https://arxiv.org/html/2610.02918v1)

### Inferences
**Memory estimate, float32, sequence length 256, hidden 1152, 28 blocks, 16 heads** (my arithmetic)
- Weights: 674M × 4 B = 2.70 GB.
- Full fine-tuning static state: weights 2.70 + gradients 2.70 + AdamW m and v 5.39 + EMA copy 2.70 = about 13.5 GB.
- Activations without checkpointing: about 35K floats per token per block (≈23·h for LN/qkv/MLP intermediates, plus about 2·heads·seq for attention scores and probabilities on the math SDPA path). That is about 139 KB/token/block, or about 1.0 GB per sample (× 256 tokens × 28 blocks). Batch 8 is about 8 GB.
- With per-block gradient checkpointing (wrap each `DiTBlock` in `torch.utils.checkpoint`), stored activations drop to about 33 MB per sample plus one block's recomputation, at about 30% extra compute.
- Totals:

  | Setup | Approximate peak |
  |---|---|
  | Full FT, batch 8, no checkpointing | 22 GB |
  | Full FT, checkpointing, no EMA | 11–12 GB |
  | PEFT (rows / DiffFit / LoRA r≤16), batch 8, no checkpointing | 11 GB |
  | PEFT, checkpointing | 3–4 GB |

- Pre-encoding all MAESTRO windows to latents once avoids keeping the VAE in memory during training. Each latent is 4×128×16 floats = 32 KB, so about 70K windows take about 2.3 GB.
- macOS limits how much unified memory the GPU may use. The exact default fraction and the `PYTORCH_MPS_HIGH_WATERMARK_RATIO` behaviour were not verified here.

**Compute estimate** (my arithmetic, assumptions stated)
- Per-token weight FLOPs come from the non-adaLN parameters (about 448M), so a forward pass is about 2 × 448M × 256 ≈ 230 GFLOP, plus about 8 GFLOP of attention.
- A full training step is about 3× forward, roughly 0.7 TFLOP per sample. Parameter-efficient methods skip most weight-gradient matmuls, roughly 0.5 TFLOP per sample; DiffFit itself measured 0.49× of full fine-tuning time on V100.
- If MPS sustains 3–8 TFLOPS fp32 on an M-series Pro/Max laptop (an assumption; measure it), then:
  - full fine-tuning batch 8: about 0.7–1.9 s/step, 1,900–5,000 steps/h;
  - over an 8 h night: about 15–40K steps, about 120–320K samples, about 2–4.5 epochs of MAESTRO windows.
- The image-model LoRA timings above (4.5–45 s/step) are not comparable. Those models are larger and run thousands of tokens per image; Huang's sequence is only 256 tokens.

**Practical recipe for a Mac**
- Use float32 for the master weights and optimiser state. Try `torch.autocast("mps", dtype=torch.bfloat16)` only after an A/B check of loss and speed: fp16 NaNs were reported for diffusion LoRA on MPS, and bf16 support and speed vary by PyTorch version.
- Use PyTorch ≥ 2.7.1 (MPS SDPA crash fix).
- Benchmark 20–50 steps before committing to an overnight run.
- The project already measured its own 7.45M model throughput at batch 8. Scaling by FLOPs (about 90× more parameters) gives a first-order sanity check.

### Gaps
- I found no published benchmark of DiT-XL-size training (sequence about 256) on any M-series Mac, and no Apple fp32/bf16 matmul TFLOPS figures for M-series GPUs from a primary source. The 3–8 TFLOPS range above is an unsourced assumption.
- No authoritative, version-specific statement found on bf16 autocast training stability and speed on MPS for PyTorch 2.9–2.15. The available sources conflict.
- MLX-based DiT training (mflux-style) would need porting Huang's model. I found no step-time numbers for MLX diffusion LoRA training.

## Q5. Symbolic- or audio-music works that fine-tuned a pretrained generator for composer/style/genre conditioning

### Takeaway
There is little direct precedent for fine-tuning a pretrained symbolic diffusion model for composer conditioning. The closest results are:
- an Oct 2026 jazz-pianist-style fine-tune of a 659M symbolic transformer, where conditioning (not just fine-tuning) roughly doubled style fidelity;
- audio-diffusion control adapters (Music ControlNet, MuseControlLite, LiLAC);
- community LoRA fine-tunes of Stable Audio for single styles.

Huang's own code hints at "composer clusters" but releases no such model.

### Cited Findings
- Jazz pianist style (arXiv 2610.02918, 2 Oct 2026): fine-tuning a pretrained 659M Aria model with per-pianist embeddings via gated cross-attention. Style agreement rose from 25% (pretrained) to 37% (fine-tuned, unconditioned) to 70% (conditioned). Fine-tuning alone captured most of the perplexity gain. Full details are in Q2 — [arXiv 2610.02918](https://arxiv.org/html/2610.02918v1)
- Music ControlNet (TASLP 2024) fine-tunes a pretrained audio-spectrogram diffusion model with a ControlNet-style adaptor for time-varying melody, dynamics and rhythm controls — [arXiv 2311.07069](https://arxiv.org/pdf/2311.07069)
- MuseControlLite fine-tunes the Stable Audio Open DiT with 85M trainable parameters, against 572M for ControlNet — [arXiv 2506.18729](https://arxiv.org/html/2506.18729v2)
- LiLAC (ISMIR 2025) is a lightweight latent ControlNet that reduces parameters while matching ControlNet's audio quality and adherence — [arXiv 2506.11476](https://arxiv.org/html/2506.11476v1)
- Time-varying textual inversion for music style transfer (Li et al., AAAI 2024): a learned-embedding approach on a pretrained diffusion model, with qualitative results only — [arXiv 2402.13763](https://arxiv.org/abs/2402.13763)
- Stable Audio LoRA tooling: community trainers fine-tune Stable Audio Open and Stable Audio 3 per style (about 10K steps, 30+ min of audio; anecdotal), and the LoRA loads on top of the frozen base — [dada-bots/underfit](https://github.com/dada-bots/underfit); [Stability explainer](https://stability.ai/explainers/can-i-self-host-stable-audio-30-and-fine-tune-it-on-my-own-library)
- MuseBarControl (2024): naive fine-tuning of a pretrained symbolic model fails to respond well to new fine-grained controls, so it adds an auxiliary task and a counterfactual loss. Seen as a snippet only — [arXiv 2407.04331](https://arxiv.org/pdf/2407.04331)
- Huang et al.'s DiT constructor defaults to `num_classes=9  # cluster composers into 9 groups`. This suggests composer-cluster conditioning was at least set up by the original authors, but the paper and repo release no such checkpoint or results — [dit.py](https://github.com/yjhuangcd/rule-guided-music/blob/master/guided_diffusion/dit.py)
- Huang et al.'s own follow-up for symbolic diffusion guidance ("Efficient Fine-Grained Guidance for Diffusion-Based Symbolic Music Generation", arXiv 2410.08435) was surfaced by search but not read. Its relevance to composer conditioning is unverified — [arXiv 2410.08435](https://arxiv.org/html/2410.08435)

### Inferences
- The jazz paper is the most transferable result: similar model size, similar task (artist identity from symbolic piano), small data. It implies three things for this project:
  1. Some fine-tuning on MAESTRO itself is valuable even before conditioning.
  2. An explicit composer signal is what delivers measurable style fidelity.
  3. A held-out composer classifier is the right evaluation metric, reported per class because of imbalance.
- For a 4-class label on an AdaLN DiT, the audio-control literature suggests heavy branches (ControlNet) are unnecessary. Those target dense, time-varying controls, while a global class label maps naturally onto the existing c-pathway (label rows, a composer embedding, DiffFit-style deltas).

**Suggested staged plan (reasoned, not sourced)**
1. Embeddings-only. Composer rows copied from Maestro; OTHER = Maestro row; 10% dropout to the original null row; learning rate about 1e-3; a few hours. Evaluate with a composer classifier and with Maestro/null samples to check that nothing degraded.
2. If style is weak: DiffFit-style (biases + rows + γ, learning rate about 1e-3), or LoRA r=8–16 on attention/MLP and optionally adaLN, overnight with checkpointing.
3. Full fine-tuning (learning rate ≤ 1e-5, low weight decay, OTHER data kept in) only on a 32 GB+ machine and if stages 1–2 fail.

### Gaps
- No ISMIR/ICASSP paper found (as of Dec 2026) that fine-tunes a pretrained symbolic-music latent diffusion model (Huang's or similar, e.g. Polyffusion) for composer or genre conditioning and reports style-classification results.
- No reports found of anyone fine-tuning Huang et al.'s `ema_0.9999_1200000.pt` for any new conditioning.
- The audio works condition on dense controls or text, not class labels, so their parameter and data budgets transfer only loosely.
