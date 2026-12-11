# Pretrained symbolic-music (MIDI) models for composer-conditioned piano generation on MAESTRO

Research date: 2026-12-11. Scope: pretrained symbolic models other than Huang et al.'s rule-guided diffusion model (that one is included only for comparison). All facts below come from the cited primary pages; anything not confirmed is under Gaps.

## 1. Which candidate models exist, and what are their size, data, representation, licence, weights and fine-tuning code?

### Takeaway
EleutherAI's **Aria** (about 650M parameters, Apache-2.0 weights, trained on about 60k h of transcribed expressive solo piano, MLX port for Apple Silicon) fits a MAESTRO performance-MIDI project best. It is also the only candidate with a published, working recipe for identity-style conditioning (gated cross-attention, ISMIR 2026). **NotaGen/NotaGen-X** is the only model with composer prompts out of the box, but it generates ABC **scores**, not performances. The other candidates are multi-instrument, older, CUDA-only, non-commercial, or text-prompted. None of them gives composer control on piano performance MIDI without fine-tuning.

### Cited Findings

**Comparison table** (each row is sourced in the bullets below; "?" = not verified)

| Model (year) | Params | Pretraining data | Representation | Licence (weights) | Weights / FT code | Composer/style control out of the box |
|---|---|---|---|---|---|---|
| Aria medium (EleutherAI, ISMIR 2025) | ~650M (paper); "0.7B" on HF | ~60k h transcribed solo piano (Aria-MIDI pruned, 820,944 files) | Performance MIDI: 10 ms onsets/durations, 12 velocity bins, pedal folded into durations | Apache-2.0 | Yes (HF: base, gen, embedding); training code in repo | None (only an end token `<D>`) |
| Moonbeam (QMUL, 2025) | 309M / 839M | 81.6K h, 18B tokens, multi-instrument MIDI | Custom "domain-knowledge" tokenization, absolute + relative attributes | Apache-2.0 | Yes (HF pretrained); LoRA FT recipes in repo | Metadata/chord conditioning via FT branch; none pretrained |
| Anticipatory Music Transformer (Stanford CRFM, 2023) | medium 360M (others ?) | Lakh MIDI (multi-instrument) | Arrival-time event tokens | Apache-2.0 | Yes (HF); training via Levanter, not in repo | Infilling/accompaniment controls only |
| NotaGen / NotaGen-X (IJCAI 2025) | 110M / 244M / 516M | 1.6M ABC pieces pretrain; ~9K classical FT | ABC notation (score) | MIT | Yes; FT code in `finetune/` | Yes: "period-composer-instrumentation" prompts, 152 composers |
| MIDI-GPT (Metacreation, 2025) | ? | GigaMIDI | Bar-based multitrack; `expressive_medium` adds velocity/microtiming | Non-commercial research licence | Yes (HF); training code included | Genre, density, polyphony, key, etc. (no composer) |
| SkyTNT midi-model tv2o-medium | ~0.2B | Los Angeles MIDI, Monster MIDI, SymphonyNet | MIDI event tokens (MIDITokenizerV2) | Apache-2.0 | Yes; `train.py` | ? (not documented on pages read) |
| Magenta Music Transformer / Piano Transformer (2018–19) | ? | Piano recordings transcribed with Onsets and Frames | Performance events | ? | TF checkpoints via Colab/GCS | Unconditional + melody-conditioned only |
| text2midi (AAAI 2025) | ? (18-layer, 768-d decoder + FLAN-T5 encoder) | SymphonyNet pretrain, MidiCaps 168k captions | REMI-like (`vocab_remi.pkl`) | Apache-2.0 | Yes; `accelerate launch train.py` | Text captions (key, tempo, style, mood; no composer) |
| MIDI-LLM (NeurIPS 2025 workshop) | Llama 3.2 1B + MIDI vocab | MidiCaps text + MIDI (LMD) | AMT/anticipation tokens | ? | Weights yes; training code not released | Text prompts |
| Huang et al. rule-guided DiT (ICML 2024) | DiTRotary_XL_8 (~674M per team; not on repo page) | MAESTRO, Muscore, Pop (3 classes) | Piano roll, fs=100, 10.24 s excerpts, KL-VAE latents 128x16 | MIT | Yes (HF `yjhuangcd/rule-guided-music`) | 3-class label conditioning + rule guidance |

**Aria (EleutherAI)**
- "Aria is a pretrained autoregressive generative model for symbolic music, based on the LLaMA 3.2 (1B) architecture"; checkpoints `aria-medium-base`, `aria-medium-gen` (fine-tuned "to improve generative quality") and `aria-medium-embedding` (SimCSE-style contrastive), plus a demo checkpoint that adds sustain-pedal control — [EleutherAI/aria GitHub](https://github.com/EleutherAI/aria)
- Trained on "~60k hours of MIDI transcriptions of expressive solo-piano recordings"; "We provide optimized model implementations for PyTorch (CUDA) and MLX (Apple Silicon)"; "Our models and MIDI tooling are released under the Apache-2.0 license"; "Aria performs best when continuing existing piano MIDI files"; not instruction-tuned or RLHF'd; "may memorize or closely reproduce" popular classical pieces — [EleutherAI/aria GitHub](https://github.com/EleutherAI/aria)
- Paper: "approximately 650 million parameters" (LLaMA 3.2 1B config with hidden size reduced from 2048 to 1536); 8192-token sequence length; tokenizer uses 10 ms onset/duration resolution, 12 velocity bins, 13 instrument classes, absolute onsets within 5000 ms segments marked by `<T>`, sustain pedal folded into note durations, key/tempo/time-signature metadata discarded — [Bradshaw et al., arXiv 2506.23869 (ISMIR 2025)](https://arxiv.org/html/2506.23869v1)
- Pretraining: 820,944 files / 60,473 h of solo piano; "pretrained for 9 days on 8 H100 GPUs"; the generative fine-tune is a single epoch on higher-quality data with a `<D>` ending token — [arXiv 2506.23869](https://arxiv.org/html/2506.23869v1)
- HF model card: "0.7B params", F32 tensors, Apache-2.0, loaded with `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)` plus `ariautils`; no mention of MAESTRO, MPS or genre/composer tokens — [loubb/aria-medium-base on HF](https://huggingface.co/loubb/aria-medium-base)
- Parameter count differs between sources: ~650M ([Aria paper](https://arxiv.org/html/2506.23869v1)), 659M with "16 layers, d=1536" ([Edwards et al., arXiv 2610.02918](https://arxiv.org/pdf/2610.02918)), 632M ([MAJEPPA, arXiv 2608.11026](https://arxiv.org/pdf/2608.11026), via search snippet), "0.7B" ([HF card](https://huggingface.co/loubb/aria-medium-base))

**Aria-MIDI dataset**
- 1,186,253 MIDI files, ~100,629 h of transcribed solo piano; licence CC-BY-NC-SA 4.0; metadata "including genre, composer, performer, as well as compositional identifiers", which "may vary in accuracy"; subsets: Pruned 820,944 (pretraining), Deduped 371,053 (generative modelling), Unique 32,522 — [loubb/aria-midi on HF](https://huggingface.co/datasets/loubb/aria-midi)
- Paper "Aria-MIDI: A Dataset of Piano MIDI Files for Symbolic Music Modeling", arXiv 2504.15071 (Apr 2025), cited as ICLR 2025 — [HF dataset card](https://huggingface.co/datasets/loubb/aria-midi)

**Moonbeam**
- Guo & Dixon (QMUL), arXiv 2505.15559 (May 2025): pretrained on "81.6K hours of music and 18 billion tokens"; small ~309M and medium ~839M parameters; "a novel attention mechanism" for absolute and relative musical attributes — [arXiv 2505.15559](https://arxiv.org/html/2505.15559v1). The project page says 85k hours — [Moonbeam project page](https://aim-qmul.github.io/moonbeam-midi-foundation-model)
- Repo: Apache-2.0; pretrained checkpoint on HF (`guozixunnicolas/moonbeam-midi-foundation-model`); downstream checkpoints (ATEPP-Bach unconditional, Commu conditional) are still "TODO"; all fine-tuning recipes use LoRA (`--use_peft True --peft_method lora`); conditional-generation fine-tuning with `--if_add_metadata_in_transformer`; examples use `torchrun`, DDP, bf16 — [Moonbeam GitHub](https://github.com/guozixunnicolas/Moonbeam-MIDI-Foundation-Model)

**Anticipatory Music Transformer (AMT)**
- Thickstun, Hall, Donahue, Liang, arXiv 2306.08620 (2023); Apache-2.0; the repo "does _not_ contain code for training these models" (training is via Levanter); supports continuation, accompaniment, infilling; no style/composer conditioning — [jthickstun/anticipation GitHub](https://github.com/jthickstun/anticipation)
- `music-medium-800k`: "Medium (360M parameter) Transformer" trained for 800k steps on "arrival-time encoded music from the Lakh MIDI dataset"; Apache-2.0 — [stanford-crfm/music-medium-800k on HF](https://huggingface.co/stanford-crfm/music-medium-800k)

**NotaGen / NotaGen-X**
- Sizes: small 110M, medium 244M, large 516M (patch-level + character-level decoders); NotaGen-X is an improved large model (extra post-training stage, key augmentation removed, extra RL rounds); MIT licence; fine-tuning code in `finetune/`; the pretrained weights "cannot be used for conditional generation based on 'period-composer-instrumentation'"; NotaGen-large needs "at least 24GB of GPU memory" for training and inference; the local NotaGen-X Gradio demo "may require 8GB of GPU memory" — [ElectricAlexis/NotaGen GitHub](https://github.com/ElectricAlexis/NotaGen)
- Paper: pretrained on "1.6M pieces of music in ABC notation", fine-tuned on ~9K (8,948) classical sheets; "The official names of a total of 152 composers"; periods Baroque/Classical/Romantic (Beethoven under Classical, Chopin under Romantic, Schubert under Romantic in the RL prompt table); instrumentation includes "Keyboard"; prompt example "Baroque-Bach, Johann Sebastian-Keyboard"; pretrained on 8 NVIDIA H800; CLaMP 2 score rose from 0.570 to 0.730 over three CLaMP-DPO iterations; output is ABC score — [NotaGen arXiv 2502.18008](https://arxiv.org/html/2502.18008)
- Published at IJCAI 2025 (AI, Arts & Creativity track, pp. 10207–10215, DOI 10.24963/ijcai.2025/1134) — [IJCAI 2025 proceedings](https://www.ijcai.org/proceedings/2025/1134)

**MIDI-GPT (Metacreation Lab, Ens & Pasquier line; successor of MMM)**
- GPT-2-style multitrack model with bar infilling and attribute controls; models `yellow_medium`, `yellow_small`, `prism_medium`, `expressive_medium` on HF `Metacreation/MIDI-GPT`; trained on GigaMIDI; `prism` adds genre, key, pitch range and similar controls; `expressive_medium` adds delta tokens for microtiming and velocity controls; code MIT but weights under the "Metacreation Non-Commercial Research License"; PyTorch Lightning training code included; server supports `cuda`, `mps` or CPU; macOS arm64 wheels exist; paper arXiv 2501.17011 (2025) — [Metacreation-Lab/MIDI-GPT GitHub](https://github.com/Metacreation-Lab/MIDI-GPT)

**SkyTNT midi-model**
- `midi-model-tv2o-medium`: ~0.2B parameters, Apache-2.0, trained on Los Angeles MIDI, Monster MIDI and SymphonyNet datasets; max length 2048 then 4096; ONNX exports included; 4 adapters and 1 fine-tune listed in its HF model tree — [skytnt/midi-model-tv2o-medium on HF](https://huggingface.co/skytnt/midi-model-tv2o-medium)
- Repo: "Midi event transformer for symbolic music generation", Apache-2.0, `python train.py`, MIDITokenizerV2 since v1.3; no LoRA or fine-tuning docs on the README — [SkyTNT/midi-model GitHub](https://github.com/SkyTNT/midi-model)

**Magenta Music Transformer / Piano Transformer**
- Magenta released unconditional and melody-conditioned Transformer checkpoints in a Colab notebook ("Generating Piano Music with Transformer"), trained on piano recordings transcribed with Onsets and Frames — [Magenta Piano Transformer blog](https://magenta.tensorflow.org/piano-transformer); [Magenta Colab list](https://magenta.tensorflow.org/demos/colab)
- A widely copied checkpoint path is `gs://magentadata/models/music_transformer/checkpoints/unconditional_model_16.ckpt` — [community port](https://github.com/Elvenson/piano_transformer)

**text2midi**
- AMAAI Lab; AAAI 2025 (arXiv 2412.16526, Dec 2024); FLAN-T5 text encoder + autoregressive decoder; SymphonyNet semi-supervised pretraining, then MidiCaps (168k captioned MIDI); captions describe "key, tempo, style, and mood" (no composer); Apache-2.0; inference on CUDA, **MPS** (requirements-mac.txt) or CPU; training via `accelerate launch train.py` — [amaai-lab/text2midi on HF](https://huggingface.co/amaai-lab/text2midi)

**MIDI-LLM**
- Wu, Kim, Huang, arXiv 2511.03942 (Nov 2025), NeurIPS 2025 workshop poster; extends Llama 3.2 1B's vocabulary with Anticipatory-Music-Transformer MIDI tokens; reports beating Text2midi on text control and quality — [arXiv 2511.03942](https://arxiv.org/abs/2511.03942v1); [NeurIPS 2025 page](https://neurips.cc/virtual/2025/123799)
- Checkpoint `slseanwu/MIDI-LLM_Llama-3.2-1B`; "A GPU with 16GB+ VRAM and CUDA 12.x is recommended"; full training pipeline not released ("we will consider releasing" it) — [slSeanWU/MIDI-LLM GitHub](https://github.com/slSeanWU/MIDI-LLM)

**Huang et al. rule-guided diffusion (comparison baseline)**
- "Symbolic Music Generation with Non-Differentiable Rule Guided Diffusion", ICML 2024 Oral, arXiv 2402.14285, MIT; backbone `DiTRotary_XL_8` ("a DiT XL model with 1D patch_size=8 (seq_len=256)"); KL-VAE `kl/f8-all-onset`, 4 latent channels; latent 128x16 per 10.24 s; piano roll at fs=100; three training classes, **Maestro (label 0)**, Muscore (1), Pop (2), with `class_cond` defaulting to True; rule guidance for pitch histogram, note density and chord progression; trained with 8 GPUs — [yjhuangcd/rule-guided-music GitHub](https://github.com/yjhuangcd/rule-guided-music)

**2025–2026 additions found**
- "Generating Piano Music with Transformers: A Comparative Study of Scale, Data, and Metrics" (NeurIPS 2025 AI for Music workshop; v2 Jan 2026): Mistral-style 62M/155M/439M/950M models, REMI + BPE (30K vocabulary), context 1024; code at github.com/kaanozaltan/piano-transformer; weight release not stated — [arXiv 2511.07268v2](https://arxiv.org/html/2511.07268v2)
- PianoCoRe (arXiv 2605.06627, May 2026) is a dataset, not a generative model: 250,046 performances of 5,625 pieces by 483 composers, 21,763 h — [PianoCoRe arXiv](https://arxiv.org/html/2605.06627v1) (via search snippet)
- No official 2026 EleutherAI/Aria model release was found; 2026 work builds on Aria-medium, e.g. MAJEPPA (Aug 2026) and Edwards et al. (Oct 2026) — [MAJEPPA arXiv 2608.11026](https://arxiv.org/pdf/2608.11026); [arXiv 2610.02918](https://arxiv.org/pdf/2610.02918)

### Inferences
- Older work that newer releases have overtaken: Magenta Music Transformer (2018–19; TF/tensor2tensor, unconditional or melody only) has been superseded for piano-performance generation by Aria. AMT (2023) lost clearly to Aria in Aria's listening test (see Q2). The original NotaGen paper checkpoints have been superseded by NotaGen-X, per the authors' README.
- Approximate checkpoint sizes, inferred from parameter count × bytes per parameter: Aria F32 ~2.6–2.8 GB; Moonbeam-839M ~3.4 GB in fp32 (~1.7 GB in bf16); NotaGen-X 516M ~2 GB in fp32; MIDI-LLM ~2.5 GB in bf16; SkyTNT ~0.4 GB in bf16. All fit the "few GB" download budget.
- Huang's DiT already has a class-label embedding, and MAESTRO is one of its classes. The least disruptive change to the current pipeline is therefore to extend that label embedding from 3 to 4–6 entries (Schubert, Beethoven, Chopin, OTHER) and fine-tune with classifier-free-guidance-style label dropout. This is an alternative to switching model family.

### Gaps
- AMT small/large parameter counts and whether AMT models velocity: not confirmed on the pages read. The HF card only gives medium = 360M.
- MIDI-GPT parameter counts and venue (the AAAI 2025 claim) were not confirmed. The repo cites only arXiv 2501.17011.
- SkyTNT tokenizer details (velocity, time resolution) and UI controls (instrument, BPM, key) are not documented on the README or HF card.
- MIDI-LLM weight licence (presumably the Llama 3.2 Community License) was not confirmed. LICENSE.md text was not readable.
- Magenta Piano Transformer: licence, parameter count and whether the Colab/GCS checkpoints still work in late 2026 were not verified.
- Huang DiT parameter count (~674M) comes from the team's brief and is not stated on the repo page.
- The full Composer Vector paper (which base models it steers) was not readable. See Q4.
- No GigaMIDI-specific generative model other than MIDI-GPT was found.

## 2. Which models were trained on MAESTRO or classical piano, and which model expressive performance vs quantized scores?

### Takeaway
Aria is the only candidate pretrained purely on expressive **solo-piano performance** MIDI (10 ms timing, velocity, pedal via durations), and in human listening tests it was not significantly different from ground truth. Huang's DiT includes MAESTRO directly. Moonbeam and a 2025 study have been fine-tuned on MAESTRO. NotaGen and text2midi produce score or quantized output. AMT, SkyTNT, MIDI-LLM and text2midi are trained on multi-instrument Lakh-style corpora.

### Cited Findings
- Aria pretraining is 60,473 h of transcribed solo piano. The tokenizer keeps 10 ms timing and 12 velocity bins and folds the sustain pedal into durations. MAESTRO appears only in related work, so the paper does not say whether it was held out — [Aria paper](https://arxiv.org/html/2506.23869v1)
- Aria human evaluation (46 participants, 45 s continuations of 15 s prompts): beat AMT (38 wins / 0 ties / 6 losses, p = 9.43e-7) and MusicGen (49/1/0); no significant difference vs Suno 3.5 (p = 0.749) or ground truth (p = 0.860) — [Aria paper](https://arxiv.org/html/2506.23869v1)
- A later demo paper reports that pretrained Aria lacked explicit sustain-pedal tokens, so its authors post-trained it with pedal-on/off tokens — [The Ghost in the Keys, arXiv 2511.01663](https://arxiv.org/pdf/2511.01663) (via search snippet; the official repo also ships a pedal-control demo checkpoint, [EleutherAI/aria](https://github.com/EleutherAI/aria))
- Huang's DiT trains on MAESTRO (classical performance), Muscore (classical sheet music) and Pop as three labelled classes — [rule-guided-music GitHub](https://github.com/yjhuangcd/rule-guided-music)
- In the 2025 comparative study, Moonbeam-839M was fine-tuned on MAESTRO (context 512, 150 epochs) and scored a mean subjective rating of 2.91, vs 3.22 for the authors' 439M REMI model and 3.17 for their 950M. Pretraining on Aria-MIDI then fine-tuning on MAESTRO beat MAESTRO-only training (155M: 2.85 from scratch → 3.09 partial FT → 3.25 full FT); "Full fine-tuning achieves the best overall performance." The study uses REMI (beat-quantized) tokens — [arXiv 2511.07268v2](https://arxiv.org/html/2511.07268v2)
- NotaGen outputs "symbolic sheet music in ABC notation", i.e. scores, not performances — [NotaGen paper](https://arxiv.org/html/2502.18008)
- AMT was trained on Lakh MIDI — [HF card](https://huggingface.co/stanford-crfm/music-medium-800k). SkyTNT was trained on Los Angeles/Monster/SymphonyNet MIDI — [HF card](https://huggingface.co/skytnt/midi-model-tv2o-medium). text2midi was trained on SymphonyNet + MidiCaps — [HF card](https://huggingface.co/amaai-lab/text2midi). MIDI-LLM was trained on MidiCaps/LMD — [GitHub](https://github.com/slSeanWU/MIDI-LLM)
- Magenta's Piano Transformer was trained on piano recordings transcribed with Onsets and Frames, i.e. performance MIDI — [Magenta blog](https://magenta.tensorflow.org/piano-transformer)
- MIDI-GPT `expressive_medium` encodes sub-grid timing (delta tokens) and velocity. The other MIDI-GPT models are not described as expressive — [MIDI-GPT GitHub](https://github.com/Metacreation-Lab/MIDI-GPT)
- MAESTRO v3.0.0: 1,276 performances, 198.7 h, CC BY-NC-SA 4.0, with a `canonical_composer` metadata field — [MAESTRO dataset page](https://magenta.tensorflow.org/datasets/maestro)

### Inferences
- Aria's 10 ms timing / velocity / pedal-in-duration representation matches MAESTRO's expressive performance MIDI almost directly. Fine-tuning would mainly add the composer signal, with no representation mismatch to fix.
- Moonbeam fine-tuned on MAESTRO was rated below smaller REMI models in one study. That is weak evidence that it is a worse starting point than Aria for classical piano.
- Any NotaGen output converted to MIDI will be deadpan (score-timed, no expressive velocity or pedal). If evaluation compares against MAESTRO performances, metrics such as velocity/IOI distributions or FAD on rendered audio will penalise it for domain mismatch, not musical quality.

### Gaps
- Whether MAESTRO recordings overlap with Aria-MIDI (risk of memorisation or test leakage) was not stated on the pages read.
- Moonbeam's pretraining corpus composition (share of classical piano) and whether its tokenization keeps velocity were not verified.

## 3. Which models already support composer or style conditioning, and could the project evaluate them zero-shot?

### Takeaway
Only NotaGen/NotaGen-X conditions on composer out of the box (152 composers, including Beethoven, Chopin and Schubert, with a "Keyboard" instrumentation), but as scores. Aria has no composer tokens, although Aria-MIDI carries composer metadata. Text/genre-controlled models (text2midi, MIDI-LLM, MIDI-GPT prism) have no composer field. A zero-shot baseline is feasible with NotaGen-X (scores) and with prompt-continuation from Aria (style via a composer-specific MIDI prompt), each with clear caveats.

### Cited Findings
- NotaGen's fine-tuned/RL checkpoints condition on "period-composer-instrumentation" prompts covering 152 composers. Beethoven (Classical), Chopin and Schubert (Romantic) appear in the period tables, and "Keyboard" covers "piano and organ works" — [NotaGen paper](https://arxiv.org/html/2502.18008). The pretrained-only weights do not support this prompt conditioning — [NotaGen GitHub](https://github.com/ElectricAlexis/NotaGen)
- Aria has no genre, composer or style tokens; metadata is discarded and the only control token is `<D>` — [Aria paper](https://arxiv.org/html/2506.23869v1). The class labels in its `metadata.json` are for evaluation only — [EleutherAI/aria](https://github.com/EleutherAI/aria)
- Aria's fine-tuned model reaches 96.30% accuracy on a 10-class composer benchmark derived from Aria-MIDI metadata (plus Genre 93.20, Form 87.53, Musical Period 86.50) — [Aria paper](https://arxiv.org/html/2506.23869v1)
- Aria-MIDI metadata includes genre, composer and performer — [Aria-MIDI HF](https://huggingface.co/datasets/loubb/aria-midi)
- text2midi captions cover key, tempo, style and mood; composer is not mentioned — [text2midi HF](https://huggingface.co/amaai-lab/text2midi)
- MIDI-GPT `prism`/`expressive` controls include genre, key, density and polyphony, but not composer — [MIDI-GPT GitHub](https://github.com/Metacreation-Lab/MIDI-GPT)
- Huang's DiT supports 3-class label conditioning (Maestro / Muscore / Pop) and rule guidance, not composer — [rule-guided-music GitHub](https://github.com/yjhuangcd/rule-guided-music)
- MuseNet (OpenAI, not open weights) "demonstrated composer-level conditioning by prepending genre, composer, and instrumentation tokens to the input sequence" — as summarised in [Edwards et al., arXiv 2610.02918](https://arxiv.org/pdf/2610.02918)
- Pretrained Aria's unconditioned continuations "collapse toward the corpus prior, not the true artist": 25% classifier agreement with the prompt's pianist, vs 70% for the cross-attention-conditioned model — [Edwards et al., arXiv 2610.02918](https://arxiv.org/pdf/2610.02918)

### Inferences
- Zero-shot baseline options for the report:
  - NotaGen-X with prompts like "Romantic-Chopin, Frederic-Keyboard", "Classical-Beethoven, Ludwig van-Keyboard" and "Romantic-Schubert, Franz-Keyboard" (exact name strings should be checked against the repo's prompt list), rendered ABC→MIDI. This measures composer control in the score domain.
  - Aria-gen continuation from a short composer-specific MAESTRO prompt. This measures prompt-based style persistence, which the Edwards results suggest decays toward the corpus prior.
- Neither baseline gives "pick a composer label, get a performance". That still needs fine-tuning.

### Gaps
- NotaGen's exact composer-name strings for Chopin, Beethoven and Schubert in the "Keyboard" category (whether all three have keyboard training data) were not verified.
- No published zero-shot evaluation of NotaGen composer accuracy specifically on Chopin, Beethoven or Schubert piano works was found.

## 4. Fine-tuning recipes for adding composer conditioning to a pretrained autoregressive MIDI transformer, and reported results

### Takeaway
The most directly relevant result is Edwards, Maezawa & Dixon (ISMIR 2026). They fine-tuned **Aria-medium** with gated cross-attention over learned per-artist embeddings, using ~57 h of data, 15 epochs and ~18 h on one RTX 6000. Classifier-measured style agreement rose from 37% (fine-tuned, no conditioning) to 70%, while perplexity barely changed. Prepended control tokens (MuseNet style) are the simplest recipe but reportedly lose influence as generation proceeds. Evaluation needs a composer classifier on the outputs, because perplexity does not detect conditioning quality.

### Cited Findings

**Gated cross-attention on Aria (Edwards, Maezawa, Dixon, ISMIR 2026, arXiv 2610.02918, Oct 2026)** — all from [arXiv 2610.02918](https://arxiv.org/pdf/2610.02918)
- Data: PiJAMA-12 subset, 779 songs (~57 h), 12 pianists. Tokenized with Aria's `AbsTokenizer` (three tokens per note: pitch-velocity, onset, duration) into 4096-token sequences (~1,200 notes): 1,383 train / 175 val / 177 test sequences.
- Architecture: "Starting from the pretrained Aria medium model, we insert a gated cross-attention layer after the self-attention block in the last 8 of 16 transformer layers". Keys and values come from a learned artist embedding E ∈ R^(4×d). The update is x' = x + g·CrossAttn(x, E), with gate g initialised to 0.1 (Flamingo-style). This adds 78M parameters to the 659M base (12%). Dropout p=0.3 is applied to the artist context.
- Training: full model + adapter, 15 epochs, AdamW (weight decay 0.02), 0.5-epoch warmup, effective batch 32, peak LR 5e-6, fp16, "on a single NVIDIA RTX 6000 GPU in approximately 18 hours".
- Results: test perplexity 11.41 (pretrained Aria), 6.96 (fine-tuned, no cross-attention), 6.82 (cross-attention). Mean sliding-window classifier agreement: 25%, 37% and 70%. An ablation with the conditioning zeroed tracks the no-cross-attention baseline. A classifier trained only on generated continuations reaches 87.1% chunk-level / 95.0% song-level accuracy on real performances. Per-artist agreement ranges from 96% to 29%.
- Motivation for cross-attention over prefix tokens: "Unlike prompt-based conditioning, which loses influence as generation advances beyond the initial context [21], cross-attention provides a persistent channel that does not decay with sequence length." Also: "standard likelihood metrics are nearly blind to conditioning quality".
- The authors' Aria-based pianist classifier (full fine-tune, LR 1e-5, batch 16, 15 epochs) reaches 96.9% track-level accuracy on the 20-class Deep Pianist Identification benchmark, vs 94.4% for a ResNet-50.

**Composer + genre cross-attention trained from MAESTRO (DAFx 2026 demo, Lyu, Cruz, Wagner, Cella)** — from [DAFx26 demo paper](https://dafx.de/paper-archive/2026/papers/DAFx26_demo_64.pdf)
- Decoder-only Transformer, 24 layers, d_model=768. Composer and genre IDs each map to 128-d embeddings, which are concatenated and passed through a 2-layer GELU MLP into a 768-d memory vector used by cross-attention in every layer.
- Anticipatory/MIDI-LLM-style note tuples (time, duration, pitch, velocity) at 100 ticks/s, plus pedal and beat tokens.
- Pretrained on MAESTRO for 10 epochs (batch 32 per GPU on 8 GPUs), then fine-tuned on ASAP (1,067 performances, 236 pieces, 15 composers) for 50–62 epochs. Augmentation: ±3 semitones, time stretch 0.8–1.2, velocity ×0.9–1.1 (~16× rows).
- Best mean FAD (VGGish, FluidSynth-rendered): Note+Vel+Pedal 1.76, Full 1.97, Note-only 3.10. Velocity and pedal help "jointly rather than independently".

**Prepended control tokens**
- MuseNet prepended genre, composer and instrumentation tokens — summarised in [arXiv 2610.02918](https://arxiv.org/pdf/2610.02918)
- The 2025 comparative study prepended genre tokens from file metadata and trained a 155M model on 35K Aria-MIDI files with this conditioning. Code is at github.com/kaanozaltan/piano-transformer — [arXiv 2511.07268v2](https://arxiv.org/html/2511.07268v2)
- In the same study, full fine-tuning beat partial fine-tuning (first 8 blocks frozen) when moving from Aria-MIDI pretraining to MAESTRO: 3.25 vs 3.09 mean subjective score — [arXiv 2511.07268v2](https://arxiv.org/html/2511.07268v2)

**LoRA / PEFT**
- Moonbeam's official fine-tuning (including conditional generation with metadata) uses LoRA (`--use_peft True --peft_method lora`) — [Moonbeam GitHub](https://github.com/guozixunnicolas/Moonbeam-MIDI-Foundation-Model)

**Other composer-style generation work**
- Zhang, Tang, Saitis, Fazekas (QMUL), "Composer Style-specific Symbolic Music Generation Using Vector Quantized Discrete Diffusion Models" (arXiv 2310.14044; MLSP 2024): VQ-VAE + discrete diffusion trained on 300 long Liszt, Chopin and Schubert compositions from MAESTRO; 72.36% composer-style accuracy — [arXiv 2310.14044](https://arxiv.org/html/2310.14044v2); [Crossref record](https://api.crossref.org/works/10.1109%2FMLSP58920.2024.10734713)
- "Composer Vector: Style-steering Symbolic Music Generation in a Latent Space" (Jiang, Yao, Huang, McAuley; arXiv 2604.03333, Apr 2026): "an inference-time steering method" that controls composer style "without retraining", with a continuous coefficient and style blending; code at github.com/JiangXunyi/Composer-Vector — [arXiv 2604.03333](https://arxiv.org/abs/2604.03333)
- Choi, Hawthorne, Simon, Dinculescu, Engel, "Encoding Musical Style with Transformer Autoencoders" (arXiv 1912.05537, v2 Jun 2020): aggregates encoder outputs over time into a "global representation of style", combined with melody embeddings, on MAESTRO and a 10,000+ h YouTube piano dataset; reports better log-likelihood and listening scores; no code or weights stated — [arXiv 1912.05537](https://arxiv.org/abs/1912.05537)
- A small public project trains a MAESTRO v3 composer-embedding transformer from scratch with weighted composer-embedding mixing — [chanwooyoon1/piano_composer_mixer](https://github.com/chanwooyoon1/piano_composer_mixer) (unreviewed; low evidential weight)

### Inferences
Suggested practical recipe for this project, synthesised from the sources above and not taken from any single paper:
- (a) Base model: `aria-medium-gen` or `aria-medium-base`.
- (b) Data: MAESTRO split by `canonical_composer` into {Schubert, Beethoven, Chopin, OTHER}, tokenized with `AbsTokenizer`, with pitch, tempo and velocity augmentation. Optionally add Aria-MIDI files whose composer metadata matches, to enlarge the minority classes. Metadata accuracy varies, so filter.
- (c) Conditioning, cheapest first:
  - (i) Add 4 new composer tokens to the vocabulary and prepend one per sequence, with ~10–20% label dropout so the model also learns an unconditional mode for CFG-style logit mixing.
  - (ii) The Edwards gated cross-attention adapter, if prefix control proves weak.
- (d) Fine-tuning: LoRA or last-N-layer fine-tuning on MPS/MLX at 1024–2048-token context rather than full 4096-token fine-tuning.
- (e) Evaluation: fine-tune an Aria-embedding composer classifier on MAESTRO and report sliding-window agreement, as in Edwards et al., plus listening tests.

Data scale: MAESTRO (~199 h) is about 3.5× the 57 h Edwards used, so with comparable epochs a full replication would cost roughly 3.5× their ~18 GPU-hours on a desktop-class GPU. This is an extrapolation.

### Gaps
- No published result was found for prefix-token composer conditioning of Aria (or any large pretrained performance model) on MAESTRO specifically, and no published LoRA vs full fine-tuning comparison for composer conditioning.
- Reference [21] in Edwards et al. (the source of the "prompt-based conditioning loses influence" claim) was not checked.
- The Composer Vector paper body (which base models it steers, data per composer, metrics) could not be read. Only the abstract and repo landing page were available.
- Choi et al. 2020's peer-reviewed venue (commonly cited as ICML 2020) was not confirmed on the arXiv page.

## 5. Practical feasibility on an Apple Silicon laptop (MPS/MLX), and licences

### Takeaway
Aria is the most practical option: Apache-2.0 weights, an official MLX implementation, and a standard HF `AutoModelForCausalLM` path that should run on MPS. A full Edwards-style fine-tune is beyond an overnight laptop run, but LoRA or shorter-context fine-tuning should fit. text2midi and MIDI-GPT explicitly support MPS. MIDI-LLM and NotaGen-large are documented as CUDA/24 GB-class. All MAESTRO- and Aria-MIDI-derived work falls under CC BY-NC-SA 4.0, which is fine for a non-commercial course project.

### Cited Findings
- Aria: "optimized model implementations for PyTorch (CUDA) and MLX (Apple Silicon)"; the real-time demo is MLX-based; CLI generation uses `--backend torch_cuda`; Apache-2.0 — [EleutherAI/aria](https://github.com/EleutherAI/aria). The HF card loads via transformers with `trust_remote_code=True`; F32; MPS not mentioned — [HF card](https://huggingface.co/loubb/aria-medium-base)
- Aria pretraining cost: 9 days on 8 H100s — [Aria paper](https://arxiv.org/html/2506.23869v1). Edwards fine-tuning cost: ~18 h on one RTX 6000 for 15 epochs over ~57 h of data at 4096 tokens, fp16 — [arXiv 2610.02918](https://arxiv.org/pdf/2610.02918)
- NotaGen-large: "at least 24GB of GPU memory" for training and inference; NotaGen-X local demo "may require 8GB of GPU memory"; fine-tune command uses `CUDA_VISIBLE_DEVICES`; MIT — [NotaGen GitHub](https://github.com/ElectricAlexis/NotaGen)
- MIDI-LLM: "16GB+ VRAM and CUDA 12.x is recommended"; vLLM backend; training pipeline not released — [MIDI-LLM GitHub](https://github.com/slSeanWU/MIDI-LLM)
- text2midi: MPS supported via `requirements-mac.txt`; Apache-2.0 — [text2midi HF](https://huggingface.co/amaai-lab/text2midi)
- MIDI-GPT: macOS arm64 wheels; device `mps` supported; weights under a non-commercial research licence — [MIDI-GPT GitHub](https://github.com/Metacreation-Lab/MIDI-GPT)
- Moonbeam: Apache-2.0; recipes use `torchrun` + bf16 + LoRA; no hardware requirements stated — [Moonbeam GitHub](https://github.com/guozixunnicolas/Moonbeam-MIDI-Foundation-Model)
- AMT: Apache-2.0; example code calls `.cuda()`; no training code in repo — [anticipation GitHub](https://github.com/jthickstun/anticipation)
- SkyTNT: Apache-2.0; ONNX exports available — [HF card](https://huggingface.co/skytnt/midi-model-tv2o-medium)
- Huang DiT: MIT; trained with 8 GPUs — [rule-guided-music GitHub](https://github.com/yjhuangcd/rule-guided-music)
- Dataset licences: MAESTRO CC BY-NC-SA 4.0 — [MAESTRO page](https://magenta.tensorflow.org/datasets/maestro). Aria-MIDI CC-BY-NC-SA 4.0 — [Aria-MIDI HF](https://huggingface.co/datasets/loubb/aria-midi)

### Inferences
These are engineering estimates, not measured.
- **Memory:**
  - Full AdamW fine-tuning of a ~650–700M model in fp32 needs ~16 bytes/param (≈10–11 GB) before activations, so it is plausible only on a 32 GB+ unified-memory Mac.
  - LoRA on attention/MLP projections, or freezing the first 8 of 16 layers, should fit in 16 GB at 1024–2048-token context.
- **Time:**
  - An Apple-laptop GPU is typically several times slower than an RTX 6000 in fp16/bf16 throughput, so Edwards' 18 GPU-hours (15 epochs, 57 h of data) would take days locally.
  - An overnight budget therefore suggests about 1–3 epochs over MAESTRO, or a composer-balanced subset, with LoRA or prefix tokens.
- **Precision:** MPS bf16/fp16 support for training varies by PyTorch version. MLX may be faster for Aria, given the official MLX implementation.
- **Download sizes:** All candidate checkpoints are ≤ ~3.5 GB.
- **Licences:** The non-commercial dataset licences (MAESTRO, Aria-MIDI) and MIDI-GPT's non-commercial weights are compatible with a course project. Share-alike may apply to redistributed fine-tuned weights or datasets derived from MAESTRO.

### Gaps
- No measured Aria inference or training throughput on Apple Silicon (MPS or MLX) was found. The MLX code's support for training/fine-tuning, as opposed to inference only, was not verified.
- Whether NotaGen-X inference runs on MPS (the code uses CUDA env vars) was not verified.
- Exact checkpoint file sizes on HF were not read. The sizes above are inferred from parameter counts.
- The RTX 6000 variant used by Edwards et al. (Turing vs Ada) is not specified, so cost scaling is approximate.
