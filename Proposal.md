# Composer-Style Piano Music Generation

**ECE1553 Applied Deep Learning · Fall 2026 · Group 13**

## Project overview

This project investigates how small neural networks can continue a piano
passage in the style of a chosen composer. Using symbolic MIDI data, we
compare recurrent and transformer-based generators and study different
ways to condition music generation on composer style.

The project is inspired by voice cloning: a separate model can encode a
reference example into a style representation, or the generator can use
the reference directly as an in-context prompt.

## Research questions

1. How does a small transformer compare with an LSTM of similar size
   for piano music prediction and generation?
2. How do composer labels, learned style representations, and
   in-context prompts compare as conditioning methods?
3. Can reference clips guide generation toward the style of a composer
   held out during training?

## Dataset and preprocessing

The proposed dataset is [MAESTRO v3](https://magenta.tensorflow.org/datasets/maestro),
which contains paired piano performances and MIDI files.

The proposed preprocessing pipeline includes:

- Selecting four composers based on the available number of pieces and
  reserving another composer for held-out evaluation.
- Converting MIDI files into REMI-style symbolic music tokens.
- Splitting pieces into token windows and applying pitch transposition
  for augmentation.
- Using the official dataset splits and checking for piece-level
  overlap to reduce data leakage.

The final composer selection, tokenization settings, and dataset splits
will be documented alongside the experiments.

## Planned models

| Model | Architecture | Style conditioning | Purpose |
| --- | --- | --- | --- |
| A | LSTM | Composer label | Recurrent baseline |
| B | Decoder-only transformer | Composer label | Transformer baseline |
| C | Decoder-only transformer | Embedding from a style encoder | Encoder-based conditioning |
| D | Decoder-only transformer | Reference music prompt | In-context conditioning |
| J | Transformer encoder | — | Composer classifier and style encoder |

The proposal targets generators of approximately five million parameters.
Models B–D are planned to use rotary position embeddings and PyTorch
scaled dot-product attention. Classifier-free guidance will be explored
as a way to control conditioning strength.

## Evaluation plan

The proposed evaluation combines:

- Next-token loss on held-out data.
- Composer classification accuracy and confusion matrices for generated music.
- Musical statistics, including pitch range, note density, and repetition.
- Tests of conflicting input-clip and requested composer styles.
- Held-out composer and style-strength experiments.
- A listening test using short generated clips.

The composer classifier will first be evaluated on real test pieces.
Generated-music evaluation will focus on the generated continuation,
excluding the input clip.

## Project status

The project is under development. The descriptions above represent the
proposal; implementation details and results will be updated as the team
integrates and validates its experiments.

## References

- Hawthorne et al. (2019), *Enabling Factorized Piano Music Modeling and
  Generation with the MAESTRO Dataset*.
- Huang and Yang (2020), *Pop Music Transformer: Beat-based Modeling and
  Generation of Expressive Pop Piano Compositions*.
- Vaswani et al. (2017), *Attention Is All You Need*.
- Hochreiter and Schmidhuber (1997), *Long Short-Term Memory*.
- Jia et al. (2018), *Transfer Learning from Speaker Verification to
  Multispeaker Text-to-Speech Synthesis*.
- Wang et al. (2023), *Neural Codec Language Models are Zero-Shot
  Text to Speech Synthesizers*.