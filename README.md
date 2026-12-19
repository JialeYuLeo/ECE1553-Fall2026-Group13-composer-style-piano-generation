# Composer-Conditioned Piano Generation

Three generative models write solo piano music in the style of **Bach, Beethoven, Chopin or Schubert**: an autoregressive Transformer [4], a VAE and a hierarchical diffusion model. All three learn from the same dataset and write MIDI files. We compare how well each one produces realistic piano music and how well the requested composer comes through.

ECE1553, Fall 2026, Group 13.

## Listen

One 30-second piece in the style of Chopin from each model with trained weights in this repository. Open a link and download the file to play it.

| Model | Audio |
|---|---|
| VAE | [vae_chopin.mp3](samples/vae_chopin.mp3) |

https://github.com/user-attachments/assets/fc198bd1-c6ef-4d3b-9663-217bf4eb2760


https://github.com/user-attachments/assets/45b51fc1-b175-4fe7-af14-2756765ba21f


| Hierarchical diffusion | [chopin.mp3](hierarchical_diffusion/results/poly/audio/chopin.mp3) |

## Table of contents

1. [Models](#1-models)
2. [Installation](#2-installation)
3. [Demo](#3-demo)
4. [Usage](#4-usage)
5. [Dataset](#5-dataset)
6. [Evaluation](#6-evaluation)
7. [Repository layout](#7-repository-layout)
8. [References](#8-references)

## 1. Models

| Model | How it writes music | How it uses the composer | Trained weights |
|---|---|---|---|
| [**Transformer**](transformer/README.md) | Predicts one REMI token [2] after another, from left to right | Composer token at the start, style adapters and classifier-free guidance [3] | Not in this repository |
| [**VAE**](vae/README.md) | Compresses music into discrete codes (VQ-VAE [5]), then samples melody codes followed by accompaniment codes | Composer embedding in the priors and composer label in the decoder | Included |
| [**Hierarchical diffusion**](hierarchical_diffusion/README.md) | Starts from a fully masked score [6] and fills it in from coarse to fine: plan, structure, skeleton, melody, bass, extra bass notes | Composer embeddings, adaptive layer normalization and classifier-free guidance [3] | Included |

Each folder has its own README with the architecture, training procedure and options.

## 2. Installation

```sh
git clone https://github.com/JialeYuLeo/ECE1553-Fall2026-Group13-composer-style-piano-generation.git
cd ECE1553-Fall2026-Group13-composer-style-piano-generation
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

We tested this with Python 3.12. The VAE and the hierarchical diffusion model generate music on a CPU. Use a GPU to train the Transformer and the VAE.

## 3. Demo

Each model has a notebook. The VAE and the hierarchical diffusion model come with trained weights, so their notebooks run without the dataset or a GPU.

| Model | Notebook | Input | Output |
|---|---|---|---|
| Transformer | [colab_train.ipynb](transformer/colab_train.ipynb) (Google Colab, trains first) | Composer, number of bars, guidance strength | MIDI files and `manifest.csv` |
| VAE | [vae_main.ipynb](vae/vae_main.ipynb) | Seed | 20 MIDI files for each composer and `manifest.csv` in `generated/vae_v1/` |
| Hierarchical diffusion | [main.ipynb](hierarchical_diffusion/main.ipynb) | Composer, seed, tempo | One MIDI file in `generated/hierarchical_diffusion/` and a plot of its notes |

For example:

```sh
jupyter notebook vae/vae_main.ipynb
```

## 4. Usage

Run all commands from the repository root. Generated music goes to `generated/`, which Git ignores.

### Generate music

```sh
# Transformer: 20 pieces of 16 bars per composer, from a checkpoint you trained
python -m transformer.generate --ckpt runs/transformer/best.pt --out generated/transformer --n-per-composer 20 --bars 16 --guidance 3

# VAE: 20 pieces per composer
python -m vae.train generate --run vae_v1

# Hierarchical diffusion: one clip, or 20 clips per composer
python -m hierarchical_diffusion.generate --composer chopin --seed 42 --bpm 128
python -m hierarchical_diffusion.generate --evaluation-set
```

The Transformer and the VAE also write pieces for a fifth label, "other".

### Train from scratch

Download the [dataset](#5-dataset) first.

```sh
# Transformer: convert MAESTRO to REMI tokens, then train
python -m shared.export_transformer_data
python -m transformer.train --data-root . --out runs/transformer --preset base

# VAE
python -m vae.train train

# Hierarchical diffusion
python -m hierarchical_diffusion.data.build
python -m hierarchical_diffusion.train --run my_run
```

## 5. Dataset

We use [MAESTRO v3.0.0](https://magenta.tensorflow.org/datasets/maestro) [1], a collection of 1,276 piano performances recorded as MIDI, with its official training, validation and test splits. You only need it for training.

```sh
mkdir -p data
curl -L -o data/maestro.zip https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-midi.zip
unzip -q data/maestro.zip -d data
```

[main.ipynb](main.ipynb) also downloads it and shows the number of recordings per split and composer.

## 6. Evaluation

All three models are scored in the same way: their clips are compared with real MAESTRO recordings. The evaluation code is in `style_eval` on the [`style-eval` branch](https://github.com/JialeYuLeo/ECE1553-Fall2026-Group13-composer-style-piano-generation/tree/style-eval/style_eval).

| Metric | Question it answers | Better |
|---|---|---|
| Probe accuracy | Does a classifier trained on real clips recognize the requested composer? | Higher |
| KNN accuracy | Are the most similar real clips by the requested composer? | Higher |
| Fréchet distance | How far are the generated clips from that composer's real clips? | Lower |
| Quality score | How closely do pitch, rhythm, loudness and structure match real music? | Higher |

## 7. Repository layout

```
.
├── main.ipynb                 downloads MAESTRO and shows an overview
├── requirements.txt           packages for all three models and the evaluator
├── samples/                   audio for this README
├── shared/                    dataset loading and REMI export for the Transformer
├── transformer/               Transformer: data, model, training, generation
│   └── colab_train.ipynb      training and generation on Google Colab
├── vae/                       VAE: data, models, training, generation, evaluation
│   └── vae_main.ipynb         demo notebook
├── runs/vae/vae_v1/           VAE: trained weights
└── hierarchical_diffusion/    diffusion model: data, models, training, generation
    ├── main.ipynb             demo notebook
    ├── weights/               trained weights
    └── results/poly/          evaluated clips and scores
```

## 8. References

[1] C. Hawthorne et al. "Enabling Factorized Piano Music Modeling and Generation with the MAESTRO Dataset." ICLR, 2019.

[2] Y.-S. Huang and Y.-H. Yang. "Pop Music Transformer: Beat-based Modeling and Generation of Expressive Pop Piano Compositions." ACM Multimedia, 2020.

[3] J. Ho and T. Salimans. "Classifier-Free Diffusion Guidance." arXiv:2207.12598, 2022.

[4] A. Vaswani et al. "Attention Is All You Need." NeurIPS, 2017.

[5] A. van den Oord, O. Vinyals, and K. Kavukcuoglu. "Neural Discrete Representation Learning." NeurIPS, 2017.

[6] J. Austin, D. D. Johnson, J. Ho, D. Tarlow, and R. van den Berg. "Structured Denoising Diffusion Models in Discrete State-Spaces." NeurIPS, 2021.
