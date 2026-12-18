# Official GnM baseline

For the full Google Colab workflow, use [gnm_colab.ipynb](./gnm_colab.ipynb). It retries short generations until it has exactly 20 saved MIDI samples of 30 seconds per supported composer, then writes samples/manifests to `My Drive/ECE1553/generated/gnm_baseline` and `My Drive/ECE1553/generated/gnm_baseline_w_maestro`.

This folder documents the two GnM runs to compare with the project models. The
project's own GnM implementation is not used by these runs. Both use the
official [Generality-to-Mastery repository](https://github.com/AndyWeasley2004/Generality-to-Mastery)
and its [Hugging Face weights and data](https://huggingface.co/Itsuki-music/Generality_to_Mastery)
(Apache-2.0).

## 1. Official GnM checkpoint

Use the released generality checkpoint followed by the released composer
adapters (the paper's “Mastery” model). The official entry point generates
MIDI directly. This repo includes a thin wrapper that calls the upstream
generator unchanged and builds our evaluator manifest from its filenames.

```sh
git clone https://github.com/AndyWeasley2004/Generality-to-Mastery.git external/Generality-to-Mastery
cd external/Generality-to-Mastery
python -m pip install -r requirement.txt
```

Download `checkpoints.zip` and `dictionary.pkl` from the Hugging Face model
repository. Extract the checkpoint archive in the official repository and
set the checkpoint and vocabulary paths in the upstream config. Upstream's
published config defaults to `cuda:1`; use an available CUDA device in that
config because its inference script calls CUDA directly. Then run from the
project root:

```sh
bash gnm_baseline/run_official.sh \
  external/Generality-to-Mastery \
  config/score_top5_finetune.yaml \
  generated/gnm_hf_mastery 20
```

The wrapper writes `generated/gnm_hf_mastery/manifest.csv`. The final argument
is the number of pieces per composer; the upstream script generates that many
for each of its four named composers.

The published Mastery adapters cover Bach, Beethoven, Chopin, and Mozart. The
MAESTRO reference labels are Bach, Beethoven, Chopin, Schubert, and Other, so
the wrapper puts only the three shared composers in the evaluation manifest
and reports/skips Mozart rather than treating it as “Other.”

## 2. Official pretrained checkpoint fine-tuned on MAESTRO

Start from the same released *generality* checkpoint and fine-tune using the
official `finetune_adapter.py` implementation with MAESTRO training pieces
only. Keep the official tokenizer/extended-REMI representation and use the
project's existing piece-disjoint `data/processed/train.csv` split; do not use
validation or test pieces for training. Convert those MIDI files to the
official event representation using the conversion utilities in the GnM
repository, then prepare the dataset/config in the format expected by its
`dataloader.py` and `config/score_top5_finetune.yaml`. Set the class tokens to
the composer labels present in the MAESTRO training split and train adapters
from the released generality checkpoint (not from the Mastery checkpoint).

```sh
cd external/Generality-to-Mastery
python finetune_adapter.py --configuration=config/maestro_finetune.yaml
bash ../../gnm_baseline/run_official.sh \
  . config/maestro_finetune.yaml ../../generated/gnm_hf_maestro 20
```

`maestro_finetune.yaml` is a project-specific config based on the official
fine-tuning config: point its initial weights at the Hugging Face generality
checkpoint, its training events at the converted MAESTRO **train** split, and
its validation events at MAESTRO **validation**. Set composer vocabulary to
the labels actually found in `train.csv`; omit labels with no training pieces.
Record the config, checkpoint revision, seed, and training split alongside
the output. The upstream repository does not publish a MAESTRO-ready config,
so this dataset/config conversion is required before this run is reproducible.

## Score both runs

The official Mastery wrapper above creates a `manifest.csv` with
`composer,midi_path` columns. For the MAESTRO run, invoke the same wrapper with
its trained config and a separate output directory. Use the same references
and options as every other model:

```sh
python -m style_eval.score --reference style_ref \
  --manifest generated/gnm_hf_mastery/manifest.csv generated/gnm_hf_maestro/manifest.csv \
  --out gnm_baseline/style_report --fmd

python -m style_eval.quality score --reference quality_ref \
  --manifest generated/gnm_hf_mastery/manifest.csv generated/gnm_hf_maestro/manifest.csv \
  --out gnm_baseline/quality_report
```

The scorer handles shared composer groups and skips labels absent from the
reference. Keep generation length/count, sampling settings, and seeds matched
when comparing systems. The existing scoring pipeline is model-agnostic, so
these official GnM outputs feed the same style, quality, FMD, perturbation,
and listening metrics as the other MIDI manifests.
