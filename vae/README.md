# Composer-conditioned piano generation

## Demo: regenerate the evaluation MIDI clips

The demo loads the four saved checkpoints from `runs/vae/vae_v1/` and skips training. You can run it without downloading MAESTRO.

1. From the repository root, install the dependencies and open [`vae/vae_main.ipynb`](vae_main.ipynb).

   ```sh
   python -m pip install -r requirements.txt
   jupyter notebook vae/vae_main.ipynb
   ```

2. Check these settings, then select **Run All**. If you kept the defaults, no edits are needed.

   | Notebook cell | Settings |
   |---|---|
   | First code cell | `mode = "vae_v1"`, `run_id = None` |
   | Section 4, generation and selection | `seed = 1553`, `output = None` |

3. Open **`generated/vae_v1/`** at the repository root. Section 4 prints the absolute path next to `MIDI folder`. The folder contains `manifest.csv` and 100 MIDI clips (30 seconds each). The final cell should report 20 clips each for Bach, Beethoven, Chopin, Schubert and Other.

The notebook regenerates the clips using the evaluation settings. Exact samples can vary across hardware and software versions. The paths in `manifest.csv` point to Google Drive for evaluation. To listen locally, open the MIDI files in `generated/vae_v1/`.

## Notebook

Set `mode` in [vae_main.ipynb](vae_main.ipynb) and use **Run All**.

| Mode | What happens |
|---|---|
| `vae_v1` (default) | Load the submitted weights and run generation and selection. |
| `train` | Fit all stages from scratch in a new timestamped folder. |
| `load` | Set `run_id` to a completed run and load its best weights. |
| `resume` | Set `run_id` to an interrupted run and continue training. |

After training, use `load` with the printed ID to avoid starting a second run. To sample again, change `seed` in the export cell and run only that cell. Nothing is uploaded automatically.

## Code map

| File | Responsibility |
|---|---|
| [train.py](train.py) | Train, resume and evaluate runs. |
| [checkpoints.py](checkpoints.py) | Load the four best checkpoints and rebuild the melody vocabulary. |
| [sampling.py](sampling.py) | Sample the melody and accompaniment and decode notes for both export and evaluation. |
| [generate.py](generate.py) | Sample piano and solo note events and predict pedal states. |
| [selection.py](selection.py) | Score the note events and sustain for each composer. |
| [export.py](export.py) | Export 20 full piano pieces per label and the manifest. |

## Optional command-line training

The full training workflow remains available separately. Run these commands from the repository root. Replace RUN_ID with the folder name printed after RUN.

```sh
python -m vae.train train
python -m vae.train resume --run RUN_ID
python -m vae.train generate --run RUN_ID
python -m vae.train evaluate --run RUN_ID
python -m vae.train generate --run RUN_ID --output vae_take2 --seed 2000 --count 40
```

The training ID selects weights. The optional output name labels a collection of samples. The default output is `vae_RUN_ID` for a new model and `vae_v1` for the reference. Changing the seed appends it to the default output name. An explicit output name takes precedence.

## Data and training

Download MAESTRO v3 with the root notebook. Place the CSV and MIDI files in `data/maestro-v3.0.0/` or set `MAESTRO_DIR`. [config.json](config.json) controls new training. A run saves its own configuration and input signatures. Grid caches in `data/processed/vae/grids/` are keyed by data content.

New runs use the same MAESTRO v3 split as `vae_v1` (854 training and 116 validation recordings). Both splits exclude all works credited to Liszt, including arrangements. The training split also excludes one Haydn recording whose composer and title match a validation recording. Set `exclude_shared_titles` to `false` to keep all 855 non-Liszt training recordings. The five labels are Bach, Beethoven, Chopin, Schubert and Other. Retraining can give different weights and samples.

1. Fit the [voice separator](data/fit_voices.py) on training recordings. Train the [dual-stream VQ-VAE](models/codec.py) on 8-beat clips. The codec uses the highest attack as the lead during reconstruction training. The loss combines count, pitch and duration CE with 0.25 times the commitment cost.
2. Freeze the best codec. [Encode](data/encoding.py) voice-separated 256-step windows into two melody codes and three accompaniment codes per step. The melody vocabulary comes from training windows only.
3. Fit the [accompaniment and melody priors](models/priors.py) separately using real encoded targets. Accompaniment uses code CE only. Melody uses token CE plus 0.05 times the [pitch-based composer loss](models/style.py). Both priors use equal label probability and uniform windows within a label.
4. Fit the independent [pedal BiGRU](models/pedal.py) on real attacks, held keys and the composer label. The loss is 0.1 times state BCE plus 0.05 times class-balanced action CE. The pedal loss has no gradient path to the note models.

Training uses AdamW at 0.0003, batch 64 with two accumulation steps and BF16 on supported GPUs. The codec has a 10,000-step cap. Each prior and the pedal model have a 5,000-step cap. Validation runs at step one, every 100 steps and the last step. Five consecutive checks without improvement stop the stage. Selection uses reconstruction or token CE for the music models and weighted validation loss for the pedal model.

## Checkpoints and generation

Each new `runs/vae/RUN_ID/` holds `config.json`, `data.json`, `voice.npz`, encoded windows, and stage folders with `last.pt`, `best.pt` and `metrics.jsonl`. Keep the run for resuming. After training, `best.json` summarizes validation. For generation on another machine copy the following five files into the same relative locations.

```text
runs/vae/RUN_ID/
    config.json
    codec/best.pt
    melody/best.pt
    accompaniment/best.pt
    pedal/best.pt
```

Load any completed run with `from vae.checkpoints import TrainedModel` and `model = TrainedModel("vae_v1")`, replacing the name as needed. The same loader works for the original submission and new runs. Generation requires no MAESTRO files.

[Generation](generate.py) uses only the composer and seeded sampling. The melody GRU with phrase memory samples first, using conditional top-p 0.96. The accompaniment GRU reads the complete melody and adds 0.50 to the log odds of an empty code triple. The decoder renders eight blocks and keeps 240 steps (30 seconds). Independent pedal decoding uses state logits plus 0.25 times action logits. MIDI velocity stays at 80.

`runs/vae/vae_v1/` follows this layout. The command-line equivalent of the demo is `python -m vae.train generate --run vae_v1 --count 40 --seed 1553`. The separate `evaluate` command requires MAESTRO and additional training files. The submitted checkpoints support generation only, with best steps of 3100 for the codec, 2100 for melody, 3500 for accompaniment and 3000 for pedal.

## MIDI delivery

Each call runs both priors with consecutive seeds. It generates 40 pieces per composer by default, scores the piano and solo events in memory and writes the selected 20. Generation never reads earlier candidates or selection lists. If the destination already contains a different selection, set `output = "vae_take2"` in Section 4 to save the new clips in `generated/vae_take2/`.

The selector favors a first and last note within 0.5 seconds of the clip boundaries and at least five melody notes per 7.5-second section. It scores motif returns, rhythmic variety, repeated patterns, scales, pitch range, density and sustain overlap. If fewer than 20 pass the coverage checks, the highest-scoring remaining pieces fill the open slots. The notebook reports that count. Empty clips are excluded.

Upload `generated/OUTPUT/` to `MyDrive/ECE1553/generated/` without renaming the folder. It contains 100 MIDI files and `manifest.csv`. Report the 40-to-20 selection when comparing models.
