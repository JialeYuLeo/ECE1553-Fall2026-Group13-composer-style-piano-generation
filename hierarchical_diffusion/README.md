# Hierarchical masked diffusion for piano

This model generates 30-second piano clips in the style of Bach, Beethoven, Chopin or Schubert. It starts from a fully masked score and fills it in from coarse to fine: a plan, then structure, anchor notes, melody, bass and extra left-hand notes. It has 6.69M parameters, was trained only on MAESTRO v3 and runs on a CPU.

## Quick start

Run these from the repository root. The trained weights are in [weights](weights), so no dataset is needed.

```sh
python -m pip install -r requirements.txt
python -m hierarchical_diffusion.generate --composer chopin --seed 42 --bpm 128
```

The MIDI file goes to `generated/hierarchical_diffusion/`. Add `--soundfont piano.sf2` to also render a WAV file with FluidSynth. [main.ipynb](main.ipynb) does the same in a notebook and plays the submitted clips.

## How it works

![Architecture](architecture.png)

The figure shows the model before we added the polyphonic bass (step 6).

| | Network | Predicts | Size |
|---|---|---|---|
| 1 | [Planner](models/planner.py) | Chord progressions and one-bar rhythms from a fixed [codebook](codebook.py) | 0.40M |
| 2 | [Structure](models/stages.py) | Chords, contour, density and repeated bars for 16 bars | 0.37M |
| 3 | [Skeleton](models/stages.py) | One anchor note per half bar | 0.93M |
| 4 | [Melody](models/stages.py) | Sixteenth-note melody around the anchors | 3.15M |
| 5 | [Bass](models/stages.py) | One bass note, hold or release per beat, given the melody | 1.00M |
| 6 | [Polyphonic bass](models/polyphony.py) | Up to two added notes per eighth, given the melody and bass | 0.41M |

A small shared [residual network](models/residual.py) (0.44M) corrects the melody and bass predictions.

**Training.** Each network is a Transformer that sees a score with random tokens masked and learns to predict them with cross-entropy. Later networks train on top of frozen earlier ones.

**Sampling.** Every token draws a random step at which it is revealed. At each step the network predicts all masked tokens from the visible ones on both sides. See [sampling.py](sampling.py).

**Composer conditioning.** The planner, structure and skeleton stages add a learned composer embedding. The melody, bass and polyphonic bass use AdaLN, so the composer scales and shifts the features in every block. The melody and bass [adapters](training/adapters.py) also use a contrastive loss that asks the correct composer to explain the notes better than a wrong one. Classifier-free guidance then pushes predictions away from the neutral label.

**Tempo.** Clips always last 30 seconds. Above 128 BPM, the model diffuses extra bars between the two halves of the score.

## Results

[results/poly](results/poly) holds the 80 evaluated MIDI clips (20 per composer), one MP3 per composer and the evaluator output. We used the `style_eval` code from the `style-eval` branch at commit `b309e86`. Later versions of the evaluator may give different numbers.

| Composer | Probe accuracy | KNN accuracy | Fréchet distance (real) | Quality score (real) |
|---|---|---|---|---|
| Bach | 0% | 0% | 917 (178) | 48 (77) |
| Beethoven | 0% | 5% | 930 (189) | 49 (81) |
| Chopin | 20% | 20% | 890 (174) | 42 (79) |
| Schubert | 0% | 5% | 877 (187) | 54 (84) |
| **Overall** | **5%** | **8%** | **904 (182)** | **56 (88)** |

Chance accuracy is 20%. The overall quality score compares all 80 clips together, so it is not the mean of the rows. **The evaluator does not recognize the requested composers.** The probe labelled 73 of the 80 clips as "other". On MAESTRO validation windows, the polyphonic bass predicts notes better with the correct composer label than with a wrong one (loss 1.74 against 1.82), but no better than with the neutral label.

The clips were lightly filtered. The sampler drew 98 clips and replaced 18 with long gaps, frequent voice crossings or very few chords. [seeds.json](results/poly/seeds.json) lists every draw. `python -m hierarchical_diffusion.generate --evaluation-set` regenerates the 80 files.

## Limitations

- **No performance detail.** Each part has one fixed loudness, the tempo is constant and there is no pedal. Real clips vary their note spacing about twice as much (0.86 against 0.39).
- **One key.** Training windows were transposed to C major or A minor, so every clip stays near those keys.
- **Little repetition.** Short melodic patterns return in 2% of cases, against 24% in real clips.
- **A coarse plan.** Only 14% of two-bar chord progressions survive the codebook exactly, and every melody bar with notes starts on beat one.
- **Errors carry forward.** Later stages cannot revise the plan or the melody.

## Train it again

1. Put MAESTRO v3 in `data/maestro-v3.0.0/` with the root notebook, or set `MAESTRO_DIR`.
2. Build the training data (about 1 minute) and train all networks (about 15 minutes on a laptop CPU).

```sh
python -m hierarchical_diffusion.data.build
python -m hierarchical_diffusion.train --run my_run
python -m hierarchical_diffusion.generate --weights runs/hierarchical_diffusion/my_run
```

Training skips finished steps when you run the command again. Use `--only planner` for one step, or `--steps 50` for a quick test.

Each checkpoint stores the hashes of the earlier ones it was trained on, and loading fails if they do not match. If you retrain a step, retrain the later ones that depend on it. Only the planner is independent.

We use the official MAESTRO training and validation splits (886 and 119 performances after filtering) and never read the test split. Liszt is part of the "other" label here, while the team's evaluator holds him out.

## Where to continue

1. **Add expressive performance.** Predict loudness, timing and pedal for each note, because the evaluator listens to complete performances.
2. **Transpose to real keys.** Predict a key per clip, or train on all transpositions.
3. **Strengthen the composer signal.** Compare guidance scales and contrastive weights with the style evaluator, not with the validation loss.
4. **Improve the plan.** Use shorter chord units and allow pickups in the rhythm codebook.
5. **Let stages revise each other.** Refine melody and bass together in a final pass.

## Code map

| Path | Purpose |
|---|---|
| [generate.py](generate.py) | Command line and the evaluation set |
| [sampling.py](sampling.py) | Reverse diffusion for every network |
| [checkpoints.py](checkpoints.py) | Load the weights and check that they match |
| [midi.py](midi.py) | Merge the parts, write MIDI and render WAV |
| [models/](models) | The networks |
| [data/](data) | MAESTRO preprocessing, run in order by [build.py](data/build.py) |
| [training/](training) | One module per training step, run in order by [train.py](train.py) |
| [tests/](tests/test_model.py) | `python -m unittest hierarchical_diffusion.tests.test_model` |
