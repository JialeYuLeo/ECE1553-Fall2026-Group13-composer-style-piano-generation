# Composer-style evaluation

An independent judge of composer style for **any** model's generated MIDI. It shares no code or weights with the generators.

## How it works

1. **Clips.** Every MIDI file is cut into 30-second clips, so long MAESTRO performances and short generated samples are compared like for like.
2. **Embeddings.** Each clip goes through the Aria embedding model (`loubb/aria-medium-embedding`, Bradshaw et al. 2025). It's trained on solo-piano performances to map slices with similar composition and performance attributes to nearby points. A hand-made feature embedder (`--embedder features`) is included as a weak baseline and for tests.
3. **Reference.** The real MAESTRO **train** clips per label (Bach, Beethoven, Chopin, Schubert, OTHER; Liszt held out) form each composer's cloud.
4. **Scores per generated sample:**

   | Score | What it is |
   |---|---|
   | `probe` | P(composer) from a class-balanced logistic-regression probe |
   | `knn` | Composer of the 10 nearest real clips (cosine) |
   | `centroid` | Cosine similarity to the composer's mean embedding |
   | `frechet` | Per composer, for a set of samples. Reported next to `real_frechet` (real test vs real train at the same n), because the value depends strongly on n. |

5. **Validation.** The evaluator is tested on real **test**-split pieces, which share no compositions with train (`validation.json`: clip and piece-vote accuracy, per-composer recall, confusion matrix). Report this next to any result on generated music.

## Run

Use `colab_style_eval.ipynb`, or:

```sh
python -m style_eval.build --data-root . --out style_ref --embedder aria
python -m style_eval.score --reference style_ref --manifest <model A>/manifest.csv <model B>/manifest.csv --out report
```

**Manifest format.** Any CSV with `composer` and `midi_path` columns. `model` and `guidance` columns are used for grouping if present. Composer names are normalised, so "Frédéric Chopin", "Chopin" and "chopin" are the same label. "None" (unconditioned samples) isn't scored.

## Performance-feature test

The embedding may respond to *how* music is played as well as *what* is played, and models differ there for reasons unrelated to style: REMI output keeps velocity and fine timing, GnM output has one velocity and notes on a grid. `perturb.py` writes copies of a run with those features removed so they can be scored side by side:

```sh
python -m style_eval.perturb --manifest generated/tf_base/manifest.csv --guidance 3 --out perf_test
python -m style_eval.score --reference style_ref --manifest perf_test/*/manifest.csv --out perf_report
```

Variants: `resaved` (unchanged; control for the MIDI round trip), `flatvel` (every note at velocity 64, as `gnm/midi.py` writes), `snapped` (note starts and ends on a grid of `--grid-div` steps per beat; 4 = 16ths) and `flatvel_snapped` (both). If style accuracy holds up without dynamics and timing, it comes from the notes. The notebook's last section runs this and summarises it.

## Tested

On a synthetic dataset with composer-specific register, scale and rhythm, using the feature embedder:
- Real-data validation is 100%.
- A "model" that generates the requested style scores 1.0 on every composer.
- A "model" that always produces Chopin scores 0 except on Chopin.
- Fréchet distances for the correct model match the real-vs-real baseline.

The Aria embedder couldn't be run in the development environment (no Hugging Face access); the notebook's first cell checks that it loads.

## Caveat

MAESTRO is performances, so the embedding can partly reflect *how* a piece was played (tempo, dynamics), not only *what* was written. Check per-composer recall on real data before reading too much into a generated-sample score.
