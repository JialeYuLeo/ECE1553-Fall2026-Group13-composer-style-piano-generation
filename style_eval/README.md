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
   | `fmd_clamp2_oas` | Official FMD using CLaMP 2 embeddings and OAS covariance; reported next to `real_fmd_clamp2_oas`, a real test-vs-train baseline with the same test clip count. |
   | `aria_frechet` | Legacy secondary Fréchet distance in the Aria embedding space. Do not compare its scale with FMD. |

5. **Validation.** The evaluator is tested on real **test**-split pieces, which share no compositions with train (`validation.json`: clip and piece-vote accuracy, per-composer recall, confusion matrix). Report this next to any result on generated music.

## Run

Use `colab_style_eval.ipynb`, or:

```sh
python -m style_eval.build --data-root . --out style_ref --embedder aria --fmd-reference
python -m style_eval.score --reference style_ref --manifest <model A>/manifest.csv <model B>/manifest.csv --out report --fmd
```

`--fmd-reference` writes persistent 30-second MAESTRO train/test MIDI clips under
`style_ref/fmd_reference`. `--fmd` uses the official `frechet-music-distance` package with
CLaMP 2 and OAS, and writes `fmd_clamp2_oas`, `real_fmd_clamp2_oas`, and `fmd_n` to
`summary.csv`. The real baseline samples the same number of held-out test clips as the
generated group, against the same full train reference used for every model. Scores below
two clips are omitted. FMD is a distribution-level similarity measure, not a per-sample style
accuracy or a direct measure of listening quality; it can only be compared across models
with the same view, clip length, reference, extractor, estimator, and preprocessing.
The scorer also writes `fmd_validation.csv`: real Bach test-vs-train compared with real
Chopin test-vs-Bach train at an equal test clip count. If cross-composer distance is not
larger than the same-composer baseline, CLaMP 2 has not shown useful separation on this
dataset and its generated FMD values should not be presented as composer-style evidence.

**Manifest format.** Any CSV with `composer` and `midi_path` columns. `model` and `guidance` columns are used for grouping if present. Composer names are normalised, so "Frédéric Chopin", "Chopin" and "chopin" are the same label. "None" (unconditioned samples) isn't scored.

## Performance-feature test

The embedding may respond to *how* music is played as well as *what* is played, and models differ there for reasons unrelated to style: REMI output keeps velocity and fine timing, GnM output has one velocity and notes on a grid. `perturb.py` writes copies of a run with those features removed so they can be scored side by side:

```sh
python -m style_eval.perturb --manifest generated/tf_base/manifest.csv --guidance 3 --out perf_test
python -m style_eval.score --reference style_ref --manifest perf_test/*/manifest.csv --out perf_report
```

Variants: `resaved` (unchanged; control for the MIDI round trip), `flatvel` (every note at velocity 64, as `gnm/midi.py` writes), `snapped` (note starts and ends on a grid of `--grid-div` steps per beat; 4 = 16ths) and `flatvel_snapped` (both). If style accuracy holds up without dynamics and timing, it comes from the notes. The notebook's last section runs this and summarises it.

## Views: judging every model on equal terms

The reference is real MAESTRO **performances**, so a model that writes MIDI differently (one velocity, notes on a timing grid, no pedal: GnM, the VAE, most piano-roll/diffusion models) looks unlike real music whatever its notes are, and the probe pushes it into "Other". `--view` on `build.py` and `quality.py build` normalises the real reference, and `score.py` / `quality.py score` then normalise every generated file the same way (`canonical.py`):

| View | Real reference and generated files | Removes the advantage of |
|---|---|---|
| `performance` (default) | as written | nothing (original behaviour) |
| `notes` | sustain pedal written into note lengths, pedal/controller messages dropped, every note velocity 64 | dynamics and pedalling |
| `grid` | `notes` + note starts and ends on a 125 ms grid (a 16th at MAESTRO's nominal 120 BPM, the coarsest grid any of the team's models uses) | also fine timing |

```sh
python -m style_eval.build --data-root . --out style_ref_notes --view notes
python -m style_eval.score --reference style_ref_notes --manifest <runs> --out style_report_notes   # view comes from the reference
python -m style_eval.quality build --data-root . --out quality_ref_notes --view notes
```

Report all three. A model's drop from `performance` to `notes` is what dynamics and pedal were worth to it; from `notes` to `grid`, what fine timing was worth. A ranking that holds in every view does not depend on output format. In `notes`/`grid` the quality dynamics group is left out (constant by construction), and the pedal no longer biases the note-length, polyphony and silence measures. `validation.json` reports real-music accuracy per view, i.e. how much composer information the normalisation leaves.

`score.py` also reports **`probe_acc_named` / `knn_acc_named`**: for named-composer requests, the prediction is the most likely of the four named composers (probe) or the most common among the 10 nearest clips of named composers (kNN). Chance is 25%, and output that looks unlike all real music is no longer counted as "Other".

Tested on synthetic music: a copy of a model's output with one velocity and grid timing (the VAE's format) scored 20% vs 87% for the original in the `performance` view, 73% vs 90% in `notes` and 83% vs 80% in `grid`; the quality measures behave the same way, and a looping or broken model stays low in every view.

## Music quality

`quality.py` measures how well-formed generated music is by comparing it with **real MAESTRO music of the same composer**. It takes the same input as the style scores (any `manifest.csv` with `composer` and `midi_path`), so every model in the project is measured the same way, and cuts samples into the same 30-second clips.

```sh
python -m style_eval.quality build --data-root . --out quality_ref            # once: real train/test clips
python -m style_eval.quality score --reference quality_ref --manifest <run A>/manifest.csv <run B>/manifest.csv --out quality_report
```

| Group | Measurements (per clip) |
|---|---|
| Pitch | `pitch_class_entropy` (bits), `pitch_range`, `pitch_mean`, `unique_pitches` |
| Rhythm | `notes_per_s`, `onsets_per_s`, `ioi_median_s` and `ioi_cv` (gaps between onsets), `duration_median_s`, `polyphony`, `silence_ratio`, `groove_consistency` (Wu & Yang 2020) |
| Dynamics | `velocity_mean`, `velocity_std` |
| Structure | `repetition_short/mid/long` (2/4/8-second stretches whose pitch-class content repeats an earlier one), `melody_ngram_repeat` (top-line interval patterns that recur), `max_loop_s` (longest near-identical stretch: a stuck model) |
| Validity (per file) | too few notes, unreadable, out-of-range, zero-length, over-8-second and duplicated notes |

Outputs:
- `quality_samples.csv`: per sample, the mean of its clips plus validity.
- `quality_summary.csv`: per run × composer (× guidance) and a pooled `all` row per run (also the row for unconditional models). It has:
  - means of each measurement;
  - `oa_<measure>`: overlap (0–1) of the run's distribution with the real composer's (kernel density estimates, as in Yang & Lerch 2020), and `kl_<measure>`;
  - group averages `oa_pitch/rhythm/dynamics/structure` and `oa_mean`;
  - `pch_js`: pitch-class profile distance;
  - `real_*`: the same numbers for an equal number of real **test** clips against the train clips, i.e. what genuine unseen music scores.
- `reference_stats.csv`: real means per composer.

Notes: overlaps compare feature distributions directly (not the intra/inter-set distance version of Yang & Lerch). Groove uses each file's own bars, so it is only comparable between outputs with the same kind of bars. A group needs `--min-compare` clips (default 10) before its distributions are compared.

## Listening test

`listening.py make` builds a blind set from any runs: `--per-group` samples per run × composer (× guidance) plus real MAESTRO test excerpts as controls, all cut to `--seconds`, shuffled, renamed `clip_001`… and optionally rendered to WAV (`--render`, needs fluidsynth). It writes `key.csv` (keep it from listeners), `responses_template.csv` (`clip_id, rater, guessed_composer, quality_1to5, comment`) and `instructions.md`. `listening.py score` combines the filled templates into:
- `listening_runs.csv`: listener composer accuracy and mean quality (95% interval) per run;
- `listening_agreement.csv`: agreement between raters;
- `listening_correlations.csv`: Spearman correlations between listener ratings and each quality measurement (per clip), between listener accuracy and the evaluator's `p_requested` (per clip), and between listener and evaluator accuracy (per run). These show which automatic measurements the listeners agree with.

Both were tested on synthetic music with known flaws: a looping model is flagged by the structure measures, flat dynamics by the dynamics overlap, broken files by validity, and a well-formed model scores like real held-out music.

## Tested

On a synthetic dataset with composer-specific register, scale and rhythm, using the feature embedder:
- Real-data validation is 100%.
- A "model" that generates the requested style scores 1.0 on every composer.
- A "model" that always produces Chopin scores 0 except on Chopin.
- Fréchet distances for the correct model match the real-vs-real baseline.

The Aria embedder couldn't be run in the development environment (no Hugging Face access); the notebook's first cell checks that it loads.

## Caveat

MAESTRO is performances, so the embedding can partly reflect *how* a piece was played (tempo, dynamics), not only *what* was written. Check per-composer recall on real data before reading too much into a generated-sample score.
