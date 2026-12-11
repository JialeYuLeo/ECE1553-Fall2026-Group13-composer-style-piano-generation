### Judge on real test clips (3-way, chance 33.3%)

| Input | n | Balanced acc | Recall Schubert | Recall Beethoven | Recall Chopin |
|---|---|---|---|---|---|
| Real MIDI (R1) | 3548 | **0.609** | 0.574 [0.55, 0.60] | 0.521 [0.49, 0.55] | 0.732 [0.71, 0.76] |
| VAE-reconstructed (R2) | 3548 | **0.611** | 0.583 [0.56, 0.61] | 0.521 [0.49, 0.55] | 0.729 [0.70, 0.75] |

### Judge on generated clips (64 seeds per set; paired lift vs rung-0 Maestro, same seeds)

| Set | Mean notes | Judge acc (requested) | 95% CI | Paired P(requested) lift | 95% CI | Predicted mix S/B/C | Same judge call as rung 0 | Note overlap with rung 0 |
|---|---|---|---|---|---|---|---|---|
| rung0|Maestro|w1 | 82.3 | – | – | – | – | 0.28/0.30/0.42 | – | – |
| rung1|Schubert|w1 | 77.5 | 0.312 | [0.21, 0.43] | +0.006 | [-0.06, 0.07] | 0.31/0.22/0.47 | 0.77 | 0.66 |
| rung1|Schubert|w2 | 72.7 | 0.344 | [0.24, 0.47] | +0.052 | [-0.03, 0.14] | 0.34/0.27/0.39 | 0.61 | 0.49 |
| rung1|Schubert|w4 | 64.3 | 0.359 | [0.25, 0.48] | +0.086 | [-0.02, 0.20] | 0.36/0.33/0.31 | 0.47 | 0.33 |
| rung1|Beethoven|w1 | 76.9 | 0.297 | [0.20, 0.42] | +0.037 | [-0.04, 0.11] | 0.28/0.30/0.42 | 0.72 | 0.66 |
| rung1|Beethoven|w2 | 71.1 | 0.344 | [0.24, 0.47] | +0.062 | [-0.03, 0.14] | 0.20/0.34/0.45 | 0.62 | 0.51 |
| rung1|Beethoven|w4 | 60.3 | 0.312 | [0.21, 0.43] | +0.054 | [-0.04, 0.15] | 0.28/0.31/0.41 | 0.53 | 0.33 |
| rung1|Chopin|w1 | 80.2 | 0.500 | [0.38, 0.62] | +0.062 | [-0.01, 0.14] | 0.30/0.20/0.50 | 0.72 | 0.71 |
| rung1|Chopin|w2 | 78.2 | 0.484 | [0.37, 0.60] | +0.039 | [-0.04, 0.13] | 0.27/0.25/0.48 | 0.70 | 0.56 |
| rung1|Chopin|w4 | 73.9 | 0.469 | [0.35, 0.59] | +0.066 | [-0.03, 0.16] | 0.27/0.27/0.47 | 0.59 | 0.42 |
| rung1b|Schubert|w1 | 80.0 | 0.312 | [0.21, 0.43] | +0.005 | [-0.04, 0.06] | 0.31/0.28/0.41 | 0.91 | 0.85 |
| rung1b|Schubert|w2 | 78.6 | 0.375 | [0.27, 0.50] | +0.060 | [-0.01, 0.13] | 0.38/0.23/0.39 | 0.73 | 0.76 |
| rung1b|Schubert|w4 | 73.3 | 0.312 | [0.21, 0.43] | +0.014 | [-0.06, 0.09] | 0.31/0.33/0.36 | 0.77 | 0.60 |
| rung1b|Beethoven|w1 | 80.5 | 0.328 | [0.23, 0.45] | +0.033 | [-0.01, 0.08] | 0.25/0.33/0.42 | 0.91 | 0.85 |
| rung1b|Beethoven|w2 | 78.1 | 0.266 | [0.17, 0.38] | +0.013 | [-0.04, 0.06] | 0.36/0.27/0.38 | 0.80 | 0.76 |
| rung1b|Beethoven|w4 | 74.6 | 0.297 | [0.20, 0.42] | +0.012 | [-0.06, 0.09] | 0.30/0.30/0.41 | 0.78 | 0.61 |
| rung1b|Chopin|w1 | 80.3 | 0.422 | [0.31, 0.54] | +0.002 | [-0.04, 0.04] | 0.28/0.30/0.42 | 0.89 | 0.86 |
| rung1b|Chopin|w2 | 78.5 | 0.375 | [0.27, 0.50] | -0.036 | [-0.10, 0.03] | 0.38/0.25/0.38 | 0.81 | 0.77 |
| rung1b|Chopin|w4 | 74.9 | 0.422 | [0.31, 0.54] | -0.003 | [-0.10, 0.09] | 0.28/0.30/0.42 | 0.73 | 0.62 |
| rung2|Schubert|w1 | 79.8 | 0.312 | [0.21, 0.43] | +0.041 | [-0.06, 0.14] | 0.31/0.22/0.47 | 0.61 | 0.44 |
| rung2|Schubert|w2 | 78.1 | 0.328 | [0.23, 0.45] | +0.033 | [-0.06, 0.14] | 0.33/0.31/0.36 | 0.61 | 0.41 |
| rung2|Schubert|w4 | 74.4 | 0.328 | [0.23, 0.45] | +0.056 | [-0.05, 0.16] | 0.33/0.33/0.34 | 0.58 | 0.35 |
| rung2|Beethoven|w1 | 82.5 | 0.312 | [0.21, 0.43] | +0.024 | [-0.06, 0.11] | 0.28/0.31/0.41 | 0.69 | 0.46 |
| rung2|Beethoven|w2 | 82.7 | 0.359 | [0.25, 0.48] | +0.053 | [-0.05, 0.14] | 0.27/0.36/0.38 | 0.61 | 0.43 |
| rung2|Beethoven|w4 | 82.1 | 0.406 | [0.29, 0.53] | +0.097 | [-0.01, 0.19] | 0.30/0.41/0.30 | 0.53 | 0.35 |
| rung2|Chopin|w1 | 86.3 | 0.391 | [0.28, 0.51] | -0.018 | [-0.11, 0.07] | 0.36/0.25/0.39 | 0.61 | 0.42 |
| rung2|Chopin|w2 | 87.8 | 0.438 | [0.32, 0.56] | +0.012 | [-0.08, 0.11] | 0.23/0.33/0.44 | 0.56 | 0.39 |
| rung2|Chopin|w4 | 90.8 | 0.406 | [0.29, 0.53] | -0.015 | [-0.13, 0.09] | 0.31/0.28/0.41 | 0.56 | 0.32 |
| rung2b|Schubert|w1 | 86.5 | 0.312 | [0.21, 0.43] | +0.037 | [-0.05, 0.13] | 0.31/0.25/0.44 | 0.66 | 0.53 |
| rung2b|Schubert|w2 | 87.0 | 0.266 | [0.17, 0.38] | +0.004 | [-0.08, 0.09] | 0.27/0.36/0.38 | 0.70 | 0.52 |
| rung2b|Schubert|w4 | 89.1 | 0.266 | [0.17, 0.38] | -0.010 | [-0.09, 0.08] | 0.27/0.27/0.47 | 0.72 | 0.49 |
| rung2b|Beethoven|w1 | 85.4 | 0.266 | [0.17, 0.38] | -0.031 | [-0.12, 0.06] | 0.31/0.27/0.42 | 0.66 | 0.54 |
| rung2b|Beethoven|w2 | 85.6 | 0.266 | [0.17, 0.38] | -0.039 | [-0.14, 0.05] | 0.34/0.27/0.39 | 0.66 | 0.53 |
| rung2b|Beethoven|w4 | 85.9 | 0.234 | [0.15, 0.35] | -0.042 | [-0.14, 0.05] | 0.38/0.23/0.39 | 0.66 | 0.52 |
| rung2b|Chopin|w1 | 87.5 | 0.438 | [0.32, 0.56] | -0.003 | [-0.08, 0.08] | 0.31/0.25/0.44 | 0.69 | 0.53 |
| rung2b|Chopin|w2 | 88.8 | 0.406 | [0.29, 0.53] | -0.039 | [-0.13, 0.05] | 0.27/0.33/0.41 | 0.69 | 0.51 |
| rung2b|Chopin|w4 | 92.2 | 0.391 | [0.28, 0.51] | -0.035 | [-0.12, 0.05] | 0.27/0.34/0.39 | 0.69 | 0.48 |

### Fréchet distance, music features (PCA-16, 72% variance); lower = closer

| Row set | vs real test Schubert | vs real test Beethoven | vs real test Chopin | Closest |
|---|---|---|---|---|
| real train Schubert (n=64, mean of 20) | 4.58 | 6.10 | 6.89 | Schubert |
| real train Beethoven (n=64, mean of 20) | 6.49 | 4.91 | 8.91 | Beethoven |
| real train Chopin (n=64, mean of 20) | 5.41 | 6.30 | 4.82 | Chopin |
| rung0 Maestro w1 | 5.92 | 4.55 | 5.45 | Beethoven |
| rung1 Schubert w1 | 6.02 | 4.86 | 5.25 | Beethoven |
| rung1 Schubert w2 | 5.99 | 4.90 | 5.32 | Beethoven |
| rung1 Schubert w4 | 6.33 | 5.42 | 6.07 | Beethoven |
| rung1 Beethoven w1 | 6.04 | 4.57 | 5.57 | Beethoven |
| rung1 Beethoven w2 | 5.88 | 4.55 | 5.41 | Beethoven |
| rung1 Beethoven w4 | 6.58 | 5.08 | 6.54 | Beethoven |
| rung1 Chopin w1 | 5.81 | 4.90 | 5.15 | Beethoven |
| rung1 Chopin w2 | 6.06 | 5.17 | 5.09 | Chopin |
| rung1 Chopin w4 | 6.13 | 5.19 | 5.52 | Beethoven |
| rung1b Schubert w1 | 5.85 | 4.51 | 5.16 | Beethoven |
| rung1b Schubert w2 | 6.11 | 4.80 | 5.19 | Beethoven |
| rung1b Schubert w4 | 6.31 | 4.50 | 5.40 | Beethoven |
| rung1b Beethoven w1 | 5.82 | 4.49 | 5.17 | Beethoven |
| rung1b Beethoven w2 | 6.15 | 4.75 | 5.36 | Beethoven |
| rung1b Beethoven w4 | 6.00 | 4.51 | 5.24 | Beethoven |
| rung1b Chopin w1 | 5.89 | 4.55 | 5.36 | Beethoven |
| rung1b Chopin w2 | 6.06 | 4.90 | 5.20 | Beethoven |
| rung1b Chopin w4 | 6.19 | 4.87 | 5.54 | Beethoven |
| rung2 Schubert w1 | 5.44 | 3.90 | 5.74 | Beethoven |
| rung2 Schubert w2 | 5.01 | 3.45 | 5.81 | Beethoven |
| rung2 Schubert w4 | 5.13 | 3.46 | 6.39 | Beethoven |
| rung2 Beethoven w1 | 5.16 | 3.65 | 5.36 | Beethoven |
| rung2 Beethoven w2 | 5.22 | 3.71 | 5.66 | Beethoven |
| rung2 Beethoven w4 | 5.68 | 3.81 | 5.87 | Beethoven |
| rung2 Chopin w1 | 5.32 | 3.70 | 5.61 | Beethoven |
| rung2 Chopin w2 | 5.69 | 3.85 | 5.62 | Beethoven |
| rung2 Chopin w4 | 6.01 | 3.97 | 6.08 | Beethoven |
| rung2b Schubert w1 | 4.92 | 3.47 | 5.05 | Beethoven |
| rung2b Schubert w2 | 5.12 | 3.61 | 5.23 | Beethoven |
| rung2b Schubert w4 | 5.07 | 3.69 | 5.21 | Beethoven |
| rung2b Beethoven w1 | 5.02 | 3.51 | 5.17 | Beethoven |
| rung2b Beethoven w2 | 5.08 | 3.47 | 5.23 | Beethoven |
| rung2b Beethoven w4 | 5.28 | 3.58 | 5.27 | Beethoven |
| rung2b Chopin w1 | 5.11 | 3.51 | 5.25 | Beethoven |
| rung2b Chopin w2 | 5.25 | 3.64 | 5.30 | Beethoven |
| rung2b Chopin w4 | 5.45 | 3.63 | 5.20 | Beethoven |

### Fréchet distance, judge features (PCA-16, 91% variance); lower = closer

| Row set | vs real test Schubert | vs real test Beethoven | vs real test Chopin | Closest |
|---|---|---|---|---|
| real train Schubert (n=64, mean of 20) | 26.62 | 53.15 | 102.89 | Schubert |
| real train Beethoven (n=64, mean of 20) | 84.60 | 40.79 | 152.47 | Beethoven |
| real train Chopin (n=64, mean of 20) | 131.17 | 160.13 | 35.03 | Chopin |
| rung0 Maestro w1 | 23.25 | 30.70 | 18.95 | Chopin |
| rung1 Schubert w1 | 21.49 | 28.40 | 21.01 | Chopin |
| rung1 Schubert w2 | 21.40 | 27.04 | 23.46 | Schubert |
| rung1 Schubert w4 | 18.06 | 23.67 | 34.02 | Schubert |
| rung1 Beethoven w1 | 20.20 | 26.43 | 20.52 | Schubert |
| rung1 Beethoven w2 | 24.00 | 28.61 | 23.11 | Chopin |
| rung1 Beethoven w4 | 26.12 | 30.91 | 28.80 | Schubert |
| rung1 Chopin w1 | 26.89 | 36.67 | 14.04 | Chopin |
| rung1 Chopin w2 | 25.09 | 32.82 | 16.38 | Chopin |
| rung1 Chopin w4 | 29.42 | 39.65 | 14.57 | Chopin |
| rung1b Schubert w1 | 22.36 | 29.68 | 19.52 | Chopin |
| rung1b Schubert w2 | 21.21 | 28.70 | 20.72 | Chopin |
| rung1b Schubert w4 | 21.85 | 28.56 | 21.36 | Chopin |
| rung1b Beethoven w1 | 21.75 | 29.52 | 19.19 | Chopin |
| rung1b Beethoven w2 | 21.81 | 29.26 | 20.82 | Chopin |
| rung1b Beethoven w4 | 23.32 | 31.48 | 19.68 | Chopin |
| rung1b Chopin w1 | 22.33 | 29.25 | 18.99 | Chopin |
| rung1b Chopin w2 | 22.57 | 30.64 | 19.24 | Chopin |
| rung1b Chopin w4 | 23.40 | 31.03 | 18.43 | Chopin |
| rung2 Schubert w1 | 20.29 | 29.32 | 18.85 | Chopin |
| rung2 Schubert w2 | 17.97 | 23.65 | 22.80 | Schubert |
| rung2 Schubert w4 | 15.66 | 18.98 | 26.55 | Schubert |
| rung2 Beethoven w1 | 19.27 | 25.87 | 19.66 | Schubert |
| rung2 Beethoven w2 | 19.44 | 24.31 | 20.00 | Schubert |
| rung2 Beethoven w4 | 16.47 | 20.05 | 24.56 | Schubert |
| rung2 Chopin w1 | 24.68 | 35.06 | 15.01 | Chopin |
| rung2 Chopin w2 | 26.49 | 34.97 | 13.21 | Chopin |
| rung2 Chopin w4 | 27.83 | 35.50 | 13.17 | Chopin |
| rung2b Schubert w1 | 22.44 | 31.24 | 17.13 | Chopin |
| rung2b Schubert w2 | 20.91 | 29.24 | 17.31 | Chopin |
| rung2b Schubert w4 | 22.75 | 31.58 | 14.94 | Chopin |
| rung2b Beethoven w1 | 22.34 | 31.21 | 17.04 | Chopin |
| rung2b Beethoven w2 | 22.92 | 32.00 | 16.26 | Chopin |
| rung2b Beethoven w4 | 22.63 | 31.85 | 17.90 | Chopin |
| rung2b Chopin w1 | 21.95 | 30.04 | 17.30 | Chopin |
| rung2b Chopin w2 | 21.11 | 28.47 | 17.72 | Chopin |
| rung2b Chopin w4 | 25.12 | 31.73 | 15.97 | Chopin |

### Diffusion model as its own classifier (300 real test windows, 12 shared (t, ε) pairs)

- **rung0_positive_control** (labels ['Maestro', 'Muscore', 'Pop']): predictions {'Maestro': 298, 'Muscore': 0, 'Pop': 2}; gap_Maestro_minus_Muscore -2.16e-03; gap_Maestro_minus_Pop -1.68e-03
- **rung1_rows** (labels ['Schubert', 'Beethoven', 'Chopin', 'Maestro']): balanced accuracy **0.370** [0.31, 0.42], recall Schubert 0.38, Beethoven 0.29, Chopin 0.44; ε-MSE gap true − other composers -4.39e-06 [-1.3e-05, +3.2e-06]; true − Maestro +3.82e-05 [+3.1e-05, +4.5e-05]; confusion [[38, 26, 36], [27, 29, 44], [30, 26, 44]]
- **rung1b_rows** (labels ['Schubert', 'Beethoven', 'Chopin', 'Maestro']): balanced accuracy **0.367** [0.31, 0.42], recall Schubert 0.32, Beethoven 0.39, Chopin 0.39; ε-MSE gap true − other composers -6.62e-07 [-1.4e-06, +8.1e-08]; true − Maestro -7.41e-06 [-9.2e-06, -5.7e-06]; confusion [[32, 29, 39], [28, 39, 33], [32, 29, 39]]
- **rung2_difffit** (labels ['Schubert', 'Beethoven', 'Chopin', 'Maestro']): balanced accuracy **0.367** [0.31, 0.42], recall Schubert 0.32, Beethoven 0.36, Chopin 0.42; ε-MSE gap true − other composers -5.63e-06 [-1.4e-05, +2.5e-06]; true − Maestro +4.82e-05 [+4.0e-05, +5.7e-05]; confusion [[32, 38, 30], [24, 36, 40], [30, 28, 42]]
- **rung2b_difffit** (labels ['Schubert', 'Beethoven', 'Chopin', 'Maestro']): balanced accuracy **0.333** [0.28, 0.39], recall Schubert 0.33, Beethoven 0.36, Chopin 0.31; ε-MSE gap true − other composers -3.20e-07 [-1.1e-06, +4.8e-07]; true − Maestro +8.99e-07 [+2.2e-07, +1.6e-06]; confusion [[33, 34, 33], [30, 36, 34], [29, 40, 31]]
