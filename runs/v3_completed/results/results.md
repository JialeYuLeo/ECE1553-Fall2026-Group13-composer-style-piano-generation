# Results (v3)

Named composers: Johann Sebastian Bach, Wolfgang Amadeus Mozart, Fr¨¦d¨¦ric Chopin, Claude Debussy. Held out: Franz Liszt.

All intervals are 95% bootstrap CIs over starting clips (or test chunks for loss).

## Classifiers on real test music
- Scorer S (used for all style scores): clip 73.5%, piece-level vote 86.0%, chance 25% ¡ª passes the 60% bar. Per composer: Bach 89%, Mozart 70%, Chopin 66%, Debussy 66%.
- Judge J (steers model C only): clip 76.8%, piece 87.7%.

## RQ1 - test loss (same target tokens for every model)
| model   | test_nll             |   test_ppl |   params |
|:--------|:---------------------|-----------:|---------:|
| A       | 2.090 [2.066, 2.113] |      8.083 |  4802304 |
| B       | 1.856 [1.832, 1.880] |      6.400 |  4807168 |
| C       | 1.856 [1.832, 1.880] |      6.400 |  4838784 |
| D       | 1.862 [1.837, 1.886] |      6.436 |  4805632 |
| B0      | 2.004 [1.980, 2.027] |      7.417 |  4807168 |
| Bv2     | 2.061 [2.037, 2.085] |      7.854 |  4807168 |

Paired per-chunk NLL difference vs B (negative = better than B):
| comparison   | nll_diff               |
|:-------------|:-----------------------|
| A - B        | 0.233 [0.226, 0.241]   |
| C - B        | -0.000 [-0.001, 0.000] |
| D - B        | 0.006 [0.005, 0.006]   |
| B0 - B       | 0.147 [0.143, 0.152]   |
| Bv2 - B      | 0.205 [0.199, 0.211]   |

## RQ2 - style accuracy (scorer on generated part only, guidance 1.0)
| model   | all                  | matched              | mismatched           |
|:--------|:---------------------|:---------------------|:---------------------|
| A       | 0.277 [0.244, 0.311] | 0.500 [0.414, 0.586] | 0.203 [0.164, 0.247] |
| B       | 0.275 [0.244, 0.307] | 0.461 [0.375, 0.539] | 0.214 [0.174, 0.250] |
| C       | 0.270 [0.236, 0.305] | 0.500 [0.414, 0.586] | 0.193 [0.156, 0.234] |
| D       | 0.240 [0.209, 0.273] | 0.422 [0.336, 0.508] | 0.180 [0.141, 0.221] |
| B0      | 0.375 [0.340, 0.408] | 0.633 [0.547, 0.719] | 0.289 [0.242, 0.336] |
| Bv2     | 0.330 [0.299, 0.363] | 0.500 [0.414, 0.586] | 0.273 [0.229, 0.320] |

Paired differences (same starting clips; CI excluding 0 = significant):
| comparison   | mismatched_diff         | matched_diff            | significant_mismatched   |
|:-------------|:------------------------|:------------------------|:-------------------------|
| B - Bv2      | -0.060 [-0.115, -0.008] | -0.039 [-0.141, 0.055]  | True                     |
| B - B0       | -0.076 [-0.128, -0.021] | -0.172 [-0.266, -0.086] | True                     |
| B - A        | 0.010 [-0.039, 0.057]   | -0.039 [-0.133, 0.055]  | False                    |
| B - C        | 0.021 [-0.029, 0.070]   | -0.039 [-0.148, 0.070]  | False                    |
| B - D        | 0.034 [-0.016, 0.081]   | 0.039 [-0.070, 0.141]   | False                    |
| C - D        | 0.013 [-0.034, 0.057]   | 0.078 [-0.016, 0.180]   | False                    |
| C - A        | -0.010 [-0.062, 0.042]  | 0.000 [-0.102, 0.102]   | False                    |
| D - A        | -0.023 [-0.078, 0.031]  | -0.078 [-0.172, 0.023]  | False                    |

## Clip vs style (prompt from one composer, request another)
| model   | style_wins           | clip_wins            | neither              |
|:--------|:---------------------|:---------------------|:---------------------|
| A       | 0.203 [0.164, 0.247] | 0.456 [0.393, 0.518] | 0.341 [0.292, 0.393] |
| B       | 0.214 [0.174, 0.250] | 0.458 [0.396, 0.518] | 0.328 [0.279, 0.380] |
| C       | 0.193 [0.156, 0.234] | 0.440 [0.383, 0.497] | 0.367 [0.320, 0.414] |
| D       | 0.180 [0.141, 0.221] | 0.440 [0.378, 0.503] | 0.380 [0.326, 0.430] |
| B0      | 0.289 [0.242, 0.336] | 0.409 [0.352, 0.469] | 0.302 [0.255, 0.352] |
| Bv2     | 0.273 [0.229, 0.320] | 0.391 [0.338, 0.440] | 0.336 [0.289, 0.383] |

## Style-strength curve (mismatched requests)
| model   |   guidance |   style_acc |   style_lo |   style_hi |   clip_wins |   repetition |
|:--------|-----------:|------------:|-----------:|-----------:|------------:|-------------:|
| A       |      0.000 |       0.167 |      0.133 |      0.201 |       0.484 |        0.016 |
| A       |      1.000 |       0.203 |      0.164 |      0.247 |       0.456 |        0.016 |
| A       |      1.500 |       0.206 |      0.167 |      0.247 |       0.471 |        0.016 |
| A       |      2.000 |       0.234 |      0.195 |      0.273 |       0.443 |        0.018 |
| A       |      3.000 |       0.284 |      0.242 |      0.328 |       0.388 |        0.016 |
| A       |      4.000 |       0.344 |      0.294 |      0.396 |       0.404 |        0.014 |
| B       |      0.000 |       0.164 |      0.130 |      0.198 |       0.456 |        0.136 |
| B       |      1.000 |       0.214 |      0.174 |      0.250 |       0.458 |        0.121 |
| B       |      1.500 |       0.211 |      0.172 |      0.253 |       0.445 |        0.114 |
| B       |      2.000 |       0.227 |      0.182 |      0.273 |       0.448 |        0.118 |
| B       |      3.000 |       0.219 |      0.182 |      0.258 |       0.438 |        0.120 |
| B       |      4.000 |       0.253 |      0.208 |      0.297 |       0.435 |        0.111 |
| C       |      0.000 |       0.190 |      0.154 |      0.229 |       0.440 |        0.104 |
| C       |      1.000 |       0.193 |      0.156 |      0.234 |       0.440 |        0.120 |
| C       |      1.500 |       0.201 |      0.159 |      0.245 |       0.453 |        0.120 |
| C       |      2.000 |       0.219 |      0.180 |      0.258 |       0.445 |        0.110 |
| C       |      3.000 |       0.227 |      0.185 |      0.271 |       0.422 |        0.102 |
| C       |      4.000 |       0.237 |      0.198 |      0.276 |       0.435 |        0.109 |
| D       |      0.000 |       0.177 |      0.143 |      0.214 |       0.438 |        0.121 |
| D       |      1.000 |       0.180 |      0.141 |      0.221 |       0.440 |        0.117 |
| D       |      1.500 |       0.208 |      0.172 |      0.250 |       0.453 |        0.134 |
| D       |      2.000 |       0.154 |      0.120 |      0.188 |       0.487 |        0.127 |
| D       |      3.000 |       0.206 |      0.167 |      0.247 |       0.432 |        0.146 |
| D       |      4.000 |       0.206 |      0.164 |      0.247 |       0.461 |        0.139 |

## Clip-free guidance (v3; mismatched requests)
`clip_free` = a: logits move toward the prediction made WITHOUT the starting clip, l = l_c + (g-1)(l_c - l_u) + a(l_free - l_c). a = 0 is ordinary guidance.
| model   |   guidance |   clip_free | style_acc            | clip_wins            |   repetition |
|:--------|-----------:|------------:|:---------------------|:---------------------|-------------:|
| B       |      1.000 |       0.000 | 0.214 [0.174, 0.250] | 0.458 [0.396, 0.518] |        0.121 |
| B       |      1.000 |       0.500 | 0.273 [0.232, 0.318] | 0.331 [0.273, 0.385] |        0.163 |
| B       |      1.000 |       1.000 | 0.396 [0.349, 0.443] | 0.188 [0.143, 0.234] |        0.156 |
| B       |      2.000 |       0.000 | 0.227 [0.182, 0.273] | 0.448 [0.385, 0.505] |        0.118 |
| B       |      2.000 |       0.500 | 0.346 [0.302, 0.391] | 0.302 [0.253, 0.354] |        0.161 |
| B       |      2.000 |       1.000 | 0.464 [0.424, 0.503] | 0.190 [0.151, 0.229] |        0.119 |
| C       |      1.000 |       0.000 | 0.193 [0.156, 0.234] | 0.440 [0.383, 0.497] |        0.120 |
| C       |      1.000 |       0.500 | 0.299 [0.253, 0.346] | 0.328 [0.279, 0.380] |        0.147 |
| C       |      1.000 |       1.000 | 0.323 [0.279, 0.370] | 0.208 [0.164, 0.253] |        0.160 |
| C       |      2.000 |       0.000 | 0.219 [0.180, 0.258] | 0.445 [0.385, 0.503] |        0.110 |
| C       |      2.000 |       0.500 | 0.271 [0.232, 0.315] | 0.302 [0.250, 0.352] |        0.137 |
| C       |      2.000 |       1.000 | 0.354 [0.310, 0.401] | 0.211 [0.172, 0.253] |        0.129 |

## Music-statistic gap to the requested composer (std units, lower = closer)
| model   |   pitch_range |   mean_pitch |   notes_per_bar |   repetition |   mean_gap |
|:--------|--------------:|-------------:|----------------:|-------------:|-----------:|
| A       |         0.261 |        0.229 |           0.105 |        0.473 |      0.267 |
| B       |         0.580 |        0.341 |           0.239 |        0.746 |      0.476 |
| C       |         0.432 |        0.168 |           0.262 |        0.587 |      0.362 |
| D       |         0.473 |        0.172 |           0.354 |        1.162 |      0.540 |
| B0      |         0.299 |        0.258 |           0.208 |        0.324 |      0.272 |
| Bv2     |         0.344 |        0.669 |           0.325 |        0.406 |      0.436 |

## RQ3 - held-out composer (Franz Liszt)
Margin = similarity to the held-out composer minus similarity to the closest named composer (scorer embeddings; held-out centroid from pieces never used for conditioning). `*` marks a shift vs baseline whose CI excludes 0.
| model               | condition                     | margin                  | shift_vs_baseline      |
|:--------------------|:------------------------------|:------------------------|:-----------------------|
| real held-out music | -                             | -0.124 [-0.162, -0.090] |                        |
| C                   | held-out style summary        | -0.727 [-0.845, -0.612] | 0.184 [0.057, 0.304] * |
| C                   | no style (null)               | -0.911 [-1.028, -0.792] | (baseline)             |
| D                   | held-out reference bars       | -0.875 [-0.990, -0.757] | 0.042 [-0.076, 0.167]  |
| D                   | reference = prompt's composer | -0.917 [-1.043, -0.788] | (baseline)             |

## Listening test
`listening_test/`: two-choice questions with clips from model B0 plus one real control per composer. See INSTRUCTIONS.txt; `answer_key.csv` is the key.

Figures: `confusion.png`, `style_strength_curve.png`, `training_curves.png`.

## v3 setup
B, C, D fine-tuned from P (pretrained on Aria-MIDI, no style labels); A and B0 from scratch; Bv2 = v2's model B. Validation loss is on MAESTRO validation for generators, Aria held-back files for P (not comparable across the two). Note: 'B - Bv2' mixes pretraining, extra composer data and balanced sampling; 'B - B0' isolates pretraining.

## Training data (tokens, millions; share of training chunks)
| composer                |   maestro_tokens_M |   aria_tokens_M |   v2_share_% |   v3_share_% |
|:------------------------|-------------------:|----------------:|-------------:|-------------:|
| Johann Sebastian Bach   |              1.170 |           5.810 |        6.500 |       20.000 |
| Wolfgang Amadeus Mozart |              0.440 |           3.430 |        2.500 |       20.000 |
| Fr¨¦d¨¦ric Chopin         |              2.770 |           3.010 |       15.500 |       20.000 |
| Claude Debussy          |              0.500 |           1.010 |        2.800 |       20.000 |
| OTHER                   |             12.970 |           0.000 |       72.700 |       20.000 |
| pretraining (P)         |              0.000 |         164.710 |      nan     |      nan     |

## Training runs
| model   | start   |   steps |   best_val_loss |   last_val_loss | early_stopped   |
|:--------|:--------|--------:|----------------:|----------------:|:----------------|
| P       | -       |   15000 |           1.901 |           1.901 | False           |
| A       | scratch |    8000 |           2.197 |           2.197 | False           |
| B       | P       |    8000 |           1.969 |           1.969 | False           |
| C       | P       |    8000 |           1.969 |           1.970 | False           |
| D       | P       |    8000 |           1.967 |           1.967 | False           |
| B0      | scratch |    8000 |           2.106 |           2.106 | False           |
| Bv2     | v2 run  |    6000 |           2.160 |           2.160 | True            |