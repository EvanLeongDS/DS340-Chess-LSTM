Players scored: 60,000 (one per side of each game).
Low band 1100:1299: 8158 players, 87.7% assigned to the low model.
High band 2100:2299: 8136 players, 94.9% assigned to the high model.
ROC-AUC separating the two bands: 0.973

Separation by number of the player's moves used:
| moves_used   |   n_low |   n_high |   acc_low |   acc_high |   auc |
|:-------------|--------:|---------:|----------:|-----------:|------:|
| 5            |    8158 |     8136 |     0.822 |      0.880 | 0.927 |
| 10           |    8158 |     8136 |     0.877 |      0.920 | 0.964 |
| 20           |    8158 |     8136 |     0.890 |      0.944 | 0.975 |
| 40           |    8158 |     8136 |     0.882 |      0.949 | 0.974 |
| all          |    8158 |     8136 |     0.877 |      0.949 | 0.973 |

Per-move separation (high-band players minus low-band players) by ply_bucket:
| ply_bucket   |   high |    low |   separation |
|:-------------|-------:|-------:|-------------:|
| 0-9          |  0.485 | -0.601 |        1.086 |
| 10-19        |  0.566 | -0.432 |        0.998 |
| 20-29        |  0.450 | -0.287 |        0.738 |
| 30-39        |  0.349 | -0.193 |        0.542 |
| 40-49        |  0.306 | -0.147 |        0.453 |
| 50-59        |  0.283 | -0.106 |        0.389 |
| 60-79        |  0.249 | -0.069 |        0.318 |
| 80+          |  0.174 | -0.040 |        0.214 |

Per-move separation (high-band players minus low-band players) by legal_bucket:
| legal_bucket   |   high |    low |   separation |
|:---------------|-------:|-------:|-------------:|
| 1              |  0.000 |  0.000 |        0.000 |
| 2-5            |  0.106 | -0.087 |        0.193 |
| 6-10           |  0.164 | -0.098 |        0.261 |
| 11-20          |  0.265 | -0.144 |        0.410 |
| 21-30          |  0.356 | -0.299 |        0.654 |
| 31-40          |  0.415 | -0.332 |        0.747 |
| 41+            |  0.399 | -0.300 |        0.698 |

Per-move separation (high-band players minus low-band players) by phase:
| phase      |   high |    low |   separation |
|:-----------|-------:|-------:|-------------:|
| opening    |  0.525 | -0.518 |        1.043 |
| middlegame |  0.326 | -0.195 |        0.522 |
| endgame    |  0.225 | -0.054 |        0.279 |
