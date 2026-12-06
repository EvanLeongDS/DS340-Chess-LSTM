Players scored: 60,000 (one per side of each game).
Low band 1100:1299: 8158 players, 87.3% assigned to the low model.
High band 2100:2299: 8136 players, 93.1% assigned to the high model.
ROC-AUC separating the two bands: 0.964

Separation by number of the player's moves used:
| moves_used   |   n_low |   n_high |   acc_low |   acc_high |   auc |
|:-------------|--------:|---------:|----------:|-----------:|------:|
| 5            |    8158 |     8136 |     0.823 |      0.874 | 0.927 |
| 10           |    8158 |     8136 |     0.881 |      0.913 | 0.963 |
| 20           |    8158 |     8136 |     0.898 |      0.927 | 0.971 |
| 40           |    8158 |     8136 |     0.880 |      0.932 | 0.967 |
| all          |    8158 |     8136 |     0.873 |      0.931 | 0.964 |

Per-move separation (high-band players minus low-band players) by ply_bucket:
| ply_bucket   |   high |    low |   separation |
|:-------------|-------:|-------:|-------------:|
| 0-9          |  0.485 | -0.586 |        1.071 |
| 10-19        |  0.531 | -0.422 |        0.952 |
| 20-29        |  0.371 | -0.260 |        0.631 |
| 30-39        |  0.267 | -0.172 |        0.438 |
| 40-49        |  0.224 | -0.102 |        0.326 |
| 50-59        |  0.192 | -0.063 |        0.255 |
| 60-79        |  0.178 | -0.027 |        0.204 |
| 80+          |  0.122 | -0.021 |        0.143 |

Per-move separation (high-band players minus low-band players) by legal_bucket:
| legal_bucket   |   high |    low |   separation |
|:---------------|-------:|-------:|-------------:|
| 1              |  0.000 |  0.000 |        0.000 |
| 2-5            |  0.063 | -0.037 |        0.100 |
| 6-10           |  0.133 | -0.014 |        0.146 |
| 11-20          |  0.213 | -0.077 |        0.290 |
| 21-30          |  0.296 | -0.260 |        0.556 |
| 31-40          |  0.354 | -0.315 |        0.670 |
| 41+            |  0.321 | -0.330 |        0.652 |

Per-move separation (high-band players minus low-band players) by phase:
| phase      |   high |    low |   separation |
|:-----------|-------:|-------:|-------------:|
| opening    |  0.508 | -0.505 |        1.013 |
| middlegame |  0.254 | -0.158 |        0.413 |
| endgame    |  0.146 | -0.032 |        0.178 |
