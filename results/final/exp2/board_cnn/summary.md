Players scored: 60,000 (one per side of each game).
Low band 1100:1299: 8158 players, 90.5% assigned to the low model.
High band 2100:2299: 8136 players, 96.3% assigned to the high model.
ROC-AUC separating the two bands: 0.980

Separation by number of the player's moves used:
| moves_used   |   n_low |   n_high |   acc_low |   acc_high |   auc |
|:-------------|--------:|---------:|----------:|-----------:|------:|
| 5            |    8158 |     8136 |     0.810 |      0.885 | 0.927 |
| 10           |    8158 |     8136 |     0.875 |      0.928 | 0.967 |
| 20           |    8158 |     8136 |     0.906 |      0.955 | 0.980 |
| 40           |    8158 |     8136 |     0.905 |      0.962 | 0.981 |
| all          |    8158 |     8136 |     0.905 |      0.963 | 0.980 |

Per-move separation (high-band players minus low-band players) by ply_bucket:
| ply_bucket   |   high |    low |   separation |
|:-------------|-------:|-------:|-------------:|
| 0-9          |  0.500 | -0.593 |        1.093 |
| 10-19        |  0.594 | -0.513 |        1.107 |
| 20-29        |  0.484 | -0.400 |        0.884 |
| 30-39        |  0.391 | -0.300 |        0.691 |
| 40-49        |  0.355 | -0.247 |        0.601 |
| 50-59        |  0.330 | -0.190 |        0.520 |
| 60-79        |  0.283 | -0.164 |        0.447 |
| 80+          |  0.195 | -0.100 |        0.295 |

Per-move separation (high-band players minus low-band players) by legal_bucket:
| legal_bucket   |   high |    low |   separation |
|:---------------|-------:|-------:|-------------:|
| 1              |  0.000 |  0.000 |        0.000 |
| 2-5            |  0.138 | -0.115 |        0.252 |
| 6-10           |  0.194 | -0.161 |        0.355 |
| 11-20          |  0.274 | -0.215 |        0.489 |
| 21-30          |  0.389 | -0.385 |        0.773 |
| 31-40          |  0.448 | -0.414 |        0.862 |
| 41+            |  0.450 | -0.387 |        0.837 |

Per-move separation (high-band players minus low-band players) by phase:
| phase      |   high |    low |   separation |
|:-----------|-------:|-------:|-------------:|
| opening    |  0.547 | -0.554 |        1.101 |
| middlegame |  0.370 | -0.295 |        0.666 |
| endgame    |  0.244 | -0.140 |        0.384 |
