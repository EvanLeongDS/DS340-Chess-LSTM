# Final results

Written 2026-11-29 by `python -m chesslstm.eval.final`. Do not edit by hand; rerun the command instead. [STATUS.md](STATUS.md) lists what is still missing.

Top-1, top-3 and top-5 are the share of positions where the move played is among the model's 1, 3 or 5 most likely moves. Columns ending in `_m` use the legal-move mask. `_lo` and `_hi` are 95% intervals from resampling whole games. `nll_m` is the average negative log-probability of the move played, in nats.

## Experiment 1: 1200-rated test games

Test set: band 1200, 24,500 games, 1,509,212 positions.
Random legal move: top-1 0.072, top-3 0.182, top-5 0.263.

Columns ending in _m use the legal-move mask.

| model                 |   top1 |   top3 |   top5 |   top1_m |   top3_m |   top5_m |   legal_rate |   nll_m |
|:----------------------|-------:|-------:|-------:|---------:|---------:|---------:|-------------:|--------:|
| baseline_unigram_1200 |  0.013 |  0.038 |  0.061 |    0.116 |    0.263 |    0.350 |        0.080 |   3.424 |
| baseline_book_1200    |  0.062 |  0.102 |  0.126 |    0.156 |    0.297 |    0.379 |        0.149 |   3.298 |
| board_mlp             |  0.388 |  0.653 |  0.766 |    0.402 |    0.671 |    0.782 |        0.966 |   1.979 |
| board_cnn             |  0.475 |  0.755 |  0.856 |    0.475 |    0.755 |    0.856 |        0.999 |   1.684 |
| lstm                  |  0.341 |  0.585 |  0.698 |    0.370 |    0.629 |    0.742 |        0.908 |   2.122 |
| gru                   |  0.340 |  0.584 |  0.698 |    0.369 |    0.629 |    0.742 |        0.910 |   2.120 |
| transformer           |  0.309 |  0.534 |  0.641 |    0.344 |    0.590 |    0.701 |        0.874 |   2.334 |
| hybrid                |  0.459 |  0.729 |  0.829 |    0.461 |    0.734 |    0.834 |        0.994 |   1.780 |

![acc_by_phase](exp1_1200/acc_by_phase.png)

![acc_by_ply_bucket](exp1_1200/acc_by_ply_bucket.png)

![acc_by_legal_bucket](exp1_1200/acc_by_legal_bucket.png)

![gain_heatmap_ply](exp1_1200/gain_heatmap_ply.png)

![training_curves](exp1_1200/training_curves.png)

More figures: [acc_by_book_exit](exp1_1200/acc_by_book_exit.png), [acc_by_clock_bucket](exp1_1200/acc_by_clock_bucket.png), [acc_by_move_type](exp1_1200/acc_by_move_type.png), [acc_by_progress_bucket](exp1_1200/acc_by_progress_bucket.png), [acc_unmasked_by_legal_bucket](exp1_1200/acc_unmasked_by_legal_bucket.png), [entropy_by_legal_bucket](exp1_1200/entropy_by_legal_bucket.png), [gain_heatmap_phase](exp1_1200/gain_heatmap_phase.png), [legal_rate_by_ply](exp1_1200/legal_rate_by_ply.png).

## Experiment 1: 2200-rated test games

Test set: band 2200, 10,152 games, 820,893 positions.
Random legal move: top-1 0.061, top-3 0.160, top-5 0.240.

Columns ending in _m use the legal-move mask.

| model                 |   top1 |   top3 |   top5 |   top1_m |   top3_m |   top5_m |   legal_rate |   nll_m |
|:----------------------|-------:|-------:|-------:|---------:|---------:|---------:|-------------:|--------:|
| baseline_unigram_2200 |  0.011 |  0.032 |  0.051 |    0.106 |    0.235 |    0.332 |        0.054 |   3.437 |
| baseline_book_2200    |  0.070 |  0.108 |  0.133 |    0.150 |    0.283 |    0.374 |        0.132 |   3.255 |
| board_cnn_2200        |  0.515 |  0.801 |  0.895 |    0.516 |    0.802 |    0.896 |        0.999 |   1.487 |
| lstm_2200             |  0.357 |  0.596 |  0.704 |    0.381 |    0.634 |    0.744 |        0.919 |   2.088 |
| hybrid_2200           |  0.477 |  0.755 |  0.854 |    0.480 |    0.760 |    0.859 |        0.993 |   1.661 |

![acc_by_phase](exp1_2200/acc_by_phase.png)

![acc_by_ply_bucket](exp1_2200/acc_by_ply_bucket.png)

![acc_by_legal_bucket](exp1_2200/acc_by_legal_bucket.png)

![gain_heatmap_ply](exp1_2200/gain_heatmap_ply.png)

![training_curves](exp1_2200/training_curves.png)

More figures: [acc_by_book_exit](exp1_2200/acc_by_book_exit.png), [acc_by_clock_bucket](exp1_2200/acc_by_clock_bucket.png), [acc_by_move_type](exp1_2200/acc_by_move_type.png), [acc_by_progress_bucket](exp1_2200/acc_by_progress_bucket.png), [acc_unmasked_by_legal_bucket](exp1_2200/acc_unmasked_by_legal_bucket.png), [entropy_by_legal_bucket](exp1_2200/entropy_by_legal_bucket.png), [gain_heatmap_phase](exp1_2200/gain_heatmap_phase.png), [legal_rate_by_ply](exp1_2200/legal_rate_by_ply.png).

## Context length

`context_k` is the number of past moves the model can see; empty means the whole game.

| run        | model   |   context_k |   hidden |   layers |   emb |   params_M |   n_positions |   top1 |   top1_m |   top1_m_lo |   top1_m_hi |   top3_m |   top5_m |   legal_rate |   nll_m |
|:-----------|:--------|------------:|---------:|---------:|------:|-----------:|--------------:|-------:|---------:|------------:|------------:|---------:|---------:|-------------:|--------:|
| hybrid_k0  | hybrid  |           0 |      512 |        2 |   128 |      5.770 |       1509212 |  0.465 |    0.467 |       0.466 |       0.468 |    0.742 |    0.842 |        0.997 |   1.748 |
| hybrid_k1  | hybrid  |           1 |      512 |        2 |   128 |      5.770 |       1509212 |  0.468 |    0.470 |       0.469 |       0.471 |    0.745 |    0.845 |        0.994 |   1.729 |
| hybrid_k16 | hybrid  |          16 |      512 |        2 |   128 |      5.770 |       1509212 |  0.475 |    0.476 |       0.475 |       0.477 |    0.750 |    0.848 |        0.997 |   1.716 |
| hybrid_k2  | hybrid  |           2 |      512 |        2 |   128 |      5.770 |       1509212 |  0.475 |    0.477 |       0.476 |       0.478 |    0.750 |    0.849 |        0.997 |   1.711 |
| hybrid_k32 | hybrid  |          32 |      512 |        2 |   128 |      5.770 |       1509212 |  0.475 |    0.476 |       0.475 |       0.477 |    0.749 |    0.848 |        0.997 |   1.717 |
| hybrid_k4  | hybrid  |           4 |      512 |        2 |   128 |      5.770 |       1509212 |  0.476 |    0.477 |       0.476 |       0.478 |    0.751 |    0.849 |        0.997 |   1.710 |
| hybrid_k8  | hybrid  |           8 |      512 |        2 |   128 |      5.770 |       1509212 |  0.474 |    0.476 |       0.475 |       0.477 |    0.749 |    0.847 |        0.997 |   1.718 |
| lstm_k16   | lstm    |          16 |      512 |        2 |   256 |      5.190 |       1509212 |  0.319 |    0.357 |       0.356 |       0.357 |    0.602 |    0.710 |        0.863 |   2.316 |
| lstm_k32   | lstm    |          32 |      512 |        2 |   256 |      5.190 |       1509212 |  0.345 |    0.373 |       0.372 |       0.374 |    0.632 |    0.743 |        0.910 |   2.136 |
| lstm_k8    | lstm    |           8 |      512 |        2 |   256 |      5.190 |       1509212 |  0.275 |    0.326 |       0.325 |       0.327 |    0.559 |    0.665 |        0.791 |   2.570 |
| hybrid     | hybrid  |             |      512 |        2 |   128 |      5.770 |       1509212 |  0.459 |    0.461 |       0.461 |       0.462 |    0.734 |    0.834 |        0.994 |   1.780 |
| lstm       | lstm    |             |      512 |        2 |   256 |      5.190 |       1509212 |  0.341 |    0.370 |       0.369 |       0.371 |    0.629 |    0.742 |        0.908 |   2.122 |

![top1_by_context_k](context/top1_by_context_k.png)

## Where history helps: hybrid with the longest context against no history

Test set: band 1200, 24,500 games, 1,509,212 positions.
Random legal move: top-1 0.072, top-3 0.182, top-5 0.263.

Columns ending in _m use the legal-move mask.

| model      |   top1 |   top3 |   top5 |   top1_m |   top3_m |   top5_m |   legal_rate |   nll_m |
|:-----------|-------:|-------:|-------:|---------:|---------:|---------:|-------------:|--------:|
| hybrid_k0  |  0.465 |  0.739 |  0.840 |    0.467 |    0.742 |    0.842 |        0.997 |   1.748 |
| hybrid_k1  |  0.468 |  0.740 |  0.840 |    0.470 |    0.745 |    0.845 |        0.994 |   1.729 |
| hybrid_k2  |  0.475 |  0.747 |  0.846 |    0.477 |    0.750 |    0.849 |        0.997 |   1.711 |
| hybrid_k4  |  0.476 |  0.748 |  0.846 |    0.477 |    0.751 |    0.849 |        0.997 |   1.710 |
| hybrid_k8  |  0.474 |  0.747 |  0.845 |    0.476 |    0.749 |    0.847 |        0.997 |   1.718 |
| hybrid_k16 |  0.475 |  0.747 |  0.845 |    0.476 |    0.750 |    0.848 |        0.997 |   1.716 |
| hybrid_k32 |  0.475 |  0.747 |  0.845 |    0.476 |    0.749 |    0.848 |        0.997 |   1.717 |

![gain_heatmap_ply](context/hybrid_slices/gain_heatmap_ply.png)

![gain_heatmap_phase](context/hybrid_slices/gain_heatmap_phase.png)

![acc_by_ply_bucket](context/hybrid_slices/acc_by_ply_bucket.png)

More figures: [acc_by_book_exit](context/hybrid_slices/acc_by_book_exit.png), [acc_by_clock_bucket](context/hybrid_slices/acc_by_clock_bucket.png), [acc_by_legal_bucket](context/hybrid_slices/acc_by_legal_bucket.png), [acc_by_move_type](context/hybrid_slices/acc_by_move_type.png), [acc_by_phase](context/hybrid_slices/acc_by_phase.png), [acc_by_progress_bucket](context/hybrid_slices/acc_by_progress_bucket.png), [acc_unmasked_by_legal_bucket](context/hybrid_slices/acc_unmasked_by_legal_bucket.png), [entropy_by_legal_bucket](context/hybrid_slices/entropy_by_legal_bucket.png), [legal_rate_by_ply](context/hybrid_slices/legal_rate_by_ply.png), [training_curves](context/hybrid_slices/training_curves.png).

## Shuffle ablation

The move history is reordered at test time. `change` is shuffled minus true order, on the same positions.

| run         | shuffle      |   n_positions |   top1_true_order |   top1_shuffled |   change |   change_lo |   change_hi |
|:------------|:-------------|--------------:|------------------:|----------------:|---------:|------------:|------------:|
| gru         | keep_last2   |         50000 |             0.374 |           0.266 |   -0.108 |      -0.112 |      -0.104 |
| gru         | within_color |         50000 |             0.374 |           0.200 |   -0.174 |      -0.178 |      -0.169 |
| gru         | reverse      |         50000 |             0.374 |           0.148 |   -0.226 |      -0.231 |      -0.222 |
| hybrid      | keep_last2   |         50000 |             0.460 |           0.460 |   -0.000 |      -0.002 |       0.001 |
| hybrid      | within_color |         50000 |             0.460 |           0.449 |   -0.011 |      -0.013 |      -0.009 |
| hybrid      | reverse      |         50000 |             0.460 |           0.446 |   -0.015 |      -0.017 |      -0.012 |
| lstm        | keep_last2   |         50000 |             0.376 |           0.276 |   -0.100 |      -0.104 |      -0.096 |
| lstm        | within_color |         50000 |             0.376 |           0.201 |   -0.174 |      -0.179 |      -0.170 |
| lstm        | reverse      |         50000 |             0.376 |           0.157 |   -0.218 |      -0.223 |      -0.214 |
| transformer | keep_last2   |         50000 |             0.341 |           0.264 |   -0.078 |      -0.081 |      -0.074 |
| transformer | within_color |         50000 |             0.341 |           0.204 |   -0.138 |      -0.142 |      -0.133 |
| transformer | reverse      |         50000 |             0.341 |           0.158 |   -0.183 |      -0.188 |      -0.179 |

![shuffle](shuffle/shuffle.png)

## Model size (LSTM, 50,000 training games)

| run           | model   |   max_train_games |   hidden |   layers |   emb |   params_M |   n_positions |   top1 |   top1_m |   top1_m_lo |   top1_m_hi |   top3_m |   top5_m |   legal_rate |   nll_m |
|:--------------|:--------|------------------:|---------:|---------:|------:|-----------:|--------------:|-------:|---------:|------------:|------------:|---------:|---------:|-------------:|--------:|
| lstm_h1024_l1 | lstm    |             50000 |     1024 |        1 |   256 |      7.780 |       1509212 |  0.276 |    0.318 |       0.317 |       0.319 |    0.554 |    0.664 |        0.833 |   2.571 |
| lstm_h1024_l2 | lstm    |             50000 |     1024 |        2 |   256 |     16.170 |       1509212 |  0.279 |    0.321 |       0.320 |       0.322 |    0.559 |    0.670 |        0.833 |   2.578 |
| lstm_h1024_l3 | lstm    |             50000 |     1024 |        3 |   256 |     24.570 |       1509212 |  0.287 |    0.327 |       0.326 |       0.328 |    0.568 |    0.680 |        0.849 |   2.534 |
| lstm_h256_l1  | lstm    |             50000 |      256 |        1 |   256 |      1.540 |       1509212 |  0.238 |    0.291 |       0.290 |       0.292 |    0.514 |    0.623 |        0.764 |   2.693 |
| lstm_h256_l2  | lstm    |             50000 |      256 |        2 |   256 |      2.060 |       1509212 |  0.233 |    0.291 |       0.290 |       0.292 |    0.514 |    0.622 |        0.733 |   2.712 |
| lstm_h256_l3  | lstm    |             50000 |      256 |        3 |   256 |      2.590 |       1509212 |  0.233 |    0.291 |       0.290 |       0.291 |    0.514 |    0.622 |        0.741 |   2.714 |
| lstm_h512_l1  | lstm    |             50000 |      512 |        1 |   256 |      3.090 |       1509212 |  0.260 |    0.307 |       0.306 |       0.308 |    0.538 |    0.648 |        0.806 |   2.610 |
| lstm_h512_l2  | lstm    |             50000 |      512 |        2 |   256 |      5.190 |       1509212 |  0.262 |    0.311 |       0.310 |       0.312 |    0.542 |    0.651 |        0.796 |   2.614 |
| lstm_h512_l3  | lstm    |             50000 |      512 |        3 |   256 |      7.300 |       1509212 |  0.267 |    0.314 |       0.313 |       0.315 |    0.548 |    0.658 |        0.807 |   2.584 |

![top1_by_hidden](model_size/top1_by_hidden.png)

## Embedding size (LSTM, 50,000 training games)

| run          | model   |   max_train_games |   hidden |   layers |   emb |   params_M |   n_positions |   top1 |   top1_m |   top1_m_lo |   top1_m_hi |   top3_m |   top5_m |   legal_rate |   nll_m |
|:-------------|:--------|------------------:|---------:|---------:|------:|-----------:|--------------:|-------:|---------:|------------:|------------:|---------:|---------:|-------------:|--------:|
| lstm_e128    | lstm    |             50000 |      512 |        2 |   128 |      4.680 |       1509212 |  0.251 |    0.303 |       0.302 |       0.304 |    0.531 |    0.640 |        0.775 |   2.657 |
| lstm_e512    | lstm    |             50000 |      512 |        2 |   512 |      6.220 |       1509212 |  0.271 |    0.317 |       0.316 |       0.318 |    0.552 |    0.662 |        0.814 |   2.554 |
| lstm_e64     | lstm    |             50000 |      512 |        2 |    64 |      4.420 |       1509212 |  0.238 |    0.294 |       0.293 |       0.295 |    0.518 |    0.626 |        0.743 |   2.716 |
| lstm_h512_l2 | lstm    |             50000 |      512 |        2 |   256 |      5.190 |       1509212 |  0.262 |    0.311 |       0.310 |       0.312 |    0.542 |    0.651 |        0.796 |   2.614 |

![top1_by_emb](embedding/top1_by_emb.png)

## Training-set size

| run               | model     |   max_train_games |   hidden |   layers |   emb |   params_M |   n_positions |   top1 |   top1_m |   top1_m_lo |   top1_m_hi |   top3_m |   top5_m |   legal_rate |   nll_m |
|:------------------|:----------|------------------:|---------:|---------:|------:|-----------:|--------------:|-------:|---------:|------------:|------------:|---------:|---------:|-------------:|--------:|
| board_cnn_n10000  | board_cnn |             10000 |          |        6 |       |      5.840 |       1509212 |  0.300 |    0.322 |       0.321 |       0.323 |    0.572 |    0.689 |        0.939 |   2.424 |
| board_cnn_n100000 | board_cnn |            100000 |          |        6 |       |      5.840 |       1509212 |  0.441 |    0.443 |       0.441 |       0.444 |    0.722 |    0.828 |        0.996 |   1.840 |
| board_cnn_n30000  | board_cnn |             30000 |          |        6 |       |      5.840 |       1509212 |  0.385 |    0.394 |       0.393 |       0.395 |    0.662 |    0.773 |        0.979 |   2.113 |
| hybrid_n10000     | hybrid    |             10000 |      512 |        2 |   128 |      5.770 |       1509212 |  0.255 |    0.293 |       0.292 |       0.294 |    0.524 |    0.638 |        0.864 |   2.607 |
| hybrid_n100000    | hybrid    |            100000 |      512 |        2 |   128 |      5.770 |       1509212 |  0.420 |    0.426 |       0.425 |       0.427 |    0.691 |    0.795 |        0.984 |   1.944 |
| hybrid_n30000     | hybrid    |             30000 |      512 |        2 |   128 |      5.770 |       1509212 |  0.350 |    0.369 |       0.368 |       0.370 |    0.617 |    0.725 |        0.948 |   2.252 |
| lstm_n10000       | lstm      |             10000 |      512 |        2 |   256 |      5.190 |       1509212 |  0.190 |    0.262 |       0.261 |       0.263 |    0.471 |    0.577 |        0.629 |   3.015 |
| lstm_n100000      | lstm      |            100000 |      512 |        2 |   256 |      5.190 |       1509212 |  0.296 |    0.336 |       0.335 |       0.337 |    0.579 |    0.690 |        0.854 |   2.392 |
| lstm_n30000       | lstm      |             30000 |      512 |        2 |   256 |      5.190 |       1509212 |  0.235 |    0.293 |       0.292 |       0.294 |    0.517 |    0.624 |        0.738 |   2.763 |
| lstm              | lstm      |                   |      512 |        2 |   256 |      5.190 |       1509212 |  0.341 |    0.370 |       0.369 |       0.371 |    0.629 |    0.742 |        0.908 |   2.122 |
| hybrid            | hybrid    |                   |      512 |        2 |   128 |      5.770 |       1509212 |  0.459 |    0.461 |       0.461 |       0.462 |    0.734 |    0.834 |        0.994 |   1.780 |
| board_cnn         | board_cnn |                   |          |        6 |       |      5.840 |       1509212 |  0.475 |    0.475 |       0.474 |       0.476 |    0.755 |    0.856 |        0.999 |   1.684 |

![top1_by_max_train_games](data_size/top1_by_max_train_games.png)

## Experiment 2: each model on each rating band

Top-1 accuracy with the legal-move mask.

| architecture   |   trained on |   1200 test |   2200 test |   mixed test |
|:---------------|-------------:|------------:|------------:|-------------:|
| board_cnn      |         1200 |       0.475 |       0.420 |        0.442 |
| board_cnn      |         2200 |       0.423 |       0.516 |        0.480 |
| lstm           |         1200 |       0.370 |       0.313 |        0.336 |
| lstm           |         2200 |       0.320 |       0.381 |        0.354 |
| hybrid         |         1200 |       0.461 |       0.398 |        0.421 |
| hybrid         |         2200 |       0.409 |       0.480 |        0.450 |

Own-band advantage: accuracy of the model trained on that band minus the model trained on the other band.

| architecture   |   on 1200 games |   on 2200 games |
|:---------------|----------------:|----------------:|
| board_cnn      |          +0.052 |          +0.096 |
| lstm           |          +0.050 |          +0.068 |
| hybrid         |          +0.052 |          +0.082 |

## Experiment 2: classifying players by rating band, board_cnn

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

![score_by_rating](exp2/board_cnn/score_by_rating.png)

## Experiment 2: classifying players by rating band, lstm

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

![score_by_rating](exp2/lstm/score_by_rating.png)

## Experiment 2: classifying players by rating band, hybrid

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

![score_by_rating](exp2/hybrid/score_by_rating.png)

## Every run

[all_runs.csv](all_runs.csv) has one row per prediction file, and `runs/<name>/` holds each run's config and training log.
