# Status of the final results

Written 2026-11-29 by `python -m chesslstm.eval.final`.

## Steps

| Step | Result | Detail |
|---|---|---|
| exp1 1200 | done | 122 s |
| exp1 2200 | done | 37 s |
| context | done | 48 s |
| context: where history helps | done | 103 s |
| model size | done | 38 s |
| embedding size | done | 19 s |
| data size | done | 45 s |
| shuffle | done | 48 s |
| exp2 board_cnn | done | 18 s |
| exp2 lstm | done | 10 s |
| exp2 hybrid | done | 9 s |
| all runs | done | 283 s |
| checkpoints | done | chess_checkpoints.tar.gz (125 MB): board_cnn, board_cnn_2200, hybrid, hybrid_2200, lstm, lstm_2200 |

## Training runs

- **checkpoint**: 2 of 2 finished.
- **exp1**: 6 of 6 finished.
- **context**: 10 of 10 finished.
- **sizes**: 21 of 21 finished.
- **transformer**: 1 of 1 finished.

## Shuffle ablation

No finished whole-game model is waiting for it.

## To complete

Nothing: every planned run is finished and summarised.
