# Verification of the code, November 25, 2026

This page records what was run on a laptop on November 25 to check the code for the remaining stages (shuffle ablation, sweeps, Transformer, final results build, demo). It is not a results page. The project's real results are in [RESULTS.md](../RESULTS.md), and the experiments added on November 25 have not been run yet.

## Summary

| Check | Result |
|---|---|
| Unit and leakage tests (`pytest`) | 36 of 36 passed |
| End-to-end smoke test (`python scripts/smoke.py`) | passed, 60 of 60 steps |
| Final results build on the smoke runs (`python -m chesslstm.eval.final`) | 13 of 13 steps done, 0 failed |
| Shuffle-ablation control equals the normal predictions | exact on 4 of 4 models tested |
| SCC job scripts (`scc/*.sh`, `scc/*.qsub`) | shell syntax valid; run names match the results build |
| SCC job chaining (`-hold_jid`) | not tested: there is no scheduler on a laptop |

Environment: Apple M5 Pro, CPU only, Python 3.14.7, PyTorch 2.15.0, python-chess 1.11.2.

## What the smoke test covers

It downloads the first 60 MB of the April 2017 Lichess archive and runs every stage on a few thousand games with tiny models. Its accuracy numbers mean nothing; it checks that each stage runs and that its output feeds the next one.

| Stage | What ran |
|---|---|
| Data | parse into the 1200, 2200 and mixed-rating sets (3,000 / 1,430 / 600 games), per-position features for three test sets |
| Training | 15 runs: board CNN, board MLP, LSTM, GRU, Transformer, hybrid; hybrid with 0 and 2 moves of history; LSTM with 8 moves; two model sizes, one embedding size, two training-set sizes; an LSTM on the 2200 band |
| Scoring | 37 prediction runs: every model on its test set, both baselines, cross-band and mixed-rating sets, and 16 shuffle-ablation files |
| Reports | Experiment 1 report, context-length sweep, rating-band experiment |
| Final build | all of the above again through `chesslstm.eval.final`: 42 figures and 14 Markdown pages, plus the checkpoint archive for the demo |
| Demo | both rating bands side by side from a given position |

## Shuffle-ablation control

The control scores the true move order on the same sampled positions as the shuffled versions. It has to reproduce the normal test predictions, otherwise the measured effect of shuffling includes something else.

| Model | Positions | Same rank for the move played | Largest difference in log-probability |
|---|---|---|---|
| LSTM (whole game) | 2,000 | 100% | 0 |
| Transformer (whole game) | 2,000 | 100% | 4.8e-07 |
| Hybrid (whole game) | 2,000 | 100% | 0 |
| LSTM (last 8 moves) | 2,000 | 100% | 0 |

Before the fix on November 25, the control for the whole-game LSTM matched on 63% of positions and its top-1 accuracy fell from 13.0% to 9.7% with no shuffling. No ablation had been run with that version.

## Tests

| Area | Tests | What they check |
|---|---|---|
| Vocabulary and parsing | 3 | all legal moves are in the vocabulary; parsed games replay to the same position; comments stripped and clocks read |
| Board encoding | 1 | the 18 planes match the board at every move of a game |
| Batches | 2 | inputs are the targets shifted by one; a history window holds exactly the last k moves |
| No future leakage | 4 | LSTM, GRU, Transformer and hybrid: changing later moves does not change earlier predictions |
| Board-only models | 2 | MLP and CNN ignore the move history |
| Scoring | 2 | legal-move masking and ranks; bootstrap intervals and metric columns |
| Baselines | 1 | most common move and opening book |
| Shuffle ablation | 6 | shuffles keep the same moves; single-position scoring equals whole-game scoring (3 models); the control equals the normal predictions (2 models) |
| Demo | 10 | demo inputs match the training layout (9 cases); a scripted game with two models |
| Sweeps and results build | 4 | setting overrides have the right types; results table, cross-band table and status page; sweep and shuffle figures |
| SCC stages | 1 | `scc/submit.sh` submits exactly the runs the results build expects, and the final job waits for the others |

## Results that exist today

These are the November 18 numbers from [RESULTS.md](../RESULTS.md), unchanged. Top-1 accuracy with the legal-move mask, 1200-rated test games (1,509,212 positions).

| Model | Sees | Top-1 |
|---|---|---|
| Random legal move | | 7.2% |
| Most common move | | 11.6% |
| Opening book | | 15.6% |
| LSTM | history | 37.0% |
| GRU | history | 37.5% |
| Board MLP | board | 40.3% |
| Hybrid | board + history | 46.1% |
| Board CNN | board | 47.5% |

Each model also predicts its own rating band best: the own-band advantage is 4.5 to 9.4 percentage points across the board CNN, hybrid and LSTM.

## Results that do not exist yet

Context-length sweep beyond the two partial rows, shuffle ablation, model-size, embedding-size and training-set-size sweeps, the Transformer, confidence intervals and breakdown figures, and the player-level rating classification. `bash scc/submit.sh ds340 rest` on SCC runs what is left and writes everything to `results/final/` (see [RESULTS.md](../RESULTS.md#still-to-come)).
