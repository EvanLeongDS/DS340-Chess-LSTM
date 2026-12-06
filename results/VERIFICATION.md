# Verification of the code

This page records what was run on a laptop on November 25 to check the code for the remaining stages (shuffle ablation, sweeps, Transformer, final results build, demo). The full pipeline was then run on BU SCC on November 28 and 29; the last section records how that run went. This is not a results page: the results are in [RESULTS.md](../RESULTS.md).

## Summary of the laptop checks, November 25

| Check | Result |
|---|---|
| Unit and leakage tests (`pytest`) | 36 of 36 passed |
| End-to-end smoke test (`python scripts/smoke.py`) | passed, 60 of 60 steps |
| Final results build on the smoke runs (`python -m chesslstm.eval.final`) | 13 of 13 steps done, 0 failed |
| Shuffle-ablation control equals the normal predictions | exact on 4 of 4 models tested |
| SCC job scripts (`scc/*.sh`, `scc/*.qsub`) | shell syntax valid; run names match the results build |
| SCC job chaining (`-hold_jid`) | not tested on the laptop, which has no scheduler; it worked on SCC on November 28 (last section) |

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

## Full run on BU SCC, November 28 and 29

Everything was set up from scratch in a second SCC account and run end to end: data, 40 training runs, Experiment 2 scoring, the shuffle ablation and the final results build.

| Check | Result |
|---|---|
| Unit and leakage tests on SCC (`pytest`) | 36 of 36 passed |
| Smoke test on a GPU node (Tesla V100) | passed |
| Data job | the same number of games and positions in every split as the November 16–18 dataset |
| Training runs | 40 of 40 finished |
| Resuming a run | the hybrid with 32 moves of history hit the 12-hour limit after epoch 9; a second job resumed it and finished epoch 10 |
| Job chaining (`-hold_jid`) | training waited for the data job; Experiment 2, the shuffle ablation and the final build each waited for the jobs before them |
| Final results build (`chess_final`) | every step done, none failed ([STATUS.md](final/STATUS.md)) |
| Agreement with the November 16–18 runs | all 24 repeated accuracies within 0.6 percentage points; 7 identical to four decimals |

The November 16–18 accuracies are kept in [test_top1.csv](test_top1.csv). Every number in [RESULTS.md](../RESULTS.md) comes from the November 28 and 29 run, in [results/final/](final/README.md).

Two problems came up and were fixed in the scripts:

- **PyTorch build.** The default wheel has no support for the V100 GPUs SCC often assigns, so `scc/setup.sh` now installs the CUDA 12.6 build.
- **Queueing training behind the data job.** `scc/submit.sh` now takes `HOLD=chess_parse`, so the training jobs can be submitted before the data job has finished.

One problem is not fixed in the scripts: the SCC login node has a 2 GB `/tmp`, which `pip install torch` fills. Running the setup with `TMPDIR` pointing at project space and `PIP_NO_CACHE_DIR=1` avoids it:

```bash
mkdir -p /projectnb/<project>/<user>/tmp
TMPDIR=/projectnb/<project>/<user>/tmp PIP_NO_CACHE_DIR=1 bash scc/setup.sh
```
