# Results

Evan Leong and Nemai Anand, DS340, Fall 2026

Results as of November 18, 2026. Every number here is a test-set result printed by `chesslstm.eval.predict` when a training job finished, collected in [results/test_top1.csv](results/test_top1.csv). Still to come: the context-length sweep for 1 to 32 moves, confidence intervals and slice figures for every model, the player-level rating classification, the shuffle ablation, the size sweeps and the Transformer. The code for all of these is in place and one command on SCC produces them (see [Still to come](#still-to-come)).

## Main findings

1. **Seeing the board matters more than seeing the move history.** The board-only CNN is the best model on both rating bands: 47.5% top-1 accuracy on 1200-rated games and 51.6% on 2200-rated games. Choosing a legal move at random gives 7.2%.
2. **History-only models are well above the baselines, but 10 points behind the board.** The LSTM (37.0%) and GRU (37.5%) have to reconstruct the position from the moves, and they lose track of it: 9% of the LSTM's top unmasked guesses are illegal moves, against 0.1% for the board CNN.
3. **So far, adding history to a board model has not helped.** The hybrid (board network feeding an LSTM) scores 46.1%. The same hybrid given no history at all scores 46.7%. The context-length sweep, still running, measures this directly.
4. **Each model plays like its training band.** For all three architectures, a model trained on 1200 games beats one trained on 2200 games at predicting 1200 players, and the reverse holds for 2200 players. Each model's advantage on its own band is 4.5 to 9.4 percentage points.

## Data

Rated blitz games from the [Lichess open database](https://database.lichess.org/). Games are standard chess, ended normally or on time, have at least 10 plies, and are truncated at 200 plies. A game belongs to a rating band when both players are inside it. Games are assigned to train, validation or test by a hash of the game id, so no game appears in two splits.

| Set | Source months | Players' ratings | Games | Positions |
|---|---|---|---|---|
| 1200 train / val / test | 2017-04 to 2017-07 | 1100–1299 | 300,000 / 24,504 / 24,500 | 18,423,985 / 1,505,952 / 1,509,212 |
| 2200 train / val / test | 2017-04 to 2017-07 | 2100–2299 | 300,000 / 10,176 / 10,152 | 23,962,703 / 809,567 / 820,893 |
| Mixed-rating test | 2017-08 | 1000–2500, 2,000 games per 100-point bin, players within 100 points of each other | 30,000 | 2,178,209 |

Games between 2200-rated players run longer: about 80 plies on average, against 61 for 1200-rated players.

## Models and training

Each move is one token in UCI notation (`e2e4`), from a fixed vocabulary of all 1,968 geometrically possible moves plus 3 special tokens. Boards are encoded as 18 planes of 8×8: 12 for the pieces, 1 for the side to move, 4 for castling rights and 1 for en passant.

| Model | Sees | Parameters | Trained on | Epochs | Best val loss | Val top-1 | Val top-3 |
|---|---|---|---|---|---|---|---|
| Board MLP | current board | 4.25M | 1200 | 10 | 2.090 | 38.7% | 65.2% |
| Board CNN | current board | 5.84M | 1200 | early stop* | 1.699 | 47.2% | 75.3% |
| LSTM | move history | 5.19M | 1200 | 10 | 2.399 | 34.4% | 59.0% |
| GRU | move history | 5.40M | 1200 | 10 | 2.387 | 34.5% | 59.1% |
| Hybrid | board + move history | 5.77M | 1200 | 10 | 1.830 | 45.9% | 72.9% |
| Board CNN | current board | 5.84M | 2200 | 10 | 1.485 | 51.8% | 80.3% |
| LSTM | move history | 5.19M | 2200 | 10 | 2.328 | 36.3% | 60.0% |
| Hybrid | board + move history | 5.77M | 2200 | 10 | 1.707 | 47.9% | 75.5% |

\*Validation loss stopped improving after epoch 6, which is the checkpoint used for testing. Validation accuracy here is without the legal-move mask.

- **Architectures:**
  - Board MLP: 2 hidden layers of 1,024 units.
  - Board CNN: 6 residual blocks of 128 channels.
  - LSTM and GRU: 256-dimensional move embeddings and 2 layers of 512 units (600 for the GRU, to match the LSTM's parameter count).
  - Hybrid: a smaller CNN (4 blocks, 64 channels) turns the board at each move into a 256-dimensional vector, which is concatenated with the move embedding and fed to a 2-layer LSTM.
- **Training:**
  - AdamW, learning rate 1e-3, weight decay 0.01, 500 warmup steps then cosine decay, gradient clipping at 1.0.
  - Batches of 128 games (sequence models) or 2,048 positions (board models).
  - Up to 10 epochs, stopping early if validation loss fails to improve for 2 epochs; the checkpoint with the lowest validation loss is the one tested.
  - One GPU per run on BU SCC, with mixed precision. The LSTM trains in under 8 minutes.

## Experiment 1: does move history help?

### 1200-rated test games (1,509,212 positions)

![Top-1 accuracy by model](results/figures/exp1_top1_1200.png)

| Model | Sees | Top-1 | Top-3 | Top-5 | Top-1, no mask | Top choice legal | Loss on played move |
|---|---|---|---|---|---|---|---|
| Random legal move | | 7.2% | 18.2% | 26.3% | | | |
| Most common move | | 11.6% | 26.3% | 35.0% | 1.3% | 8.0% | 3.42 |
| Opening book | | 15.6% | 29.7% | 37.9% | 6.2% | 14.9% | 3.30 |
| Board MLP | board | 40.3% | | | 38.9% | | |
| **Board CNN** | board | **47.5%** | **75.5%** | **85.6%** | **47.5%** | **99.9%** | **1.68** |
| LSTM | history | 37.0% | 62.9% | 74.1% | 34.0% | 90.8% | 2.12 |
| GRU | history | 37.5% | | | 34.6% | | |
| Hybrid | board + history | 46.1% | | | 45.9% | | |

- **Metrics:**
  - Top-k is the share of positions where the move actually played is among the model's k most likely legal moves.
  - "No mask" lets the model choose any move in the vocabulary, including illegal ones.
  - "Top choice legal" is how often that unrestricted first choice is a legal move.
  - Loss is the average negative log-probability of the played move, in nats.
- **Baselines:**
  - Random legal move is the expected accuracy of guessing uniformly among the legal moves.
  - The opening book plays the most frequent continuation seen at least 20 times in training, and otherwise falls back to the most common move.
- **Not yet available:** the full metrics for the board MLP, GRU and hybrid. The final job writes them to `results/final/exp1_1200/table.md` (see [Still to come](#still-to-come)).

### 2200-rated test games (820,893 positions)

| Model | Sees | Top-1 | Top-1, no mask |
|---|---|---|---|
| **Board CNN** | board | **51.6%** | **51.5%** |
| Hybrid | board + history | 47.5% | 47.2% |
| LSTM | history | 37.6% | 35.2% |

### How to read the hybrid result

At matched size (about 5–6M parameters each), the hybrid spends most of its parameters on the LSTM. Its board network is therefore much smaller than the board CNN's: 4 blocks of 64 channels, against 6 blocks of 128. It also took about a quarter as many optimizer steps. Its 1.4-point deficit against the board CNN may reflect a weaker board network, not harm from history. The fair test holds the architecture fixed and changes only how much history it sees, which is the context-length sweep below.

## Context length (partial)

| Model | History seen | Top-1 (1200 test) | Top-1, no mask |
|---|---|---|---|
| Hybrid | none (board only) | 46.7% | 46.5% |
| Hybrid | whole game | 46.1% | 45.9% |
| LSTM | last 8 moves | 32.6% | 27.5% |
| LSTM | whole game | 37.0% | 34.0% |

- **The history-only model needs the whole game.** Cutting the LSTM to the last 8 moves costs 4.4 points, and its illegal-move rate rises, because it can no longer reconstruct the position.
- **The hybrid gained nothing from the whole game so far.** With no history it is 0.6 points better than with the whole game. However, the two were trained differently: the no-history run used batches of random positions, the whole-game run used whole games. The runs with 1, 2, 4, 8, 16 and 32 moves are trained exactly like the no-history run, so they will give the clean comparison.

## Experiment 2: does a model play like its rating band?

Each architecture was trained twice, on 1200 games and on 2200 games, with identical settings and the same number of training games (300,000). Each model was then tested on both bands' test sets and on the mixed-rating set.

![Cross-band accuracy](results/figures/exp2_cross_band.png)

| Architecture | Trained on | 1200 test | 2200 test | Mixed-rating test |
|---|---|---|---|---|
| Board CNN | 1200 | **47.5%** | 42.1% | 44.4% |
| Board CNN | 2200 | 42.4% | **51.6%** | 48.0% |
| Hybrid | 1200 | **46.1%** | 40.3% | 42.6% |
| Hybrid | 2200 | 41.3% | **47.5%** | 45.4% |
| LSTM | 1200 | **37.0%** | 31.8% | 34.1% |
| LSTM | 2200 | 32.5% | **37.6%** | 36.0% |

Top-1 accuracy with the legal-move mask. Bold marks each model's own band.

Own-band advantage in percentage points:

| Architecture | On 1200 games | On 2200 games |
|---|---|---|
| Board CNN | +5.1 | +9.4 |
| Hybrid | +4.8 | +7.3 |
| LSTM | +4.5 | +5.8 |

- **The 2200 model is not simply the better model.** On 1200-rated games it loses to the model trained on those players, for every architecture. The models learn how each band plays, not only which moves are good.
- **The advantage is larger on 2200 games.** A model trained on weaker players is further off when predicting stronger players than the reverse.
- **On the mixed-rating set the 2200 models score higher overall.** Accuracy on the mixed set depends on how its ratings are spread, so this comparison carries less weight than the two band test sets.

## Challenges (for the presentation)

- **GPU compatibility on SCC.**
  - The first training jobs crashed with "no kernel image is available". The default PyTorch build (CUDA 13) doesn't support the V100 GPUs that SCC often assigns, so we reinstalled the CUDA 12.6 build.
  - After that, the board CNN still ran over 100 times slower than expected: fewer than 200 steps in 16 minutes. The cause was bfloat16 mixed precision, which V100s have to emulate. Training now picks float16 with a gradient scaler on older GPUs and bfloat16 on newer ones. After the fix the same model ran at over 1,000 steps per minute.
- **Data scale.**
  - Each Lichess month is about 3.5 GB compressed and holds close to 10 million games, so the parser streams the compressed file and reads headers before replaying any moves.
  - 2200-rated games are rare: about 0.7% of games in our sample, against 1.8% for 1200. Reaching 300,000 training games for both bands took four months of data.
- **A fair test of history.** Comparing a board model to a history model mixes two effects: whether history helps, and how hard it is to reconstruct the board from moves. The hybrid with variable context length separates the two.

## Still to come

As of November 25 no result below has been produced or copied yet. One command on SCC runs what is left and gathers everything, including the jobs that finished earlier:

```bash
git pull
bash scc/submit.sh ds340 rest
```

It submits the size sweeps and the Transformer (22 GPU jobs), then the shuffle ablation once all training jobs have ended, then a final job that writes every table and figure to `results/final/`. That job waits for all other jobs, so it also covers the context-length runs submitted on November 18.

| Result | Produced by | Appears in |
|---|---|---|
| Full Experiment 1 tables with 95% confidence intervals (game-level bootstrap) for both bands; accuracy by ply, game phase, number of legal moves, clock time and move type; history-gain heatmap | final job, from existing runs | `results/final/exp1_1200/`, `exp1_2200/` |
| Player-level rating classification: accuracy, ROC-AUC, score against rating, moves needed | final job, from the predictions of Experiment 2 job 8753057 | `results/final/exp2/` |
| Hybrid with 0 to 32 moves of history; LSTM with 8, 16, 32 moves | context jobs 8753059–8753067, then the final job | `results/final/context/` |
| Where history helps: hybrid with 32 moves against the same hybrid with none, by ply and number of legal moves | final job | `results/final/context/hybrid_slices/` |
| LSTM against GRU against Transformer at matched size (5.2M, 5.4M, 5.8M parameters) | `transformer` stage | `results/final/exp1_1200/` |
| Shuffle ablation on the LSTM, GRU, Transformer and hybrid | `shuffle` stage | `results/final/shuffle/` |
| Model size (hidden units × layers, embedding size) and training-set size | `sizes` stage | `results/final/model_size/`, `embedding/`, `data_size/` |

`results/final/STATUS.md` lists any run that did not finish, with the command to resubmit it. The context-length jobs have a 12-hour limit, and the longer contexts may need one resubmission.

### How the shuffle ablation is scored

- **Same positions for every ordering.** 50,000 test positions are sampled once. Each model scores them with the history in its true order and under three reorderings: each side's moves shuffled among themselves, everything shuffled except the last two plies, and reversed.
- **The control is the unmodified model.** Each model gets the input layout it was trained on, so the true-order control gives exactly the predictions of the normal test run. A first version of this code padded the front of every history, which a model trained on whole games never sees. On a small test model that padding alone cut top-1 accuracy from 13.0% to 9.7% with no shuffling, so it was replaced before any ablation was run.
- **Paired comparison.** The reported change is shuffled minus true order on the same positions, with a 95% interval from resampling games.
- **Hybrid.** Only the move tokens are reordered. The hybrid still sees the true board at every step, so its ablation asks whether it uses the order of the move tokens at all.

## Reproducing these numbers

```bash
bash scc/submit.sh ds340 checkpoint      # board CNN and LSTM on 1200
bash scc/submit.sh ds340 exp1            # board MLP, GRU, hybrid on 1200; CNN, LSTM, hybrid on 2200
bash scc/submit.sh ds340 context         # context-length sweep
qsub -P ds340 scc/exp2.qsub board_cnn hybrid lstm
bash scc/submit.sh ds340 rest            # size sweeps, Transformer, shuffle ablation, then results/final/
python scripts/results_figures.py        # the two figures on this page
```

See [README.md](README.md) for setup and the full pipeline.
