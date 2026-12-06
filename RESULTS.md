# Results

Evan Leong and Nemai Anand, DS340, Fall 2026

Results as of November 29, 2026. Every model on this page was trained and scored in one run of the full pipeline on BU SCC on November 28 and 29. All 40 planned training runs finished ([results/final/STATUS.md](results/final/STATUS.md)). Every number comes from [results/final/](results/final/README.md), which `chesslstm.eval.final` writes from the per-position prediction files. Accuracy is top-1 with the legal-move mask unless a column says otherwise, and 95% intervals come from resampling whole games. On the 1200 test set those intervals are about ±0.1 percentage points for every model, so they are not repeated in each table.

The models first trained on November 16–18 gave the same results within 0.6 points ([results/test_top1.csv](results/test_top1.csv) keeps those numbers).

## Main findings

1. **The board matters more than the move history.** The board-only CNN reaches 47.5% on 1200-rated games and 51.6% on 2200-rated games. The best history-only model, the LSTM, reaches 37.0% and 38.1%. Choosing a legal move at random gives 7.2%.
2. **A little history helps on top of the board, and then it stops helping.** The hybrid with no history scores 46.7%. Seeing the last 2 moves raises it to 47.7%, and longer windows, up to 32 moves, add nothing more.
3. **History-only models are strong in the opening and lose the position afterwards.** The LSTM is within 2 points of the board CNN in the opening (45.1% against 47.3%) and 18 points behind in the endgame (33.0% against 50.8%).
4. **History-only models depend on move order; the hybrid does not.** Reversing the history costs the LSTM 21.8 points and the hybrid 1.5.
5. **Each model plays like its training band.** A model trained on one band beats the model trained on the other band by 5.0 to 9.6 points on its own band's games. Comparing the two models on a player's moves separates 1200-rated from 2200-rated players with a ROC-AUC of 0.980.
6. **More data still helps every model.** Accuracy rises at every step from 10,000 to 300,000 training games and has not levelled off.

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

| Model | Sees | Parameters | Trained on | Epochs run | Best epoch | Best val loss | Val top-1 | Val top-3 |
|---|---|---|---|---|---|---|---|---|
| Board MLP | current board | 4.25M | 1200 | 10 | 10 | 2.091 | 38.7% | 65.3% |
| Board CNN | current board | 5.84M | 1200 | 8* | 6 | 1.699 | 47.2% | 75.3% |
| LSTM | move history | 5.19M | 1200 | 10 | 10 | 2.398 | 34.5% | 59.0% |
| GRU | move history | 5.40M | 1200 | 10 | 10 | 2.390 | 34.4% | 58.9% |
| Transformer | move history | 5.82M | 1200 | 10 | 10 | 2.721 | 30.9% | 53.5% |
| Hybrid | board + move history | 5.77M | 1200 | 10 | 9 | 1.830 | 45.9% | 72.9% |
| Board CNN | current board | 5.84M | 2200 | 10 | 8 | 1.485 | 51.9% | 80.3% |
| LSTM | move history | 5.19M | 2200 | 10 | 10 | 2.330 | 36.3% | 60.1% |
| Hybrid | board + move history | 5.77M | 2200 | 10 | 10 | 1.704 | 48.0% | 75.5% |

\*Stopped early: validation loss did not improve for 2 epochs. Validation accuracy is without the legal-move mask.

- **Architectures:**
  - Board MLP: 2 hidden layers of 1,024 units.
  - Board CNN: 6 residual blocks of 128 channels.
  - LSTM and GRU: 256-dimensional move embeddings and 2 layers of 512 units (600 for the GRU, to match the LSTM's parameter count).
  - Transformer: a causal Transformer over the move tokens, sized to match the LSTM.
  - Hybrid: a smaller CNN (4 blocks, 64 channels) turns the board at each move into a 256-dimensional vector, which is concatenated with the move embedding and fed to a 2-layer LSTM.
- **Training:**
  - AdamW, learning rate 1e-3, weight decay 0.01, 500 warmup steps then cosine decay, gradient clipping at 1.0.
  - Batches of 128 games (sequence models) or 2,048 positions (board models).
  - Up to 10 epochs, stopping early if validation loss fails to improve for 2 epochs; the checkpoint with the lowest validation loss is the one tested.
  - One GPU per run on BU SCC, with mixed precision.

## Experiment 1: does move history help?

### 1200-rated test games (1,509,212 positions)

![Top-1 accuracy by model](results/figures/exp1_top1_1200.png)

| Model | Sees | Top-1 | Top-3 | Top-5 | Top-1, no mask | Top choice legal | Loss on played move |
|---|---|---|---|---|---|---|---|
| Random legal move | | 7.2% | 18.2% | 26.3% | | | |
| Most common move | | 11.6% | 26.3% | 35.0% | 1.3% | 8.0% | 3.42 |
| Opening book | | 15.6% | 29.7% | 37.9% | 6.2% | 14.9% | 3.30 |
| Transformer | history | 34.4% | 59.0% | 70.1% | 30.9% | 87.4% | 2.33 |
| GRU | history | 36.9% | 62.9% | 74.2% | 34.0% | 91.0% | 2.12 |
| LSTM | history | 37.0% | 62.9% | 74.2% | 34.1% | 90.8% | 2.12 |
| Board MLP | board | 40.2% | 67.1% | 78.2% | 38.8% | 96.6% | 1.98 |
| Hybrid | board + history | 46.1% | 73.4% | 83.4% | 45.9% | 99.4% | 1.78 |
| **Board CNN** | board | **47.5%** | **75.5%** | **85.6%** | **47.5%** | **99.9%** | **1.68** |

- **Metrics:**
  - Top-k is the share of positions where the move actually played is among the model's k most likely legal moves.
  - "No mask" lets the model choose any move in the vocabulary, including illegal ones.
  - "Top choice legal" is how often that unrestricted first choice is a legal move.
  - Loss is the average negative log-probability of the played move, in nats.
- **Baselines:**
  - Random legal move is the expected accuracy of guessing uniformly among the legal moves.
  - The opening book plays the most frequent continuation seen at least 20 times in training, and otherwise falls back to the most common move.
- **Sequence architectures at matched size:** the LSTM and GRU are level, and the Transformer is 2.6 points behind them. All three were trained with the same settings, which were chosen for the LSTM.

### 2200-rated test games (820,893 positions)

| Model | Sees | Top-1 | Top-3 | Top-5 | Top-1, no mask | Top choice legal |
|---|---|---|---|---|---|---|
| Random legal move | | 6.1% | 16.0% | 24.0% | | |
| Most common move | | 10.6% | 23.5% | 33.2% | 1.1% | 5.4% |
| Opening book | | 15.0% | 28.3% | 37.4% | 7.0% | 13.2% |
| LSTM | history | 38.1% | 63.4% | 74.4% | 35.7% | 91.9% |
| Hybrid | board + history | 48.0% | 76.0% | 85.9% | 47.7% | 99.3% |
| **Board CNN** | board | **51.6%** | **80.2%** | **89.6%** | **51.5%** | **99.9%** |

### Where the history-only models fall behind

Top-1 accuracy on 1200-rated test games by game phase:

| Model | Opening | Middlegame | Endgame |
|---|---|---|---|
| Board CNN | 47.3% | 46.2% | 50.8% |
| Hybrid | 47.5% | 44.4% | 47.8% |
| LSTM | 45.1% | 33.4% | 33.0% |
| Transformer | 44.8% | 29.8% | 28.7% |

- **In the opening the move history is nearly as good as the board.** Few moves have been played, so the history pins down the position.
- **Later the history-only models lose track of the position.** Without the mask, 9% of the LSTM's first choices are illegal moves, against 0.1% for the board CNN.
- **They are weakest on moves that depend on exact piece placement.** The LSTM finds 48% of captures that are not recaptures and 20% of checks; the board CNN finds 72% and 48%. On recaptures, where the previous move says where to capture, the LSTM is close: 78% against 83%.

Figures for every breakdown (ply, share of game completed, number of legal moves, clock time, move type) are in [results/final/exp1_1200/](results/final/exp1_1200/) and [results/final/exp1_2200/](results/final/exp1_2200/).

## Context length: how much history is useful?

Each run sees only the last k moves (one move is one player's turn). All context-length runs are trained the same way, on batches of random positions, so they differ only in k.

![Accuracy against context length](results/final/context/top1_by_context_k.png)

| Model | History seen | Top-1 (1200 test) | Top-1, no mask | Top choice legal |
|---|---|---|---|---|
| Hybrid | none (board only) | 46.7% | 46.5% | 99.7% |
| Hybrid | last 1 move | 47.0% | 46.8% | 99.4% |
| Hybrid | last 2 moves | 47.7% | 47.5% | 99.7% |
| Hybrid | last 4 moves | 47.7% | 47.6% | 99.7% |
| Hybrid | last 8 moves | 47.6% | 47.4% | 99.7% |
| Hybrid | last 16 moves | 47.6% | 47.5% | 99.7% |
| Hybrid | last 32 moves | 47.6% | 47.5% | 99.7% |
| Hybrid | whole game | 46.1% | 45.9% | 99.4% |
| LSTM | last 8 moves | 32.6% | 27.5% | 79.1% |
| LSTM | last 16 moves | 35.7% | 31.9% | 86.3% |
| LSTM | last 32 moves | 37.3% | 34.5% | 91.0% |
| LSTM | whole game | 37.0% | 34.1% | 90.8% |

- **With the board available, two moves of history are enough.** The gain from none to 2 moves is 1.0 point, about ten times the width of the intervals. Beyond 2 moves the hybrid does not improve: every window from 2 to 32 moves scores 47.6% or 47.7%.
- **The gain is spread across the game.** The hybrid with 32 moves beats the hybrid with none by about 1 point at most plies, wherever the player has more than 10 legal moves, and by about 2 points after ply 80 ([heatmap](results/final/context/hybrid_slices/gain_heatmap_ply.png)).
- **Without the board, the model needs a long window.** The LSTM gains 4.7 points going from 8 to 32 moves, and its rate of illegal first choices falls from 21% to 9%. At 32 moves it matches the whole-game LSTM.
- **The whole-game hybrid is not comparable to the windowed ones.** It was trained on batches of whole games and took far fewer optimizer steps, and it scores below the hybrid with no history. Its result says more about that training setup than about long histories: the 16- and 32-move runs, trained like the short windows, match the 2-move run.

## Shuffle ablation: does the order of the history matter?

The move tokens in the history are reordered at test time, with no retraining. Change in top-1 accuracy against the true order, in percentage points, on the same 50,000 test positions:

![Shuffle ablation](results/final/shuffle/shuffle.png)

| Model | True-order top-1 | Shuffled, last 2 moves kept | Shuffled within each side | Reversed |
|---|---|---|---|---|
| LSTM | 37.6% | −10.0 | −17.4 | −21.8 |
| GRU | 37.4% | −10.8 | −17.4 | −22.6 |
| Transformer | 34.1% | −7.8 | −13.8 | −18.3 |
| Hybrid | 46.0% | 0.0 | −1.1 | −1.5 |

Every interval is within ±0.5 points of the value shown ([full table](results/final/shuffle/shuffle_drops.md)).

- **History-only models use the order, not only which moves were played.** Even with the last two moves left in place, the LSTM loses 10 points.
- **Shuffled histories still carry information.** A reversed history leaves the LSTM at 15.7%, above the most-common-move baseline (11.6%).
- **The hybrid reads the position from the board.** Only the move tokens are reordered; it still sees the true board at every step, and loses at most 1.5 points.

### How the ablation is scored

- **Same positions for every ordering.** 50,000 test positions are sampled once and scored under each ordering.
- **The control is the unmodified model.** Each model gets the input layout it was trained on, so the true-order control gives exactly the predictions of the normal test run.
- **Paired comparison.** The reported change is shuffled minus true order on the same positions, with a 95% interval from resampling games.

## Model size and training-set size

### Training-set size (1200 band)

![Accuracy against training games](results/final/data_size/top1_by_max_train_games.png)

| Training games | Board CNN | Hybrid | LSTM |
|---|---|---|---|
| 10,000 | 32.2% | 29.3% | 26.2% |
| 30,000 | 39.4% | 36.9% | 29.3% |
| 100,000 | 44.3% | 42.6% | 33.6% |
| 300,000 | 47.5% | 46.1% | 37.0% |

- **No model has levelled off.** Tripling the data from 100,000 to 300,000 games still adds 3.2 to 3.5 points.
- **The board CNN leads at every size.** The order of the three models does not change with the amount of data.

### LSTM size (50,000 training games)

Top-1 accuracy on the 1200 test set, by hidden units per layer and number of layers:

| Hidden units | 1 layer | 2 layers | 3 layers |
|---|---|---|---|
| 256 | 29.1% | 29.1% | 29.1% |
| 512 | 30.7% | 31.1% | 31.4% |
| 1,024 | 31.8% | 32.1% | 32.7% |

| Embedding size (512 units, 2 layers) | 64 | 128 | 256 | 512 |
|---|---|---|---|---|
| Top-1 | 29.4% | 30.3% | 31.1% | 31.7% |

- **Width helps more than depth.** Going from 256 to 1,024 units adds about 3 points; going from 1 to 3 layers adds at most 0.9.
- **Data helps more than size.** The largest LSTM here (24.6M parameters, 50,000 games) scores 32.7%. The standard 5.2M-parameter LSTM scores 33.6% with 100,000 games.

## Experiment 2: does a model play like its rating band?

Each architecture was trained twice, on 1200 games and on 2200 games, with identical settings and the same number of training games (300,000). Each model was then tested on both bands' test sets and on the mixed-rating set.

![Cross-band accuracy](results/figures/exp2_cross_band.png)

| Architecture | Trained on | 1200 test | 2200 test | Mixed-rating test |
|---|---|---|---|---|
| Board CNN | 1200 | **47.5%** | 42.0% | 44.2% |
| Board CNN | 2200 | 42.3% | **51.6%** | 48.0% |
| Hybrid | 1200 | **46.1%** | 39.8% | 42.1% |
| Hybrid | 2200 | 40.9% | **48.0%** | 45.0% |
| LSTM | 1200 | **37.0%** | 31.3% | 33.6% |
| LSTM | 2200 | 32.0% | **38.1%** | 35.4% |

Bold marks each model's own band.

Own-band advantage in percentage points:

| Architecture | On 1200 games | On 2200 games |
|---|---|---|
| Board CNN | +5.2 | +9.6 |
| Hybrid | +5.2 | +8.2 |
| LSTM | +5.0 | +6.8 |

- **The 2200 model is not simply the better model.** On 1200-rated games it loses to the model trained on those players, for every architecture. The models learn how each band plays, not only which moves are good.
- **The advantage is larger on 2200 games.** A model trained on weaker players is further off when predicting stronger players than the reverse.

### Telling players apart by rating

For each player in the mixed-rating test set, both models score that player's moves in one game. The player is assigned to the band whose model gives the moves the higher probability. The mixed set has 8,158 players rated 1100–1299 and 8,136 rated 2100–2299.

| Architecture | 1200 players assigned correctly | 2200 players assigned correctly | ROC-AUC |
|---|---|---|---|
| Board CNN | 90.5% | 96.3% | 0.980 |
| Hybrid | 87.7% | 94.9% | 0.973 |
| LSTM | 87.3% | 93.1% | 0.964 |

![Which model explains a player's moves, by rating](results/final/exp2/board_cnn/score_by_rating.png)

- **A few moves are enough.** With only a player's first 5 moves the ROC-AUC is already 0.927 for all three architectures; the board CNN reaches 0.967 with 10 moves and 0.980 with 20.
- **The score tracks rating between the bands.** Players at ratings the models never trained on fall in order between the two bands, and the two models explain a player's moves equally well between 1500 and 1600.
- **The bands differ most in the opening.** The per-move gap between the two models is about three times as large in the opening as in the endgame, for the board CNN.

## Demo

`python -m chesslstm.demo --run runs/board_cnn --also runs/board_cnn_2200` shows both bands' models side by side. After 1.e4 e5 2.Nf3 Nc6 the 1200 model's first choice is Bc4 (40%) and the 2200 model's is Bb5 (43%). The trained models are in `chess_checkpoints.tar.gz`, written by the final job (see [README.md](README.md#getting-the-results)).

## Challenges (for the presentation)

- **GPU compatibility on SCC.**
  - The first training jobs crashed with "no kernel image is available". The default PyTorch build (CUDA 13) doesn't support the V100 GPUs that SCC often assigns, so `scc/setup.sh` installs the CUDA 12.6 build.
  - After that, the board CNN still ran over 100 times slower than expected: fewer than 200 steps in 16 minutes. The cause was bfloat16 mixed precision, which V100s have to emulate. Training now picks float16 with a gradient scaler on older GPUs and bfloat16 on newer ones. After the fix the same model ran at over 1,000 steps per minute.
- **Data scale.**
  - Each Lichess month is about 3.5 GB compressed and holds close to 10 million games, so the parser streams the compressed file and reads headers before replaying any moves.
  - 2200-rated games are rare: about 0.7% of games in our sample, against 1.8% for 1200. Reaching 300,000 training games for both bands took four months of data.
- **A fair test of history.** Comparing a board model to a history model mixes two effects: whether history helps, and how hard it is to reconstruct the board from moves. The hybrid with variable context length separates the two.
- **A biased control in the shuffle ablation.** A first version padded the front of every history, which a model trained on whole games never sees. On a small test model that padding alone cut top-1 accuracy from 13.0% to 9.7% with no shuffling. It was replaced before any ablation was run, and a test now checks that the control reproduces the normal predictions exactly.
- **Long context windows are slow to train.** Training on random positions with the last k moves repeats each position's history, so the hybrid with 32 moves takes about 76 minutes per epoch. Its 10 epochs did not fit in one 12-hour job, so a second job resumed it from the last finished epoch.

## Reproducing these numbers

```bash
bash scc/setup.sh                                                      # once, on a login node
qsub -P ds340 scc/parse.qsub 2017-04 2017-05 2017-06 2017-07 2017-08   # data
export HOLD=chess_parse                                                # training waits for the data job
bash scc/submit.sh ds340 checkpoint      # board CNN and LSTM on 1200
bash scc/submit.sh ds340 exp1            # board MLP, GRU, hybrid on 1200; CNN, LSTM, hybrid on 2200
bash scc/submit.sh ds340 context         # context-length sweep
bash scc/submit.sh ds340 sizes           # model-size, embedding-size and training-set-size sweeps
bash scc/submit.sh ds340 transformer
unset HOLD
qsub -P ds340 -hold_jid chess_train scc/exp2.qsub board_cnn hybrid lstm
bash scc/submit.sh ds340 shuffle         # shuffle ablation, after training
bash scc/submit.sh ds340 final           # results/final/ and the demo checkpoints, after everything else
python scripts/results_figures.py        # the two summary figures on this page
```

See [README.md](README.md) for setup and the full pipeline.
