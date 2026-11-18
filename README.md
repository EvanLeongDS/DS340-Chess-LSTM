# DS340-Chess-LSTM

Evan Leong and Nemai Anand

We train an LSTM on Lichess games to predict a player's next chess move from the move history, compare it against models that only see the current board, and test whether a model plays like the rating band it was trained on.

**Results so far: [RESULTS.md](RESULTS.md).**

## Setup

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch                    # on a laptop without a GPU: add --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .
pytest                               # unit and leakage tests
python scripts/smoke.py              # end-to-end check on a few thousand games (CPU, several minutes)
```

## Running on BU SCC

```bash
# once, on a login node, from the repo root (project space is set in scc/config.sh)
bash scc/setup.sh

# download + parse + slice features (CPU job). Last month listed becomes the mixed-rating test set.
qsub -P ds340 scc/parse.qsub 2017-04 2017-05 2017-06 2017-07 2017-08

# training jobs, grouped by stage: checkpoint, exp1, context, sizes, exp2, transformer
bash scc/submit.sh ds340 checkpoint
```

Each training job scores its model on the test split when it finishes. Resubmitting a job resumes it from the last finished epoch. Job logs go to `logs/`. Parsing more months into the same output folder appends games until each band reaches `--max-train-games`; never parse the same month twice.

## Pipeline

| Step | Command | Output |
|---|---|---|
| 1. Download a month | `python -m chesslstm.data.download 2017-04` | `data/raw/*.pgn.zst` |
| 2. Parse into rating bands | `python -m chesslstm.data.parse data/raw/<file> --band 1200:1100:1299 --band 2200:2100:2299 --max-train-games 300000` | `data/processed/<band>/{train,val,test}/` |
| 3. Slice features and legal moves | `python -m chesslstm.data.features data/processed/1200/test --book-from data/processed/1200/train` | `positions.parquet`, `features.npz` |
| 4. Train | `python -m chesslstm.train configs/lstm.yaml` | `runs/lstm/` (`log.csv`, `best.pt`) |
| 5. Score the test set | `python -m chesslstm.eval.predict --run runs/lstm` | `runs/lstm/pred_1200_test.parquet` |
| 6. Baselines | `python -m chesslstm.eval.predict --baseline book --band 1200` | `runs/baseline_book_1200/` |
| 7. Tables and figures | `python -m chesslstm.eval.report --data data/processed/1200/test --runs runs/... --reference board_cnn --history hybrid` | `figures/` |
| 8. Rating-band experiment | `python -m chesslstm.eval.rating_band --data data/processed/mixed/test --low runs/<1200 model> --high runs/<2200 model>` | `figures/rating_band/` |
| 9. Demo | `python -m chesslstm.demo --run runs/hybrid --play white` | play in the terminal |

Any config value can be overridden on the command line, for example:

```bash
python -m chesslstm.train configs/hybrid.yaml --set batch.context_k=8 --set name=hybrid_k8      # last 8 moves only
python -m chesslstm.train configs/lstm.yaml --set data.band=2200 --set name=lstm_2200            # other rating band
python -m chesslstm.train configs/lstm.yaml --set data.max_train_games=30000 --set name=lstm_30k # data-size sweep
python -m chesslstm.eval.predict --run runs/lstm --shuffle within_color --max-positions 50000    # shuffle ablation
```

Summaries across many runs (context length, data size, model size, shuffle ablation):

```bash
python -m chesslstm.eval.sweeps --data data/processed/1200/test --runs runs/hybrid_k* runs/hybrid --x context_k --out figures/context_length
```

For the shuffle ablation, also run `--shuffle none` with the same `--max-positions`, so the intact and shuffled histories are scored on the same positions.

## Data choices

- **Games:** rated blitz only, standard chess, ended normally or on time, at least 10 plies, truncated at 200 plies. Lichess keeps a separate rating per time control, so one time control keeps the rating bands consistent.
- **Bands:** a game is in band "1200" when both players are rated 1100-1299, and in "2200" when both are rated 2100-2299.
- **Moves:** each move is one token in UCI form (`g1f3`). The vocabulary is fixed: all 1,968 geometrically possible moves plus 3 special tokens.
- **Splits:** by game (hash of the game id), so positions from one game never appear in two splits.
- **Mixed set:** games across ratings 1000-2500 from a later month, for the rating-band experiment.

## Models

| Config | Sees | Description |
|---|---|---|
| `board_mlp`, `board_cnn` | current board only | MLP and residual CNN over 18 board planes |
| `lstm`, `gru`, `transformer` | move history only | move embeddings into a recurrent or causal Transformer network |
| `hybrid` | board and history | CNN board features concatenated with the move embedding at each step, into an LSTM |
| baselines | | most frequent move (`unigram`); opening book with back-off (`book`); random legal move (computed analytically) |

All trained models have about 4-6M parameters. With `batch.context_k=0` the hybrid sees only the current board, so comparing context lengths on the hybrid measures what move history adds beyond the board.

## Evaluation

Every test position is one row in `positions.parquet`, with its ply, share of the game completed, game phase, whether it is still in the opening book, clock time left, number of legal moves, and the type of move played. Each model's prediction file adds the rank and probability of the move actually played, with and without the legal-move mask. All breakdowns are group-bys on the join of the two, and confidence intervals resample whole games.

`chesslstm.eval.report` writes the headline table and these figures: accuracy by ply, by share of game completed, by phase, by number of legal moves, by clock time, by move type, around the point a game leaves book, model uncertainty against number of legal moves, and a heatmap of the gain from history over (number of legal moves x ply).
