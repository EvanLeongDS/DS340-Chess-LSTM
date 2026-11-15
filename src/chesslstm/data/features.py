"""Per-position features for slicing results (validation / test splits).

    python -m chesslstm.data.features data/processed/1200/test --book-from data/processed/1200/train

Replays every game once and writes two files into the split directory:

    features.npz       legal-move lists (ragged) used for legal-move masking
    positions.parquet  one row per position: game progression, number of legal moves,
                       move context. Every results breakdown is a groupby on this table.
"""
from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

import chess
import numpy as np
import pandas as pd

from .datasets import GameStore
from .vocab import ID_TO_UCI, UCI_TO_ID

PHASE_WEIGHTS = ((chess.KNIGHT, 1), (chess.BISHOP, 1), (chess.ROOK, 2), (chess.QUEEN, 4))
COLS = ["num_legal", "in_check", "num_captures", "phase_score", "is_capture", "gives_check",
        "is_castle", "is_promotion", "piece_moved", "last_was_capture", "is_recapture"]


def game_features(tokens: np.ndarray):
    """Replay one game -> (rows [T, len(COLS)] int16, legal ids per position)."""
    board = chess.Board()
    rows, legal = [], []
    last_capture_sq = None
    for tok in tokens:
        move = chess.Move.from_uci(ID_TO_UCI[int(tok)])
        moves = list(board.legal_moves)
        legal.append(np.array([UCI_TO_ID[m.uci()] for m in moves], np.int16))
        phase = sum(w * chess.popcount(board.pieces_mask(pt, c))
                    for pt, w in PHASE_WEIGHTS for c in (chess.WHITE, chess.BLACK))
        capture = board.is_capture(move)
        rows.append((
            len(moves), board.is_check(), sum(board.is_capture(m) for m in moves), phase,
            capture, board.gives_check(move), board.is_castling(move), move.promotion is not None,
            board.piece_type_at(move.from_square) or 0, last_capture_sq is not None,
            capture and last_capture_sq == move.to_square))
        last_capture_sq = move.to_square if capture else None
        board.push(move)
    return np.array(rows, np.int16), legal


def _chunk(games: list[np.ndarray]):
    return [game_features(g) for g in games]


def compute(store: GameStore, workers: int = 4):
    games = [store.tokens[store.offsets[i]:store.offsets[i + 1]] for i in range(store.n_games)]
    chunks = [games[i:i + 200] for i in range(0, len(games), 200)]
    if workers > 1 and len(chunks) > 1:
        with Pool(workers) as pool:
            results = pool.map(_chunk, chunks)
    else:
        results = [_chunk(c) for c in chunks]
    flat = [r for chunk in results for r in chunk]
    rows = np.concatenate([r[0] for r in flat])
    legal = [l for r in flat for l in r[1]]
    legal_offsets = np.concatenate([[0], np.cumsum([len(l) for l in legal])]).astype(np.int64)
    return rows, np.concatenate(legal), legal_offsets


def phase_label(ply: np.ndarray, phase_score: np.ndarray) -> np.ndarray:
    """opening = first 20 plies; endgame = little material left; else middlegame."""
    return np.where(ply < 20, "opening", np.where(phase_score <= 8, "endgame", "middlegame"))


def build_positions(store: GameStore, rows: np.ndarray, in_book: np.ndarray | None = None) -> pd.DataFrame:
    g, ply = store.game_of, store.ply
    white = ply % 2 == 0
    df = pd.DataFrame({
        "pos": np.arange(store.n_positions), "game": g, "ply": ply,
        "total_plies": store.total_plies[g], "white_to_move": white,
        "mover_elo": np.where(white, store.white_elo[g], store.black_elo[g]),
        "clock": store.clocks,
    })
    df["progress"] = df.ply / df.total_plies
    for i, c in enumerate(COLS):
        df[c] = rows[:, i]
    for c in ("in_check", "is_capture", "gives_check", "is_castle", "is_promotion",
              "last_was_capture", "is_recapture"):
        df[c] = df[c].astype(bool)
    df["phase"] = phase_label(ply, rows[:, COLS.index("phase_score")])
    if in_book is not None:
        df["in_book"] = in_book
        # Plies since the game left book (0 = first out-of-book position; negative = still in book,
        # counted back from the exit point; NaN-free: games that never leave book get large negatives).
        first_out = np.full(store.n_games, 10 ** 6)
        out_idx = np.flatnonzero(~in_book)
        np.minimum.at(first_out, g[out_idx], ply[out_idx])
        df["plies_from_book_exit"] = ply - first_out[g]
    return df


def load_features(split_dir: str | Path):
    z = np.load(Path(split_dir) / "features.npz")
    return z["legal_ids"], z["legal_offsets"]


def legal_mask(legal_ids: np.ndarray, legal_offsets: np.ndarray, pos: np.ndarray, vocab: int) -> np.ndarray:
    """Dense bool [len(pos), vocab] of legal moves for the given positions."""
    starts, lens = legal_offsets[pos], legal_offsets[pos + 1] - legal_offsets[pos]
    rows = np.repeat(np.arange(len(pos)), lens)
    within = np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens)
    mask = np.zeros((len(pos), vocab), bool)
    mask[rows, legal_ids[np.repeat(starts, lens) + within]] = True
    return mask


def main() -> None:
    from ..models.baselines import OpeningBook
    ap = argparse.ArgumentParser()
    ap.add_argument("split_dir", type=Path)
    ap.add_argument("--book-from", type=Path, default=None, help="train split used to define 'in book'")
    ap.add_argument("--book-min-count", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    store = GameStore.load(a.split_dir)
    rows, legal_ids, legal_offsets = compute(store, a.workers)
    np.savez(a.split_dir / "features.npz", legal_ids=legal_ids, legal_offsets=legal_offsets)
    in_book = None
    if a.book_from:
        book = OpeningBook(GameStore.load(a.book_from), a.book_min_count)
        in_book = book.in_book(store)
    df = build_positions(store, rows, in_book)
    df.to_parquet(a.split_dir / "positions.parquet")
    print(f"[features] {store.n_games:,} games, {len(df):,} positions -> {a.split_dir}")


if __name__ == "__main__":
    main()
