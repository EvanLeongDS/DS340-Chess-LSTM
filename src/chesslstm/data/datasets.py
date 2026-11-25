"""In-memory game store and batch iterators.

Every batch has the same shape convention so one training / eval loop serves all models:

    inp    int64 [B,T]      input tokens (move history shifted right by one)
    tgt    int64 [B,T]      move to predict at each step; 0 (PAD) = no loss
    boards int64 [B,T,12]   position before the move at each step
    flags  int64 [B,T,2]
    pos    int64 [B,T]      global position index into the store, -1 where padded

Three kinds of batch:
    game_batches      whole games, T = longest game in the batch (sequence models, full history)
    position_batches  single positions, T = 1 (board-only models)
    window_batches    last-k history, T = k+1, loss only on the final step (context-length runs)

prefix_batch scores chosen positions of whole-game models one row at a time (shuffle ablation).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import torch

from .vocab import BOS, PAD, WIN


@dataclass
class GameStore:
    tokens: np.ndarray       # int16 [N]
    offsets: np.ndarray      # int64 [G+1]
    boards: np.ndarray       # int64 view of uint64 [N,12]
    flags: np.ndarray        # uint8 [N,2]
    clocks: np.ndarray       # int16 [N]
    total_plies: np.ndarray  # int32 [G]
    white_elo: np.ndarray
    black_elo: np.ndarray
    game_id: np.ndarray
    result: np.ndarray

    @property
    def n_games(self) -> int:
        return len(self.offsets) - 1

    @property
    def n_positions(self) -> int:
        return len(self.tokens)

    @property
    def lengths(self) -> np.ndarray:
        return np.diff(self.offsets)

    @property
    def game_of(self) -> np.ndarray:
        """Game index of every position."""
        return np.repeat(np.arange(self.n_games), self.lengths)

    @property
    def ply(self) -> np.ndarray:
        """0-based ply of every position within its game."""
        return np.arange(self.n_positions) - self.offsets[:-1][self.game_of]

    @classmethod
    def load(cls, directory: str | Path, max_games: int | None = None) -> "GameStore":
        files = sorted(Path(directory).glob("shard-*.npz"))
        if not files:
            raise FileNotFoundError(f"no shards in {directory}")
        parts, n = [], 0
        for f in files:
            z = np.load(f)
            parts.append({k: z[k] for k in z.files})
            n += len(z["offsets"]) - 1
            if max_games and n >= max_games:
                break
        cat = lambda k: np.concatenate([p[k] for p in parts])
        lens = np.concatenate([np.diff(p["offsets"]) for p in parts])
        store = cls(
            tokens=cat("tokens"), offsets=np.concatenate([[0], np.cumsum(lens)]).astype(np.int64),
            boards=cat("boards").view(np.int64), flags=cat("flags"), clocks=cat("clocks"),
            total_plies=cat("total_plies"), white_elo=cat("white_elo"), black_elo=cat("black_elo"),
            game_id=cat("game_id"), result=cat("result"))
        return store.head(max_games) if max_games and store.n_games > max_games else store

    def head(self, n_games: int) -> "GameStore":
        n_pos = int(self.offsets[n_games])
        return GameStore(
            self.tokens[:n_pos], self.offsets[:n_games + 1], self.boards[:n_pos], self.flags[:n_pos],
            self.clocks[:n_pos], self.total_plies[:n_games], self.white_elo[:n_games],
            self.black_elo[:n_games], self.game_id[:n_games], self.result[:n_games])


def _to_torch(batch: dict, device) -> dict:
    return {k: torch.from_numpy(np.ascontiguousarray(v).astype(np.int64)).to(device, non_blocking=True)
            for k, v in batch.items()}


def game_batch(store: GameStore, games: np.ndarray, with_boards: bool = True) -> dict:
    starts, lens = store.offsets[games], store.lengths[games]
    t = int(lens.max())
    steps = np.arange(t)
    mask = steps[None, :] < lens[:, None]
    idx = np.where(mask, starts[:, None] + steps[None, :], 0)
    tgt = np.where(mask, store.tokens[idx], PAD)
    inp = np.concatenate([np.full((len(games), 1), BOS), tgt[:, :-1]], axis=1)
    out = {"inp": inp, "tgt": tgt, "pos": np.where(mask, idx, -1)}
    if with_boards:
        out["boards"] = store.boards[idx]
        out["flags"] = store.flags[idx]
    return out


def game_batches(store: GameStore, batch_size: int, device, shuffle: bool = False,
                 seed: int = 0, with_boards: bool = True) -> Iterator[dict]:
    order = np.arange(store.n_games)
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(order)
        # Sort by length inside large chunks so batches have little padding but stay random.
        chunk = batch_size * 50
        lens = store.lengths
        order = np.concatenate([c[np.argsort(lens[c])] for c in np.array_split(
            order, max(1, len(order) // chunk))])
        batches = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
        rng.shuffle(batches)
    else:
        batches = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    for g in batches:
        yield _to_torch(game_batch(store, g, with_boards), device)


def _position_order(store: GameStore, shuffle: bool, seed: int, max_positions: int | None) -> np.ndarray:
    order = np.arange(store.n_positions)
    if shuffle:
        np.random.default_rng(seed).shuffle(order)
    elif max_positions and len(order) > max_positions:  # even subsample for validation
        order = order[np.linspace(0, len(order) - 1, max_positions).astype(np.int64)]
    return order[:max_positions] if max_positions else order


def position_batches(store: GameStore, batch_size: int, device, shuffle: bool = False,
                     seed: int = 0, max_positions: int | None = None) -> Iterator[dict]:
    order = _position_order(store, shuffle, seed, max_positions)
    for i in range(0, len(order), batch_size):
        p = order[i:i + batch_size]
        yield _to_torch({
            "inp": np.full((len(p), 1), BOS), "tgt": store.tokens[p][:, None], "pos": p[:, None],
            "boards": store.boards[p][:, None], "flags": store.flags[p][:, None]}, device)


def window_batch(store: GameStore, p: np.ndarray, k: int, game_of: np.ndarray) -> dict:
    """History limited to the last k moves before position p.

    Step j (0..k) is fed the token at q = p-k-1+j and predicts the move at q+1.
    Before the game start the input is PAD, then BOS; if the window cuts off earlier
    moves, step 0 is fed WIN instead of a real move so exactly k moves are visible.
    """
    s = store.offsets[game_of[p]][:, None]
    q = p[:, None] - k - 1 + np.arange(k + 1)[None, :]
    inp = np.where(q >= s, store.tokens[np.maximum(q, 0)], np.where(q == s - 1, BOS, PAD))
    inp[:, 0] = np.where(q[:, 0] >= s[:, 0], WIN, inp[:, 0])
    tgt = np.zeros_like(inp)
    tgt[:, -1] = store.tokens[p]
    step_pos = q + 1
    valid = step_pos >= s
    safe = np.where(valid, step_pos, 0)
    pos = np.full_like(q, -1)
    pos[:, -1] = p
    return {"inp": inp, "tgt": tgt, "pos": pos,
            "boards": np.where(valid[:, :, None], store.boards[safe], 0),
            "flags": np.where(valid[:, :, None], store.flags[safe], 0)}


def prefix_batch(store: GameStore, p: np.ndarray, game_of: np.ndarray) -> dict:
    """Whole history before each position p, laid out like the start of a training game.

    Row = [BOS, m0, ..., m(t-1), PAD, ...] where t is the ply of p, with the target on step t
    only. A model trained on whole games gets exactly the input it had in training up to that
    move (window_batch would put padding in front, which such a model has never seen).
    """
    s = store.offsets[game_of[p]]
    t = p - s
    steps = np.arange(int(t.max()) + 1)[None, :]
    mask = steps <= t[:, None]
    idx = np.where(mask, s[:, None] + steps, 0)
    inp = np.where(mask & (steps > 0), store.tokens[np.maximum(idx - 1, 0)], PAD)
    inp[:, 0] = BOS
    rows = np.arange(len(p))
    tgt = np.zeros_like(inp)
    tgt[rows, t] = store.tokens[p]
    pos = np.full(inp.shape, -1, np.int64)
    pos[rows, t] = p
    return {"inp": inp, "tgt": tgt, "pos": pos,
            "boards": np.where(mask[:, :, None], store.boards[idx], 0),
            "flags": np.where(mask[:, :, None], store.flags[idx], 0)}


def window_batches(store: GameStore, batch_size: int, k: int, device, shuffle: bool = False,
                   seed: int = 0, max_positions: int | None = None) -> Iterator[dict]:
    order = _position_order(store, shuffle, seed, max_positions)
    game_of = store.game_of
    for i in range(0, len(order), batch_size):
        yield _to_torch(window_batch(store, order[i:i + batch_size], k, game_of), device)


def make_batches(store: GameStore, kind: str, batch_size: int, device, *, context_k: int | None = None,
                 shuffle: bool = False, seed: int = 0, max_positions: int | None = None) -> Iterator[dict]:
    if kind == "game":
        return game_batches(store, batch_size, device, shuffle, seed)
    if kind == "position":
        return position_batches(store, batch_size, device, shuffle, seed, max_positions)
    if kind == "window":
        return window_batches(store, batch_size, int(context_k), device, shuffle, seed, max_positions)
    raise ValueError(kind)
