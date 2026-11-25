"""Score a model (or baseline) on every position of a split.

    python -m chesslstm.eval.predict --run runs/lstm --split test
    python -m chesslstm.eval.predict --baseline book --band 1200 --split test
    python -m chesslstm.eval.predict --run runs/lstm --split test --shuffle within_color --max-positions 50000

Requires `python -m chesslstm.data.features <split_dir>` to have been run (legal-move lists).
Writes <run>/pred_<band>_<split>[_<shuffle>].parquet with one row per position:

    pos            position index (joins to positions.parquet)
    rank, rank_m   0-based rank of the move played, without / with the legal-move mask
    top1_legal     is the unmasked top prediction a legal move?
    logp, logp_m   log-probability of the move played, without / with the mask
    entropy_m      entropy (nats) of the masked distribution
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..data.datasets import GameStore, make_batches, prefix_batch, window_batch, _to_torch
from ..data.features import legal_mask, load_features
from ..data.vocab import BOS, PAD, VOCAB_SIZE, WIN
from ..models.baselines import OpeningBook, Unigram
from ..models.nets import batch_kind
from ..train import amp_dtype, load_checkpoint

FIELDS = ["rank", "rank_m", "top1_legal", "logp", "logp_m", "entropy_m"]


@torch.no_grad()
def score_logits(logits: torch.Tensor, tgt: torch.Tensor, legal: torch.Tensor) -> dict:
    """logits [N,V], tgt [N], legal bool [N,V]. Ties count against the model."""
    logits = logits.float()
    lp = logits.log_softmax(-1)
    t = lp.gather(1, tgt[:, None])
    lpm = logits.masked_fill(~legal, float("-inf")).log_softmax(-1)
    tm = lpm.gather(1, tgt[:, None])
    pm = lpm.exp()
    return {
        "rank": ((lp >= t).sum(1) - 1).cpu().numpy(),
        "rank_m": ((lpm >= tm).sum(1) - 1).cpu().numpy(),
        "top1_legal": legal.gather(1, lp.argmax(1, keepdim=True))[:, 0].cpu().numpy(),
        "logp": t[:, 0].cpu().numpy(), "logp_m": tm[:, 0].cpu().numpy(),
        "entropy_m": -(pm * lpm.masked_fill(~legal, 0.0)).sum(1).cpu().numpy(),
    }


class Collector:
    def __init__(self, split_dir: Path, device):
        self.legal_ids, self.legal_offsets = load_features(split_dir)
        self.device = device
        self.parts: list[pd.DataFrame] = []

    def add(self, logits: torch.Tensor, tgt: torch.Tensor, pos: np.ndarray):
        legal = torch.from_numpy(legal_mask(self.legal_ids, self.legal_offsets, pos, VOCAB_SIZE)).to(self.device)
        out = score_logits(logits, tgt, legal)
        out["pos"] = pos
        self.parts.append(pd.DataFrame(out))

    def frame(self) -> pd.DataFrame:
        return pd.concat(self.parts).sort_values("pos").reset_index(drop=True)


def shuffle_history(inp: np.ndarray, mode: str, rng: np.random.Generator) -> np.ndarray:
    """Reorder the real move tokens in each row; padding and start markers stay where they are.

    Only the move tokens move. A hybrid model still gets the true board at every step.
    """
    out = inp.copy()
    for r in range(len(out)):
        idx = np.flatnonzero(out[r] > WIN)
        if mode == "reverse":
            out[r, idx] = out[r, idx[::-1]]
        elif mode == "within_color":      # shuffle each side's moves among themselves
            for par in (0, 1):
                sub = idx[par::2]
                out[r, sub] = out[r, rng.permutation(sub)]
        elif mode == "keep_last2":        # last two plies stay in place
            head = idx[:-2]
            out[r, head] = out[r, rng.permutation(head)]
        elif mode != "none":
            raise ValueError(mode)
    return out


@torch.no_grad()
def predict_model(model, cfg: dict, store: GameStore, split_dir: Path, device,
                  shuffle: str | None = None, max_positions: int | None = None) -> pd.DataFrame:
    col = Collector(split_dir, device)
    amp = amp_dtype(device, cfg.get("amp", "auto"))
    k = cfg["batch"]["context_k"]

    def run(batch):
        with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
            logits = model(batch["inp"], batch.get("boards"), batch.get("flags"))
        mask = batch["tgt"] != PAD
        col.add(logits[mask], batch["tgt"][mask], batch["pos"][mask].cpu().numpy())

    if shuffle:  # one row per position, full (or last-k) history, reordered at test time
        rng = np.random.default_rng(0)
        order = np.arange(store.n_positions)
        if max_positions and len(order) > max_positions:  # first draw, so every mode scores the same positions
            order = np.sort(rng.choice(order, max_positions, replace=False))
        game_of = store.game_of
        if k is None:  # whole-game model: rows of similar length together, to limit padding
            order = order[np.argsort(store.ply[order], kind="stable")]
        for i in range(0, len(order), 128):
            p = order[i:i + 128]
            # Each model gets the input layout it was trained on, so `--shuffle none` gives the
            # same predictions as the plain run and the only change in the other modes is the order.
            b = prefix_batch(store, p, game_of) if k is None else window_batch(store, p, int(k), game_of)
            b["inp"] = shuffle_history(b["inp"], shuffle, rng)
            run(_to_torch(b, device))
    else:
        kind = batch_kind(cfg["model"], k)
        size = cfg["batch"]["size"] * (1 if kind == "game" else 4)
        for batch in make_batches(store, kind, size, device, context_k=k, max_positions=max_positions):
            run(batch)
    return col.frame()


@torch.no_grad()
def predict_baseline(baseline, store: GameStore, split_dir: Path, device) -> pd.DataFrame:
    col = Collector(split_dir, device)
    for g0 in range(0, store.n_games, 64):
        logits, tgts, poss = [], [], []
        for g in range(g0, min(g0 + 64, store.n_games)):
            a, b = int(store.offsets[g]), int(store.offsets[g + 1])
            logits.append(baseline.game_logits(store.tokens[a:b]))
            tgts.append(store.tokens[a:b]); poss.append(np.arange(a, b))
        col.add(torch.from_numpy(np.concatenate(logits)).to(device),
                torch.from_numpy(np.concatenate(tgts).astype(np.int64)).to(device), np.concatenate(poss))
    return col.frame()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, help="run directory containing best.pt")
    ap.add_argument("--baseline", choices=["unigram", "book"])
    ap.add_argument("--band", default=None, help="band to evaluate on (default: the run's training band)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--train-band", default=None, help="baselines: band whose train split is counted")
    ap.add_argument("--shuffle", choices=["none", "within_color", "keep_last2", "reverse"], default=None)
    ap.add_argument("--max-positions", type=int, default=None)
    ap.add_argument("--out-root", type=Path, default=Path("runs"))
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    suffix = f"_{a.shuffle}" if a.shuffle else ""
    if a.run:
        model, cfg = load_checkpoint(a.run / "best.pt", device)
        root = a.data_root or Path(cfg["data"]["root"])
        band = a.band or str(cfg["data"]["band"])
        split_dir = root / band / a.split
        df = predict_model(model, cfg, GameStore.load(split_dir), split_dir, device, a.shuffle, a.max_positions)
        out = a.run / f"pred_{band}_{a.split}{suffix}.parquet"
    else:
        root = a.data_root or Path("data/processed")
        train_band = a.train_band or a.band
        train = GameStore.load(root / train_band / "train")
        baseline = Unigram(train) if a.baseline == "unigram" else OpeningBook(train)
        split_dir = root / a.band / a.split
        df = predict_baseline(baseline, GameStore.load(split_dir), split_dir, device)
        out = a.out_root / f"baseline_{a.baseline}_{train_band}" / f"pred_{a.band}_{a.split}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    print(f"[predict] {len(df):,} positions -> {out}  top1 masked {np.mean(df.rank_m == 0):.4f} "
          f"unmasked {np.mean(df['rank'] == 0):.4f}")


if __name__ == "__main__":
    main()
