"""Breakdowns of accuracy by game progression, number of legal moves, and move context.

Everything works on one long table: positions.parquet (one row per position) joined to
each model's prediction file, with a `model` column.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import add_metric_columns, boot_mean

PLY_EDGES = [0, 10, 20, 30, 40, 50, 60, 80, 10 ** 6]
PLY_LABELS = ["0-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-79", "80+"]
LEGAL_EDGES = [1, 2, 6, 11, 21, 31, 41, 10 ** 6]
LEGAL_LABELS = ["1", "2-5", "6-10", "11-20", "21-30", "31-40", "41+"]
PROGRESS_LABELS = [f"{i * 10}-{i * 10 + 10}%" for i in range(10)]
CLOCK_EDGES = [0, 10, 30, 60, 120, 10 ** 6]
CLOCK_LABELS = ["<10s", "10-29s", "30-59s", "1-2min", "2min+"]
PHASES = ["opening", "middlegame", "endgame"]


def add_buckets(pos: pd.DataFrame) -> pd.DataFrame:
    pos = pos.copy()
    pos["ply_bucket"] = pd.cut(pos.ply, PLY_EDGES, right=False, labels=PLY_LABELS)
    pos["legal_bucket"] = pd.cut(pos.num_legal, LEGAL_EDGES, right=False, labels=LEGAL_LABELS)
    pos["progress_bucket"] = pd.cut(pos.progress.clip(0, 0.999), np.linspace(0, 1, 11), right=False,
                                    labels=PROGRESS_LABELS)
    pos["phase"] = pd.Categorical(pos.phase, PHASES)
    pos["clock_bucket"] = pd.cut(pos.clock.where(pos.clock >= 0), CLOCK_EDGES, right=False, labels=CLOCK_LABELS)
    kind = np.select(
        [pos.is_recapture, pos.is_capture, pos.gives_check, pos.is_castle | pos.is_promotion],
        ["recapture", "other capture", "check", "castle / promotion"], "quiet move")
    pos["move_type"] = pd.Categorical(kind, ["recapture", "other capture", "check", "castle / promotion",
                                             "quiet move"])
    return pos


def load_joined(positions_path: str | Path, preds: dict[str, str | Path]) -> pd.DataFrame:
    """Long table: one row per (model, position) with features, buckets and metric columns."""
    pos = add_buckets(pd.read_parquet(positions_path))
    frames = []
    for name, path in preds.items():
        df = pd.read_parquet(path).merge(pos, on="pos", how="inner")
        df["model"] = name
        frames.append(add_metric_columns(df))
    out = pd.concat(frames, ignore_index=True)
    out["model"] = pd.Categorical(out.model, list(preds))
    return out


def slice_table(df: pd.DataFrame, by: str, metric: str = "top1_m", n_boot: int = 300,
                min_n: int = 200) -> pd.DataFrame:
    """Mean of `metric` per (model, bucket) with a game-bootstrap CI.

    Also reports n and, for accuracy metrics, the random-legal-move chance level.
    Buckets with fewer than `min_n` positions are dropped as too noisy.
    """
    chance_col = {"top1": "chance1", "top3": "chance3", "top5": "chance5"}.get(metric.replace("_m", ""))
    rows = []
    for (model, bucket), grp in df.groupby(["model", by], observed=True):
        if len(grp) < min_n:
            continue
        mean, lo, hi = boot_mean(grp[metric].to_numpy(float), grp["game"].to_numpy(), n_boot)
        row = {"model": model, by: bucket, "n": len(grp), metric: mean, "lo": lo, "hi": hi}
        if chance_col and chance_col in grp:
            row["chance"] = grp[chance_col].mean()
        rows.append(row)
    out = pd.DataFrame(rows)
    if len(out) and isinstance(df[by].dtype, pd.CategoricalDtype):  # keep the bucket order
        out[by] = pd.Categorical(out[by], df[by].cat.categories)
    return out


def gain_grid(df: pd.DataFrame, model: str, reference: str, metric: str = "top1_m",
              rows: str = "legal_bucket", cols: str = "ply_bucket", min_n: int = 500):
    """Accuracy of `model` minus `reference` on the same positions, over a 2-D grid.

    Returns (gain, counts) DataFrames; cells with fewer than `min_n` positions are NaN.
    """
    a = df[df.model == model].set_index("pos")
    b = df[df.model == reference].set_index("pos")
    common = a.index.intersection(b.index)
    a = a.loc[common]
    diff = a[metric] - b.loc[common, metric]
    grp = pd.DataFrame({rows: a[rows], cols: a[cols], "d": diff}).groupby([rows, cols], observed=False)["d"]
    counts = grp.size().unstack(cols)
    gain = grp.mean().unstack(cols).where(counts >= min_n)
    return gain, counts


def book_exit_table(df: pd.DataFrame, metric: str = "top1_m", lo: int = -5, hi: int = 20,
                    min_n: int = 200) -> pd.DataFrame:
    """Accuracy by plies since the game left the opening book (0 = first out-of-book position)."""
    sub = df[(df.plies_from_book_exit >= lo) & (df.plies_from_book_exit <= hi)]
    return slice_table(sub, "plies_from_book_exit", metric, n_boot=0, min_n=min_n)
