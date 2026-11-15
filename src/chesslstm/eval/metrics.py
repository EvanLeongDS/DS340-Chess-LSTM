"""Headline metrics with game-level bootstrap confidence intervals.

Positions inside one game are correlated, so games (not positions) are resampled.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

METRICS = ["top1", "top3", "top5", "top1_m", "top3_m", "top5_m", "legal_rate", "nll", "nll_m"]


def add_metric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Per-position 0/1 (or NLL) columns from the raw prediction columns."""
    df = df.copy()
    for k in (1, 3, 5):
        df[f"top{k}"] = (df["rank"] < k).astype(float)
        df[f"top{k}_m"] = (df["rank_m"] < k).astype(float)
        if "num_legal" in df:  # expected accuracy of a uniformly random legal move
            df[f"chance{k}"] = np.minimum(k, df["num_legal"]) / df["num_legal"]
    df["legal_rate"] = df["top1_legal"].astype(float)
    df["nll"], df["nll_m"] = -df["logp"], -df["logp_m"]
    return df


def boot_mean(values: np.ndarray, games: np.ndarray, n_boot: int = 1000, seed: int = 0):
    """Mean of `values` with a 95% CI from resampling games. Returns (mean, lo, hi)."""
    _, g = np.unique(games, return_inverse=True)
    sums = np.bincount(g, weights=values)
    counts = np.bincount(g).astype(float)
    mean = sums.sum() / counts.sum()
    if len(sums) < 2 or n_boot == 0:
        return mean, np.nan, np.nan
    idx = np.random.default_rng(seed).integers(0, len(sums), (n_boot, len(sums)))
    boots = sums[idx].sum(1) / counts[idx].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return mean, lo, hi


def summarize(df: pd.DataFrame, metrics=METRICS, n_boot: int = 1000) -> dict:
    """df needs the metric columns plus `game`."""
    out = {"n_positions": len(df), "n_games": df["game"].nunique()}
    for m in metrics:
        mean, lo, hi = boot_mean(df[m].to_numpy(float), df["game"].to_numpy(), n_boot)
        out[m], out[f"{m}_lo"], out[f"{m}_hi"] = mean, lo, hi
    return out
