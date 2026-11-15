"""Experiment 2: does a model play like the rating band it was trained on?

    python -m chesslstm.eval.rating_band --data data/processed/mixed/test \
        --low runs/best_1200 --high runs/best_2200 --low-band 1100:1299 --high-band 2100:2299 \
        --out figures/rating_band

Both runs must already have pred_mixed_test.parquet (chesslstm.eval.predict --band mixed).
Each side of each game is scored separately, because the two players have different ratings:

    score = mean over that player's moves of [ log p_high(move) - log p_low(move) ]

A positive score means the high-band model explains the player's moves better.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import plots
from .slices import add_buckets


def player_scores(pos: pd.DataFrame, low: pd.DataFrame, high: pd.DataFrame, col: str = "logp_m",
                  max_moves: int | None = None, skip_plies: int = 0) -> pd.DataFrame:
    """One row per (game, side): rating, moves used, mean log-likelihood difference (high - low)."""
    df = pos[["pos", "game", "ply", "white_to_move", "mover_elo"]].merge(
        low[["pos", col]].rename(columns={col: "lp_low"}), on="pos").merge(
        high[["pos", col]].rename(columns={col: "lp_high"}), on="pos")
    df = df[df.ply >= skip_plies]
    if max_moves:  # only the player's first `max_moves` moves
        df = df[df.groupby(["game", "white_to_move"]).cumcount() < max_moves]
    df["diff"] = df.lp_high - df.lp_low
    out = df.groupby(["game", "white_to_move"]).agg(
        elo=("mover_elo", "first"), n_moves=("diff", "size"), score=("diff", "mean")).reset_index()
    return out


def classify(players: pd.DataFrame, low_band: tuple[int, int], high_band: tuple[int, int]) -> dict:
    lo = players[players.elo.between(*low_band)]
    hi = players[players.elo.between(*high_band)]
    both = pd.concat([lo.assign(y=0), hi.assign(y=1)])
    return {
        "n_low": len(lo), "n_high": len(hi),
        "acc_low": float((lo.score < 0).mean()) if len(lo) else np.nan,
        "acc_high": float((hi.score > 0).mean()) if len(hi) else np.nan,
        "auc": float(roc_auc_score(both.y, both.score)) if both.y.nunique() == 2 else np.nan,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="mixed-rating split dir")
    ap.add_argument("--low", type=Path, required=True, help="run trained on the low band")
    ap.add_argument("--high", type=Path, required=True, help="run trained on the high band")
    ap.add_argument("--low-band", default="1100:1299")
    ap.add_argument("--high-band", default="2100:2299")
    ap.add_argument("--bin", type=int, default=100)
    ap.add_argument("--out", type=Path, default=Path("figures/rating_band"))
    a = ap.parse_args()
    band, split = a.data.parent.name, a.data.name
    pos = add_buckets(pd.read_parquet(a.data / "positions.parquet"))
    low = pd.read_parquet(a.low / f"pred_{band}_{split}.parquet")
    high = pd.read_parquet(a.high / f"pred_{band}_{split}.parquet")
    low_band = tuple(int(x) for x in a.low_band.split(":"))
    high_band = tuple(int(x) for x in a.high_band.split(":"))
    a.out.mkdir(parents=True, exist_ok=True)
    lines = []

    players = player_scores(pos, low, high)
    players.to_csv(a.out / "player_scores.csv", index=False)
    res = classify(players, low_band, high_band)
    lines += [f"Players scored: {len(players):,} (one per side of each game).",
              f"Low band {a.low_band}: {res['n_low']} players, {res['acc_low']:.1%} assigned to the low model.",
              f"High band {a.high_band}: {res['n_high']} players, {res['acc_high']:.1%} assigned to the high model.",
              f"ROC-AUC separating the two bands: {res['auc']:.3f}", ""]

    # How many moves does it take to tell the bands apart?
    rows = []
    for m in (5, 10, 20, 40, None):
        r = classify(player_scores(pos, low, high, max_moves=m), low_band, high_band)
        rows.append({"moves_used": m or "all", **r})
    by_moves = pd.DataFrame(rows)
    by_moves.to_csv(a.out / "by_moves_used.csv", index=False)
    lines += ["Separation by number of the player's moves used:", by_moves.to_markdown(index=False, floatfmt=".3f"), ""]

    # Score vs true rating: should rise with rating if the models carry their band's style.
    players["elo_bin"] = (players.elo // a.bin) * a.bin
    curve = players.groupby("elo_bin").agg(score=("score", "mean"), sem=("score", "sem"),
                                           n=("score", "size"), high_share=("score", lambda s: (s > 0).mean()))
    curve = curve[curve.n >= 10]
    curve.to_csv(a.out / "score_by_rating.csv")
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.axhline(0, color=plots.AXIS, linewidth=1)
    ax.fill_between(curve.index, curve.score - 1.96 * curve["sem"], curve.score + 1.96 * curve["sem"],
                    color=plots.SERIES[0], alpha=0.15, linewidth=0)
    ax.plot(curve.index, curve.score, marker="o", color=plots.SERIES[0], markeredgecolor=plots.SURFACE)
    for band_range in (low_band, high_band):
        ax.axvspan(*band_range, color=plots.MUTED, alpha=0.12, linewidth=0)
    ax.set(title="Which model explains a player's moves better, by the player's rating",
           xlabel="player rating (shaded = training bands)",
           ylabel="log-likelihood per move:\nhigh-band model minus low-band model")
    plots._save(fig, a.out / "score_by_rating.png")

    # Which positions reveal skill? Mean per-move difference for true high-band minus true low-band players.
    df = pos.merge(low[["pos", "logp_m"]].rename(columns={"logp_m": "lp_low"}), on="pos").merge(
        high[["pos", "logp_m"]].rename(columns={"logp_m": "lp_high"}), on="pos")
    df["diff"] = df.lp_high - df.lp_low
    df["group"] = np.where(df.mover_elo.between(*high_band), "high",
                           np.where(df.mover_elo.between(*low_band), "low", None))
    for by in ("ply_bucket", "legal_bucket", "phase"):
        t = df.dropna(subset=["group"]).groupby([by, "group"], observed=True)["diff"].mean().unstack("group")
        if {"high", "low"} <= set(t.columns):
            t["separation"] = t["high"] - t["low"]
            t.to_csv(a.out / f"separation_by_{by}.csv")
            lines += [f"Per-move separation (high-band players minus low-band players) by {by}:",
                      t.to_markdown(floatfmt=".3f"), ""]
    (a.out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
