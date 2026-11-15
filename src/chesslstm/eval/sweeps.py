"""Summarise many runs in one table: context length, data size, model size, shuffle ablation.

    python -m chesslstm.eval.sweeps --data data/processed/1200/test --runs runs/hybrid_k* runs/hybrid \
        --out figures/context_length --x context_k

Reads each run's config and every pred_<band>_<split>*.parquet in it (the plain file plus any
shuffle-ablation files) and writes sweep.csv, sweep.md and, with --x, a line plot of masked
top-1 accuracy against that config value (context_k, max_train_games, hidden, ...).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch

from . import plots
from .metrics import add_metric_columns, summarize
from ..models.nets import build_model, n_params


def run_rows(run: Path, pos: pd.DataFrame, band: str, split: str, n_boot: int) -> list[dict]:
    cfg = torch.load(run / "best.pt", map_location="cpu", weights_only=False)["config"]
    base = {
        "run": run.name, "model": cfg["model"]["type"], "train_band": str(cfg["data"]["band"]),
        "context_k": cfg["batch"]["context_k"], "max_train_games": cfg["data"]["max_train_games"],
        "hidden": cfg["model"].get("hidden"), "layers": cfg["model"].get("layers"),
        "params_M": round(n_params(build_model(cfg["model"])) / 1e6, 2),
    }
    rows = []
    prefix = f"pred_{band}_{split}"
    for f in sorted(run.glob(f"{prefix}*.parquet")):
        df = add_metric_columns(pd.read_parquet(f).merge(pos, on="pos"))
        s = summarize(df, ["top1", "top1_m", "top3_m", "top5_m", "legal_rate", "nll_m"], n_boot)
        rows.append({**base, "history": f.stem[len(prefix):].lstrip("_") or "intact", **s})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("figures/sweep"))
    ap.add_argument("--x", default=None, help="config column for the x axis, e.g. context_k or max_train_games")
    ap.add_argument("--n-boot", type=int, default=500)
    a = ap.parse_args()
    band, split = a.data.parent.name, a.data.name
    pos = pd.read_parquet(a.data / "positions.parquet")
    table = pd.DataFrame([r for run in a.runs for r in run_rows(run, pos, band, split, a.n_boot)])
    a.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(a.out / "sweep.csv", index=False)
    show = table[["run", "model", "context_k", "max_train_games", "params_M", "history", "n_positions",
                  "top1", "top1_m", "top3_m", "top5_m", "legal_rate", "nll_m"]]
    text = show.to_markdown(index=False, floatfmt=".3f")
    (a.out / "sweep.md").write_text(text)
    print(text)
    if a.x:
        sub = table[table.history == "intact"].copy()
        full = sub[a.x].isna()                      # None = full history / all games
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        for i, (model, grp) in enumerate(sub[~full].groupby("model")):
            grp = grp.sort_values(a.x)
            c = plots.SERIES[i % len(plots.SERIES)]
            ax.plot(grp[a.x], grp.top1_m, marker="o", color=c, label=model, markeredgecolor=plots.SURFACE)
            ax.fill_between(grp[a.x], grp.top1_m_lo, grp.top1_m_hi, color=c, alpha=0.15, linewidth=0)
            for _, r in sub[full & (sub.model == model)].iterrows():
                ax.axhline(r.top1_m, color=c, linestyle="--", linewidth=1.5)
                ax.annotate(f"{model}, {'full history' if a.x == 'context_k' else 'all'}", (1, r.top1_m),
                            xycoords=("axes fraction", "data"), ha="right", va="bottom", fontsize=8,
                            color=plots.INK2)
        if a.x != "context_k":
            ax.set_xscale("log")
        else:
            ax.set_xscale("symlog", linthresh=1)
            ticks = sorted(sub.loc[~full, a.x].unique())
            ax.set_xticks(ticks, [str(int(t)) for t in ticks])
        ax.set(title=f"Accuracy against {a.x}", ylabel="top-1 accuracy (legal moves only)",
               xlabel="number of past moves the model can see" if a.x == "context_k" else a.x)
        ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
        plots._save(fig, a.out / f"top1_by_{a.x}.png")


if __name__ == "__main__":
    main()
