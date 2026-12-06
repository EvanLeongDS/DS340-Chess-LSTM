"""Summarise a group of runs in one table and figure: context length, data size, model size, shuffle ablation.

    python -m chesslstm.eval.sweeps --data data/processed/1200/test --runs runs/hybrid_k* runs/hybrid \
        --x context_k --out figures/context_length
    python -m chesslstm.eval.sweeps --data data/processed/1200/test --runs runs/lstm_h* \
        --x hidden --group layers --out figures/model_size
    python -m chesslstm.eval.sweeps --data data/processed/1200/test --runs runs/lstm_n* runs/lstm \
        --x max_train_games --full-x 300000 --out figures/data_size
    python -m chesslstm.eval.sweeps --data data/processed/1200/test --runs runs/lstm runs/gru --out figures/shuffle

Reads each run's config and its pred_<band>_<split>.parquet and writes sweep.csv and sweep.md.
With --x it also draws masked top-1 accuracy against that setting, one line per model (and per
--group value). Runs where the setting is unset (whole history, all training games) are drawn
as dashed reference lines, or placed at --full-x. Without --x it also reads the shuffle-ablation
files (pred_<band>_<split>_<mode>.parquet) and writes shuffle.png and shuffle_drops.md: the
change in accuracy against the true order on the same positions.
Runs that have no predictions yet are skipped.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from . import plots
from .collect import collect, to_markdown
from .metrics import boot_mean

X_LABELS = {"context_k": "number of past moves the model can see", "max_train_games": "training games",
            "hidden": "hidden units per layer", "emb": "embedding size", "params_M": "parameters (millions)"}
SHUFFLE_LABELS = {"none": "true order", "keep_last2": "shuffled, last 2 moves kept",
                  "within_color": "shuffled within each side", "reverse": "reversed"}
ACC = "top-1 accuracy (legal moves only)"


def percent_axis(ax) -> None:
    """Percent tick labels; one decimal when the axis spans only a few points."""
    lo, hi = ax.get_ylim()
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0 if hi - lo > 0.08 else 1))


def sweep_plot(table: pd.DataFrame, x: str, path: Path, group: str | None = None,
               full_x: float | None = None) -> Path | None:
    """Masked top-1 accuracy against the config value `x`, with 95% bands."""
    sub = table[table.history == "intact"].copy()
    sub[x] = pd.to_numeric(sub[x], errors="coerce")
    if full_x is not None:
        sub[x] = sub[x].fillna(full_x)
    full = sub[x].isna()
    if not (~full).any():
        return None
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    keys = ["model"] + ([group] if group else [])
    color: dict[str, str] = {}
    for i, (key, grp) in enumerate(sub[~full].groupby(keys, sort=True)):
        key = key if isinstance(key, tuple) else (key,)
        grp = grp.sort_values(x)
        c = plots.SERIES[i % len(plots.SERIES)]
        color.setdefault(key[0], c)
        label = key[0] if not group else f"{key[0]}, {group} = {key[1]:g}"
        ax.plot(grp[x], grp.top1_m, marker="o", color=c, label=label, markeredgecolor=plots.SURFACE)
        ax.fill_between(grp[x], grp.top1_m_lo, grp.top1_m_hi, color=c, alpha=0.15, linewidth=0)
    for _, r in sub[full].iterrows():  # the unrestricted run of each model, as a reference line
        c = color.get(r.model, plots.MUTED)
        ax.axhline(r.top1_m, color=c, linestyle="--", linewidth=1.5)
        ax.annotate(f"{r.run}, {'whole game' if x == 'context_k' else 'full setting'}", (0.01, r.top1_m),
                    xycoords=("axes fraction", "data"), ha="left", va="bottom", fontsize=8, color=plots.INK2)
    ticks = sorted(sub.loc[~full, x].unique())
    if x == "context_k":
        ax.set_xscale("symlog", linthresh=1)
    else:
        ax.set_xscale("log")
    ax.set_xticks(ticks, [f"{t:,.0f}" if float(t).is_integer() else f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set(title=f"Accuracy against {X_LABELS.get(x, x)}", ylabel=ACC, xlabel=X_LABELS.get(x, x))
    percent_axis(ax)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    return plots._save(fig, path)


def shuffle_plot(table: pd.DataFrame, path: Path) -> Path | None:
    """Bars per run: accuracy with the history in its true order and under each shuffle."""
    sub = table[table.history != "intact"]
    modes = [m for m in SHUFFLE_LABELS if m in set(sub.history)]
    runs = list(dict.fromkeys(sub.run))
    if not modes or not runs:
        return None
    fig, ax = plt.subplots(figsize=(1.6 + 1.5 * len(runs) + 2.4, 4.2))
    width = 0.8 / len(modes)
    for i, mode in enumerate(modes):
        grp = sub[sub.history == mode].set_index("run").reindex(runs)
        xs = np.arange(len(runs)) + (i - (len(modes) - 1) / 2) * width
        err = np.vstack([grp.top1_m - grp.top1_m_lo, grp.top1_m_hi - grp.top1_m])
        ax.bar(xs, grp.top1_m, width * 0.9, color=plots.MUTED if mode == "none" else plots.SERIES[i - 1],
               label=SHUFFLE_LABELS[mode], yerr=np.nan_to_num(err), error_kw={"ecolor": plots.INK2, "elinewidth": 1})
    ax.set_xticks(range(len(runs)), runs)
    ax.grid(axis="x", visible=False)
    ax.set(title="Shuffling the move history at test time", ylabel=ACC)
    percent_axis(ax)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    return plots._save(fig, path)


def shuffle_drops(runs: list[Path], positions: pd.DataFrame, band: str, split: str, n_boot: int) -> pd.DataFrame:
    """Accuracy change of each shuffle against the true order, paired on the same positions."""
    rows = []
    for run in runs:
        base = run / f"pred_{band}_{split}_none.parquet"
        if not base.exists():
            continue
        ref = pd.read_parquet(base, columns=["pos", "rank_m"]).merge(positions[["pos", "game"]], on="pos")
        for mode in SHUFFLE_LABELS:
            f = run / f"pred_{band}_{split}_{mode}.parquet"
            if mode == "none" or not f.exists():
                continue
            both = ref.merge(pd.read_parquet(f, columns=["pos", "rank_m"]), on="pos", suffixes=("", "_s"))
            diff = (both.rank_m_s == 0).astype(float) - (both.rank_m == 0).astype(float)
            mean, lo, hi = boot_mean(diff.to_numpy(), both.game.to_numpy(), n_boot)
            rows.append({"run": run.name, "shuffle": mode, "n_positions": len(both),
                         "top1_true_order": float((both.rank_m == 0).mean()),
                         "top1_shuffled": float((both.rank_m_s == 0).mean()),
                         "change": mean, "change_lo": lo, "change_hi": hi})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("figures/sweep"))
    ap.add_argument("--x", default=None, help="config column for the x axis: context_k, max_train_games, hidden, emb, params_M")
    ap.add_argument("--group", default=None, help="second config column: one line per value, e.g. layers")
    ap.add_argument("--full-x", type=float, default=None,
                    help="x value for runs where --x is unset, e.g. the full number of training games")
    ap.add_argument("--n-boot", type=int, default=500)
    a = ap.parse_args()
    band, split = a.data.parent.name, a.data.name
    table = collect(a.runs, a.data.parent.parent, split, a.n_boot, bands=[band], intact_only=bool(a.x),
                    metrics=["top1", "top1_m", "top3_m", "top5_m", "legal_rate", "nll_m"])
    if not len(table):
        raise SystemExit("[sweeps] none of the runs has predictions for this split")
    a.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(a.out / "sweep.csv", index=False)
    columns = ["run", "model", "context_k", "max_train_games", "hidden", "layers", "emb", "params_M", "history",
               "n_positions", "top1", "top1_m", "top1_m_lo", "top1_m_hi", "top3_m", "top5_m", "legal_rate", "nll_m"]
    text = to_markdown(table, [c for c in columns if a.x is None or c != "history"])
    (a.out / "sweep.md").write_text(text + "\n")
    print(text)
    if a.x:
        sweep_plot(table, a.x, a.out / f"top1_by_{a.x}.png", a.group, a.full_x)
    if (table.history != "intact").any():
        shuffle_plot(table, a.out / "shuffle.png")
        drops = shuffle_drops(a.runs, pd.read_parquet(a.data / "positions.parquet", columns=["pos", "game"]),
                              band, split, a.n_boot)
        if len(drops):
            drops.to_csv(a.out / "shuffle_drops.csv", index=False)
            text = drops.to_markdown(index=False, floatfmt=".3f")
            (a.out / "shuffle_drops.md").write_text(text + "\n")
            print("\nChange in top-1 accuracy against the true order (same positions):\n" + text)


if __name__ == "__main__":
    main()
