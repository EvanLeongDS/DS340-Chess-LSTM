"""Figures. One visual system: fixed color per model, thin lines, quiet grid."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
DIVERGING = LinearSegmentedColormap.from_list("gain", ["#e34948", "#f0efec", "#2a78d6"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "text.color": INK, "axes.titlecolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "font.size": 10, "legend.frameon": False, "lines.linewidth": 2,
    "lines.markersize": 6, "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
})

_colors: dict[str, str] = {}


def color_of(model: str) -> str:
    """A model keeps the same color in every figure of a session (assigned in first-seen order)."""
    if model not in _colors:
        _colors[model] = SERIES[len(_colors) % len(SERIES)]
    return _colors[model]


def set_model_order(models) -> None:
    _colors.clear()
    for m in models:
        color_of(m)


def _ordered(models) -> list:
    """Models in their fixed color order, so legends match across figures."""
    present = set(models)
    known = [m for m in _colors if m in present]
    return known + sorted(present - set(known))


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def line_by_bucket(table: pd.DataFrame, by: str, metric: str, title: str, xlabel: str, ylabel: str,
                   path: Path, chance: bool = True, numeric_x: bool = False) -> Path:
    """One line per model across ordered buckets, with CI bands and the chance level."""
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    order = list(table[by].cat.categories) if hasattr(table[by], "cat") else sorted(table[by].unique())
    order = [b for b in order if b in set(table[by])]
    xs = {b: (b if numeric_x else i) for i, b in enumerate(order)}
    for model in _ordered(table.model):
        grp = table[table.model == model]
        grp = grp.set_index(by).reindex(order).dropna(subset=[metric])
        x = [xs[b] for b in grp.index]
        ax.plot(x, grp[metric], marker="o", color=color_of(model), label=str(model),
                markeredgecolor=SURFACE, markeredgewidth=1.5)
        if grp["lo"].notna().any():
            ax.fill_between(x, grp["lo"], grp["hi"], color=color_of(model), alpha=0.15, linewidth=0)
    if chance and "chance" in table:
        ch = table.groupby(by, observed=True)["chance"].mean().reindex(order)
        ax.plot([xs[b] for b in order], ch, color=MUTED, linestyle="--", linewidth=1.5, label="random legal move")
    if not numeric_x:
        ax.set_xticks(range(len(order)), [str(b) for b in order])
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    if metric.startswith("top") or metric == "legal_rate":
        ax.set_ylim(0, max(1.0 if table[metric].max() > 0.8 else table[metric].max() * 1.15, 0.05))
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    return _save(fig, path)


def gain_heatmap(gain: pd.DataFrame, counts: pd.DataFrame, title: str, xlabel: str, ylabel: str,
                 path: Path) -> Path:
    """Diverging heatmap of accuracy difference; each cell shows the gain and its position count."""
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    vals = gain.to_numpy(float) * 100
    lim = max(1.0, np.nanmax(np.abs(vals))) if np.isfinite(vals).any() else 1.0
    cmap = DIVERGING.copy()
    cmap.set_bad("#eeeeea")
    im = ax.pcolormesh(np.ma.masked_invalid(vals), cmap=cmap, vmin=-lim, vmax=lim, edgecolors=SURFACE, linewidth=2)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            n = int(counts.iloc[i, j]) if not pd.isna(counts.iloc[i, j]) else 0
            if np.isfinite(vals[i, j]):
                dark = abs(vals[i, j]) > 0.6 * lim
                ax.text(j + 0.5, i + 0.58, f"{vals[i, j]:+.1f}", ha="center", va="center", fontsize=9,
                        color="#ffffff" if dark else INK)
                ax.text(j + 0.5, i + 0.25, f"n={n:,}", ha="center", va="center", fontsize=6.5,
                        color="#ffffff" if dark else INK2)
            elif n:
                ax.text(j + 0.5, i + 0.5, f"n={n:,}", ha="center", va="center", fontsize=6.5, color=MUTED)
    ax.set_xticks(np.arange(vals.shape[1]) + 0.5, [str(c) for c in gain.columns])
    ax.set_yticks(np.arange(vals.shape[0]) + 0.5, [str(r) for r in gain.index])
    ax.grid(False)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    fig.colorbar(im, ax=ax, label="accuracy difference (percentage points)")
    return _save(fig, path)


def grouped_bars(table: pd.DataFrame, by: str, metric: str, title: str, ylabel: str, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    cats = [c for c in table[by].cat.categories if c in set(table[by])] if hasattr(table[by], "cat") \
        else sorted(table[by].unique())
    models = _ordered(table.model)
    width = 0.8 / len(models)
    for i, model in enumerate(models):
        grp = table[table.model == model].set_index(by).reindex(cats)
        x = np.arange(len(cats)) + (i - (len(models) - 1) / 2) * width
        err = np.vstack([grp[metric] - grp["lo"], grp["hi"] - grp[metric]]) if grp["lo"].notna().any() else None
        ax.bar(x, grp[metric], width * 0.88, color=color_of(model), label=str(model), yerr=err,
               error_kw={"ecolor": INK2, "elinewidth": 1})
    ax.set_xticks(range(len(cats)), [str(c) for c in cats])
    ax.grid(axis="x", visible=False)
    ax.set(title=title, ylabel=ylabel)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    return _save(fig, path)


def training_curves(run_dirs: list[Path], path: Path) -> Path:
    """Validation loss and top-1 accuracy per epoch (training loss dashed), one color per run."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
    for run in run_dirs:
        log = pd.read_csv(Path(run) / "log.csv")
        name, c = Path(run).name, color_of(Path(run).name)
        axes[0].plot(log.epoch, log.val_loss, marker="o", color=c, label=name, markeredgecolor=SURFACE)
        axes[0].plot(log.epoch, log.train_loss, color=c, linestyle="--", linewidth=1.2)
        axes[1].plot(log.epoch, log.val_top1, marker="o", color=c, label=name, markeredgecolor=SURFACE)
    axes[0].set(title="Loss (solid = validation, dashed = training)", xlabel="epoch", ylabel="cross-entropy (nats)")
    axes[1].set(title="Validation top-1 accuracy (no legal mask)", xlabel="epoch", ylabel="accuracy")
    axes[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    for ax in axes:
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    axes[1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    return _save(fig, path)
