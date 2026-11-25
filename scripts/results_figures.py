"""Figures for RESULTS.md.

    python scripts/results_figures.py

Reads results/final/all_runs.csv when it exists (written by `python -m chesslstm.eval.final`,
see README), and otherwise results/test_top1.csv, the test-set accuracies copied by hand from
the [predict] lines of the first SCC job logs.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd

from chesslstm.eval import plots  # shared figure style and palette

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures"
RANDOM_LEGAL_1200 = 0.072  # mean of 1/num_legal over the 1200 test positions (report job)

INPUT_COLOR = {"board": plots.SERIES[0], "history": plots.SERIES[1], "board+history": plots.SERIES[2],
               "none": plots.MUTED}
LABELS = {"baseline_unigram": "Most common move", "baseline_book": "Opening book", "board_mlp": "Board MLP",
          "board_cnn": "Board CNN", "lstm": "LSTM", "gru": "GRU", "transformer": "Transformer",
          "hybrid": "Hybrid (board + LSTM)"}
pct = mticker.PercentFormatter(1.0, decimals=0)


def load_results() -> tuple[pd.DataFrame, float]:
    """Columns model, input, train_band, test_set, top1_masked; and the random-legal-move accuracy on 1200."""
    final = ROOT / "results" / "final" / "all_runs.csv"
    if not final.exists():
        return pd.read_csv(ROOT / "results" / "test_top1.csv", dtype={"test_set": str}), RANDOM_LEGAL_1200
    df = pd.read_csv(final, dtype={"test_set": str})
    df = df[df.history == "intact"]
    df = df.assign(model=df.run.str.replace(r"^(baseline_\w+?)_\d+$", r"\1", regex=True),
                   train_band=pd.to_numeric(df.train_band, errors="coerce"), top1_masked=df.top1_m)
    return df, float(df.loc[df.test_set == "1200", "random_top1"].mean())


def experiment1(df: pd.DataFrame, random_legal: float) -> Path:
    d = df[(df.test_set == "1200") & (df.train_band == 1200) & df.model.isin(LABELS)]
    d = d.sort_values("top1_masked")
    fig, ax = plt.subplots(figsize=(7.4, 0.9 + 0.43 * len(d)))
    y = range(len(d))
    ax.barh(y, d.top1_masked, height=0.66, color=[INPUT_COLOR[i] for i in d.input])
    for yi, v in zip(y, d.top1_masked):
        ax.text(v + 0.006, yi, f"{v:.1%}", va="center", fontsize=9, color=plots.INK2)
    ax.axvline(random_legal, color=plots.INK2, linestyle="--", linewidth=1.2)
    ax.text(random_legal + 0.004, len(d) - 0.45, "random legal move", fontsize=8, color=plots.INK2)
    ax.set_yticks(list(y), [LABELS[m] for m in d.model])
    ax.xaxis.set_major_formatter(pct)
    ax.set_xlim(0, 0.56)
    ax.grid(axis="y", visible=False)
    ax.set(title="Next-move accuracy, 1200-rated test games", xlabel="top-1 accuracy (legal moves only)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in INPUT_COLOR.values()]
    ax.legend(handles, ["board only", "move history only", "board + history", "baseline"],
              loc="lower right", fontsize=8.5)
    return plots._save(fig, OUT / "exp1_top1_1200.png")


def experiment2(df: pd.DataFrame) -> Path:
    archs = [("board_cnn", "Board CNN"), ("hybrid", "Hybrid"), ("lstm", "LSTM")]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.8), sharey=True)
    for ax, (arch, title) in zip(axes, archs):
        for j, (band, color) in enumerate([(1200, plots.SERIES[0]), (2200, plots.SERIES[1])]):
            name = arch if band == 1200 else f"{arch}_2200"
            vals = [df[(df.model == name) & (df.test_set == t)].top1_masked.item() for t in ("1200", "2200")]
            x = [i + (j - 0.5) * 0.38 for i in range(2)]
            ax.bar(x, vals, width=0.36, color=color, label=f"trained on {band} games")
            for xi, v in zip(x, vals):
                ax.text(xi, v + 0.008, f"{v:.1%}", ha="center", fontsize=8.5, color=plots.INK2)
        ax.set_xticks([0, 1], ["1200 games", "2200 games"])
        ax.grid(axis="x", visible=False)
        ax.set_title(title)
        ax.set_ylim(0, 0.6)
        ax.yaxis.set_major_formatter(pct)
    axes[0].set_ylabel("top-1 accuracy (legal moves only)")
    axes[-1].legend(loc="upper center", bbox_to_anchor=(-0.7, -0.13), ncol=2)
    fig.suptitle("Each model predicts its own rating band best", x=0.07, y=1.04, ha="left",
                 fontsize=12, fontweight="bold", color=plots.INK)
    return plots._save(fig, OUT / "exp2_cross_band.png")


if __name__ == "__main__":
    results, random_legal = load_results()
    for path in (experiment1(results, random_legal), experiment2(results)):
        print("wrote", path.relative_to(ROOT))
