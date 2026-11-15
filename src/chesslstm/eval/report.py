"""Experiment 1 report: headline table plus every slice figure.

    python -m chesslstm.eval.report --data data/processed/1200/test \
        --runs runs/baseline_unigram_1200 runs/baseline_book_1200 runs/board_cnn runs/lstm runs/hybrid \
        --reference board_cnn --history hybrid --out figures/1200

Each run directory must contain pred_<band>_<split>.parquet (from chesslstm.eval.predict).
`--history` minus `--reference` is the "history gain" shown in the heatmaps.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import plots
from .metrics import METRICS, summarize
from .slices import book_exit_table, gain_grid, load_joined, slice_table


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="split dir, e.g. data/processed/1200/test")
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--reference", default=None, help="board-only model name (run directory name)")
    ap.add_argument("--history", default=None, help="history model name to compare against --reference")
    ap.add_argument("--out", type=Path, default=Path("figures"))
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()

    band, split = a.data.parent.name, a.data.name
    preds = {r.name: r / f"pred_{band}_{split}.parquet" for r in a.runs}
    missing = [str(p) for p in preds.values() if not p.exists()]
    if missing:
        raise SystemExit(f"missing prediction files (run chesslstm.eval.predict first): {missing}")
    df = load_joined(a.data / "positions.parquet", preds)
    plots.set_model_order(preds)
    a.out.mkdir(parents=True, exist_ok=True)

    # Headline table
    table = pd.DataFrame([{"model": m, **summarize(g, METRICS, a.n_boot)}
                          for m, g in df.groupby("model", observed=True)])
    chance = df[df.model == df.model.cat.categories[0]]
    table.to_csv(a.out / "table.csv", index=False)
    show = table[["model", "top1", "top3", "top5", "top1_m", "top3_m", "top5_m", "legal_rate", "nll_m"]]
    lines = [f"Test set: band {band}, {table.n_games.iloc[0]:,} games, {table.n_positions.iloc[0]:,} positions.",
             f"Random legal move: top-1 {chance.chance1.mean():.3f}, top-3 {chance.chance3.mean():.3f}, "
             f"top-5 {chance.chance5.mean():.3f}.", "",
             "Columns ending in _m use the legal-move mask.", "", show.to_markdown(index=False, floatfmt=".3f")]
    (a.out / "table.md").write_text("\n".join(lines))
    print("\n".join(lines))

    # Accuracy by game progression and by number of legal moves
    acc = "top-1 accuracy (legal moves only)"
    for by, xlabel, title in [
        ("ply_bucket", "ply (half-moves played so far)", "Accuracy by ply"),
        ("progress_bucket", "share of the game completed", "Accuracy by game progress"),
        ("phase", "game phase", "Accuracy by game phase"),
        ("legal_bucket", "number of legal moves in the position", "Accuracy by number of legal moves"),
        ("clock_bucket", "mover's clock time remaining", "Accuracy by time left on the clock"),
    ]:
        t = slice_table(df, by, "top1_m")
        if len(t):
            t.to_csv(a.out / f"acc_by_{by}.csv", index=False)
            plots.line_by_bucket(t, by, "top1_m", title, xlabel, acc, a.out / f"acc_by_{by}.png")
    t = slice_table(df, "legal_bucket", "top1")
    plots.line_by_bucket(t, "legal_bucket", "top1", "Accuracy by number of legal moves, no legal mask",
                         "number of legal moves in the position", "top-1 accuracy (no mask)",
                         a.out / "acc_unmasked_by_legal_bucket.png", chance=False)
    t = slice_table(df, "ply_bucket", "legal_rate")
    plots.line_by_bucket(t, "ply_bucket", "legal_rate", "How often the unmasked top prediction is legal",
                         "ply", "share of top-1 predictions that are legal", a.out / "legal_rate_by_ply.png",
                         chance=False)
    t = slice_table(df, "legal_bucket", "entropy_m")
    plots.line_by_bucket(t, "legal_bucket", "entropy_m", "Model uncertainty by number of legal moves",
                         "number of legal moves in the position", "entropy of predicted distribution (nats)",
                         a.out / "entropy_by_legal_bucket.png", chance=False)
    t = slice_table(df, "move_type", "top1_m")
    t.to_csv(a.out / "acc_by_move_type.csv", index=False)
    plots.grouped_bars(t, "move_type", "top1_m", "Accuracy by type of move played", acc,
                       a.out / "acc_by_move_type.png")
    if "plies_from_book_exit" in df:
        t = book_exit_table(df)
        if len(t):
            plots.line_by_bucket(t, "plies_from_book_exit", "top1_m", "Accuracy around the point a game leaves book",
                                 "plies since leaving the opening book (0 = first new position)", acc,
                                 a.out / "acc_by_book_exit.png", numeric_x=True)

    # History gain: where does seeing the move history help beyond the board?
    if a.reference and a.history:
        for rows, cols, name in [("legal_bucket", "ply_bucket", "ply"), ("legal_bucket", "phase", "phase")]:
            gain, counts = gain_grid(df, a.history, a.reference, rows=rows, cols=cols)
            gain.to_csv(a.out / f"gain_{name}.csv")
            plots.gain_heatmap(gain, counts, f"Accuracy gain from history: {a.history} minus {a.reference}",
                               "ply" if name == "ply" else "game phase", "number of legal moves",
                               a.out / f"gain_heatmap_{name}.png")
    plots.training_curves([r for r in a.runs if (r / "log.csv").exists()], a.out / "training_curves.png")
    print(f"[report] wrote figures and tables to {a.out}")


if __name__ == "__main__":
    main()
