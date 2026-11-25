"""One table of every result: a row per prediction file under the runs folder.

    python -m chesslstm.eval.collect --runs-root runs --data-root data/processed --out figures/all_runs.csv

Each row has the run's settings (model, training band, context length, training games, size),
its training log (epochs, best validation loss) and its test metrics with 95% intervals from
resampling games. The sweep summaries and the cross-band table are filters of this table.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
import yaml

from .metrics import METRICS, add_metric_columns, summarize
from ..models.nets import build_model, n_params

INPUT = {"board_mlp": "board", "board_cnn": "board", "lstm": "history", "gru": "history",
         "transformer": "history", "hybrid": "board+history", "unigram": "none", "book": "none"}
BASELINE_RE = re.compile(r"baseline_(unigram|book)_(\w+)")


def load_run_config(run: Path) -> dict | None:
    """The run's full training config, or None if the folder is not a training run."""
    if (run / "config.yaml").exists():
        return yaml.safe_load((run / "config.yaml").read_text())
    if (run / "best.pt").exists():
        return torch.load(run / "best.pt", map_location="cpu", weights_only=False)["config"]
    return None


def training_minutes(minutes: np.ndarray) -> float:
    """Total training time from log.csv, where the clock restarts each time a job resumes."""
    step = np.diff(minutes, prepend=0.0)
    return float(np.where(step < 0, minutes, step).sum())


def run_info(run: Path) -> dict | None:
    """Settings and training log of one run folder (baseline folders have no config)."""
    m = BASELINE_RE.fullmatch(run.name)
    if m:
        return {"run": run.name, "model": m[1], "input": "none", "train_band": m[2]}
    cfg = load_run_config(run)
    if cfg is None:
        return None
    model = cfg["model"]
    info = {
        "run": run.name, "model": model["type"], "input": INPUT[model["type"]],
        "train_band": str(cfg["data"]["band"]), "context_k": cfg["batch"]["context_k"],
        "max_train_games": cfg["data"]["max_train_games"],
        "emb": model.get("emb", model.get("d_model")), "hidden": model.get("hidden"),
        "layers": model.get("layers", model.get("blocks")),
        "params_M": round(n_params(build_model(model)) / 1e6, 2),
    }
    if (run / "log.csv").exists():
        log = pd.read_csv(run / "log.csv")
        if len(log):
            best = log.loc[log.val_loss.idxmin()]
            info.update(epochs=int(log.epoch.max()), best_epoch=int(best.epoch), val_loss=float(best.val_loss),
                        val_top1=float(best.val_top1), val_top3=float(best.val_top3),
                        train_minutes=round(training_minutes(log.minutes.to_numpy(float)), 1))
    return info


def parse_pred_name(path: Path) -> tuple[str, str, str]:
    """pred_<band>_<split>[_<shuffle mode>].parquet -> (band, split, history)."""
    parts = path.stem.split("_")
    return parts[1], parts[2], "_".join(parts[3:]) or "intact"


def score_file(path: Path, pos: pd.DataFrame, n_boot: int = 500, metrics=METRICS) -> dict:
    """Metrics of one prediction file. `pos` needs the columns pos, game and num_legal."""
    df = add_metric_columns(pd.read_parquet(path).merge(pos, on="pos"))
    out = summarize(df, metrics, n_boot)
    out["random_top1"] = float(df.chance1.mean())
    return out


def collect(runs: Iterable[Path], data_root: Path, split: str = "test", n_boot: int = 500,
            bands: Iterable[str] | None = None, metrics=METRICS, intact_only: bool = False) -> pd.DataFrame:
    """A row per (run, test set, history mode). Runs or data that do not exist are skipped.

    `intact_only` leaves out the shuffle-ablation files, keeping one row per run and test set.
    """
    bands = None if bands is None else {str(b) for b in bands}
    positions: dict[str, pd.DataFrame | None] = {}
    rows = []
    for run in runs:
        files = sorted(Path(run).glob(f"pred_*_{split}*.parquet"))
        info = run_info(Path(run)) if files else None
        if info is None:
            if Path(run).is_dir() and not files:
                print(f"[collect] {run}: no {split} predictions yet, skipped", flush=True)
            continue
        for f in files:
            band, sp, history = parse_pred_name(f)
            if sp != split or (bands is not None and band not in bands) or (intact_only and history != "intact"):
                continue
            if band not in positions:
                p = Path(data_root) / band / split / "positions.parquet"
                positions[band] = pd.read_parquet(p, columns=["pos", "game", "num_legal"]) if p.exists() else None
            if positions[band] is None:
                print(f"[collect] no positions.parquet for {band}/{split}; {f.name} skipped", flush=True)
                continue
            rows.append({**info, "test_set": band, "history": history,
                         **score_file(f, positions[band], n_boot, metrics)})
    return pd.DataFrame(rows)


def to_markdown(table: pd.DataFrame, columns: list[str]) -> str:
    """Markdown table of the given columns that exist and are not all empty; unset settings print blank."""
    show = table[[c for c in columns if c in table and table[c].notna().any()]].copy()
    for c in ("context_k", "max_train_games", "emb", "hidden", "layers", "n_positions"):
        if c in show:
            show[c] = [("" if pd.isna(v) else f"{int(v)}") for v in show[c]]
    return show.to_markdown(index=False, floatfmt=".3f")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", type=Path, default=Path("runs"))
    ap.add_argument("--data-root", type=Path, default=Path("data/processed"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", type=Path, default=Path("figures/all_runs.csv"))
    ap.add_argument("--n-boot", type=int, default=500)
    a = ap.parse_args()
    table = collect(sorted(p for p in a.runs_root.iterdir() if p.is_dir()), a.data_root, a.split, a.n_boot)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(a.out, index=False)
    text = to_markdown(table, ["run", "train_band", "test_set", "history", "context_k", "max_train_games",
                               "params_M", "n_positions", "top1", "top1_m", "top3_m", "top5_m", "legal_rate",
                               "nll_m"]) if len(table) else "No prediction files found."
    a.out.with_suffix(".md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
