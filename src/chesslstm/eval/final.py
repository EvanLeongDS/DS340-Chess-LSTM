"""Everything after training, in one command.

    python -m chesslstm.eval.final                       # on SCC: qsub -P ds340 scc/final.qsub
    python -m chesslstm.eval.final --only context shuffle

Finds the finished runs under --runs-root, skips what has not been trained yet, and writes
--out (default results/final/, which is tracked in git):

    README.md       every table, with the main figures
    STATUS.md       what was produced, what failed, and which runs are still missing
    all_runs.csv    one row per prediction file (chesslstm.eval.collect)
    exp1_<band>/    Experiment 1 table and breakdown figures (chesslstm.eval.report)
    context/        context-length sweep, and where history helps (largest k against k = 0)
    model_size/, embedding/, data_size/, shuffle/     the other variations (chesslstm.eval.sweeps)
    exp2/           cross-band table and player-level rating classification (chesslstm.eval.rating_band)
    runs/<name>/    each run's config.yaml, log.csv and steps.csv (training curves)

It also packs the checkpoints the terminal demo needs into chess_checkpoints.tar.gz.
Each step runs as its own process, so one failure does not stop the rest; the exit code is 1
if any step failed.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tarfile
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .collect import load_run_config

MAIN = ["board_mlp", "board_cnn", "lstm", "gru", "transformer", "hybrid"]
BASE_BAND = "1200"  # runs on this band have no suffix; other bands are named <model>_<band>
# Stage of scc/submit.sh -> the runs it trains (tests/test_final.py checks the two agree).
STAGES = {
    "checkpoint": ["board_cnn", "lstm"],
    "exp1": ["board_mlp", "gru", "hybrid", "board_cnn_2200", "lstm_2200", "hybrid_2200"],
    "context": [f"hybrid_k{k}" for k in (0, 1, 2, 4, 8, 16, 32)] + [f"lstm_k{k}" for k in (8, 16, 32)],
    "sizes": [f"lstm_h{h}_l{n}" for h in (256, 512, 1024) for n in (1, 2, 3)]
             + [f"lstm_e{e}" for e in (64, 128, 512)]
             + [f"{m}_n{n}" for n in (10000, 30000, 100000) for m in ("lstm", "hybrid", "board_cnn")],
    "transformer": ["transformer"],
}
SHUFFLE_RUNS = ["lstm", "gru", "transformer", "hybrid"]  # whole-game history models (scc/shuffle.qsub)
DEMO_RUNS = ["board_cnn", "board_cnn_2200", "hybrid", "hybrid_2200", "lstm", "lstm_2200"]
STEPS = ["baselines", "exp1", "context", "model_size", "data_size", "shuffle", "exp2", "all_runs"]


def run_name(arch: str, band: str) -> str:
    return arch if band == BASE_BAND else f"{arch}_{band}"


def count_games(split_dir: Path) -> int:
    return sum(len(np.load(f)["offsets"]) - 1 for f in sorted(split_dir.glob("shard-*.npz")))


class Final:
    def __init__(self, runs_root: Path, data_root: Path, out: Path, bands: list[str], n_boot: int):
        self.runs_root, self.data_root, self.out, self.bands, self.n_boot = runs_root, data_root, out, bands, n_boot
        self.status: list[tuple[str, str, str]] = []
        self.cfgs = {p.name: load_run_config(p) for p in sorted(runs_root.iterdir()) if p.is_dir()} \
            if runs_root.exists() else {}
        self.cfgs = {k: v for k, v in self.cfgs.items() if v is not None}

    # ------------------------------------------------------------------ helpers
    def run(self, name: str) -> Path:
        return self.runs_root / name

    def has(self, name: str, band: str, suffix: str = "") -> bool:
        return (self.run(name) / f"pred_{band}_test{suffix}.parquet").exists()

    def test_dir(self, band: str) -> Path:
        return self.data_root / band / "test"

    def named(self, pattern: str, band: str = BASE_BAND) -> list[str]:
        """Finished runs whose name matches `pattern`."""
        return [n for n in self.cfgs if re.fullmatch(pattern, n) and self.has(n, band)]

    def sh(self, step: str, module: str, *args) -> bool:
        args = [str(a) for a in args]
        print(f"\n[final] {step}: python -m {module} {' '.join(args)}", flush=True)
        t0 = time.time()
        ok = subprocess.run([sys.executable, "-m", module, *args]).returncode == 0
        self.status.append((step, "done" if ok else "FAILED", f"{time.time() - t0:.0f} s"))
        return ok

    def skip(self, step: str, why: str) -> None:
        print(f"\n[final] {step}: skipped ({why})", flush=True)
        self.status.append((step, "skipped", why))

    # ------------------------------------------------------------------ steps
    def baselines(self) -> None:
        for band in self.bands:
            if not (self.test_dir(band) / "positions.parquet").exists():
                self.skip(f"baselines {band}", f"no test data in {self.test_dir(band)}")
                continue
            for kind in ("unigram", "book"):
                if not self.has(f"baseline_{kind}_{band}", band):
                    self.sh(f"baseline {kind} {band}", "chesslstm.eval.predict", "--baseline", kind, "--band", band,
                            "--data-root", self.data_root, "--out-root", self.runs_root)

    def exp1(self) -> None:
        for band in self.bands:
            runs = [f"baseline_unigram_{band}", f"baseline_book_{band}"] + [run_name(a, band) for a in MAIN]
            runs = [r for r in runs if self.has(r, band)]
            if not any(r in self.cfgs for r in runs):
                self.skip(f"exp1 {band}", "no trained model has test predictions on this band")
                continue
            args = ["--data", self.test_dir(band), "--runs", *[self.run(r) for r in runs],
                    "--out", self.out / f"exp1_{band}", "--n-boot", self.n_boot]
            ref, hist = run_name("board_cnn", band), run_name("hybrid", band)
            if ref in runs and hist in runs:
                args += ["--reference", ref, "--history", hist]
            self.sh(f"exp1 {band}", "chesslstm.eval.report", *args)

    def context(self) -> None:
        band = BASE_BAND
        ctx = [n for n, c in self.cfgs.items() if c["batch"]["context_k"] is not None
               and str(c["data"]["band"]) == band and c["data"]["max_train_games"] is None and self.has(n, band)]
        if not ctx:
            return self.skip("context", "no finished context-length runs (bash scc/submit.sh <project> context)")
        whole = [t for t in sorted({self.cfgs[n]["model"]["type"] for n in ctx}) if self.has(t, band)]
        self.sh("context", "chesslstm.eval.sweeps", "--data", self.test_dir(band), "--runs",
                *[self.run(n) for n in ctx + whole], "--x", "context_k", "--out", self.out / "context",
                "--n-boot", self.n_boot)
        # Same architecture and training, only the history differs: the clean test of what history adds.
        hyb = sorted((int(self.cfgs[n]["batch"]["context_k"]), n) for n in ctx
                     if self.cfgs[n]["model"]["type"] == "hybrid")
        if len(hyb) >= 2 and hyb[0][0] == 0:
            self.sh("context: where history helps", "chesslstm.eval.report", "--data", self.test_dir(band),
                    "--runs", *[self.run(n) for _, n in hyb], "--reference", hyb[0][1], "--history", hyb[-1][1],
                    "--out", self.out / "context" / "hybrid_slices", "--n-boot", self.n_boot)
        else:
            self.skip("context: where history helps", "needs hybrid_k0 and at least one longer context")

    def model_size(self) -> None:
        band = BASE_BAND
        size = self.named(r"lstm_h\d+_l\d+")
        if size:
            self.sh("model size", "chesslstm.eval.sweeps", "--data", self.test_dir(band), "--runs",
                    *[self.run(n) for n in size], "--x", "hidden", "--group", "layers",
                    "--out", self.out / "model_size", "--n-boot", self.n_boot)
        else:
            self.skip("model size", "no finished lstm_h*_l* runs (bash scc/submit.sh <project> sizes)")
        emb = self.named(r"lstm_e\d+")
        if emb:  # lstm_h512_l2 is the same model with the default embedding size
            self.sh("embedding size", "chesslstm.eval.sweeps", "--data", self.test_dir(band), "--runs",
                    *[self.run(n) for n in emb + self.named("lstm_h512_l2")], "--x", "emb",
                    "--out", self.out / "embedding", "--n-boot", self.n_boot)
        else:
            self.skip("embedding size", "no finished lstm_e* runs (bash scc/submit.sh <project> sizes)")

    def data_size(self) -> None:
        band = BASE_BAND
        runs = self.named(r"(lstm|hybrid|board_cnn)_n\d+")
        if not runs:
            return self.skip("data size", "no finished *_n* runs (bash scc/submit.sh <project> sizes)")
        whole = [m for m in ("lstm", "hybrid", "board_cnn") if self.has(m, band)
                 and any(r.startswith(m + "_n") for r in runs)]
        args = ["--data", self.test_dir(band), "--runs", *[self.run(n) for n in runs + whole],
                "--x", "max_train_games", "--out", self.out / "data_size", "--n-boot", self.n_boot]
        n_train = count_games(self.data_root / band / "train")
        if n_train:
            args += ["--full-x", n_train]
        self.sh("data size", "chesslstm.eval.sweeps", *args)

    def shuffle(self) -> None:
        band = BASE_BAND
        runs = [n for n in self.cfgs if self.has(n, band, "_none")]
        if not runs:
            return self.skip("shuffle", "no shuffle-ablation files (qsub -P <project> scc/shuffle.qsub)")
        self.sh("shuffle", "chesslstm.eval.sweeps", "--data", self.test_dir(band), "--runs",
                *[self.run(n) for n in runs], "--out", self.out / "shuffle", "--n-boot", self.n_boot)

    def exp2(self) -> None:
        if len(self.bands) < 2:
            return self.skip("exp2", "needs two rating bands")
        low_band, high_band = self.bands[0], self.bands[-1]
        found = False
        for arch in MAIN:
            low, high = run_name(arch, low_band), run_name(arch, high_band)
            if not (self.has(low, "mixed") and self.has(high, "mixed")):
                continue
            found = True
            out = self.out / "exp2" / arch
            if self.sh(f"exp2 {arch}", "chesslstm.eval.rating_band", "--data", self.test_dir("mixed"),
                       "--low", self.run(low), "--high", self.run(high), "--out", out):
                (out / "player_scores.csv").unlink(missing_ok=True)  # one row per player: large, and rebuilt on demand
        if not found:
            self.skip("exp2", "no architecture has mixed-set predictions for both bands "
                              "(qsub -P <project> scc/exp2.qsub board_cnn hybrid lstm)")

    def all_runs(self) -> None:
        path = self.out / "all_runs.csv"
        if not self.sh("all runs", "chesslstm.eval.collect", "--runs-root", self.runs_root, "--data-root",
                       self.data_root, "--out", path, "--n-boot", self.n_boot):
            return
        try:
            text = cross_band(pd.read_csv(path, dtype={"train_band": str, "test_set": str}), self.bands)
        except Exception as e:  # an empty table has no columns
            text = None
            print(f"[final] cross-band table not written ({type(e).__name__}: {e})", flush=True)
        if text:
            (self.out / "exp2").mkdir(parents=True, exist_ok=True)
            (self.out / "exp2" / "cross_band.md").write_text(text + "\n")

    # ------------------------------------------------------------------ outputs
    def copy_logs(self) -> None:
        for name in self.cfgs:
            dest = self.out / "runs" / name
            for f in ("config.yaml", "log.csv", "steps.csv"):
                if (self.run(name) / f).exists():
                    dest.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(self.run(name) / f, dest / f)

    def run_state(self, name: str) -> str:
        cfg = self.cfgs.get(name)
        if cfg is None:
            return "not started"
        if self.has(name, str(cfg["data"]["band"])):
            return "finished"
        log = self.run(name) / "log.csv"
        epochs = max(len(log.read_text().splitlines()) - 1, 0) if log.exists() else 0
        return f"unfinished ({epochs} of {int(cfg['epochs'])} epochs logged, no test predictions)"

    def write_status(self, project: str) -> None:
        lines = ["# Status of the final results", "",
                 f"Written {date.today()} by `python -m chesslstm.eval.final`.", "",
                 "## Steps", "", "| Step | Result | Detail |", "|---|---|---|"]
        lines += [f"| {s} | {r} | {d} |" for s, r, d in self.status]
        lines += ["", "## Training runs", ""]
        todo = []
        for stage, names in STAGES.items():
            states = {n: self.run_state(n) for n in names}
            open_runs = [f"`{n}`: {s}" for n, s in states.items() if s != "finished"]
            lines.append(f"- **{stage}**: {len(names) - len(open_runs)} of {len(names)} finished"
                         + ("." if not open_runs else ". Open: " + "; ".join(open_runs) + "."))
            if open_runs:
                todo.append(f"bash scc/submit.sh {project} {stage}")
        missing = [n for n in SHUFFLE_RUNS if self.cfgs.get(n) is not None and self.has(n, BASE_BAND)
                   and not self.has(n, BASE_BAND, "_none")]
        lines += ["", "## Shuffle ablation", "",
                  "No finished whole-game model is waiting for it." if not missing else
                  "Finished models without shuffle files: " + ", ".join(f"`{n}`" for n in missing) + "."]
        if missing:
            todo.append(f"qsub -P {project} scc/shuffle.qsub")
        lines += ["", "## To complete", ""]
        if todo:
            lines += ["Resubmitting a stage resumes its unfinished runs. Then rebuild this folder.", "", "```bash",
                      *todo, f"bash scc/submit.sh {project} final", "```"]
        else:
            lines.append("Nothing: every planned run is finished and summarised.")
        (self.out / "STATUS.md").write_text("\n".join(lines) + "\n")
        print("\n" + "\n".join(lines), flush=True)

    def write_readme(self) -> None:
        lines = ["# Final results", "",
                 f"Written {date.today()} by `python -m chesslstm.eval.final`. Do not edit by hand; rerun the "
                 "command instead. [STATUS.md](STATUS.md) lists what is still missing.", "",
                 "Top-1, top-3 and top-5 are the share of positions where the move played is among the model's "
                 "1, 3 or 5 most likely moves. Columns ending in `_m` use the legal-move mask. `_lo` and `_hi` "
                 "are 95% intervals from resampling whole games. `nll_m` is the average negative "
                 "log-probability of the move played, in nats.", ""]

        def section(title: str, folder: str, tables: list[str], show: list[str], note: str = "") -> None:
            d = self.out / folder
            if not d.exists():
                return
            lines.extend([f"## {title}", ""] + ([note, ""] if note else []))
            for t in tables:
                if (d / t).exists():
                    lines.extend([(d / t).read_text().strip(), ""])
            for png in show:
                if (d / png).exists():
                    lines.extend([f"![{png[:-4]}]({folder}/{png})", ""])
            rest = sorted(p.name for p in d.glob("*.png") if p.name not in show)
            if rest:
                lines.extend(["More figures: " + ", ".join(f"[{p[:-4]}]({folder}/{p})" for p in rest) + ".", ""])

        for band in self.bands:
            section(f"Experiment 1: {band}-rated test games", f"exp1_{band}", ["table.md"],
                    ["acc_by_phase.png", "acc_by_ply_bucket.png", "acc_by_legal_bucket.png", "gain_heatmap_ply.png",
                     "training_curves.png"])
        section("Context length", "context", ["sweep.md"], ["top1_by_context_k.png"],
                "`context_k` is the number of past moves the model can see; empty means the whole game.")
        section("Where history helps: hybrid with the longest context against no history", "context/hybrid_slices",
                ["table.md"], ["gain_heatmap_ply.png", "gain_heatmap_phase.png", "acc_by_ply_bucket.png"])
        section("Shuffle ablation", "shuffle", ["shuffle_drops.md"], ["shuffle.png"],
                "The move history is reordered at test time. `change` is shuffled minus true order, on the same "
                "positions.")
        section("Model size (LSTM, 50,000 training games)", "model_size", ["sweep.md"], ["top1_by_hidden.png"])
        section("Embedding size (LSTM, 50,000 training games)", "embedding", ["sweep.md"], ["top1_by_emb.png"])
        section("Training-set size", "data_size", ["sweep.md"], ["top1_by_max_train_games.png"])
        section("Experiment 2: each model on each rating band", "exp2", ["cross_band.md"], [])
        for arch in MAIN:
            section(f"Experiment 2: classifying players by rating band, {arch}", f"exp2/{arch}", ["summary.md"],
                    ["score_by_rating.png"])
        if (self.out / "all_runs.csv").exists():
            lines += ["## Every run", "", "[all_runs.csv](all_runs.csv) has one row per prediction file, and "
                      "`runs/<name>/` holds each run's config and training log.", ""]
        (self.out / "README.md").write_text("\n".join(lines))

    def pack_checkpoints(self, path: Path, names: list[str]) -> None:
        names = [n for n in names if (self.run(n) / "best.pt").exists()]
        if not names:
            return self.skip("checkpoints", "none of the demo runs has a best.pt")
        with tarfile.open(path, "w:gz") as tar:
            for n in names:
                for f in ("best.pt", "config.yaml"):
                    if (self.run(n) / f).exists():
                        tar.add(self.run(n) / f, arcname=f"runs/{n}/{f}")
        self.status.append(("checkpoints", "done", f"{path} ({path.stat().st_size / 1e6:.0f} MB): " + ", ".join(names)))


def cross_band(table: pd.DataFrame, bands: list[str]) -> str | None:
    """Markdown: each architecture trained on each band, scored on every test set (masked top-1)."""
    t = table[table.history == "intact"]
    acc = {(r.run, r.test_set): r.top1_m for r in t.itertuples()}
    sets = bands + (["mixed"] if (t.test_set == "mixed").any() else [])
    rows, adv = [], []
    for arch in MAIN:
        names = {b: run_name(arch, b) for b in bands}
        if not all((names[b], b) in acc for b in bands):
            continue
        for b in bands:
            rows.append({"architecture": arch, "trained on": b,
                         **{f"{s} test": acc.get((names[b], s), float("nan")) for s in sets}})
        if len(bands) == 2:
            lo, hi = bands
            adv.append({"architecture": arch,
                        f"on {lo} games": acc[(names[lo], lo)] - acc.get((names[hi], lo), float("nan")),
                        f"on {hi} games": acc[(names[hi], hi)] - acc.get((names[lo], hi), float("nan"))})
    if not rows:
        return None
    text = "Top-1 accuracy with the legal-move mask.\n\n" + pd.DataFrame(rows).to_markdown(index=False, floatfmt=".3f")
    if adv:
        text += ("\n\nOwn-band advantage: accuracy of the model trained on that band minus the model trained on "
                 "the other band.\n\n" + pd.DataFrame(adv).to_markdown(index=False, floatfmt="+.3f"))
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", type=Path, default=Path("runs"))
    ap.add_argument("--data-root", type=Path, default=Path("data/processed"))
    ap.add_argument("--out", type=Path, default=Path("results/final"))
    ap.add_argument("--bands", nargs="+", default=["1200", "2200"], help="low band first")
    ap.add_argument("--only", nargs="+", choices=STEPS, default=STEPS)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--project", default="ds340", help="SCC project name, used in the commands STATUS.md suggests")
    ap.add_argument("--checkpoints", type=Path, default=Path("chess_checkpoints.tar.gz"),
                    help="where to pack the demo checkpoints")
    ap.add_argument("--demo-runs", nargs="*", default=DEMO_RUNS, help="runs to pack; give none to skip")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    f = Final(a.runs_root, a.data_root, a.out, a.bands, a.n_boot)
    for step in STEPS:
        if step in a.only:
            getattr(f, step)()
    f.copy_logs()
    if a.demo_runs:
        f.pack_checkpoints(a.checkpoints, a.demo_runs)
    f.write_readme()
    f.write_status(a.project)
    failed = [s for s, r, _ in f.status if r == "FAILED"]
    if failed:
        raise SystemExit(f"[final] failed steps: {', '.join(failed)}")
    print(f"\n[final] wrote {a.out}/README.md and {a.out}/STATUS.md")


if __name__ == "__main__":
    main()
