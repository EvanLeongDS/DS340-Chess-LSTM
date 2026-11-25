"""End-to-end CPU smoke test of every stage: parse -> features -> train -> predict -> all reports.

    python scripts/smoke.py            # downloads the first 60 MB of 2017-04 if needed

Takes 5 to 10 minutes on a laptop. Run this before submitting SCC jobs. The numbers it
prints are meaningless (tiny models, a few thousand games); it only checks the plumbing.
It trains one tiny run for each kind of job in scc/submit.sh, using the same run names, then
builds the final results folder from them (figures_smoke/final/README.md).
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA, RUNS, FIGS = "data/smoke", "runs_smoke", "figures_smoke"
SEQ = ["model.emb=64", "model.hidden=128", "batch.size=64"]
TINY = {
    "board_cnn": ["model.channels=32", "model.blocks=2", "batch.size=512"],
    "lstm": SEQ,
    "hybrid": ["model.emb=32", "model.hidden=128", "model.channels=16", "model.blocks=1",
               "model.board_dim=64", "batch.size=64"],
    "board_mlp": ["model.hidden=128", "batch.size=512"],
    "gru": SEQ,
    "transformer": ["model.d_model=32", "model.layers=2", "model.heads=4", "batch.size=64"],
}
COMMON = [f"data.root={DATA}", f"out_root={RUNS}", "log_every=20"]
SHORT = ["epochs=1", "max_steps_per_epoch=60", "max_val_positions=10000"]  # for the sweep runs
# name -> (config, overrides): one or two runs for each sweep in scc/submit.sh
SWEEPS = {
    "hybrid_k0": ("hybrid", TINY["hybrid"] + ["batch.context_k=0", "batch.size=256"]),
    "hybrid_k2": ("hybrid", TINY["hybrid"] + ["batch.context_k=2", "batch.size=256"]),
    "lstm_k8": ("lstm", SEQ + ["batch.context_k=8", "batch.size=256"]),
    "lstm_h64_l1": ("lstm", ["model.emb=64", "model.hidden=64", "model.layers=1", "batch.size=64",
                             "data.max_train_games=1500"]),
    "lstm_h128_l2": ("lstm", SEQ + ["data.max_train_games=1500"]),
    "lstm_e32": ("lstm", ["model.emb=32", "model.hidden=128", "batch.size=64", "data.max_train_games=1500"]),
    "lstm_n500": ("lstm", SEQ + ["data.max_train_games=500"]),
    "lstm_n1500": ("lstm", SEQ + ["data.max_train_games=1500"]),
}


def sh(*args: str, **kw) -> None:
    print("\n$ python -m", " ".join(args), flush=True)
    subprocess.run([sys.executable, "-m", *args], cwd=ROOT, check=True, **kw)


def train(config: str, sets: list[str]) -> None:
    sh("chesslstm.train", f"configs/{config}.yaml", *[x for s in COMMON + sets for x in ("--set", s)])


def main() -> None:
    raw = ROOT / "data/raw/lichess_db_standard_rated_2017-04.pgn.zst"
    if not raw.exists():
        sh("chesslstm.data.download", "2017-04", "--out", "data/raw", "--max-bytes", "60000000")
    if not (ROOT / DATA / "1200" / "train").exists():
        sh("chesslstm.data.parse", str(raw), "--out", DATA, "--band", "1200:1100:1299",
           "--band", "2200:2100:2299", "--mixed", "mixed:1000:2500:100:40",
           "--max-train-games", "3000", "--val-frac", "0.1", "--test-frac", "0.1")
    for band in ("1200", "2200", "mixed"):
        sh("chesslstm.data.features", f"{DATA}/{band}/test", "--book-from", f"{DATA}/1200/train",
           "--book-min-count", "5")

    # Experiment 1 models on the 1200 band, each scored on its test split.
    for name, extra in TINY.items():
        train(name, ["epochs=2"] + extra)
        sh("chesslstm.eval.predict", "--run", f"{RUNS}/{name}")
    for b in ("unigram", "book"):
        sh("chesslstm.eval.predict", "--baseline", b, "--band", "1200", "--data-root", DATA, "--out-root", RUNS)
    sh("chesslstm.eval.report", "--data", f"{DATA}/1200/test", "--runs",
       f"{RUNS}/baseline_unigram_1200", f"{RUNS}/baseline_book_1200", f"{RUNS}/board_cnn", f"{RUNS}/lstm",
       f"{RUNS}/hybrid", "--reference", "board_cnn", "--history", "hybrid", "--out", FIGS, "--n-boot", "200")

    # Context-length, model-size and data-size sweeps.
    for name, (config, extra) in SWEEPS.items():
        train(config, SHORT + extra + [f"name={name}"])
        sh("chesslstm.eval.predict", "--run", f"{RUNS}/{name}")
    sh("chesslstm.eval.sweeps", "--data", f"{DATA}/1200/test", "--runs", f"{RUNS}/hybrid_k0", f"{RUNS}/hybrid_k2",
       f"{RUNS}/hybrid", "--x", "context_k", "--out", f"{FIGS}/context_length", "--n-boot", "100")

    # Shuffle ablation: whole-game models and a context-window model, same positions in every mode.
    for run in ("lstm", "transformer", "hybrid", "lstm_k8"):
        for mode in ("none", "keep_last2", "within_color", "reverse"):
            sh("chesslstm.eval.predict", "--run", f"{RUNS}/{run}", "--shuffle", mode, "--max-positions", "2000")

    # Experiment 2: a 1200-trained and a 2200-trained model on the mixed-rating set and each other's band.
    train("lstm", ["epochs=2"] + SEQ + ["data.band=2200", "name=lstm_2200"])
    sh("chesslstm.eval.predict", "--run", f"{RUNS}/lstm_2200")
    for run, other in (("lstm", "2200"), ("lstm_2200", "1200")):
        sh("chesslstm.eval.predict", "--run", f"{RUNS}/{run}", "--band", "mixed")
        sh("chesslstm.eval.predict", "--run", f"{RUNS}/{run}", "--band", other)
    sh("chesslstm.eval.rating_band", "--data", f"{DATA}/mixed/test", "--low", f"{RUNS}/lstm",
       "--high", f"{RUNS}/lstm_2200", "--low-band", "1100:1299", "--high-band", "2100:2299",
       "--out", f"{FIGS}/rating_band")

    # Everything above again in one command, as scc/final.qsub runs it.
    sh("chesslstm.eval.final", "--runs-root", RUNS, "--data-root", DATA, "--out", f"{FIGS}/final",
       "--n-boot", "100", "--checkpoints", f"{FIGS}/checkpoints.tar.gz", "--demo-runs", "lstm", "lstm_2200")
    for needed in ("README.md", "STATUS.md", "all_runs.csv", "exp1_1200/table.md", "exp1_2200/table.md",
                   "context/top1_by_context_k.png", "context/hybrid_slices/gain_heatmap_ply.png",
                   "model_size/top1_by_hidden.png", "embedding/top1_by_emb.png",
                   "data_size/top1_by_max_train_games.png", "shuffle/shuffle.png", "shuffle/shuffle_drops.md",
                   "exp2/cross_band.md", "exp2/lstm/summary.md", "runs/lstm/log.csv"):
        assert (ROOT / FIGS / "final" / needed).exists(), f"final results are missing {needed}"

    # Terminal demo: both rating bands side by side, from a given position, no moves typed.
    sh("chesslstm.demo", "--run", f"{RUNS}/lstm", "--also", f"{RUNS}/lstm_2200", "--moves", "e4 e5 Nf3",
       stdin=subprocess.DEVNULL)
    print("\nSmoke test passed.")


if __name__ == "__main__":
    main()
