"""End-to-end CPU smoke test: parse -> features -> train tiny models -> predict -> report.

    python scripts/smoke.py            # downloads the first 60 MB of 2017-04 if needed

Takes a few minutes on a laptop. Run this before submitting SCC jobs. The numbers it
prints are meaningless (tiny models, a few thousand games); it only checks the plumbing.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA, RUNS, FIGS = "data/smoke", "runs_smoke", "figures_smoke"
TINY = {
    "board_cnn": ["model.channels=32", "model.blocks=2", "batch.size=512"],
    "lstm": ["model.emb=64", "model.hidden=128", "batch.size=64"],
    "hybrid": ["model.emb=32", "model.hidden=128", "model.channels=16", "model.blocks=1",
               "model.board_dim=64", "batch.size=64"],
}


def sh(*args: str) -> None:
    print("\n$ python -m", " ".join(args), flush=True)
    subprocess.run([sys.executable, "-m", *args], cwd=ROOT, check=True)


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
    common = [f"data.root={DATA}", f"out_root={RUNS}", "epochs=2", "log_every=20"]
    for name, extra in TINY.items():
        sets = [x for s in common + extra for x in ("--set", s)]
        sh("chesslstm.train", f"configs/{name}.yaml", *sets)
        sh("chesslstm.eval.predict", "--run", f"{RUNS}/{name}")
    for b in ("unigram", "book"):
        sh("chesslstm.eval.predict", "--baseline", b, "--band", "1200", "--data-root", DATA, "--out-root", RUNS)
    sh("chesslstm.eval.predict", "--run", f"{RUNS}/lstm", "--shuffle", "within_color", "--max-positions", "2000")
    sh("chesslstm.eval.report", "--data", f"{DATA}/1200/test", "--runs",
       f"{RUNS}/baseline_unigram_1200", f"{RUNS}/baseline_book_1200", f"{RUNS}/board_cnn", f"{RUNS}/lstm",
       f"{RUNS}/hybrid", "--reference", "board_cnn", "--history", "hybrid", "--out", FIGS, "--n-boot", "200")
    # Experiment 2 plumbing: a 1200-trained and a 2200-trained model scored on the mixed-rating set.
    sets = [x for s in common + TINY["lstm"] + ["data.band=2200", "name=lstm_2200"] for x in ("--set", s)]
    sh("chesslstm.train", "configs/lstm.yaml", *sets)
    for run in ("lstm", "lstm_2200"):
        sh("chesslstm.eval.predict", "--run", f"{RUNS}/{run}", "--band", "mixed")
    sh("chesslstm.eval.rating_band", "--data", f"{DATA}/mixed/test", "--low", f"{RUNS}/lstm",
       "--high", f"{RUNS}/lstm_2200", "--low-band", "1100:1299", "--high-band", "2100:2299",
       "--out", f"{FIGS}/rating_band")
    print("\nSmoke test passed.")


if __name__ == "__main__":
    main()
