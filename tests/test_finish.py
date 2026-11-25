"""Tests for the last stages: shuffle ablation, demo inputs, sweeps, results collection, SCC stages."""
import os
import shutil
import subprocess
from pathlib import Path

import chess
import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from chesslstm import demo
from chesslstm.data.datasets import game_batch, prefix_batch, window_batch
from chesslstm.data.features import compute
from chesslstm.data.vocab import BOS, ID_TO_UCI, PAD, VOCAB_SIZE, WIN
from chesslstm.eval import sweeps
from chesslstm.eval.collect import collect, parse_pred_name, training_minutes
from chesslstm.eval.final import STAGES, Final, cross_band
from chesslstm.eval.predict import predict_model
from chesslstm.models.nets import build_model
from chesslstm.train import DEFAULTS, load_config, merge

ROOT = Path(__file__).resolve().parents[1]
TINY = {
    "lstm": {"type": "lstm", "emb": 16, "hidden": 32, "layers": 2},
    "transformer": {"type": "transformer", "d_model": 32, "layers": 2, "heads": 4},
    "hybrid": {"type": "hybrid", "emb": 16, "hidden": 32, "layers": 1, "channels": 8, "blocks": 1, "board_dim": 16},
}


def as_torch(batch: dict) -> dict:
    return {k: torch.from_numpy(np.ascontiguousarray(v).astype(np.int64)) for k, v in batch.items()}


def board_at(store, game: int, ply: int) -> chess.Board:
    board = chess.Board()
    for tok in store.tokens[store.offsets[game]:store.offsets[game] + ply]:
        board.push_uci(ID_TO_UCI[tok])
    return board


@pytest.mark.parametrize("kind", list(TINY))
def test_prefix_batch_gives_the_same_logits_as_whole_games(store, kind):
    """Scoring single positions of a whole-game model must not change its predictions."""
    torch.manual_seed(0)
    model = build_model(TINY[kind]).eval()
    games = np.array([0, 1, 2])
    g = as_torch(game_batch(store, games))
    with torch.no_grad():
        whole = model(g["inp"], g["boards"], g["flags"])
        p = np.concatenate([store.offsets[games] + ply for ply in (0, 1, 7, 20)])
        b = as_torch(prefix_batch(store, p, store.game_of))
        single = model(b["inp"], b["boards"], b["flags"])
    mask = b["tgt"] != PAD
    assert (mask.sum(1) == 1).all() and (b["pos"][mask].numpy() == p).all()
    assert (b["tgt"][mask].numpy() == store.tokens[p]).all() and (b["inp"][:, 0] == BOS).all()
    for row, pos in enumerate(p):
        game = int(np.flatnonzero(games == store.game_of[pos])[0])
        ply = int(pos - store.offsets[games[game]])
        assert torch.allclose(single[row, ply], whole[game, ply], atol=1e-5)


@pytest.mark.parametrize("kind", ["lstm", "hybrid"])
def test_shuffle_none_reproduces_the_plain_predictions(store, kind, tmp_path):
    """The control of the shuffle ablation is the unshuffled model, not a degraded copy of it."""
    sub = store.head(8)
    _, legal_ids, legal_offsets = compute(sub, workers=1)
    np.savez(tmp_path / "features.npz", legal_ids=legal_ids, legal_offsets=legal_offsets)
    torch.manual_seed(0)
    model = build_model(TINY[kind]).eval()
    cfg = {"model": TINY[kind], "batch": {"size": 4, "context_k": None}}
    cpu = torch.device("cpu")
    plain = predict_model(model, cfg, sub, tmp_path, cpu).set_index("pos")
    same = predict_model(model, cfg, sub, tmp_path, cpu, shuffle="none", max_positions=100).set_index("pos")
    mixed = predict_model(model, cfg, sub, tmp_path, cpu, shuffle="reverse", max_positions=100).set_index("pos")
    assert len(same) == 100 and (same.index == mixed.index).all()      # every mode scores the same positions
    assert (same.rank_m == plain.rank_m[same.index]).all()
    assert np.allclose(same.logp, plain.logp[same.index], atol=1e-4)
    assert not np.allclose(mixed.logp, plain.logp[mixed.index], atol=1e-4)  # reordering does reach the model


@pytest.mark.parametrize("ply,k", [(0, None), (9, None), (0, 0), (5, 0), (0, 4), (3, 4), (4, 4), (5, 4), (30, 4)])
def test_demo_inputs_match_the_training_layout(store, ply, k):
    game = 3
    p = np.array([store.offsets[game] + ply])
    want = prefix_batch(store, p, store.game_of) if k is None else window_batch(store, p, k, store.game_of)
    tokens, boards, flags = demo.encode_history(board_at(store, game, ply), k)
    assert tokens == list(want["inp"][0])
    assert (np.array(boards, np.uint64).view(np.int64) == want["boards"][0]).all()
    assert (np.array(flags) == want["flags"][0]).all()
    if k is not None and ply > k:
        assert tokens[0] == WIN


def save_run(root: Path, name: str, band: str, model_cfg: dict, context_k=None) -> Path:
    cfg = merge(DEFAULTS, {"name": name, "model": model_cfg})
    cfg["data"]["band"], cfg["batch"]["context_k"] = band, context_k
    run = root / name
    run.mkdir(parents=True)
    torch.manual_seed(len(name))
    torch.save({"model": build_model(model_cfg).state_dict(), "config": cfg, "state": {}}, run / "best.pt")
    (run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    return run


def test_demo_plays_a_scripted_game(tmp_path, monkeypatch, capsys):
    low = save_run(tmp_path, "lstm", "1200", TINY["lstm"])
    high = save_run(tmp_path, "hybrid_k2", "2200", TINY["hybrid"], context_k=2)
    for model, k in ((low, None), (high, 2)):
        net, cfg = demo.load_checkpoint(model / "best.pt")
        board = board_from("e4 e5 Nf3 Nc6 Bb5")
        ranked = demo.predict(net, board, k)
        assert {m for m, _ in ranked} == set(board.legal_moves)
        assert abs(sum(p for _, p in ranked) - 1) < 1e-4 and ranked[0][1] >= ranked[-1][1]
    typed = iter(["e4", "flip", "undo", "d4", "not a move", "Nf3", "quit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(typed))
    demo.main(["--run", str(low), "--also", str(high), "--play", "white"])
    out = capsys.readouterr().out
    assert "Top 5 guesses for your move" in out and "You played d4" in out and "Not a legal move" in out
    assert "Model plays" in out and "Your 2 moves" in out and "Your moves looked most like" in out
    # One model, playing black from a given position, input ends without "quit".
    monkeypatch.setattr("builtins.input", lambda prompt="": (_ for _ in ()).throw(EOFError))
    demo.main(["--run", str(low), "--play", "black", "--moves", "e4"])
    out = capsys.readouterr().out
    assert "Model's top 5 guesses for your move" in out and "looked most like" not in out


def board_from(moves: str) -> chess.Board:
    board = chess.Board()
    for san in moves.split():
        board.push_san(san)
    return board


def test_sweep_overrides_parse_to_the_right_types():
    cfg = load_config(ROOT / "configs/hybrid.yaml", ["batch.context_k=0", "batch.size=1024", "name=hybrid_k0"])
    assert cfg["batch"]["context_k"] == 0 and cfg["batch"]["context_k"] is not None and cfg["name"] == "hybrid_k0"
    cfg = load_config(ROOT / "configs/lstm.yaml", ["model.hidden=1024", "model.layers=3", "model.emb=64",
                                                   "data.max_train_games=50000", "data.band=2200", "name=lstm_x"])
    assert (cfg["model"]["hidden"], cfg["model"]["layers"], cfg["model"]["emb"]) == (1024, 3, 64)
    assert cfg["data"]["max_train_games"] == 50000 and str(cfg["data"]["band"]) == "2200"
    assert build_model(cfg["model"]).rnn.num_layers == 3
    assert load_config(ROOT / "configs/transformer.yaml")["optim"]["lr"] == pytest.approx(3e-4)


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_submit_stages_train_the_runs_final_expects(tmp_path):
    """scc/submit.sh and the run list in chesslstm.eval.final must name the same runs."""
    fake = tmp_path / "qsub"
    fake.write_text('#!/bin/bash\necho "$@" >> "$QSUB_LOG"\n')
    fake.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"}

    def submitted(stage: str) -> list[str]:
        log = tmp_path / f"{stage}.log"
        subprocess.run(["bash", "scc/submit.sh", "ds340", stage], cwd=ROOT, check=True, capture_output=True,
                       env={**env, "QSUB_LOG": str(log)})
        return log.read_text().splitlines()

    def run_names(lines: list[str]) -> list[str]:
        names = []
        for line in lines:
            if "scc/train.qsub" not in line:
                continue
            args = line.split()
            given = [a.split("=", 1)[1] for a in args if a.startswith("name=")]
            config = next(a for a in args if a.startswith("configs/"))
            names.append(given[0] if given else Path(config).stem)
            assert (ROOT / config).exists()
        return names

    for stage, expected in STAGES.items():
        assert sorted(run_names(submitted(stage))) == sorted(expected), stage
    rest = submitted("rest")
    assert sorted(run_names(rest)) == sorted(STAGES["sizes"] + STAGES["transformer"])
    held = [line for line in rest if "-hold_jid" in line]
    assert len(held) == 2 and "scc/shuffle.qsub" in held[0] and "chess_train" in held[0]
    assert "scc/final.qsub" in held[1] and "chess_shuffle" in held[1] and rest.index(held[0]) > len(rest) - 3
    for script in sorted((ROOT / "scc").glob("*.qsub")) + sorted((ROOT / "scc").glob("*.sh")):
        subprocess.run(["bash", "-n", str(script)], check=True)


def fake_results(tmp_path: Path) -> tuple[Path, Path]:
    """Two bands of 400 positions, and an LSTM 'trained' on each that is better on its own band."""
    rng = np.random.default_rng(0)
    data, runs, n = tmp_path / "data", tmp_path / "runs", 400
    for band in ("1200", "2200"):
        d = data / band / "test"
        d.mkdir(parents=True)
        pd.DataFrame({"pos": np.arange(n), "game": np.arange(n) // 20, "num_legal": 30}).to_parquet(
            d / "positions.parquet")
    for name, band, rates in (("lstm", "1200", {"1200": 0.6, "2200": 0.3}),
                              ("lstm_2200", "2200", {"1200": 0.3, "2200": 0.6})):
        run = save_run(runs, name, band, TINY["lstm"])
        pd.DataFrame({"epoch": [1, 2, 3], "val_loss": [2.0, 1.5, 1.6], "val_top1": [0.2, 0.3, 0.3],
                      "val_top3": [0.4, 0.5, 0.5], "minutes": [1.0, 2.0, 0.5]}).to_csv(run / "log.csv", index=False)
        for test, rate in rates.items():
            hit = rng.random(n) < rate
            pd.DataFrame({"pos": np.arange(n), "rank": np.where(hit, 0, 3), "rank_m": np.where(hit, 0, 2),
                          "top1_legal": True, "logp": -1.0, "logp_m": -0.5, "entropy_m": 1.0}).to_parquet(
                run / f"pred_{test}_test.parquet")
    return data, runs


def test_collect_cross_band_and_status(tmp_path):
    data, runs = fake_results(tmp_path)
    save_run(runs, "gru", "1200", {"type": "gru", "emb": 8, "hidden": 8, "layers": 1})  # trained, never scored
    (runs / "empty").mkdir()
    table = collect(sorted(runs.iterdir()), data, n_boot=50)
    assert len(table) == 4 and set(table.test_set) == {"1200", "2200"} and set(table.history) == {"intact"}
    row = table[(table.run == "lstm") & (table.test_set == "1200")].iloc[0]
    assert row.best_epoch == 2 and row.val_loss == 1.5 and row.train_minutes == 2.5   # 2.0, then a resumed 0.5
    assert row.top1_m_lo <= row.top1_m <= row.top1_m_hi and row.random_top1 == pytest.approx(1 / 30)
    assert row.top3_m == 1.0 and row.params_M > 0 and row.train_band == "1200"
    text = cross_band(table, ["1200", "2200"])
    assert "Own-band advantage" in text and "| lstm" in text and "+0." in text
    assert cross_band(table[table.run == "lstm"], ["1200", "2200"]) is None   # needs both bands

    final = Final(runs, data, tmp_path / "out", ["1200", "2200"], n_boot=50)
    assert final.run_state("lstm") == "finished" and final.run_state("lstm_2200") == "finished"
    assert final.run_state("gru").startswith("unfinished") and final.run_state("transformer") == "not started"
    (tmp_path / "out").mkdir()
    final.write_status("ds340")
    status = (tmp_path / "out" / "STATUS.md").read_text()
    assert "bash scc/submit.sh ds340 transformer" in status and "qsub -P ds340 scc/shuffle.qsub" in status
    final.pack_checkpoints(tmp_path / "ck.tar.gz", ["lstm", "lstm_2200", "board_cnn"])
    import tarfile
    with tarfile.open(tmp_path / "ck.tar.gz") as tar:
        assert sorted(tar.getnames()) == ["runs/lstm/best.pt", "runs/lstm/config.yaml",
                                          "runs/lstm_2200/best.pt", "runs/lstm_2200/config.yaml"]


def test_pred_names_and_training_minutes():
    assert parse_pred_name(Path("pred_1200_test.parquet")) == ("1200", "test", "intact")
    assert parse_pred_name(Path("pred_mixed_test_within_color.parquet")) == ("mixed", "test", "within_color")
    assert training_minutes(np.array([1.0, 2.0, 3.0])) == 3.0
    assert training_minutes(np.array([1.0, 2.0, 0.5, 1.5])) == 3.5        # job resumed after epoch 2


def test_sweep_and_shuffle_tables(tmp_path):
    data, runs = fake_results(tmp_path)
    pos = pd.read_parquet(data / "1200" / "test" / "positions.parquet")
    base = pd.read_parquet(runs / "lstm" / "pred_1200_test.parquet").iloc[:200]
    base.to_parquet(runs / "lstm" / "pred_1200_test_none.parquet")
    worse = base.assign(rank_m=2)                                         # shuffling loses every hit
    worse.to_parquet(runs / "lstm" / "pred_1200_test_reverse.parquet")
    drops = sweeps.shuffle_drops([runs / "lstm", runs / "lstm_2200"], pos, "1200", "test", n_boot=50)
    assert list(drops.run) == ["lstm"] and list(drops["shuffle"]) == ["reverse"]
    assert drops.change[0] == pytest.approx(-(base.rank_m == 0).mean()) and drops.change_hi[0] < 0
    table = collect([runs / "lstm", runs / "lstm_2200"], data, n_boot=50, bands=["1200"])
    assert set(table.history) == {"intact", "none", "reverse"} and set(table.test_set) == {"1200"}
    assert sweeps.shuffle_plot(table, tmp_path / "shuffle.png").exists()
    table["max_train_games"] = [1000, 1000, 1000, None]                    # lstm_2200 stands in for "all games"
    assert sweeps.sweep_plot(table, "max_train_games", tmp_path / "a.png", full_x=3000).exists()
    assert sweeps.sweep_plot(table, "max_train_games", tmp_path / "b.png", group="layers").exists()
    assert sweeps.sweep_plot(table, "context_k", tmp_path / "c.png") is None  # nothing varies on that axis
