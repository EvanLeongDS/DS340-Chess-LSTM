"""Unit and leakage tests. Run with: pytest"""
import io
import random

import chess
import chess.pgn
import numpy as np
import pytest
import torch

from chesslstm.data import parse
from chesslstm.data.board_encode import encode_board, planes
from chesslstm.data.datasets import GameStore, game_batch, window_batch
from chesslstm.data.features import build_positions, compute, legal_mask
from chesslstm.data.vocab import BOS, ID_TO_UCI, PAD, UCI_TO_ID, VOCAB_SIZE, WIN
from chesslstm.eval.metrics import add_metric_columns, boot_mean
from chesslstm.eval.predict import score_logits, shuffle_history
from chesslstm.models.baselines import OpeningBook, Unigram
from chesslstm.models.nets import build_model


def random_game(rng: random.Random, max_plies=80) -> chess.Board:
    board = chess.Board()
    while not board.is_game_over() and len(board.move_stack) < max_plies:
        board.push(rng.choice(list(board.legal_moves)))
    return board


def pgn_text(board: chess.Board, gid: str, elo=1200) -> str:
    game = chess.pgn.Game.from_board(board)
    game.headers.update({"Event": "Rated Blitz game", "Site": f"https://lichess.org/{gid}",
                         "WhiteElo": str(elo), "BlackElo": str(elo + 10), "Termination": "Normal"})
    return str(game) + "\n\n"


@pytest.fixture(scope="module")
def store(tmp_path_factory) -> GameStore:
    rng = random.Random(0)
    root = tmp_path_factory.mktemp("data")
    pgn = root / "games.pgn"
    pgn.write_text("".join(pgn_text(random_game(rng), f"g{i:05d}") for i in range(60)))
    parse.run(pgn, root / "out", [parse.Band("1200", 1100, 1299)], None, None, 0.0, 0.0, workers=1)
    return GameStore.load(root / "out" / "1200" / "train")


def test_vocab_size_and_coverage():
    assert VOCAB_SIZE == 1971 and len(set(ID_TO_UCI)) == VOCAB_SIZE
    rng = random.Random(1)
    for _ in range(20):
        board = chess.Board()
        while not board.is_game_over() and len(board.move_stack) < 150:
            assert all(m.uci() in UCI_TO_ID for m in board.legal_moves)
            board.push(rng.choice(list(board.legal_moves)))


def test_parse_replays_to_same_position(store):
    assert store.n_games == 60
    rng = random.Random(0)  # same seed as the fixture -> same games
    for g in range(5):
        expected = random_game(rng)
        board = chess.Board()
        for tok in store.tokens[store.offsets[g]:store.offsets[g + 1]]:
            board.push_uci(ID_TO_UCI[tok])
        assert board.fen() == expected.fen()


def test_parse_strips_comments_and_reads_clocks():
    mt = ("1. e4 { [%clk 0:05:00] } 1... e5 { [%clk 0:04:58] } 2. Nf3?! { [%clk 0:04:55] } "
          "2... Nc6 { [%clk 0:04:50] } 3. Bb5 { [%clk 0:04:40] } 3... a6 { [%clk 0:04:30] } "
          "4. Ba4 { [%clk 0:04:20] } 4... Nf6 { [%clk 0:04:10] } 5. O-O { [%clk 0:04:00] } "
          "5... Be7 { [%clk 0:03:50] } 1-0")
    tokens, boards, flags, clocks, total = parse.parse_movetext(mt)
    assert total == 10 and [ID_TO_UCI[t] for t in tokens[:3]] == ["e2e4", "e7e5", "g1f3"]
    assert ID_TO_UCI[tokens[8]] == "e1g1" and clocks[0] == 300 and clocks[-1] == 230


def test_board_encoding_roundtrip():
    rng = random.Random(2)
    board = random_game(rng, 60)
    replay = chess.Board()
    for move in board.move_stack:
        bbs, f0, f1 = encode_board(replay)
        p = planes(torch.tensor(np.array([bbs], np.uint64).view(np.int64)), torch.tensor([[f0, f1]]))[0]
        for sq, piece in replay.piece_map().items():
            plane = (piece.piece_type - 1) + (0 if piece.color else 6)
            assert p[plane, chess.square_rank(sq), chess.square_file(sq)] == 1
        assert p[:12].sum() == len(replay.piece_map())
        assert p[12, 0, 0] == float(replay.turn)
        assert p[13, 0, 0] == float(replay.has_kingside_castling_rights(chess.WHITE))
        assert p[16, 0, 0] == float(replay.has_queenside_castling_rights(chess.BLACK))
        if replay.ep_square is not None:
            assert p[17, 0, chess.square_file(replay.ep_square)] == 1
        else:
            assert p[17].sum() == 0
        replay.push(move)


def test_game_batch_is_shifted_by_one(store):
    b = game_batch(store, np.array([0, 1, 2]))
    assert (b["inp"][:, 0] == BOS).all()
    assert (b["inp"][:, 1:][b["tgt"][:, 1:] != PAD] == b["tgt"][:, :-1][b["tgt"][:, 1:] != PAD]).all()
    valid = b["pos"] >= 0
    assert (store.tokens[b["pos"][valid]] == b["tgt"][valid]).all()


def test_window_batch_matches_history(store):
    game_of = store.game_of
    g = 3
    s = int(store.offsets[g])
    for ply, k in [(0, 4), (2, 4), (4, 4), (10, 4), (10, 0), (5, 200)]:
        b = window_batch(store, np.array([s + ply]), k, game_of)
        inp, tgt = b["inp"][0], b["tgt"][0]
        assert tgt[-1] == store.tokens[s + ply] and (tgt[:-1] == PAD).all()
        hist = store.tokens[s + max(0, ply - k):s + ply]
        assert list(inp[len(inp) - len(hist):]) == list(hist)      # last k moves, in order
        marker = inp[len(inp) - len(hist) - 1]
        assert marker == (WIN if ply > k else BOS)                   # truncated vs true game start
        assert (b["boards"][0, -1] == store.boards[s + ply]).all()   # board at the predicted position


@pytest.mark.parametrize("cfg", [
    {"type": "lstm", "emb": 16, "hidden": 32, "layers": 2},
    {"type": "gru", "emb": 16, "hidden": 32, "layers": 1},
    {"type": "transformer", "d_model": 32, "layers": 2, "heads": 4},
    {"type": "hybrid", "emb": 16, "hidden": 32, "layers": 1, "channels": 8, "blocks": 1, "board_dim": 16},
])
def test_no_future_leakage(store, cfg):
    """Changing moves at step >= t must not change predictions before step t."""
    torch.manual_seed(0)
    model = build_model(cfg).eval()
    b = {k: torch.from_numpy(v.astype(np.int64)) for k, v in game_batch(store, np.array([0, 1])).items()}
    t = 6
    base = model(b["inp"], b["boards"], b["flags"])
    inp2, boards2 = b["inp"].clone(), b["boards"].clone()
    inp2[:, t + 1:] = torch.randint(3, VOCAB_SIZE, inp2[:, t + 1:].shape)  # inp[t+1] is the move played at t
    boards2[:, t + 1:] = 0
    changed = model(inp2, boards2, b["flags"])
    assert torch.allclose(base[:, :t + 1], changed[:, :t + 1], atol=1e-5)
    assert not torch.allclose(base[:, t + 1:], changed[:, t + 1:], atol=1e-5)


@pytest.mark.parametrize("kind", ["board_mlp", "board_cnn"])
def test_board_models_ignore_history(store, kind):
    cfg = {"type": kind, "hidden": 32} if kind == "board_mlp" else {"type": kind, "channels": 8, "blocks": 1}
    model = build_model(cfg).eval()
    b = {k: torch.from_numpy(v.astype(np.int64)) for k, v in game_batch(store, np.array([0])).items()}
    out = model(b["inp"], b["boards"], b["flags"])
    assert out.shape == (*b["inp"].shape, VOCAB_SIZE)
    assert torch.allclose(out, model(torch.zeros_like(b["inp"]), b["boards"], b["flags"]))


def test_score_logits_and_masking(store):
    rows, legal_ids, legal_offsets = compute(store.head(5), workers=1)
    sub = store.head(5)
    pos = np.arange(sub.n_positions)
    legal = torch.from_numpy(legal_mask(legal_ids, legal_offsets, pos, VOCAB_SIZE))
    tgt = torch.from_numpy(sub.tokens.astype(np.int64))
    assert legal.gather(1, tgt[:, None]).all()                      # the move played is always legal
    assert (legal.sum(1).numpy() == rows[:, 0]).all()               # num_legal matches the mask
    torch.manual_seed(0)
    out = score_logits(torch.randn(len(pos), VOCAB_SIZE), tgt, legal)
    assert (out["rank_m"] <= out["rank"]).all()                     # masking can only help
    assert (out["logp_m"] >= out["logp"] - 1e-5).all()
    assert (out["rank_m"] < rows[:, 0]).all()
    perfect = torch.full((len(pos), VOCAB_SIZE), -10.0).scatter(1, tgt[:, None], 10.0)
    out = score_logits(perfect, tgt, legal)
    assert (out["rank"] == 0).all() and out["top1_legal"].all()
    uniform = score_logits(torch.zeros(len(pos), VOCAB_SIZE), tgt, legal)
    assert np.allclose(uniform["entropy_m"], np.log(rows[:, 0]), atol=1e-4)
    assert (uniform["rank_m"] == rows[:, 0] - 1).all()             # ties count against the model


def test_baselines_and_book(store):
    uni = Unigram(store)
    assert uni.logits.argmax() == np.bincount(store.tokens).argmax()
    book = OpeningBook(store, min_count=2)
    first = store.tokens[store.offsets[:-1]]
    logits = book.game_logits(store.tokens[:store.offsets[1]])
    assert logits[0].argmax() == np.bincount(first).argmax()        # most common first move
    in_book = book.in_book(store)
    assert in_book[store.offsets[:-1]].all()                        # the start position is always in book
    for g in range(store.n_games):                                  # once out of book, a game stays out
        flags = in_book[store.offsets[g]:store.offsets[g + 1]]
        assert (np.diff(flags.astype(int)) <= 0).all()
    df = build_positions(store, compute(store, workers=1)[0], in_book)
    assert len(df) == store.n_positions and df.ply.iloc[0] == 0
    assert df.num_legal.iloc[0] == 20 and df.phase_score.iloc[0] == 24
    exit_rows = df[df.plies_from_book_exit == 0]
    assert (~exit_rows.in_book).all()


def test_shuffle_history_keeps_the_same_moves():
    rng = np.random.default_rng(0)
    inp = np.array([[PAD, BOS, 10, 11, 12, 13, 14, 15]])
    for mode in ("within_color", "keep_last2", "reverse"):
        out = shuffle_history(inp, mode, rng)
        assert sorted(out[0]) == sorted(inp[0]) and (out[0, :2] == inp[0, :2]).all()
    assert list(shuffle_history(inp, "reverse", rng)[0, 2:]) == [15, 14, 13, 12, 11, 10]
    assert list(shuffle_history(inp, "keep_last2", rng)[0, -2:]) == [14, 15]
    wc = shuffle_history(inp, "within_color", rng)[0, 2:]
    assert set(wc[0::2]) == {10, 12, 14} and set(wc[1::2]) == {11, 13, 15}


def test_bootstrap_and_metric_columns():
    import pandas as pd
    df = pd.DataFrame({"rank": [0, 2, 5], "rank_m": [0, 1, 4], "top1_legal": [True, False, True],
                       "logp": [-0.1, -1.0, -3.0], "logp_m": [-0.05, -0.5, -2.0], "num_legal": [1, 4, 30]})
    m = add_metric_columns(df)
    assert list(m.top1) == [1, 0, 0] and list(m.top3) == [1, 1, 0] and list(m.top5_m) == [1, 1, 1]
    assert list(m.chance1) == [1.0, 0.25, 1 / 30] and list(m.chance5) == [1.0, 1.0, 5 / 30]
    mean, lo, hi = boot_mean(np.array([1.0, 0.0, 1.0, 1.0]), np.array([0, 0, 1, 2]))
    assert mean == 0.75 and lo <= mean <= hi
