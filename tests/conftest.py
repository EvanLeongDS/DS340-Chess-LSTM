"""Shared test data: 60 random games written as PGN and parsed by the real pipeline."""
import random

import chess
import chess.pgn
import pytest

from chesslstm.data import parse
from chesslstm.data.datasets import GameStore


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


@pytest.fixture(scope="session")
def store(tmp_path_factory) -> GameStore:
    rng = random.Random(0)
    root = tmp_path_factory.mktemp("data")
    pgn = root / "games.pgn"
    pgn.write_text("".join(pgn_text(random_game(rng), f"g{i:05d}") for i in range(60)))
    parse.run(pgn, root / "out", [parse.Band("1200", 1100, 1299)], None, None, 0.0, 0.0, workers=1)
    return GameStore.load(root / "out" / "1200" / "train")
