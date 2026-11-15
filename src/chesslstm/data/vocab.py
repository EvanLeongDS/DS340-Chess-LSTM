"""Fixed UCI move vocabulary shared by every model.

The vocabulary is every geometrically possible move: queen-style and knight-style
from-to pairs, plus the four promotion pieces for pawn moves onto the last rank.
Castling is covered as a two-square king move (e1g1 etc.).
"""
from __future__ import annotations

import chess

PAD, BOS, WIN = 0, 1, 2  # padding, game start, start of a truncated history window
SPECIALS = ["<pad>", "<bos>", "<win>"]


def _enumerate_uci() -> list[str]:
    moves: list[str] = []
    for frm in chess.SQUARES:
        ff, fr = chess.square_file(frm), chess.square_rank(frm)
        for to in chess.SQUARES:
            if to == frm:
                continue
            df, dr = abs(chess.square_file(to) - ff), abs(chess.square_rank(to) - fr)
            queen_like = df == 0 or dr == 0 or df == dr
            knight_like = (df, dr) in ((1, 2), (2, 1))
            if queen_like or knight_like:
                moves.append(chess.SQUARE_NAMES[frm] + chess.SQUARE_NAMES[to])
    for from_rank, to_rank in ((6, 7), (1, 0)):  # white, then black promotions
        for ff in range(8):
            for tf in (ff - 1, ff, ff + 1):
                if 0 <= tf < 8:
                    base = (chess.square_name(chess.square(ff, from_rank))
                            + chess.square_name(chess.square(tf, to_rank)))
                    moves.extend(base + p for p in "qrbn")
    return moves


ID_TO_UCI: list[str] = SPECIALS + _enumerate_uci()
UCI_TO_ID: dict[str, int] = {u: i for i, u in enumerate(ID_TO_UCI)}
VOCAB_SIZE = len(ID_TO_UCI)  # 1971 = 3 specials + 1968 moves


def encode(move: chess.Move) -> int:
    return UCI_TO_ID[move.uci()]


def decode(token: int) -> chess.Move:
    return chess.Move.from_uci(ID_TO_UCI[token])


def legal_ids(board: chess.Board) -> list[int]:
    return [UCI_TO_ID[m.uci()] for m in board.legal_moves]
