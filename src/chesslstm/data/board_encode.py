"""Board <-> compact arrays.

Storage per position: 12 uint64 piece bitboards (white P N B R Q K, then black) and
2 flag bytes. flags[0]: bit0 = white to move, bits1-4 = castling rights K Q k q.
flags[1]: en-passant file + 1, or 0 when there is none.

`planes` unpacks these to an 18x8x8 float tensor on whatever device the model uses.
"""
from __future__ import annotations

import chess
import torch
import torch.nn.functional as F

N_PLANES = 18


def encode_board(board: chess.Board) -> tuple[list[int], int, int]:
    w, b = board.occupied_co[chess.WHITE], board.occupied_co[chess.BLACK]
    kinds = (board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings)
    bbs = [k & w for k in kinds] + [k & b for k in kinds]
    cr = board.castling_rights
    f0 = (int(board.turn)
          | (bool(cr & chess.BB_H1) << 1) | (bool(cr & chess.BB_A1) << 2)
          | (bool(cr & chess.BB_H8) << 3) | (bool(cr & chess.BB_A8) << 4))
    f1 = 0 if board.ep_square is None else chess.square_file(board.ep_square) + 1
    return bbs, f0, f1


def planes(boards: torch.Tensor, flags: torch.Tensor) -> torch.Tensor:
    """boards: int64 [N,12] (uint64 bit patterns), flags: [N,2] -> float [N,18,8,8].

    Plane layout is [rank, file] with a1 at [0,0].
    """
    n = boards.shape[0]
    sq = torch.arange(64, device=boards.device)
    pieces = ((boards.unsqueeze(-1) >> sq) & 1).view(n, 12, 8, 8).float()
    f0 = flags[:, 0].long()
    bits = ((f0.unsqueeze(-1) >> torch.arange(5, device=boards.device)) & 1).float()
    const = bits[:, :, None, None].expand(n, 5, 8, 8)
    ep = F.one_hot(flags[:, 1].long(), 9)[:, 1:].float()  # [N,8] over files
    ep_plane = ep[:, None, None, :].expand(n, 1, 8, 8)
    return torch.cat([pieces, const, ep_plane], dim=1)
