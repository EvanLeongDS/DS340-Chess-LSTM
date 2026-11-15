"""Play against a trained model in the terminal and see its top-5 predictions.

    python -m chesslstm.demo --run runs/hybrid --play white
    python -m chesslstm.demo --run runs/lstm --play black --temperature 0.7

Type moves in SAN (Nf3) or UCI (g1f3). Commands: undo, flip, quit.
Before each of your moves the model shows what it expects a human at its rating band to play.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import chess
import numpy as np
import torch

from .data.board_encode import encode_board
from .data.vocab import BOS, ID_TO_UCI, UCI_TO_ID, WIN, legal_ids
from .train import load_checkpoint


@torch.no_grad()
def predict(model, board: chess.Board, context_k: int | None = None) -> list[tuple[chess.Move, float]]:
    """Legal moves with the model's probabilities (legal-move mask applied), best first."""
    replay = chess.Board()
    tokens, boards, flags = [BOS], [], []
    for move in board.move_stack:
        bbs, f0, f1 = encode_board(replay)
        boards.append(bbs); flags.append((f0, f1))
        tokens.append(UCI_TO_ID[move.uci()])
        replay.push(move)
    bbs, f0, f1 = encode_board(replay)
    boards.append(bbs); flags.append((f0, f1))
    if context_k is not None and len(tokens) > context_k + 1:  # same windowing as training
        tokens = [WIN] + tokens[len(tokens) - context_k:]
        boards, flags = boards[-(context_k + 1):], flags[-(context_k + 1):]
    inp = torch.tensor([tokens])
    b = torch.from_numpy(np.array([boards], np.uint64).view(np.int64))
    logits = model(inp, b, torch.tensor([flags]))[0, -1].float()
    ids = legal_ids(board)
    probs = logits[ids].softmax(-1).tolist()
    ranked = sorted(zip(ids, probs), key=lambda x: -x[1])
    return [(chess.Move.from_uci(ID_TO_UCI[i]), p) for i, p in ranked]


def show(board: chess.Board, flipped: bool) -> None:
    print()
    print(board.unicode(invert_color=True, borders=True, orientation=chess.BLACK if flipped else chess.WHITE))


def parse_move(board: chess.Board, text: str) -> chess.Move | None:
    for parser in (board.parse_san, board.parse_uci):
        try:
            return parser(text)
        except ValueError:
            pass
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True, help="run directory containing best.pt")
    ap.add_argument("--play", choices=["white", "black"], default="white", help="the side you play")
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = model plays its top move")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):  # chess piece symbols need UTF-8 (Windows consoles default to cp1252)
        sys.stdout.reconfigure(encoding="utf-8")
    model, cfg = load_checkpoint(a.run / "best.pt")
    k = cfg["batch"]["context_k"]
    human = chess.WHITE if a.play == "white" else chess.BLACK
    board, flipped = chess.Board(), human == chess.BLACK
    rng = np.random.default_rng()
    print(f"Model: {cfg['name']} (trained on band {cfg['data']['band']}). Commands: undo, flip, quit.")

    while not board.is_game_over():
        show(board, flipped)
        ranked = predict(model, board, k)
        top = ", ".join(f"{board.san(m)} {p:.0%}" for m, p in ranked[:5])
        if board.turn == human:
            print(f"Model's top 5 guesses for your move: {top}")
            text = input("Your move: ").strip()
            if text == "quit":
                return
            if text == "flip":
                flipped = not flipped
                continue
            if text == "undo":
                for _ in range(min(2, len(board.move_stack))):
                    board.pop()
                continue
            move = parse_move(board, text)
            if move is None:
                print("Not a legal move. Use SAN (Nf3) or UCI (g1f3).")
                continue
            rank = [m for m, _ in ranked].index(move) + 1
            print(f"You played {board.san(move)} (the model ranked it #{rank} of {len(ranked)}).")
        else:
            if a.temperature > 0:
                p = np.array([p for _, p in ranked]) ** (1 / a.temperature)
                move = ranked[rng.choice(len(ranked), p=p / p.sum())][0]
            else:
                move = ranked[0][0]
            print(f"Model's top 5: {top}")
            print(f"Model plays {board.san(move)}")
        board.push(move)
    show(board, flipped)
    print("Game over:", board.result(), "-", board.outcome().termination.name.lower().replace("_", " "))


if __name__ == "__main__":
    main()
