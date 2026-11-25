"""Play against a trained model in the terminal and see its top-5 predictions.

    python -m chesslstm.demo --run runs/hybrid --play white
    python -m chesslstm.demo --run runs/lstm --play black --temperature 0.7
    python -m chesslstm.demo --run runs/board_cnn --also runs/board_cnn_2200      # two rating bands side by side
    python -m chesslstm.demo --run runs/board_cnn --moves "e4 e5 Nf3 Nc6"         # start from a position

Type moves in SAN (Nf3) or UCI (g1f3). Commands: undo, flip, quit.
Before each of your moves the model shows what it expects a human at its rating band to play.
With --also, every listed model shows its guesses, and at the end the demo reports which
model explained your moves best (Experiment 2 on one player: you).
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import chess
import numpy as np
import torch

from .data.board_encode import encode_board
from .data.vocab import BOS, ID_TO_UCI, PAD, UCI_TO_ID, WIN, legal_ids
from .train import load_checkpoint


def encode_history(board: chess.Board, context_k: int | None = None):
    """Model inputs for the position on `board`: (tokens [T], boards [T][12], flags [T][2]).

    The layout matches training: the whole game from <bos> for a model trained on whole
    games, or the last-k window with its padding (datasets.window_batch) when context_k is set.
    """
    replay = chess.Board()
    tokens, boards, flags = [BOS], [], []
    for move in board.move_stack:
        bbs, f0, f1 = encode_board(replay)
        boards.append(bbs); flags.append((f0, f1))
        tokens.append(UCI_TO_ID[move.uci()])
        replay.push(move)
    bbs, f0, f1 = encode_board(replay)
    boards.append(bbs); flags.append((f0, f1))
    if context_k is not None:
        n = context_k + 1
        if len(tokens) > n:  # earlier moves cut off: <win> marks the cut
            tokens = [WIN] + tokens[len(tokens) - context_k:]
            boards, flags = boards[-n:], flags[-n:]
        else:
            pad = n - len(tokens)
            tokens = [PAD] * pad + tokens
            boards, flags = [[0] * 12] * pad + boards, [(0, 0)] * pad + flags
    return tokens, boards, flags


@torch.no_grad()
def predict(model, board: chess.Board, context_k: int | None = None) -> list[tuple[chess.Move, float]]:
    """Legal moves with the model's probabilities (legal-move mask applied), best first."""
    tokens, boards, flags = encode_history(board, context_k)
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


def style_summary(labels: list[str], logps: list[list[float]]) -> str:
    """Which model gave the player's moves the highest average log-probability."""
    means = [sum(lp[i] for lp in logps) / len(logps) for i in range(len(labels))]
    lines = [f"Your {len(logps)} moves, average log-probability per move (higher = more like that model):"]
    lines += [f"  {label}: {m:.3f}" for label, m in zip(labels, means)]
    lines.append(f"Your moves looked most like: {labels[int(np.argmax(means))]}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True, help="run directory containing best.pt (this model plays)")
    ap.add_argument("--also", type=Path, action="append", default=[],
                    help="another run whose guesses are shown next to the first (repeatable)")
    ap.add_argument("--play", choices=["white", "black"], default="white", help="the side you play")
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = model plays its top move")
    ap.add_argument("--moves", default="", help='moves already played, e.g. "e4 e5 Nf3"')
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):  # chess piece symbols need UTF-8 (Windows consoles default to cp1252)
        sys.stdout.reconfigure(encoding="utf-8")
    models, labels = [], []
    for run in [a.run, *a.also]:
        model, cfg = load_checkpoint(run / "best.pt")
        models.append((model, cfg["batch"]["context_k"]))
        labels.append(f"{cfg['name']} (trained on {cfg['data']['band']})")
    width = max(len(s) for s in labels)
    human = chess.WHITE if a.play == "white" else chess.BLACK
    board, flipped = chess.Board(), human == chess.BLACK
    for text in a.moves.split():
        move = parse_move(board, text)
        if move is None:
            raise SystemExit(f"--moves: {text!r} is not a legal move here")
        board.push(move)
    rng = np.random.default_rng()
    logps: list[list[float]] = []  # log-probability of each of your moves under each model
    print(f"Model: {labels[0]}. Commands: undo, flip, quit.")

    while not board.is_game_over():
        show(board, flipped)
        ranked = [predict(model, board, k) for model, k in models]
        tops = [", ".join(f"{board.san(m)} {p:.0%}" for m, p in r[:5]) for r in ranked]
        if board.turn == human:
            if len(models) == 1:
                print(f"Model's top 5 guesses for your move: {tops[0]}")
            else:
                print("Top 5 guesses for your move:")
                for label, top in zip(labels, tops):
                    print(f"  {label:<{width}}  {top}")
            try:
                text = input("Your move: ").strip()
            except EOFError:
                break
            if text == "quit":
                break
            if text == "flip":
                flipped = not flipped
                continue
            if text == "undo":
                for _ in range(min(2, len(board.move_stack))):
                    board.pop()
                    if board.turn == human and logps:  # one of your moves was taken back
                        logps.pop()
                continue
            move = parse_move(board, text)
            if move is None:
                print("Not a legal move. Use SAN (Nf3) or UCI (g1f3).")
                continue
            ranks = [[m for m, _ in r].index(move) + 1 for r in ranked]
            logps.append([math.log(max(dict(r)[move], 1e-12)) for r in ranked])
            if len(models) == 1:
                print(f"You played {board.san(move)} (the model ranked it #{ranks[0]} of {len(ranked[0])}).")
            else:
                print(f"You played {board.san(move)}. Ranked " + ", ".join(
                    f"#{rank} by {label.split(' ')[0]}" for rank, label in zip(ranks, labels))
                      + f" (of {len(ranked[0])} legal moves).")
        else:
            if a.temperature > 0:
                p = np.array([p for _, p in ranked[0]]) ** (1 / a.temperature)
                move = ranked[0][rng.choice(len(ranked[0]), p=p / p.sum())][0]
            else:
                move = ranked[0][0][0]
            print(f"Model's top 5: {tops[0]}")
            print(f"Model plays {board.san(move)}")
        board.push(move)
    if board.is_game_over():
        show(board, flipped)
        print("Game over:", board.result(), "-", board.outcome().termination.name.lower().replace("_", " "))
    if logps and len(models) > 1:
        print(style_summary(labels, logps))


if __name__ == "__main__":
    main()
