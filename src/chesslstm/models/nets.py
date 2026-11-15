"""All trainable models. Every model maps a batch to logits [B,T,V]:

    model(inp, boards, flags) -> [B, T, VOCAB_SIZE]

Sequence models ignore boards; board models ignore inp; the hybrid uses both.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.board_encode import N_PLANES, planes
from ..data.vocab import PAD, VOCAB_SIZE


class SeqModel(nn.Module):
    """Move embeddings -> stacked LSTM/GRU -> softmax over the move vocabulary."""
    uses_board, uses_history = False, True

    def __init__(self, emb=256, hidden=512, layers=2, dropout=0.2, cell="lstm"):
        super().__init__()
        self.emb = nn.Embedding(VOCAB_SIZE, emb, padding_idx=PAD)
        rnn = {"lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.rnn = rnn(emb, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, VOCAB_SIZE)

    def forward(self, inp, boards=None, flags=None):
        h, _ = self.rnn(self.drop(self.emb(inp)))
        return self.head(self.drop(self.norm(h)))


class TransformerSeq(nn.Module):
    """Causal Transformer encoder over move tokens."""
    uses_board, uses_history = False, True

    def __init__(self, d_model=256, layers=6, heads=8, dropout=0.1, max_len=256):
        super().__init__()
        self.emb = nn.Embedding(VOCAB_SIZE, d_model, padding_idx=PAD)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, dropout,
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, VOCAB_SIZE)

    def forward(self, inp, boards=None, flags=None):
        t = inp.shape[1]
        x = self.emb(inp) + self.pos(torch.arange(t, device=inp.device))
        causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=inp.device), diagonal=1)
        return self.head(self.norm(self.enc(x, mask=causal)))


class BoardMLP(nn.Module):
    uses_board, uses_history = True, False

    def __init__(self, hidden=1024, layers=2, dropout=0.1):
        super().__init__()
        dims = [N_PLANES * 64] + [hidden] * layers
        body = []
        for a, b in zip(dims[:-1], dims[1:]):
            body += [nn.Linear(a, b), nn.ReLU(), nn.Dropout(dropout)]
        self.body = nn.Sequential(*body)
        self.head = nn.Linear(hidden, VOCAB_SIZE)

    def forward(self, inp, boards, flags):
        b, t = boards.shape[:2]
        x = planes(boards.flatten(0, 1), flags.flatten(0, 1)).flatten(1)
        return self.head(self.body(x)).view(b, t, -1)


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch)
        self.c2, self.b2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch)

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        return F.relu(x + self.b2(self.c2(y)))


class BoardTrunk(nn.Module):
    """Residual conv tower -> one feature vector per board."""

    def __init__(self, channels=128, blocks=6, head_channels=32, out_dim=None):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(N_PLANES, channels, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(channels), nn.ReLU())
        self.blocks = nn.Sequential(*[ResBlock(channels) for _ in range(blocks)])
        self.reduce = nn.Sequential(nn.Conv2d(channels, head_channels, 1, bias=False),
                                    nn.BatchNorm2d(head_channels), nn.ReLU())
        self.out_dim = head_channels * 64
        self.proj = None
        if out_dim:
            self.proj = nn.Sequential(nn.Linear(self.out_dim, out_dim), nn.ReLU())
            self.out_dim = out_dim

    def forward(self, boards, flags):  # [N,12], [N,2] -> [N,out_dim]
        x = self.reduce(self.blocks(self.stem(planes(boards, flags)))).flatten(1)
        return self.proj(x) if self.proj else x


class BoardCNN(nn.Module):
    uses_board, uses_history = True, False

    def __init__(self, channels=128, blocks=6, head_channels=32):
        super().__init__()
        self.trunk = BoardTrunk(channels, blocks, head_channels)
        self.head = nn.Linear(self.trunk.out_dim, VOCAB_SIZE)

    def forward(self, inp, boards, flags):
        b, t = boards.shape[:2]
        return self.head(self.trunk(boards.flatten(0, 1), flags.flatten(0, 1))).view(b, t, -1)


class Hybrid(nn.Module):
    """Board features at each step concatenated with the move embedding, then an LSTM.

    With context length 0 this sees only the current board, so the gap between k=0 and
    longer contexts measures what move history adds beyond the board.
    """
    uses_board, uses_history = True, True

    def __init__(self, emb=128, hidden=512, layers=2, dropout=0.2, channels=64, blocks=4,
                 board_dim=256, cell="lstm"):
        super().__init__()
        self.emb = nn.Embedding(VOCAB_SIZE, emb, padding_idx=PAD)
        self.trunk = BoardTrunk(channels, blocks, 16, board_dim)
        rnn = {"lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.rnn = rnn(emb + board_dim, hidden, layers, batch_first=True,
                       dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, VOCAB_SIZE)

    def forward(self, inp, boards, flags):
        b, t = inp.shape
        feat = self.trunk(boards.flatten(0, 1), flags.flatten(0, 1)).view(b, t, -1)
        h, _ = self.rnn(torch.cat([self.drop(self.emb(inp)), feat], dim=-1))
        return self.head(self.drop(self.norm(h)))


MODELS = {
    "lstm": lambda **kw: SeqModel(cell="lstm", **kw),
    "gru": lambda **kw: SeqModel(cell="gru", **kw),
    "transformer": TransformerSeq,
    "board_mlp": BoardMLP,
    "board_cnn": BoardCNN,
    "hybrid": Hybrid,
}


def build_model(cfg: dict) -> nn.Module:
    cfg = dict(cfg)
    return MODELS[cfg.pop("type")](**cfg)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def batch_kind(model_cfg: dict, context_k) -> str:
    """Which batch iterator a model trains and evaluates on."""
    if context_k is not None:
        return "window"
    return "position" if model_cfg["type"] in ("board_mlp", "board_cnn") else "game"
