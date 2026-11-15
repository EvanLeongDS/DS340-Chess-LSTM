"""Reference baselines that need no training.

Both return scores over the vocabulary for every position of a game, so they are
evaluated by exactly the same code as the neural models.
"""
from __future__ import annotations

import numpy as np

from ..data.datasets import GameStore
from ..data.vocab import VOCAB_SIZE


class Unigram:
    """Always predicts the most frequent training move (most frequent legal move when masked)."""

    def __init__(self, train: GameStore):
        counts = np.bincount(train.tokens, minlength=VOCAB_SIZE).astype(np.float64)
        self.prob = counts / counts.sum()
        self.logits = np.log(counts + 0.5).astype(np.float32)

    def game_logits(self, tokens: np.ndarray) -> np.ndarray:
        return np.broadcast_to(self.logits, (len(tokens), VOCAB_SIZE))


class OpeningBook:
    """Prefix trie over training games.

    A node is a move prefix seen at least `min_count` times. In book, the prediction is
    the most common continuation of the exact prefix; out of book it backs off to Unigram.
    """

    def __init__(self, train: GameStore, min_count: int = 20, max_depth: int = 60):
        self.unigram = Unigram(train)
        self.child: dict[int, int] = {}                           # node * V + token -> child node
        self.dist: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # node -> (tokens, counts)
        starts, lens = train.offsets[:-1], train.lengths
        node = np.zeros(train.n_games, np.int64)                  # every game starts at the root
        active = np.arange(train.n_games)
        n_nodes = 1
        for depth in range(max_depth):
            active = active[lens[active] > depth]
            if not len(active):
                break
            tok = train.tokens[starts[active] + depth].astype(np.int64)
            uniq, inv, cnt = np.unique(node[active] * VOCAB_SIZE + tok, return_inverse=True, return_counts=True)
            parents = uniq // VOCAB_SIZE
            bounds = np.flatnonzero(np.diff(parents)) + 1
            for part_u, part_c in zip(np.split(uniq, bounds), np.split(cnt, bounds)):
                self.dist[int(part_u[0] // VOCAB_SIZE)] = (part_u % VOCAB_SIZE, part_c)
            keep = cnt >= min_count
            new_id = np.full(len(uniq), -1, np.int64)
            new_id[keep] = n_nodes + np.arange(keep.sum())
            n_nodes += int(keep.sum())
            self.child.update(zip(uniq[keep].tolist(), new_id[keep].tolist()))
            node[active] = new_id[inv]
            active = active[new_id[inv] >= 0]

    def _walk(self, tokens: np.ndarray):
        """Yield the trie node before each move (None once out of book)."""
        node = 0
        for tok in tokens:
            yield node if node in self.dist else None
            node = self.child.get(node * VOCAB_SIZE + int(tok)) if node is not None else None

    def game_logits(self, tokens: np.ndarray) -> np.ndarray:
        out = np.tile(self.unigram.logits, (len(tokens), 1))
        for t, node in enumerate(self._walk(tokens)):
            if node is not None:
                toks, counts = self.dist[node]
                score = 1e-3 * self.unigram.prob  # tie-break unseen moves by overall frequency
                score[toks] += counts
                out[t] = np.log(score + 1e-12)
        return out

    def in_book(self, store: GameStore) -> np.ndarray:
        flags = np.zeros(store.n_positions, bool)
        for g in range(store.n_games):
            a, b = store.offsets[g], store.offsets[g + 1]
            flags[a:b] = [n is not None for n in self._walk(store.tokens[a:b])]
        return flags
