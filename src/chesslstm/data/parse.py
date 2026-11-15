"""Stream a Lichess .pgn(.zst) archive into training shards.

    python -m chesslstm.data.parse data/raw/lichess_db_standard_rated_2017-04.pgn.zst \
        --out data/processed --band 1200:1100:1299 --band 2200:2100:2299 \
        --max-train-games 300000

Parsing a second month into the same --out appends to the existing shards and counts the
games already there towards --max-train-games. Do not parse the same month twice.

    # Experiment 2 mixed-rating test set (all games go to the "test" split):
    python -m chesslstm.data.parse data/raw/..._2017-05.pgn.zst --out data/processed \
        --mixed mixed:1000:2500:100:2000

Headers are filtered as plain text first; only matching games are replayed with
python-chess (in a worker pool), which is what keeps this fast.

Output: <out>/<band>/<split>/shard-XXXXX.npz with
    tokens  int16  [N]      UCI token ids, all games concatenated
    offsets int64  [G+1]    game boundaries into the per-position arrays
    boards  uint64 [N,12]   position BEFORE each move
    flags   uint8  [N,2]
    clocks  int16  [N]      mover's clock in seconds after the move, -1 if unknown
    game_id, white_elo, black_elo, result, total_plies, month   (per game)
"""
from __future__ import annotations

import argparse
import hashlib
import io
import re
from collections import defaultdict
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path
from typing import Iterable, Iterator

import chess
import numpy as np

from .board_encode import encode_board
from .vocab import UCI_TO_ID

MAX_PLIES = 200
MIN_PLIES = 10
HEADER_RE = re.compile(r'\[(\w+) "([^"]*)"\]')
COMMENT_RE = re.compile(r"\{[^}]*\}")
CLK_RE = re.compile(r"\[%clk (\d+):(\d+):(\d+)\]")
MOVENUM_RE = re.compile(r"^\d+\.+$")
RESULTS = {"1-0", "0-1", "1/2-1/2", "*"}
OK_TERMINATIONS = {"Normal", "Time forfeit"}


# ----------------------------------------------------------------------------- reading

def open_text(path: Path) -> Iterable[str]:
    if str(path).endswith(".zst"):
        import zstandard
        fh = open(path, "rb")
        reader = zstandard.ZstdDecompressor(max_window_size=2 ** 31).stream_reader(fh)
        return io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")


def iter_games(lines: Iterable[str]) -> Iterator[tuple[dict, str]]:
    """Yield (headers, movetext). Stops cleanly if the archive is truncated."""
    headers: dict[str, str] = {}
    moves: list[str] = []
    it = iter(lines)
    while True:
        try:
            line = next(it)
        except StopIteration:
            break
        except Exception as e:  # truncated / partial .zst download
            print(f"[parse] input ended early ({type(e).__name__}); stopping.")
            return
        if line.startswith("["):
            if moves:
                yield headers, " ".join(moves)
                headers, moves = {}, []
            m = HEADER_RE.match(line)
            if m:
                headers[m.group(1)] = m.group(2)
        elif line.strip():
            moves.append(line.strip())
        elif moves:
            yield headers, " ".join(moves)
            headers, moves = {}, []
    if moves:
        yield headers, " ".join(moves)


# ----------------------------------------------------------------------------- filtering

@dataclass
class Band:
    name: str
    lo: int
    hi: int


@dataclass
class Mixed:
    name: str
    lo: int
    hi: int
    bin: int
    per_bin: int


def game_id(h: dict) -> str:
    return h.get("GameId") or h.get("Site", "").rsplit("/", 1)[-1]


def basic_ok(h: dict) -> tuple[int, int] | None:
    ev = h.get("Event", "")
    if not ev.startswith("Rated Blitz"):
        return None
    if h.get("Variant", "Standard") != "Standard":
        return None
    if h.get("Termination", "Normal") not in OK_TERMINATIONS:
        return None
    try:
        return int(h["WhiteElo"]), int(h["BlackElo"])
    except (KeyError, ValueError):
        return None


def split_of(gid: str, val_frac: float, test_frac: float) -> str:
    u = int(hashlib.md5(gid.encode()).hexdigest()[:8], 16) / 2 ** 32
    if u < test_frac:
        return "test"
    if u < test_frac + val_frac:
        return "val"
    return "train"


# ----------------------------------------------------------------------------- worker

def parse_movetext(movetext: str):
    """Replay one game. Returns (tokens, boards, flags, clocks, total_plies) or None."""
    clk = [int(h) * 3600 + int(m) * 60 + int(s) for h, m, s in CLK_RE.findall(movetext)]
    sans = []
    for tok in COMMENT_RE.sub(" ", movetext).split():
        if tok in RESULTS or MOVENUM_RE.match(tok) or tok.startswith("$"):
            continue
        sans.append(tok.rstrip("?!"))
    total = len(sans)
    if total < MIN_PLIES:
        return None
    board = chess.Board()
    tokens, boards, flags = [], [], []
    try:
        for san in sans[:MAX_PLIES]:
            bbs, f0, f1 = encode_board(board)
            move = board.push_san(san)
            tokens.append(UCI_TO_ID[move.uci()])
            boards.append(bbs)
            flags.append((f0, f1))
    except (ValueError, KeyError):
        return None
    n = len(tokens)
    clocks = np.array(clk[:n], dtype=np.int16) if len(clk) == total else np.full(n, -1, np.int16)
    return (np.array(tokens, np.int16), np.array(boards, np.uint64),
            np.array(flags, np.uint8), clocks, total)


# ----------------------------------------------------------------------------- writing

class ShardWriter:
    def __init__(self, directory: Path, shard_games: int = 20000):
        self.dir, self.shard_games, self.n_shards, self.n_games = directory, shard_games, 0, 0
        self.dir.mkdir(parents=True, exist_ok=True)
        # Append to shards written by earlier runs (e.g. a previous month) instead of overwriting them.
        for f in sorted(self.dir.glob("shard-*.npz")):
            self.n_shards = max(self.n_shards, int(f.stem.split("-")[1]) + 1)
            self.n_games += len(np.load(f)["offsets"]) - 1
        self._reset()

    def _reset(self):
        self.buf = defaultdict(list)

    def add(self, parsed, meta: dict):
        tokens, boards, flags, clocks, total = parsed
        b = self.buf
        b["tokens"].append(tokens); b["boards"].append(boards)
        b["flags"].append(flags); b["clocks"].append(clocks)
        b["len"].append(len(tokens)); b["total_plies"].append(total)
        for k, v in meta.items():
            b[k].append(v)
        self.n_games += 1
        if len(b["len"]) >= self.shard_games:
            self.flush()

    def flush(self):
        b = self.buf
        if not b["len"]:
            return
        np.savez(
            self.dir / f"shard-{self.n_shards:05d}.npz",
            tokens=np.concatenate(b["tokens"]), boards=np.concatenate(b["boards"]),
            flags=np.concatenate(b["flags"]), clocks=np.concatenate(b["clocks"]),
            offsets=np.concatenate([[0], np.cumsum(b["len"])]).astype(np.int64),
            total_plies=np.array(b["total_plies"], np.int32),
            game_id=np.array(b["game_id"]), month=np.array(b["month"]),
            white_elo=np.array(b["white_elo"], np.int16),
            black_elo=np.array(b["black_elo"], np.int16),
            result=np.array(b["result"]),
        )
        self.n_shards += 1
        self._reset()


# ----------------------------------------------------------------------------- driver

def run(path: Path, out: Path, bands: list[Band], mixed: Mixed | None, max_train_games: int | None,
        val_frac: float, test_frac: float, workers: int, max_games_read: int | None = None) -> dict:
    writers: dict[tuple[str, str], ShardWriter] = {}
    train_count = defaultdict(int)
    bin_count = defaultdict(int)
    month = re.search(r"\d{4}-\d{2}", path.name)
    month = month.group(0) if month else "unknown"

    def writer(band: str, split: str) -> ShardWriter:
        if (band, split) not in writers:
            writers[(band, split)] = ShardWriter(out / band / split)
        return writers[(band, split)]

    # Games already on disk from earlier months count towards the per-band cap.
    for band in bands:
        if (out / band.name / "train").exists():
            train_count[band.name] = writer(band.name, "train").n_games
            print(f"[parse] {band.name}: {train_count[band.name]:,} training games already on disk", flush=True)

    def targets(h: dict) -> list[tuple[str, str, int | None]]:
        elos = basic_ok(h)
        if elos is None:
            return []
        w, b = elos
        out_t = []
        for band in bands:
            if band.lo <= w <= band.hi and band.lo <= b <= band.hi:
                split = split_of(game_id(h), val_frac, test_frac)
                if split == "train" and max_train_games and train_count[band.name] >= max_train_games:
                    continue
                out_t.append((band.name, split, None))
        if mixed and abs(w - b) <= 100 and mixed.lo <= (w + b) // 2 < mixed.hi:
            k = ((w + b) // 2 - mixed.lo) // mixed.bin
            if bin_count[k] < mixed.per_bin:
                out_t.append((mixed.name, "test", k))
        return out_t

    def done() -> bool:
        """True once every requested band and rating bin has all the games it needs."""
        if bands and not max_train_games:
            return False  # no cap: read the whole archive
        if any(train_count[b.name] < max_train_games for b in bands):
            return False
        if mixed:
            n_bins = (mixed.hi - mixed.lo) // mixed.bin
            return all(bin_count[k] >= mixed.per_bin for k in range(n_bins))
        return True

    def process(batch, pool):
        parsed = pool.map(parse_movetext, [mt for _, mt, _ in batch], chunksize=64) if pool \
            else [parse_movetext(mt) for _, mt, _ in batch]
        for (h, _, tgts), p in zip(batch, parsed):
            if p is None:
                continue
            meta = dict(game_id=game_id(h), month=month, white_elo=int(h["WhiteElo"]),
                        black_elo=int(h["BlackElo"]), result=h.get("Result", "*"))
            for band, split, k in tgts:
                if k is not None:
                    if bin_count[k] >= mixed.per_bin:
                        continue
                    bin_count[k] += 1
                elif split == "train":
                    if max_train_games and train_count[band] >= max_train_games:
                        continue
                    train_count[band] += 1
                writer(band, split).add(p, meta)

    pool = Pool(workers) if workers > 1 else None
    batch, n_read = [], 0
    try:
        for h, mt in iter_games(open_text(path)):
            n_read += 1
            tg = targets(h)
            if tg:
                batch.append((h, mt, tg))
                if len(batch) >= 4000:
                    process(batch, pool)
                    batch = []
                    print(f"[parse] read {n_read:,} games; kept "
                          + ", ".join(f"{b}/{s}={w.n_games:,}" for (b, s), w in sorted(writers.items())),
                          flush=True)
                    if done():
                        break
            if max_games_read and n_read >= max_games_read:
                break
        if batch:
            process(batch, pool)
    finally:
        if pool:
            pool.close()
            pool.join()
    for w in writers.values():
        w.flush()
    return {f"{b}/{s}": w.n_games for (b, s), w in sorted(writers.items())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pgn", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/processed"))
    ap.add_argument("--band", action="append", default=[], help="NAME:LO:HI (both players in [LO,HI])")
    ap.add_argument("--mixed", default=None, help="NAME:LO:HI:BIN:PER_BIN (Experiment 2 test set)")
    ap.add_argument("--max-train-games", type=int, default=None, help="per band")
    ap.add_argument("--val-frac", type=float, default=0.03)
    ap.add_argument("--test-frac", type=float, default=0.03)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-games-read", type=int, default=None)
    a = ap.parse_args()
    bands = [Band(n, int(lo), int(hi)) for n, lo, hi in (b.split(":") for b in a.band)]
    mixed = None
    if a.mixed:
        n, lo, hi, bn, per = a.mixed.split(":")
        mixed = Mixed(n, int(lo), int(hi), int(bn), int(per))
    counts = run(a.pgn, a.out, bands, mixed, a.max_train_games, a.val_frac, a.test_frac,
                 a.workers, a.max_games_read)
    print("[parse] done:", counts)


if __name__ == "__main__":
    main()
