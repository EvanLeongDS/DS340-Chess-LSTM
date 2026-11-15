"""Download a Lichess monthly archive (resumable).

    python -m chesslstm.data.download 2017-04 --out data/raw
    python -m chesslstm.data.download 2017-04 --out data/raw --max-bytes 50000000   # partial, for smoke tests

A partial file is still usable: the parser stops cleanly at the truncation point.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import requests
from tqdm import tqdm

URL = "https://database.lichess.org/standard/lichess_db_standard_rated_{month}.pgn.zst"


def download(month: str, out_dir: Path, max_bytes: int | None = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"lichess_db_standard_rated_{month}.pgn.zst"
    have = dest.stat().st_size if dest.exists() else 0
    if max_bytes is not None and have >= max_bytes:
        return dest
    headers = {"Range": f"bytes={have}-"} if have else {}
    with requests.get(URL.format(month=month), headers=headers, stream=True, timeout=60) as r:
        if r.status_code == 416:  # already complete
            return dest
        r.raise_for_status()
        if have and r.status_code != 206:  # server ignored the range request
            have = 0
        total = int(r.headers.get("Content-Length", 0)) + have
        with open(dest, "ab" if have else "wb") as f, tqdm(
                total=total, initial=have, unit="B", unit_scale=True, desc=dest.name) as bar:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
                have += len(chunk)
                if max_bytes is not None and have >= max_bytes:
                    break
    return dest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("month", help="YYYY-MM")
    ap.add_argument("--out", type=Path, default=Path("data/raw"))
    ap.add_argument("--max-bytes", type=int, default=None)
    a = ap.parse_args()
    print(download(a.month, a.out, a.max_bytes))


if __name__ == "__main__":
    main()
