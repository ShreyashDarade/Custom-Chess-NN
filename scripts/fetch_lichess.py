"""Stream a sample of human games from the Lichess open database (CC0) without downloading the whole month.

The monthly dumps at https://database.lichess.org are released under CC0 (public domain). A recent month is
tens of GB compressed, so this script streams the .pgn.zst over HTTP, decompresses on the fly and stops after
``--games`` games that pass a cheap header pre-filter:

* rated standard game (no variant / custom start position), both Elos present;
* not bullet: estimated duration ``base + 40 * increment >= --min-seconds`` (default 180 s, i.e. blitz and up,
  the same choice Maia made: bullet moves are dominated by time pressure);
* every game has ``[%clk]`` comments (needed for the decision-time head).

The full quality filters, dedup and player-disjoint split still run in ``chess-ml ingest``.

    python scripts/fetch_lichess.py --month 2026-11 --games 120000
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

import zstandard

ROOT = Path(__file__).resolve().parents[1]
URL = "https://database.lichess.org/standard/lichess_db_standard_rated_{month}.pgn.zst"
_TC = re.compile(r"^(\d+)\+(\d+)$")


def _headers(block: str) -> dict[str, str]:
    out = {}
    for line in block.splitlines():
        if line.startswith("[") and '"' in line:
            k = line[1:line.index(" ")]
            out[k] = line[line.index('"') + 1:line.rindex('"')]
    return out


def keep(block: str, min_seconds: int) -> bool:
    h = _headers(block)
    if "Rated" not in h.get("Event", "") or h.get("Variant", "Standard") != "Standard" or "FEN" in h:
        return False
    if not (h.get("WhiteElo", "?").isdigit() and h.get("BlackElo", "?").isdigit()):
        return False
    m = _TC.match(h.get("TimeControl", ""))
    if not m or int(m.group(1)) + 40 * int(m.group(2)) < min_seconds:
        return False
    return "[%clk" in block


def iter_games(text: io.TextIOBase):
    """Yield one PGN game (headers + movetext) at a time."""
    buf: list[str] = []
    seen_moves = False
    for line in text:
        if line.startswith("[Event ") and seen_moves:
            yield "".join(buf)
            buf, seen_moves = [], False
        buf.append(line)
        if line.strip() and not line.startswith("["):
            seen_moves = True
    if buf and seen_moves:
        yield "".join(buf)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--month", default="2026-11", help="YYYY-MM of the monthly dump")
    ap.add_argument("--games", type=int, default=120_000, help="games to keep")
    ap.add_argument("--min-seconds", type=int, default=180)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    url = URL.format(month=a.month)
    out = Path(a.out) if a.out else ROOT / "data" / "raw" / f"lichess_db_{a.month}_sample{a.games}.pgn"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    req = urllib.request.Request(url, headers={"User-Agent": "chess-trainer-dataset-fetch/1.0"})
    kept = scanned = 0
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "w", encoding="utf-8", newline="\n") as f:
        reader = zstandard.ZstdDecompressor().stream_reader(resp, read_size=1 << 20)
        text = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
        for block in iter_games(text):
            scanned += 1
            if keep(block, a.min_seconds):
                f.write(block.rstrip("\n") + "\n\n")
                kept += 1
                if kept >= a.games:
                    break
            if scanned % 50_000 == 0:
                print(f"scanned {scanned:,}  kept {kept:,}  {time.time() - t0:.0f}s", flush=True)
    tmp.replace(out)
    lic = ROOT / "data" / "raw" / "DATASET_LICENSE.json"
    meta = json.loads(lic.read_text()) if lic.exists() else {}
    sources = meta.setdefault("additional_sources", [])
    sources.append({"file": out.name, "source": url, "license": "CC0 1.0 (Lichess open database)",
                    "games": kept, "scanned": scanned, "filter": f"rated standard, base+40*inc >= {a.min_seconds}s, clocks",
                    "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    lic.write_text(json.dumps(meta, indent=2))
    print(json.dumps({"out": str(out), "kept": kept, "scanned": scanned, "seconds": round(time.time() - t0)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
