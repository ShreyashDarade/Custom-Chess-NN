"""Download the official Stockfish release for this platform into bin/stockfish/.

Usage: python scripts/setup_stockfish.py
Stockfish is GPL-3.0; the license is saved next to the binary as COPYING.txt.
"""

from __future__ import annotations

import io
import platform
import shutil
import stat
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "bin" / "stockfish"
BASE = "https://github.com/official-stockfish/Stockfish/releases/latest/download/"
LICENSE_URL = "https://raw.githubusercontent.com/official-stockfish/Stockfish/master/Copying.txt"


def asset_name() -> str:
    system, machine = platform.system(), platform.machine().lower()
    if system == "Darwin":
        return "stockfish-macos-m1-apple-silicon.tar" if machine in {"arm64", "aarch64"} else "stockfish-macos-x86-64-avx2.tar"
    if system == "Windows":
        return "stockfish-windows-x86-64-avx2.zip"
    if machine in {"arm64", "aarch64"}:
        return "stockfish-android-armv8.tar"
    return "stockfish-ubuntu-x86-64-avx2.tar"


def main() -> int:
    if shutil.which("stockfish"):
        print(f"stockfish already on PATH: {shutil.which('stockfish')}")
    name = asset_name()
    print(f"downloading {BASE}{name}")
    data = urllib.request.urlopen(BASE + name, timeout=120).read()
    DEST.mkdir(parents=True, exist_ok=True)
    target = DEST / ("stockfish.exe" if name.endswith(".zip") else "stockfish")
    if name.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            member = next(m for m in zf.namelist() if m.lower().endswith(".exe") and "stockfish" in m.lower())
            target.write_bytes(zf.read(member))
    else:
        with tarfile.open(fileobj=io.BytesIO(data)) as tf:
            member = next(m for m in tf.getmembers() if m.isfile() and Path(m.name).name.startswith("stockfish-"))
            target.write_bytes(tf.extractfile(member).read())  # type: ignore[union-attr]
        target.chmod(target.stat().st_mode | stat.S_IEXEC)
    try:
        (DEST / "COPYING.txt").write_bytes(urllib.request.urlopen(LICENSE_URL, timeout=60).read())
    except OSError:
        pass
    print(f"installed {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
