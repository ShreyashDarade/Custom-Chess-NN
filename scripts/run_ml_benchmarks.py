#!/usr/bin/env python
"""Run the ML inference benchmarks and update docs/BENCHMARKS.md (Inference section).

Usage: python scripts/run_ml_benchmarks.py [--quick] [--model-id ID] [--no-docs] [--clients N]
(equivalent to `chess-ml benchmark ...`).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml" / "src"))

from chess_ml.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(["benchmark", *sys.argv[1:]]))
