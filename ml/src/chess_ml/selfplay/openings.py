"""Opening variation for self-play, tournaments, benchmarks and gating.

Lines are drawn from the human opening tree (`data/processed/opening_tree.json`: FEN-4-fields ->
{eco, opening, moves:[{uci, games, ...}]}) by a random walk weighted by popularity, so evaluation
games start from realistic, varied positions. When the tree is missing, a curated suite of
balanced mainline openings is used instead.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import chess
import numpy as np

# Balanced, well-known starting lines (UCI). Used as fallback and as a deterministic suite.
CURATED_OPENINGS: tuple[tuple[str, ...], ...] = (
    ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5"),            # Ruy Lopez
    ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4"),            # Italian
    ("e2e4", "c7c5", "g1f3", "d7d6", "d2d4"),            # Sicilian Open
    ("e2e4", "c7c5", "b1c3", "b8c6"),                    # Closed Sicilian
    ("e2e4", "e7e6", "d2d4", "d7d5"),                    # French
    ("e2e4", "c7c6", "d2d4", "d7d5"),                    # Caro-Kann
    ("e2e4", "d7d5", "e4d5", "d8d5"),                    # Scandinavian
    ("e2e4", "g8f6", "e4e5", "f6d5"),                    # Alekhine
    ("e2e4", "d7d6", "d2d4", "g8f6"),                    # Pirc
    ("d2d4", "d7d5", "c2c4", "e7e6"),                    # QGD
    ("d2d4", "d7d5", "c2c4", "c7c6"),                    # Slav
    ("d2d4", "d7d5", "c2c4", "d5c4"),                    # QGA
    ("d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7"),    # King's Indian
    ("d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4"),    # Nimzo-Indian
    ("d2d4", "g8f6", "c2c4", "e7e6", "g1f3", "b7b6"),    # Queen's Indian
    ("d2d4", "f7f5"),                                    # Dutch
    ("d2d4", "d7d5", "c1f4"),                            # London
    ("c2c4", "e7e5", "b1c3"),                            # English
    ("c2c4", "g8f6", "g1f3", "c7c5"),                    # Symmetrical English
    ("g1f3", "d7d5", "g2g3"),                            # Reti / KIA
    ("e2e4", "e7e5", "f2f4"),                            # King's Gambit
    ("e2e4", "e7e5", "g1f3", "g8f6"),                    # Petrov
    ("d2d4", "g8f6", "c2c4", "c7c5", "d4d5"),            # Benoni
    ("e2e4", "c7c5", "c2c3"),                            # Alapin
)


def _key(board: chess.Board) -> str:
    return " ".join(board.fen().split()[:4])


@dataclass
class OpeningBook:
    tree: dict[str, dict]
    min_games: int = 2

    @classmethod
    def load(cls, path: str | Path | None, min_games: int = 2) -> "OpeningBook":
        tree: dict[str, dict] = {}
        if path is not None and Path(path).is_file():
            try:
                tree = json.loads(Path(path).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                tree = {}
        return cls(tree=tree, min_games=min_games)

    @property
    def available(self) -> bool:
        return bool(self.tree)

    def sample_line(self, rng: np.random.Generator, max_plies: int = 8, min_plies: int = 2) -> list[str]:
        """Popularity-weighted random walk through the human opening tree (UCI moves)."""
        if not self.tree:
            line = list(CURATED_OPENINGS[int(rng.integers(len(CURATED_OPENINGS)))])
            return line[:max_plies]
        target = int(rng.integers(min_plies, max_plies + 1)) if max_plies > min_plies else max_plies
        board = chess.Board()
        line: list[str] = []
        while len(line) < target:
            node = self.tree.get(_key(board))
            if not node:
                break
            cands = [m for m in node.get("moves", []) if int(m.get("games", 0)) >= self.min_games]
            if not cands:
                break
            w = np.asarray([float(m["games"]) for m in cands], dtype=np.float64)
            pick = cands[int(rng.choice(len(cands), p=w / w.sum()))]
            try:
                mv = chess.Move.from_uci(pick["uci"])
            except ValueError:
                break
            if mv not in board.legal_moves:
                break
            board.push(mv)
            line.append(pick["uci"])
        return line

    def suite(self, n: int, rng: np.random.Generator, max_plies: int = 8, min_plies: int = 2) -> list[list[str]]:
        """`n` opening lines, distinct where possible (each line is later played with both colours)."""
        out: list[list[str]] = []
        seen: set[tuple[str, ...]] = set()
        attempts = 0
        while len(out) < n and attempts < n * 20:
            attempts += 1
            line = self.sample_line(rng, max_plies=max_plies, min_plies=min_plies)
            key = tuple(line)
            if key in seen and attempts < n * 10:
                continue
            seen.add(key)
            out.append(line)
        while len(out) < n:
            out.append(list(CURATED_OPENINGS[len(out) % len(CURATED_OPENINGS)]))
        return out


def apply_line(board: chess.Board, line: list[str]) -> chess.Board:
    """Push a UCI line, stopping at the first illegal move or when the game ends."""
    for uci in line:
        try:
            mv = chess.Move.from_uci(uci)
        except ValueError:
            break
        if mv not in board.legal_moves:
            break
        board.push(mv)
        if board.is_game_over():
            break
    return board
