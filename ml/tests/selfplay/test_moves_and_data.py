from __future__ import annotations

import random

import chess
import numpy as np

from chess_ml.core.board_encoding import encode_board
from chess_ml.core.move_encoding import move_to_index
from chess_ml.selfplay.human_data import board_from_planes
from chess_ml.selfplay.moves import index_of, legal_indices
from chess_ml.selfplay.openings import CURATED_OPENINGS, OpeningBook, apply_line

from trackb_testutils import DATA_DIR, requires_data


def _positions(n: int, seed: int = 3) -> list[chess.Board]:
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        b = chess.Board()
        while not b.is_game_over() and len(out) < n and b.ply() < 200:
            ms = list(b.legal_moves)
            promo = [m for m in ms if m.promotion]
            b.push(rng.choice(promo) if promo and rng.random() < 0.7 else rng.choice(ms))
            out.append(b.copy(stack=False))
    return out


def test_fast_index_matches_codec():
    for b in _positions(1500):
        ms = list(b.legal_moves)
        expect = [move_to_index(m, b.turn) for m in ms]
        assert legal_indices(b, ms).tolist() == expect
        for m in ms[:3]:
            assert index_of(b, m) == move_to_index(m, b.turn)


def test_board_from_planes_roundtrip():
    """Rebuilt oriented board encodes to the same planes (except the history-only repetition flag)
    and has the same legal policy indices as the original position."""
    for b in _positions(400, seed=11):
        planes = encode_board(b)
        rb = board_from_planes(planes)
        p2 = encode_board(rb)
        keep = [c for c in range(22) if c != 12]
        assert np.array_equal(planes[keep], p2[keep]), b.fen()
        orig = sorted(legal_indices(b, list(b.legal_moves)).tolist())
        rebuilt = sorted(legal_indices(rb, list(rb.legal_moves)).tolist())
        assert orig == rebuilt, b.fen()


@requires_data
def test_opening_book_lines_are_legal():
    book = OpeningBook.load(DATA_DIR / "processed" / "opening_tree.json")
    assert book.available
    rng = np.random.default_rng(0)
    lines = book.suite(40, rng, max_plies=8)
    assert len(lines) == 40 and len({tuple(x) for x in lines}) > 10
    for line in lines:
        b = chess.Board()
        for u in line:
            m = chess.Move.from_uci(u)
            assert m in b.legal_moves
            b.push(m)
    for line in CURATED_OPENINGS:
        assert apply_line(chess.Board(), list(line)).ply() == len(line)
    empty = OpeningBook.load(None)
    assert not empty.available and empty.sample_line(rng)  # curated fallback
