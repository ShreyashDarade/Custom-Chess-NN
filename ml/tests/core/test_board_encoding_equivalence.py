"""The optimised bitboard encoders must be bit-identical to the original per-square implementation."""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path

import chess
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import _reference_encoding as ref  # noqa: E402

from chess_ml.core import board_encoding as fast  # noqa: E402

SPECIAL_FENS = [
    "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
    "r3k2r/8/8/8/8/8/8/R3K2R b Kq - 7 30",
    "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2",                       # en passant available
    "4k3/1P6/8/8/8/8/6p1/4K3 w - - 0 1",                         # promotions both sides
    "4k3/8/8/8/8/8/4r3/R3K2R w KQ - 0 1",                        # in check, castling blocked
    "3k4/8/8/8/8/8/3B4/3RK3 w - - 0 1",                          # discovered-check geometry
    "8/8/8/2k5/3Pp3/8/8/4KB2 b - d3 0 1",                        # ep capture that gives check
    "r1bqkb1r/pppp1Qpp/2n2n2/4p3/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4",  # checkmated
    "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",                            # stalemate
    "8/8/8/8/8/8/8/K6k w - - 99 120",
]


def _random_positions(n: int, seed: int) -> list[chess.Board]:
    rng = random.Random(seed)
    out: list[chess.Board] = []
    while len(out) < n:
        b = chess.Board()
        while not b.is_game_over() and b.ply() < 300 and len(out) < n:
            moves = list(b.legal_moves)
            # bias towards captures/checks/promotions so special cases are well covered
            special = [m for m in moves if b.is_capture(m) or m.promotion or b.is_castling(m)]
            b.push(rng.choice(special) if special and rng.random() < 0.35 else rng.choice(moves))
            out.append(b.copy(stack=True))
    return out


@pytest.fixture(scope="module")
def positions() -> list[chess.Board]:
    boards = _random_positions(3500, seed=7)
    boards += [chess.Board(f) for f in SPECIAL_FENS]
    # positions with repetitions in their history
    b = chess.Board()
    for uci in ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8", "e2e4"]:
        b.push_uci(uci)
        boards.append(b.copy(stack=True))
    return boards


def test_encode_board_bit_identical(positions):
    assert len(positions) >= 3000
    for b in positions:
        a = ref.encode_board(b)
        f = fast.encode_board(b)
        assert a.dtype == f.dtype and a.shape == f.shape
        assert a.tobytes() == f.tobytes(), b.fen()


def test_encode_boards_batch_matches_single(positions):
    batch = fast.encode_boards(positions[:700])
    stacked = np.stack([ref.encode_board(b) for b in positions[:700]])
    assert batch.tobytes() == stacked.tobytes()
    assert fast.encode_boards([]).shape == (0, 22, 8, 8)


@pytest.mark.parametrize("personality", ["balanced_tournament", "aggressive_attacker", 3])
def test_context_bit_identical(positions, personality):
    for i, b in enumerate(positions):
        if i % 3:  # a third of the positions per personality keeps the test quick
            continue
        kw = dict(target_elo=1000.0 + (i % 13) * 100.0, opponent_elo=1500.0, personality=personality,
                  time_control_base_sec=180.0, time_control_inc_sec=2.0, remaining_clock_sec=25.0 + i % 50)
        a = ref.encode_context_vector(ref.build_context_from_board(b, **kw))
        f = fast.encode_context_vector(fast.build_context_from_board(b, **kw))
        assert a.tobytes() == f.tobytes(), b.fen()


def test_move_counts_match_python_chess(positions):
    for b in positions:
        legal = list(b.legal_moves)
        expect = (len(legal), sum(b.is_capture(m) for m in legal), sum(b.gives_check(m) for m in legal))
        assert fast.move_counts(b, legal) == expect, b.fen()
        assert fast.move_counts(b) == expect


def test_encoder_is_much_faster(positions):
    sample = positions[:600]

    def bench(fn) -> float:
        best = float("inf")
        for _ in range(3):
            t = time.perf_counter()
            for b in sample:
                fn(b)
            best = min(best, time.perf_counter() - t)
        return best

    t_ref = bench(ref.encode_board)
    t_batch = min(
        (lambda t0: (fast.encode_boards(sample[:300]), fast.encode_boards(sample[300:]), time.perf_counter() - t0)[-1])(time.perf_counter())
        for _ in range(3)
    )
    # conservative bound so the test is robust on a loaded CI machine; measured ~10-20x
    assert t_ref / t_batch > 5.0
