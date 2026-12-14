from __future__ import annotations

import random
import shutil

import chess
import pytest
import torch

from chess_ml.config import Settings, get_settings
from chess_ml.inference.engine import InferenceEngine
from chess_ml.inference.model_registry import ModelRegistry

torch.set_num_threads(2)


@pytest.fixture(scope="session")
def real_model_record():
    """The service's current default model (the trained Track A model) — read-only."""
    reg = ModelRegistry(get_settings().models_dir)
    rec = reg.get(None)
    return rec, reg.resolve_path(rec)


@pytest.fixture(scope="session")
def inf_settings(tmp_path_factory):
    root = tmp_path_factory.mktemp("inf")
    s = Settings(artifacts_dir=root / "artifacts", device="cpu", batch_window_ms=3.0, max_batch_size=64,
                 inference_cache_size=4096)
    for d in (s.models_dir, s.jobs_dir, s.runs_dir, s.calibration_path.parent):
        d.mkdir(parents=True, exist_ok=True)
    return s


@pytest.fixture(scope="session")
def inf_registry(inf_settings, real_model_record):
    rec, path = real_model_record
    reg = ModelRegistry(inf_settings.models_dir)
    if rec.model_id not in {r.model_id for r in reg.list()}:
        reg.register(path, display_name=rec.display_name, copy=False, model_id=rec.model_id, make_default=True)
    return reg


@pytest.fixture(scope="session")
def engine(inf_settings, inf_registry):
    eng = InferenceEngine(inf_settings, inf_registry, use_batcher=True)
    yield eng
    eng.close()


def _random_playout(rng: random.Random, plies: int) -> chess.Board:
    b = chess.Board()
    for _ in range(plies):
        moves = list(b.legal_moves)
        if not moves:
            break
        b.push(rng.choice(moves))
    return b


@pytest.fixture(scope="session")
def diverse_positions() -> list[chess.Board]:
    """>= 300 diverse positions: human-game positions from the CC0 sample (opening..endgame), random
    playouts, and special positions (promotions, castling, en passant, checks, sparse endgames)."""
    from chess_ml.data.pgn_pipeline import PipelineConfig, iter_games

    out: list[chess.Board] = []
    path = get_settings().raw_dir / "lichess_cc0_human_sample.pgn"
    if path.exists():
        cfg = PipelineConfig(input_paths=[str(path)], output_dir="", max_games=60)
        for gi, rec in enumerate(iter_games(cfg.input_paths, cfg)):
            b = chess.Board()
            for i, u in enumerate(rec.ucis):
                b.push_uci(u)
                if (i + gi) % 11 == 0 and any(True for _ in b.legal_moves):
                    out.append(b.copy())
    rng = random.Random(7)
    while len(out) < 300:
        b = _random_playout(rng, rng.randint(1, 120))
        if any(True for _ in b.legal_moves):
            out.append(b)
    special = [
        "8/P7/8/8/8/8/k6K/8 w - - 0 1",                                 # promotion
        "8/8/8/8/8/K7/7p/7k b - - 0 1",                                  # black promotion
        "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",            # castling both sides
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",  # en passant
        "4k3/8/8/8/8/8/8/R3K3 w Q - 0 1",
        "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",                          # back-rank mate in one
        "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",  # scholar's mate
        "8/8/8/4k3/8/8/4K3/4R3 b - - 0 1",                                # in check-free sparse endgame
        "4k3/8/4PK2/8/8/8/8/8 b - - 0 1",                                 # king + pawn endgame
    ]
    for fen in special:
        b = chess.Board(fen)
        assert any(True for _ in b.legal_moves), fen
        out.append(b)
    return out[:300] + out[-len(special):]
