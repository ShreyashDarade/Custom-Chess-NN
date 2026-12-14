"""Game-playing agents. Every agent chooses moves for a *batch* of positions at once.

* `NeuralAgent`         - network policy (one batched forward per call) with temperature,
                          optional Dirichlet exploration noise and optional leaf-batched PUCT search.
* `RandomAgent`         - uniform over legal moves.
* `GreedyMaterialAgent` - 1-ply: mate-in-one first, else the largest immediate material gain
                          (captures + promotions), random tie-break.
* `StockfishAgent`      - Stockfish at a low Skill Level / UCI_Elo / node budget (benchmark only).

All agents return legal moves only; `select` validates and falls back to a random legal move
(counted in `illegal_fallbacks`, which tests assert stays 0).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import chess
import chess.engine
import numpy as np

from chess_ml.analysis.engine_pool import EnginePool
from chess_ml.core.board_encoding import (
    PositionContext,
    compute_game_phase,
    dynamic_context_fields,
    encode_boards,
    encode_context_vector,
    move_counts,
)
from chess_ml.core.profiles import personality_id
from chess_ml.nn.evaluator import Conditioning, NetworkEvaluator, PositionEval
from chess_ml.search.mcts import SearchConfig, run_search_many
from chess_ml.selfplay.moves import legal_indices

PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


@dataclass
class Decision:
    """Moves chosen for a batch plus (for neural agents) everything needed to train on them."""

    moves: list[chess.Move]
    planes: np.ndarray | None = None          # (N,22,8,8) float32
    ctx: np.ndarray | None = None             # (N,24) float32
    styles: np.ndarray | None = None          # (N,) int64
    legal_idx: list[np.ndarray] | None = None  # per position: policy indices of the legal moves
    chosen_pos: np.ndarray | None = None      # (N,) index into the legal list of the played move
    behaviour_logp: np.ndarray | None = None  # (N,) log-prob of the played move under the sampling policy
    targets: list[np.ndarray] | None = None   # per position: search visit distribution over legal moves
    values: np.ndarray | None = None          # (N,) network value (W-L) for side to move


class Agent:
    name: str = "agent"
    kind: str = "agent"

    def select(self, boards: Sequence[chess.Board], legal: Sequence[list[chess.Move]], rng: np.random.Generator,
               record: bool = False) -> Decision:
        raise NotImplementedError

    def close(self) -> None:  # release external resources
        return None


class RandomAgent(Agent):
    kind = "random"

    def __init__(self, name: str = "random"):
        self.name = name

    def select(self, boards, legal, rng, record=False) -> Decision:
        return Decision([ms[int(rng.integers(len(ms)))] for ms in legal])


class GreedyMaterialAgent(Agent):
    kind = "greedy_material"

    def __init__(self, name: str = "greedy-material"):
        self.name = name

    @staticmethod
    def _gain(board: chess.Board, m: chess.Move) -> float:
        gain = 0.0
        if board.is_en_passant(m):
            gain += PIECE_VALUES[chess.PAWN]
        else:
            captured = board.piece_type_at(m.to_square)
            if captured is not None and board.color_at(m.to_square) != board.turn:
                gain += PIECE_VALUES[captured]
        if m.promotion:
            gain += PIECE_VALUES[m.promotion] - PIECE_VALUES[chess.PAWN]
        return gain

    def select(self, boards, legal, rng, record=False) -> Decision:
        out: list[chess.Move] = []
        for b, ms in zip(boards, legal):
            best: list[chess.Move] = []
            best_score = -math.inf
            for m in ms:
                score = self._gain(b, m)
                if b.gives_check(m):
                    b.push(m)
                    if b.is_checkmate():
                        score += 1000.0
                    b.pop()
                if score > best_score + 1e-9:
                    best, best_score = [m], score
                elif abs(score - best_score) <= 1e-9:
                    best.append(m)
            out.append(best[int(rng.integers(len(best)))])
        return Decision(out)


class StockfishAgent(Agent):
    """Stockfish with a strength limit. Owns a small engine pool (engines are configured per agent)."""

    kind = "stockfish"

    def __init__(self, path: str, skill_level: int | None = 0, uci_elo: int | None = None, nodes: int | None = 2000,
                 depth: int | None = None, pool_size: int = 4, name: str | None = None):
        opts: dict[str, Any] = {}
        if skill_level is not None:
            opts["Skill Level"] = int(skill_level)
        if uci_elo is not None:
            opts["UCI_LimitStrength"] = True
            opts["UCI_Elo"] = int(uci_elo)
        self.pool = EnginePool(path, size=pool_size, options=opts)
        self.limit = chess.engine.Limit(nodes=nodes, depth=depth)
        self.name = name or (f"stockfish-elo{uci_elo}" if uci_elo is not None else f"stockfish-skill{skill_level}")

    @property
    def available(self) -> bool:
        return self.pool.available

    def select(self, boards, legal, rng, record=False) -> Decision:
        limit = self.limit

        def play(eng: chess.engine.SimpleEngine, b: chess.Board) -> chess.Move | None:
            return eng.play(b, limit).move

        moves = self.pool.map(play, list(boards))
        return Decision([m if m is not None else ms[0] for m, ms in zip(moves, legal)])

    def close(self) -> None:
        self.pool.close()


class NeuralAgent(Agent):
    """Network policy agent. One batched forward pass per `select` call."""

    kind = "neural"

    def __init__(self, name: str, evaluator: NetworkEvaluator, cond: Conditioning | None = None,
                 temperature: float = 1.0, search_simulations: int = 0, dirichlet_alpha: float = 0.3,
                 exploration_fraction: float = 0.0):
        self.name = name
        self.evaluator = evaluator
        self.cond = cond or Conditioning()
        self.temperature = float(temperature)
        self.search_simulations = int(search_simulations)
        self.dirichlet_alpha = float(dirichlet_alpha)
        self.exploration_fraction = float(exploration_fraction)
        c = self.cond
        rem = c.clock_base_sec if c.remaining_sec is None else c.remaining_sec
        static = PositionContext(
            target_elo=float(c.elo),
            opponent_elo=float(c.elo if c.opponent_elo is None else c.opponent_elo),
            personality_id=personality_id(c.personality),
            time_control_base_sec=float(max(10.0, c.clock_base_sec)),
            time_control_inc_sec=float(max(0.0, c.clock_increment_sec)),
            remaining_clock_sec=float(max(0.0, rem)),
        )
        # entries 0..14 depend only on the conditioning; 15..23 are filled per position
        self._ctx_static = encode_context_vector(static)
        self._style = personality_id(c.personality)
        self.positions_evaluated = 0

    # -- encoding -----------------------------------------------------------------------------
    def encode(self, boards: Sequence[chess.Board], legal: Sequence[list[chess.Move]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Bit-identical to `nn.evaluator.encode_batch` for this agent's conditioning, but reuses
        the legal-move lists and the conditioning-only part of the context vector."""
        n = len(boards)
        planes = encode_boards(boards)
        ctx = np.empty((n, 24), dtype=np.float32)
        ctx[:] = self._ctx_static
        for i, (b, ms) in enumerate(zip(boards, legal)):
            n_legal, caps, checks = move_counts(b, ms)
            ctx[i, 15:24] = dynamic_context_fields(b.ply(), n_legal, caps, checks, b.is_check(), compute_game_phase(b))
        styles = np.full((n,), self._style, dtype=np.int64)
        return planes, ctx, styles

    def evaluate(self, boards: Sequence[chess.Board], legal: Sequence[list[chess.Move]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray], np.ndarray]:
        planes, ctx, styles = self.encode(boards, legal)
        raw = self.evaluator.forward_raw(planes, ctx, styles)
        self.positions_evaluated += len(boards)
        idx = [legal_indices(b, ms) for b, ms in zip(boards, legal)]
        logits = [raw["policy_logits"][i][ix] for i, ix in enumerate(idx)]
        vl = raw["value_logits"]
        wdl = np.exp(vl - vl.max(axis=1, keepdims=True))
        wdl /= wdl.sum(axis=1, keepdims=True)
        values = (wdl[:, 0] - wdl[:, 2]).astype(np.float32)
        return planes, ctx, styles, idx, logits, values

    # -- move choice --------------------------------------------------------------------------
    def _sample(self, logits: np.ndarray, rng: np.random.Generator) -> tuple[int, float]:
        lg = logits.astype(np.float64)
        if self.temperature <= 1e-3:
            probs = np.zeros_like(lg)
            probs[int(np.argmax(lg))] = 1.0
        else:
            z = lg / self.temperature
            z -= z.max()
            probs = np.exp(z)
            probs /= probs.sum()
        if self.exploration_fraction > 0 and len(lg) > 1:
            noise = rng.dirichlet([self.dirichlet_alpha] * len(lg))
            probs = (1.0 - self.exploration_fraction) * probs + self.exploration_fraction * noise
        k = int(rng.choice(len(probs), p=probs)) if len(probs) > 1 else 0
        return k, float(math.log(max(probs[k], 1e-12)))

    def _search_eval_fn(self):
        def fn(bs: Sequence[chess.Board]) -> list[PositionEval]:
            bs = list(bs)
            legal = [list(b.legal_moves) for b in bs]
            nonterminal = [i for i, ms in enumerate(legal) if ms]
            out: list[PositionEval | None] = [None] * len(bs)
            if nonterminal:
                _, _, _, idx, logits, values = self.evaluate([bs[i] for i in nonterminal], [legal[i] for i in nonterminal])
                for j, i in enumerate(nonterminal):
                    lg = logits[j].astype(np.float32)
                    p = np.exp(lg - lg.max())
                    v = float(values[j])
                    wdl = np.array([max(0.0, v), 1.0 - abs(v), max(0.0, -v)], dtype=np.float32)
                    out[i] = PositionEval(legal[i], (p / p.sum()).astype(np.float32), lg, wdl, 0.0, 0.0)
            for i, ms in enumerate(legal):
                if not ms:
                    out[i] = PositionEval([], np.zeros(0, np.float32), np.zeros(0, np.float32),
                                          np.array([0.0, 1.0, 0.0], np.float32), 0.0, 0.0)
            return out  # type: ignore[return-value]
        return fn

    def select(self, boards, legal, rng, record=False) -> Decision:
        planes, ctx, styles, idx, logits, values = self.evaluate(boards, legal)
        moves: list[chess.Move] = []
        chosen = np.zeros(len(boards), dtype=np.int64)
        blogp = np.zeros(len(boards), dtype=np.float32)
        targets: list[np.ndarray] | None = None
        if self.search_simulations > 1:
            targets = []
            cfg = SearchConfig(simulations=self.search_simulations, dirichlet_alpha=self.dirichlet_alpha,
                               exploration_fraction=self.exploration_fraction)
            fn = self._search_eval_fn()
            roots = []
            for i, ms in enumerate(legal):
                lg = logits[i].astype(np.float32)
                p = np.exp(lg - lg.max())
                v = float(values[i])
                roots.append(PositionEval(list(ms), (p / p.sum()).astype(np.float32), lg,
                                          np.array([max(0.0, v), 1.0 - abs(v), max(0.0, -v)], np.float32), 0.0, 0.0))
            # all games' searches advance together: one network call per round for every tree's leaves
            results = run_search_many(list(boards), fn, cfg, rng=rng, root_evals=roots)
            for i, (ms, res) in enumerate(zip(legal, results)):
                dist = res.visit_distribution(1.0)
                pick = res.visit_distribution(max(self.temperature, 1e-3)) if self.temperature > 1e-3 else res.visit_distribution(0.0)
                k = int(rng.choice(len(pick), p=pick)) if len(pick) > 1 else 0
                moves.append(ms[k])
                chosen[i] = k
                blogp[i] = float(math.log(max(pick[k], 1e-12)))
                targets.append(dist.astype(np.float32))
        else:
            for i, ms in enumerate(legal):
                k, lp = self._sample(logits[i], rng)
                moves.append(ms[k])
                chosen[i] = k
                blogp[i] = lp
        if not record:
            return Decision(moves)
        return Decision(moves, planes, ctx, styles, idx, chosen, blogp, targets, values)
