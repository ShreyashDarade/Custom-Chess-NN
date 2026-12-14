"""Neural PUCT search (AlphaZero-style) with leaf batching + virtual loss.

The network is the only evaluator: priors come from the human-conditioned policy head and leaf
values from the WDL head. Leaves are gathered `leaf_batch` at a time (virtual loss keeps the
selections diverse) so one batched forward pass serves many simulations, which is what makes
search affordable on CPU / Apple MPS.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import chess
import numpy as np

from chess_ml.nn.evaluator import Conditioning, NetworkEvaluator, PositionEval

# (boards) -> evals ; lets callers plug in a cached/batched backend instead of a raw NetworkEvaluator
BatchEvalFn = Callable[[Sequence[chess.Board]], list[PositionEval]]


@dataclass
class SearchConfig:
    simulations: int = 0               # 0/1 = no search, policy only
    c_puct: float = 1.5
    leaf_batch: int = 8
    dirichlet_alpha: float = 0.3
    exploration_fraction: float = 0.0  # >0 adds Dirichlet noise at the root (self-play exploration)
    virtual_loss: float = 1.0
    fpu_reduction: float = 0.25        # unvisited child value = parent value - fpu_reduction (Leela-style FPU)
    detect_mates: bool = True          # mark mate-in-one children as proven wins at expansion (MCTS-solver lite)
    mate_detect_depth: int = 1         # ...only for nodes at this depth or shallower (root = 0): the root's own
                                       # mates and the opponent's replies; deeper leaves are found by visiting


@dataclass
class _Node:
    prior: float
    visits: int = 0
    value_sum: float = 0.0             # from the perspective of the player who moved INTO this node
    virtual: int = 0
    children: dict[chess.Move, "_Node"] = field(default_factory=dict)
    expanded: bool = False
    terminal_value: float | None = None

    def q(self, vloss: float) -> float:
        n = self.visits + self.virtual
        if n == 0:
            return 0.0
        return (self.value_sum - vloss * self.virtual) / n


@dataclass
class SearchResult:
    moves: list[chess.Move]
    visits: np.ndarray        # int visits per move (aligned with moves)
    q_values: np.ndarray      # mean value per move from the root player's perspective, [-1,1]
    priors: np.ndarray        # network priors (after root noise if any)
    root_eval: PositionEval
    simulations: int

    def visit_distribution(self, temperature: float = 1.0) -> np.ndarray:
        v = self.visits.astype(np.float64)
        if v.sum() <= 0:
            return self.priors.astype(np.float64) / max(1e-12, float(self.priors.sum()))
        if temperature <= 1e-3:
            out = np.zeros_like(v)
            out[int(np.argmax(v))] = 1.0
            return out
        v = v ** (1.0 / temperature)
        return v / v.sum()


def _terminal_value(board: chess.Board) -> float | None:
    """Value for the side to move if the game is over, else None.

    Draws by repetition / fifty moves use the positions that actually occurred (``is_repetition(3)``,
    ``halfmove_clock``). ``outcome(claim_draw=True)`` would also try every legal move to see whether a draw
    *could be claimed after it*, which costs ~35 board pushes per leaf and dominated search time."""
    outcome = board.outcome(claim_draw=False)
    if outcome is not None:
        if outcome.winner is None:
            return 0.0
        return 1.0 if outcome.winner == board.turn else -1.0
    if board.halfmove_clock >= 100 or (board.halfmove_clock >= 4 and board.is_repetition(3)):
        return 0.0
    return None


def _expand(node: _Node, board: chess.Board, moves: Sequence[chess.Move], priors: Sequence[float], detect_mates: bool) -> None:
    for m, p in zip(moves, priors):
        child = _Node(prior=float(p))
        if detect_mates and board.gives_check(m):
            board.push(m)
            if board.is_checkmate():
                child.terminal_value = -1.0  # side to move in the child is mated
            board.pop()
        node.children[m] = child
    node.expanded = True


def _select_child(node: _Node, config: SearchConfig) -> chess.Move:
    # Proven win: a child where the opponent is already mated.
    for mv, ch in node.children.items():
        if ch.terminal_value == -1.0:
            return mv
    vloss = config.virtual_loss
    n_parent = node.visits + node.virtual
    sqrt_n = math.sqrt(max(1, n_parent))
    # node.value_sum is from the perspective of the player who moved INTO node, so the side
    # choosing a child here sees the parent value as -node.q.
    fpu = (-node.q(vloss) if n_parent > 0 else 0.0) - config.fpu_reduction
    best_mv, best_score = None, -1e18
    for mv, ch in node.children.items():
        if ch.visits + ch.virtual > 0:
            q = ch.q(vloss)
        elif ch.terminal_value is not None:
            q = -ch.terminal_value
        else:
            q = fpu
        score = q + config.c_puct * ch.prior * sqrt_n / (1 + ch.visits + ch.virtual)
        if score > best_score:
            best_mv, best_score = mv, score
    assert best_mv is not None
    return best_mv


class _Tree:
    """One search tree. ``gather`` selects up to ``n`` leaves (with virtual loss); ``backup`` applies their
    evaluations. Splitting the two lets many trees share one batched network call (``run_search_many``)."""

    def __init__(self, board: chess.Board, root_eval: PositionEval, config: SearchConfig, rng: np.random.Generator):
        self.board, self.config, self.root_eval = board, config, root_eval
        self.moves = root_eval.moves
        priors = root_eval.priors.astype(np.float64).copy()
        if config.exploration_fraction > 0 and len(self.moves) > 1:
            noise = rng.dirichlet([config.dirichlet_alpha] * len(self.moves))
            priors = (1 - config.exploration_fraction) * priors + config.exploration_fraction * noise
        self.priors = priors
        self.root = _Node(prior=1.0)
        _expand(self.root, board, self.moves, priors, config.detect_mates and config.mate_detect_depth >= 0)
        # Seed the root with the network value so FPU has a reference before the first backup.
        self.root.visits, self.root.value_sum = 1, -root_eval.value
        self.sims_done = 0
        self.target = config.simulations if (config.simulations > 1 and len(self.moves) > 1) else 0

    @property
    def done(self) -> bool:
        return self.sims_done >= self.target

    def gather(self) -> list[tuple[list[_Node], chess.Board, _Node]]:
        batch_n = min(self.config.leaf_batch, self.target - self.sims_done)
        pending: list[tuple[list[_Node], chess.Board, _Node]] = []
        for _ in range(batch_n):
            node, path, sim = self.root, [self.root], self.board.copy(stack=True)
            while node.expanded and node.children and node.terminal_value is None:
                best_mv = _select_child(node, self.config)
                sim.push(best_mv)
                node = node.children[best_mv]
                path.append(node)
            for n in path:
                n.virtual += 1
            if node.terminal_value is None and not node.expanded:
                tv = _terminal_value(sim)
                if tv is not None:
                    node.terminal_value = tv
            pending.append((path, sim, node))
        return pending

    @staticmethod
    def needs_eval(pending) -> list[int]:
        return [i for i, (_, _, leaf) in enumerate(pending) if leaf.terminal_value is None and not leaf.expanded]

    def backup(self, pending, evals: dict[int, PositionEval]) -> None:
        for i, (path, sim, leaf) in enumerate(pending):
            if leaf.terminal_value is not None:
                v_leaf = leaf.terminal_value          # side to move at leaf
            elif i in evals:
                ev = evals[i]
                if not leaf.expanded:
                    depth = len(path) - 1
                    _expand(leaf, sim, ev.moves, ev.priors,
                            self.config.detect_mates and depth <= self.config.mate_detect_depth)
                v_leaf = ev.value
            else:  # same leaf selected twice in one batch; value from its current estimate
                v_leaf = -leaf.q(0.0)
            # leaf value is for the side to move at the leaf; the node's value_sum is stored from
            # the perspective of the player who moved into it, i.e. the opposite side.
            v = -v_leaf
            for n in reversed(path):
                n.virtual -= 1
                n.visits += 1
                n.value_sum += v
                v = -v
        self.sims_done += len(pending)

    def result(self) -> SearchResult:
        visits = np.array([self.root.children[m].visits for m in self.moves], dtype=np.int64)
        qs = np.array([self.root.children[m].q(0.0) for m in self.moves], dtype=np.float32)
        return SearchResult(self.moves, visits, qs, self.priors.astype(np.float32), self.root_eval, self.sims_done)


def run_search(
    board: chess.Board,
    eval_fn: BatchEvalFn,
    config: SearchConfig,
    rng: np.random.Generator | None = None,
    root_eval: PositionEval | None = None,
) -> SearchResult:
    rng = rng or np.random.default_rng()
    root_eval = root_eval or eval_fn([board])[0]
    tree = _Tree(board, root_eval, config, rng)
    while not tree.done:
        pending = tree.gather()
        idx = _Tree.needs_eval(pending)
        evals: dict[int, PositionEval] = {}
        if idx:
            res = eval_fn([pending[i][1] for i in idx])
            evals = dict(zip(idx, res))
        tree.backup(pending, evals)
    return tree.result()


def run_search_many(
    boards: Sequence[chess.Board],
    eval_fn: BatchEvalFn,
    config: SearchConfig,
    rng: np.random.Generator | None = None,
    root_evals: Sequence[PositionEval] | None = None,
) -> list[SearchResult]:
    """Search many positions in lockstep: every round gathers ``leaf_batch`` leaves from *each* unfinished tree
    and evaluates all of them in one ``eval_fn`` call. Same algorithm per tree as ``run_search``; the network
    sees batches of up to ``len(boards) * leaf_batch`` positions, which is what makes self-play search
    affordable (one forward pass per round instead of one per tree)."""
    rng = rng or np.random.default_rng()
    boards = list(boards)
    root_evals = list(root_evals) if root_evals is not None else eval_fn(boards)
    trees = [_Tree(b, ev, config, rng) for b, ev in zip(boards, root_evals)]
    while True:
        active = [t for t in trees if not t.done]
        if not active:
            break
        gathered = [(t, t.gather()) for t in active]
        flat: list[chess.Board] = []
        owners: list[tuple[int, int]] = []
        for ti, (_t, pending) in enumerate(gathered):
            for i in _Tree.needs_eval(pending):
                flat.append(pending[i][1])
                owners.append((ti, i))
        results = eval_fn(flat) if flat else []
        per_tree: list[dict[int, PositionEval]] = [{} for _ in gathered]
        for (ti, i), ev in zip(owners, results):
            per_tree[ti][i] = ev
        for (t, pending), evals in zip(gathered, per_tree):
            t.backup(pending, evals)
    return [t.result() for t in trees]


def evaluator_fn(evaluator: NetworkEvaluator, cond: Conditioning) -> BatchEvalFn:
    """Adapter: a NetworkEvaluator with fixed conditioning -> BatchEvalFn."""
    return lambda boards: evaluator.evaluate(list(boards), cond)
