import chess
import numpy as np

from chess_ml.inference.move_selector import TierPolicy, shape_distribution
from chess_ml.inference.tactical_guard import MATE, move_safety_scores, qsearch, unsafe_mask


def _scores(fen: str) -> dict[str, float]:
    b = chess.Board(fen)
    moves = list(b.legal_moves)
    return {m.uci(): s for m, s in zip(moves, move_safety_scores(b, moves))}


def test_qsearch_sees_hanging_piece():
    # white to move, black queen on d5 attacked by the e4 pawn and undefended
    b = chess.Board("4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1")
    assert qsearch(b, -MATE, MATE, 6) >= 1.0  # stand-pat is -8; exd5 wins the queen -> +1


def test_moving_an_attacked_piece_away_is_safe_and_leaving_it_is_not():
    # white bishop f4 attacked by the black queen f5, nothing defends it
    sc = _scores("4k3/8/8/5q2/5B2/8/PP6/4K3 w - - 0 1")
    unsafe = dict(zip(sc, unsafe_mask(list(sc.values()))))
    assert unsafe["a2a3"]          # ignores the threat: loses the bishop
    assert not unsafe["f4e3"]      # saves it
    assert not unsafe["f4d6"]


def test_allowing_mate_in_one_is_unsafe_and_giving_mate_is_best():
    # back-rank: white Ra1 can mate on a8
    sc = _scores("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
    assert sc["a1a8"] == MATE
    assert all(unsafe_mask(list(sc.values()))[i] for i, u in enumerate(sc) if u != "a1a8")
    # Scholar's mate set-up: ...Nf6?? allows Qxf7#, ...Qe7 defends
    sc = _scores("r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3")
    assert sc["g8f6"] == -MATE
    assert sc["d8e7"] > -MATE
    unsafe = dict(zip(sc, unsafe_mask(list(sc.values()))))
    assert unsafe["g8f6"] and not unsafe["d8e7"]


def test_quiet_position_marks_nothing_unsafe():
    sc = _scores(chess.STARTING_FEN)
    assert not any(unsafe_mask(list(sc.values())))


def test_shape_distribution_respects_allowed_mask():
    pol = TierPolicy("t", 1400, 0.6, 0, 0.9, 0.0, guard=1.0)
    prior = np.array([0.7, 0.2, 0.1])
    allowed = np.array([False, True, True])
    out = shape_distribution(prior, None, pol, allowed=allowed)
    assert out[0] == 0.0
    assert abs(out.sum() - 1.0) < 1e-9
    assert out[1] > out[2]


def test_coach_mode_never_suggests_a_move_that_allows_mate(engine):
    """Coach suggestions always run the blunder check and are deterministic (argmax), at every tier."""
    from chess_ml.inference.move_selector import MoveSelector, all_tier_ids

    sel = MoveSelector(engine)
    b = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3")
    for tid in all_tier_ids():
        picks = {sel.select(b, profile_id=tid, seed=s, coach=True).uci for s in (0, 0, 0)}
        assert len(picks) == 1, (tid, picks)
        mv = chess.Move.from_uci(picks.pop())
        after = b.copy()
        after.push(mv)
        assert not any(after.copy(stack=False).is_checkmate() or _mates(after, r) for r in after.legal_moves), (tid, mv)


def _mates(board: chess.Board, reply: chess.Move) -> bool:
    board.push(reply)
    mate = board.is_checkmate()
    board.pop()
    return mate
