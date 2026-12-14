import type { AnalysedMove } from "@/api/types";
import { fmtPct } from "@/lib/format";
import { evalText, moveNumberLabel } from "./analysisTransforms";
import { ClassBadge } from "./ClassBadge";

/** Detail card for the selected analysed move. */
export function MoveDetail({ move, startFen }: { move: AnalysedMove | undefined; startFen: string }) {
  if (!move) {
    return <p className="an-detail__empty">Select a move to see how it was judged.</p>;
  }
  const playedBest = move.best_move_uci === move.uci;
  return (
    <div className="an-detail">
      <div className="an-detail__head">
        <span className="an-detail__move mono">
          {moveNumberLabel(move.ply, startFen)} {move.san}
        </span>
        <ClassBadge cls={move.classification} />
      </div>
      <dl className="kv">
        <dt>Eval before → after</dt>
        <dd className="mono">
          {evalText(move.cp_before)} → {evalText(move.cp_after)}
        </dd>
        <dt>Centipawn loss</dt>
        <dd>{move.classification === "book" ? "—" : Math.round(move.cp_loss)}</dd>
        <dt>Engine best</dt>
        <dd className="mono">{playedBest ? `${move.best_move_san || move.san} (played)` : move.best_move_san || "—"}</dd>
        <dt>Human probability</dt>
        <dd>{move.human_probability === null ? "—" : fmtPct(move.human_probability, 1)}</dd>
        <dt>Human rank</dt>
        <dd>{move.human_rank === null ? "—" : `#${move.human_rank} most likely`}</dd>
      </dl>
    </div>
  );
}
