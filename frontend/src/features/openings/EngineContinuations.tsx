import type { KeyboardEvent } from "react";
import { useQuery } from "@tanstack/react-query";
import { Cpu } from "lucide-react";
import { analysisApi } from "@/api/endpoints";
import { qk } from "@/api/queryKeys";
import { useHealth } from "@/app/health";
import { EmptyState, ErrorState, LoadingState } from "@/components/ui";
import { fmtEval } from "@/lib/format";

const DEPTH = 14;
const LINES = 4;

/**
 * Shown when the human opening tree has no games for the position: Stockfish's best moves, each
 * clickable, so exploring the line never dead-ends.
 */
export function EngineContinuations({ fen, onPick }: { fen: string; onPick: (uci: string) => void }) {
  const { stockfishUp } = useHealth();
  const q = useQuery({
    queryKey: qk.positionAnalysis(`explorer:${fen}:${DEPTH}:${LINES}`),
    queryFn: () => analysisApi.position({ fen, depth: DEPTH, multipv: LINES }),
    enabled: stockfishUp,
    staleTime: 10 * 60_000,
    meta: { silent: true },
  });

  if (!stockfishUp)
    return (
      <EmptyState compact title="Out of book">
        No human games reached this position, and Stockfish is unavailable. You can keep playing moves on the board.
      </EmptyState>
    );
  if (q.isPending) return <LoadingState compact label="Out of book: asking Stockfish for continuations" />;
  if (q.isError) return <ErrorState compact error={q.error} onRetry={() => q.refetch()} />;
  const lines = (q.data.stockfish?.lines ?? []).filter((l) => l.pv_uci.length > 0);
  if (lines.length === 0)
    return (
      <EmptyState compact title="Game over">
        There are no legal moves in this position.
      </EmptyState>
    );

  const onKey = (e: KeyboardEvent<HTMLTableRowElement>, uci: string) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      onPick(uci);
    }
  };

  return (
    <div className="op-engine">
      <p className="op-engine__note faint">
        <Cpu size={14} aria-hidden="true" /> Out of book: no human games reached this position. Stockfish's best continuations
        (depth {q.data.stockfish?.depth ?? DEPTH}) — click one to keep exploring.
      </p>
      <div className="table-wrap">
        <table className="table op-table">
          <thead>
            <tr>
              <th scope="col">Move</th>
              <th scope="col" className="r">
                Eval
              </th>
              <th scope="col">Line</th>
            </tr>
          </thead>
          <tbody>
            {lines.map((l) => {
              const ev = fmtEval(l.cp, l.mate);
              return (
                <tr
                  key={l.pv_uci[0]}
                  className="is-clickable"
                  tabIndex={0}
                  onClick={() => onPick(l.pv_uci[0])}
                  onKeyDown={(e) => onKey(e, l.pv_uci[0])}
                  aria-label={`${l.pv_san[0]}: evaluation ${ev} for White`}
                >
                  <td className="mono op-san">{l.pv_san[0]}</td>
                  <td className="r mono">{ev}</td>
                  <td className="mono faint op-pv">{l.pv_san.slice(1, 6).join(" ")}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
