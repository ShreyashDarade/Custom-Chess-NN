import { useEffect, useRef } from "react";
import type { MoveClass } from "@/api/types";
import { pairMoves } from "@/lib/chess";
import { cx } from "@/components/ui";
import "./game.css";

export interface MoveAnnotation {
  cls: MoveClass;
  /** Short glyph, e.g. "??", "?", "!". */
  glyph?: string;
  title?: string;
}

/**
 * Two-column SAN move list. `currentPly` 0 = start position. Clicking a move calls onSelect(ply).
 */
export function MoveList({
  sans,
  startFen,
  currentPly,
  onSelect,
  annotations,
  emptyText = "No moves yet",
  maxHeight = 320,
}: {
  sans: string[];
  startFen?: string;
  currentPly: number;
  onSelect?: (ply: number) => void;
  annotations?: Record<number, MoveAnnotation>;
  emptyText?: string;
  maxHeight?: number | string;
}) {
  const pairs = pairMoves(sans, startFen);
  const listRef = useRef<HTMLOListElement>(null);
  useEffect(() => {
    const el = listRef.current?.querySelector<HTMLElement>(`[data-ply="${currentPly}"]`);
    if (el && listRef.current) {
      const box = listRef.current;
      const top = el.offsetTop - box.offsetTop;
      if (top < box.scrollTop || top > box.scrollTop + box.clientHeight - 30) {
        box.scrollTop = top - box.clientHeight / 2;
      }
    }
  }, [currentPly, sans.length]);

  if (sans.length === 0) return <p className="movelist-empty">{emptyText}</p>;

  const cell = (m: { san: string; ply: number } | undefined) => {
    if (!m) return <span className="movelist__move movelist__move--empty" />;
    const a = annotations?.[m.ply];
    return (
      <button
        type="button"
        data-ply={m.ply}
        className={cx("movelist__move", m.ply === currentPly && "is-current", a && `cls-${a.cls}`)}
        onClick={() => onSelect?.(m.ply)}
        aria-current={m.ply === currentPly ? "step" : undefined}
        title={a?.title}
      >
        <span className="movelist__san">{m.san}</span>
        {a?.glyph && <span className={cx("movelist__glyph", `cls-${a.cls}`)}>{a.glyph}</span>}
      </button>
    );
  };

  return (
    <ol className="movelist" ref={listRef} style={{ maxHeight }} aria-label="Moves">
      {pairs.map((p) => (
        <li key={p.number} className="movelist__row">
          <span className="movelist__num num">{p.number}.</span>
          {p.white ? cell(p.white) : <span className="movelist__move movelist__move--empty">…</span>}
          {cell(p.black)}
        </li>
      ))}
    </ol>
  );
}
