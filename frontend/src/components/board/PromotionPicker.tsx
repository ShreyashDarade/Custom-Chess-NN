import { useEffect, useRef } from "react";
import type { Color } from "@/api/types";
import { squareToCoords, type PieceColor, type PieceType } from "./boardLogic";
import { PieceSvg } from "./pieces";

const NAMES: Record<string, string> = { q: "Queen", r: "Rook", b: "Bishop", n: "Knight" };

/** Column of promotion choices over the destination file; queen sits on the promotion square. */
export function PromotionPicker({
  to,
  options,
  color,
  orientation,
  onPick,
  onCancel,
}: {
  to: string;
  options: string[];
  color: PieceColor;
  orientation: Color;
  onPick: (uci: string) => void;
  onCancel: () => void;
}) {
  const firstRef = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    firstRef.current?.focus();
  }, []);
  const { col, row } = squareToCoords(to, orientation);
  const fromTop = row === 0;
  return (
    <div
      className="promo"
      onPointerDown={(e) => {
        e.stopPropagation();
        if (e.target === e.currentTarget) onCancel();
      }}
      onKeyDown={(e) => {
        if (e.key === "Escape") {
          e.stopPropagation();
          onCancel();
        }
        if (e.key === "ArrowDown" || e.key === "ArrowUp") {
          e.preventDefault();
          const btns = Array.from(e.currentTarget.querySelectorAll<HTMLButtonElement>("button"));
          const i = btns.indexOf(document.activeElement as HTMLButtonElement);
          const n = e.key === "ArrowDown" ? (i + 1) % btns.length : (i - 1 + btns.length) % btns.length;
          btns[n]?.focus();
        }
      }}
      role="dialog"
      aria-label="Choose promotion piece"
    >
      <div
        className="promo__col"
        style={{
          left: `${col * 12.5}%`,
          top: fromTop ? 0 : undefined,
          bottom: fromTop ? undefined : 0,
          flexDirection: fromTop ? "column" : "column-reverse",
        }}
      >
        {options.map((uci, i) => {
          const t = uci[4] as PieceType;
          return (
            <button
              key={uci}
              ref={i === 0 ? firstRef : undefined}
              type="button"
              className="promo__btn"
              aria-label={`Promote to ${NAMES[t] ?? t}`}
              onClick={() => onPick(uci)}
            >
              <PieceSvg color={color} type={t} />
            </button>
          );
        })}
      </div>
    </div>
  );
}
