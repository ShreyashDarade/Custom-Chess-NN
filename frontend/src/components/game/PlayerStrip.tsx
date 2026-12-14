import type { ReactNode } from "react";
import { Bot, User } from "lucide-react";
import type { Color, Side } from "@/api/types";
import { PieceSvg } from "@/components/board";
import { cx } from "@/components/ui";
import { humanize } from "@/lib/format";
import type { PieceType } from "@/components/board/boardLogic";
import { sideLabel } from "@/lib/gameText";

/** Name row above/below the board: identity, rating, captured material and an optional clock slot. */
export function PlayerStrip({
  side,
  color,
  captured,
  advantage,
  clock,
  active,
  thinking,
}: {
  side: Side;
  color: Color;
  /** Pieces this side has captured. */
  captured?: PieceType[];
  /** Material lead in pawns (only shown when > 0). */
  advantage?: number;
  clock?: ReactNode;
  active?: boolean;
  thinking?: boolean;
}) {
  const capturedColor = color === "white" ? "b" : "w";
  return (
    <div className={cx("player-strip", active && "is-active")}>
      <span className={cx("player-strip__avatar", side.kind === "ai" && "is-ai")} aria-hidden="true">
        {side.kind === "ai" ? <Bot size={16} /> : <User size={16} />}
      </span>
      <div className="player-strip__id">
        <div className="player-strip__name">
          <span className="truncate">{sideLabel(side, color)}</span>
          {side.elo > 0 && <span className="player-strip__elo num">{Math.round(side.elo)}</span>}
          {thinking && (
            <span className="thinking" role="status">
              <span className="thinking__dots" aria-hidden="true">
                <i />
                <i />
                <i />
              </span>
              thinking
            </span>
          )}
        </div>
        <div className="player-strip__meta">
          {side.kind === "ai" ? (
            <span className="truncate">
              {humanize(side.profile_id)}
              {side.personality ? ` · ${humanize(side.personality)}` : ""}
            </span>
          ) : null}
          {captured && captured.length > 0 && (
            <span className="captured" aria-label={`Captured: ${captured.join(", ")}`}>
              {captured.map((t, i) => (
                <span key={i} className="captured__piece">
                  <PieceSvg color={capturedColor} type={t} />
                </span>
              ))}
              {advantage !== undefined && advantage > 0 && <span className="captured__adv num">+{advantage}</span>}
            </span>
          )}
        </div>
      </div>
      {clock}
    </div>
  );
}
