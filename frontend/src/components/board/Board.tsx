import {
  memo,
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent,
  type PointerEvent as ReactPointerEvent,
} from "react";
import type { Color } from "@/api/types";
import { cx } from "@/components/ui/cx";
import {
  arrowPolygon,
  diffPieces,
  FILES,
  initialPieces,
  isLightSquare,
  moveCursor,
  movableSquares,
  parseFenBoard,
  pieceName,
  pointToSquare,
  resolveMove,
  squareToCoords,
  targetsFrom,
  type PlacedPiece,
  type PieceType,
} from "./boardLogic";
import { PieceSvg } from "./pieces";
import { PromotionPicker } from "./PromotionPicker";
import "./board.css";

export interface BoardArrow {
  from: string;
  to: string;
  /** "primary" (best move), "alt" (secondary line), "danger" (played mistake). */
  tone?: "primary" | "alt" | "danger" | "muted";
  /** 0..1 opacity scale (e.g. by probability). */
  weight?: number;
}

export interface SquareBadge {
  square: string;
  label: string;
  tone: "best" | "excellent" | "good" | "book" | "inaccuracy" | "mistake" | "blunder";
}

export interface BoardProps {
  fen: string;
  orientation?: Color;
  /** UCI legal moves for the side allowed to move. Empty/undefined → view only. */
  legalMoves?: readonly string[];
  onMove?: (uci: string) => void;
  lastMove?: { from: string; to: string } | null;
  /** King square to mark as in check. */
  checkSquare?: string | null;
  arrows?: BoardArrow[];
  badges?: SquareBadge[];
  showCoordinates?: boolean;
  animate?: boolean;
  /** Accessible name of the board. */
  label?: string;
  className?: string;
  /** Compact boards (mini boards) skip coordinates, keyboard, and hints. */
  mini?: boolean;
}

interface DragState {
  pointerId: number;
  from: string;
  startX: number;
  startY: number;
  x: number;
  y: number;
  active: boolean;
  wasSelected: boolean;
}

const DRAG_THRESHOLD = 4;

function BoardImpl({
  fen,
  orientation = "white",
  legalMoves,
  onMove,
  lastMove,
  checkSquare,
  arrows,
  badges,
  showCoordinates = true,
  animate = true,
  label = "Chess board",
  className,
  mini,
}: BoardProps) {
  const boardRef = useRef<HTMLDivElement>(null);
  const gridRef = useRef<HTMLDivElement>(null);
  const descId = useId();
  const interactive = !mini && !!onMove && !!legalMoves && legalMoves.length > 0;
  const legal = useMemo(() => legalMoves ?? [], [legalMoves]);

  // ── Piece identity (animation) via the "derive state from props" pattern ──
  const [pieceState, setPieceState] = useState(() => ({ fen, pieces: initialPieces(fen) }));
  let pieces: PlacedPiece[] = pieceState.pieces;
  if (pieceState.fen !== fen) {
    pieces = diffPieces(pieceState.pieces, parseFenBoard(fen), lastMove ?? null);
    setPieceState({ fen, pieces });
  }
  const bySquare = useMemo(() => {
    const m = new Map<string, PlacedPiece>();
    for (const p of pieces) m.set(p.square, p);
    return m;
  }, [pieces]);

  // ── Selection / drag / promotion ──
  const [selected, setSelected] = useState<string | null>(null);
  const [drag, setDrag] = useState<DragState | null>(null);
  const [hover, setHover] = useState<string | null>(null);
  const [promotion, setPromotion] = useState<{ from: string; to: string; options: string[] } | null>(null);
  const [cursor, setCursor] = useState<string>(orientation === "white" ? "e2" : "e7");
  const [keyboardActive, setKeyboardActive] = useState(false);
  /** The square a piece was just dropped on: suppress its slide animation. */
  const [droppedOn, setDroppedOn] = useState<string | null>(null);
  const [announce, setAnnounce] = useState("");

  // Reset transient interaction state when the position changes (adjusting state during render).
  const [seenFen, setSeenFen] = useState(fen);
  if (seenFen !== fen) {
    setSeenFen(fen);
    setSelected(null);
    setPromotion(null);
    setDrag(null);
  }
  useEffect(() => {
    if (!droppedOn) return;
    const t = setTimeout(() => setDroppedOn(null), 400);
    return () => clearTimeout(t);
  }, [droppedOn]);

  const movable = useMemo(() => (interactive ? movableSquares(legal) : new Set<string>()), [interactive, legal]);
  const targets = useMemo(() => (selected ? targetsFrom(legal, selected) : []), [legal, selected]);

  const attemptMove = useCallback(
    (from: string, to: string, viaDrop: boolean): boolean => {
      const res = resolveMove(legal, from, to);
      if (res.kind === "move") {
        if (viaDrop) setDroppedOn(to);
        setSelected(null);
        onMove?.(res.uci);
        return true;
      }
      if (res.kind === "promotion") {
        if (viaDrop) setDroppedOn(to);
        setPromotion({ from: res.from, to: res.to, options: res.options });
        return true;
      }
      return false;
    },
    [legal, onMove],
  );

  const squareFromEvent = (e: { clientX: number; clientY: number }): string | null => {
    const el = boardRef.current;
    if (!el) return null;
    const rect = el.getBoundingClientRect();
    return pointToSquare(e.clientX - rect.left, e.clientY - rect.top, rect.width, orientation);
  };

  const onPointerDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (!interactive || promotion) return;
    if (e.button !== 0 && e.pointerType === "mouse") return;
    const sq = squareFromEvent(e);
    if (!sq) return;
    setKeyboardActive(false);
    setCursor(sq);
    if (selected && sq !== selected && targets.includes(sq)) {
      e.preventDefault();
      attemptMove(selected, sq, false);
      return;
    }
    if (movable.has(sq)) {
      e.preventDefault();
      const rect = boardRef.current!.getBoundingClientRect();
      boardRef.current!.setPointerCapture(e.pointerId);
      const wasSelected = selected === sq;
      setSelected(sq);
      setDrag({
        pointerId: e.pointerId,
        from: sq,
        startX: e.clientX,
        startY: e.clientY,
        x: e.clientX - rect.left,
        y: e.clientY - rect.top,
        active: false,
        wasSelected,
      });
      return;
    }
    setSelected(null);
  };

  const onPointerMove = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (!drag || e.pointerId !== drag.pointerId) return;
    const rect = boardRef.current!.getBoundingClientRect();
    const dist = Math.hypot(e.clientX - drag.startX, e.clientY - drag.startY);
    const active = drag.active || dist > DRAG_THRESHOLD;
    setDrag({ ...drag, x: e.clientX - rect.left, y: e.clientY - rect.top, active });
    if (active) setHover(squareFromEvent(e));
  };

  const endDrag = (e: ReactPointerEvent<HTMLDivElement>, cancelled: boolean) => {
    if (!drag || e.pointerId !== drag.pointerId) return;
    const d = drag;
    setDrag(null);
    setHover(null);
    if (boardRef.current?.hasPointerCapture(e.pointerId)) boardRef.current.releasePointerCapture(e.pointerId);
    if (cancelled) return;
    if (d.active) {
      const to = squareFromEvent(e);
      if (to && to !== d.from) {
        if (!attemptMove(d.from, to, true)) setSelected(null);
      }
      return;
    }
    // A click (no drag) on an already-selected piece toggles it off.
    if (d.wasSelected) setSelected(null);
  };

  // ── Keyboard ──
  const activateSquare = (sq: string) => {
    if (!interactive) return;
    if (selected && targets.includes(sq)) {
      attemptMove(selected, sq, false);
      return;
    }
    if (movable.has(sq)) {
      const next = selected === sq ? null : sq;
      setSelected(next);
      const p = bySquare.get(sq);
      if (next && p) {
        const n = targetsFrom(legal, sq).length;
        setAnnounce(`${pieceName(p.piece)} on ${sq} selected, ${n} legal move${n === 1 ? "" : "s"}`);
      }
      return;
    }
    setSelected(null);
  };

  const onGridKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (promotion) return;
    if (["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) {
      e.preventDefault();
      setKeyboardActive(true);
      const next = moveCursor(cursor, e.key, orientation);
      setCursor(next);
      gridRef.current?.querySelector<HTMLElement>(`[data-square="${next}"]`)?.focus();
    } else if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      setKeyboardActive(true);
      activateSquare(cursor);
    } else if (e.key === "Escape") {
      setSelected(null);
    }
  };

  const onPromotionPick = (uci: string) => {
    setPromotion(null);
    setSelected(null);
    onMove?.(uci);
  };

  // ── Render helpers ──
  const pct = (n: number) => `${n * 100}%`;
  const draggingFrom = drag?.active ? drag.from : null;
  const promoHide = promotion ? promotion.from : null;

  const squares = useMemo(() => {
    const out: string[] = [];
    for (let row = 0; row < 8; row++)
      for (let col = 0; col < 8; col++) {
        const file = orientation === "white" ? col : 7 - col;
        const rank = orientation === "white" ? 7 - row : row;
        out.push(`${FILES[file]}${rank + 1}`);
      }
    return out;
  }, [orientation]);

  const badgeMap = useMemo(() => new Map((badges ?? []).map((b) => [b.square, b])), [badges]);

  return (
    <div
      className={cx("board", mini && "board--mini", interactive && "board--interactive", className)}
      ref={boardRef}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={(e) => endDrag(e, false)}
      onPointerCancel={(e) => endDrag(e, true)}
      onContextMenu={(e) => drag && e.preventDefault()}
    >
      {/* Squares (also the keyboard grid) */}
      <div
        className="board__squares"
        ref={gridRef}
        role={mini ? "img" : "grid"}
        aria-label={label}
        aria-describedby={mini ? undefined : descId}
        onKeyDown={mini ? undefined : onGridKeyDown}
      >
        {squares.map((sq, i) => {
          const light = isLightSquare(sq);
          const p = bySquare.get(sq);
          const col = i % 8;
          const row = Math.floor(i / 8);
          const isLast = lastMove && (lastMove.from === sq || lastMove.to === sq);
          const isTarget = targets.includes(sq);
          const badge = badgeMap.get(sq);
          return (
            <div
              key={sq}
              data-square={sq}
              role={mini ? undefined : "gridcell"}
              tabIndex={mini ? undefined : sq === cursor ? 0 : -1}
              aria-label={mini ? undefined : `${sq}${p ? `, ${pieceName(p.piece)}` : ""}${isTarget ? ", legal target" : ""}`}
              aria-selected={mini ? undefined : selected === sq}
              onFocus={() => setCursor(sq)}
              className={cx(
                "sq",
                light ? "sq--light" : "sq--dark",
                isLast && "sq--last",
                selected === sq && "sq--selected",
                hover === sq && drag?.active && "sq--hover",
                checkSquare === sq && "sq--check",
                keyboardActive && cursor === sq && "sq--cursor",
              )}
            >
              {showCoordinates && !mini && col === 0 && <span className="sq__rank">{sq[1]}</span>}
              {showCoordinates && !mini && row === 7 && <span className="sq__file">{sq[0]}</span>}
              {isTarget && <span className={cx("sq__hint", p ? "sq__hint--capture" : "sq__hint--move")} />}
              {badge && (
                <span className={cx("sq__badge", `sq__badge--${badge.tone}`)} aria-hidden="true">
                  {badge.label}
                </span>
              )}
            </div>
          );
        })}
      </div>

      {/* Pieces */}
      <div className="board__pieces" aria-hidden="true">
        {pieces.map((p) => {
          const { col, row } = squareToCoords(p.square, orientation);
          const hidden = p.square === draggingFrom || p.square === promoHide;
          return (
            <div
              key={p.id}
              className={cx(
                "piece",
                animate && droppedOn !== p.square && "piece--anim",
                hidden && "piece--ghosted",
              )}
              style={{ transform: `translate(${pct(col)}, ${pct(row)})` }}
            >
              <PieceSvg color={p.piece.color} type={p.piece.type} />
            </div>
          );
        })}
      </div>

      {/* Arrows */}
      {arrows && arrows.length > 0 && (
        <svg className="board__arrows" viewBox="0 0 8 8" aria-hidden="true">
          {arrows.map((a, i) => {
            const g = arrowPolygon(a.from, a.to, orientation);
            if (!g) return null;
            return (
              <polygon
                key={`${a.from}${a.to}${i}`}
                points={g.points}
                className={`arrow arrow--${a.tone ?? "primary"}`}
                style={{ opacity: a.weight !== undefined ? 0.35 + 0.55 * a.weight : undefined }}
              />
            );
          })}
        </svg>
      )}

      {/* Drag ghost */}
      {drag?.active && bySquare.get(drag.from) && (
        <div
          className="piece piece--drag"
          aria-hidden="true"
          style={{ left: drag.x, top: drag.y }}
        >
          <PieceSvg color={bySquare.get(drag.from)!.piece.color} type={bySquare.get(drag.from)!.piece.type} />
        </div>
      )}

      {promotion && (
        <PromotionPicker
          to={promotion.to}
          options={promotion.options}
          color={bySquare.get(promotion.from)?.piece.color ?? "w"}
          orientation={orientation}
          onPick={onPromotionPick}
          onCancel={() => {
            setPromotion(null);
            setSelected(null);
          }}
        />
      )}

      {!mini && (
        <>
          <p id={descId} className="sr-only">
            Use arrow keys to move between squares, Enter or Space to pick up and drop a piece, Escape to cancel.
          </p>
          <div className="sr-only" aria-live="polite">
            {announce}
          </div>
        </>
      )}
    </div>
  );
}

export const Board = memo(BoardImpl);

export type { PieceType };
