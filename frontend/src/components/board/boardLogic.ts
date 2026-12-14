/**
 * Pure board logic shared by the Board component and unit tests:
 * FEN placement parsing, square/coordinate mapping, move resolution (incl. promotion),
 * piece identity tracking for animations, and keyboard cursor movement.
 */
import type { Color } from "@/api/types";

export const FILES = "abcdefgh";

export type PieceColor = "w" | "b";
export type PieceType = "p" | "n" | "b" | "r" | "q" | "k";
export interface Piece {
  color: PieceColor;
  type: PieceType;
}
export type PieceCode = `${PieceColor}${Uppercase<PieceType>}`;

export function pieceCode(p: Piece): PieceCode {
  return `${p.color}${p.type.toUpperCase()}` as PieceCode;
}

const PIECE_NAMES: Record<PieceType, string> = {
  p: "pawn",
  n: "knight",
  b: "bishop",
  r: "rook",
  q: "queen",
  k: "king",
};

export function pieceName(p: Piece): string {
  return `${p.color === "w" ? "white" : "black"} ${PIECE_NAMES[p.type]}`;
}

export function isSquare(s: string): boolean {
  return /^[a-h][1-8]$/.test(s);
}

/** Parse the placement field of a FEN into a square → piece map. Invalid input yields an empty board. */
export function parseFenBoard(fen: string): Map<string, Piece> {
  const board = new Map<string, Piece>();
  const placement = fen.trim().split(/\s+/)[0] ?? "";
  const rows = placement.split("/");
  if (rows.length !== 8) return board;
  for (let r = 0; r < 8; r++) {
    let file = 0;
    for (const ch of rows[r]) {
      if (ch >= "1" && ch <= "8") {
        file += Number(ch);
        continue;
      }
      const lower = ch.toLowerCase();
      if (!"pnbrqk".includes(lower) || file > 7) return new Map();
      board.set(`${FILES[file]}${8 - r}`, {
        color: ch === lower ? "b" : "w",
        type: lower as PieceType,
      });
      file++;
    }
  }
  return board;
}

/** Visual coordinates (col 0 = left, row 0 = top) of a square for a given orientation. */
export function squareToCoords(square: string, orientation: Color): { col: number; row: number } {
  const file = FILES.indexOf(square[0]);
  const rank = Number(square[1]) - 1;
  return orientation === "white" ? { col: file, row: 7 - rank } : { col: 7 - file, row: rank };
}

export function coordsToSquare(col: number, row: number, orientation: Color): string | null {
  if (col < 0 || col > 7 || row < 0 || row > 7) return null;
  const file = orientation === "white" ? col : 7 - col;
  const rank = orientation === "white" ? 7 - row : row;
  return `${FILES[file]}${rank + 1}`;
}

/** Map a point relative to the board's top-left corner to a square (null when outside). */
export function pointToSquare(x: number, y: number, boardSize: number, orientation: Color): string | null {
  if (boardSize <= 0 || x < 0 || y < 0 || x >= boardSize || y >= boardSize) return null;
  const sq = boardSize / 8;
  return coordsToSquare(Math.floor(x / sq), Math.floor(y / sq), orientation);
}

export function isLightSquare(square: string): boolean {
  const file = FILES.indexOf(square[0]);
  const rank = Number(square[1]) - 1;
  return (file + rank) % 2 === 1;
}

/** Destination squares reachable from `from` according to a UCI legal-move list (deduplicated). */
export function targetsFrom(legalMoves: readonly string[], from: string): string[] {
  const out = new Set<string>();
  for (const m of legalMoves) if (m.startsWith(from)) out.add(m.slice(2, 4));
  return [...out];
}

export function movableSquares(legalMoves: readonly string[]): Set<string> {
  return new Set(legalMoves.map((m) => m.slice(0, 2)));
}

export type MoveResolution =
  | { kind: "none" }
  | { kind: "move"; uci: string }
  | { kind: "promotion"; from: string; to: string; options: string[] };

/**
 * Decide what a from→to gesture means given the server's legal moves:
 * a plain move, a promotion that needs a piece choice, or nothing (illegal).
 */
export function resolveMove(legalMoves: readonly string[], from: string, to: string): MoveResolution {
  if (from === to) return { kind: "none" };
  const prefix = from + to;
  const matches = legalMoves.filter((m) => m.slice(0, 4) === prefix);
  if (matches.length === 0) return { kind: "none" };
  const promos = matches.filter((m) => m.length === 5);
  if (promos.length > 0) {
    const order = ["q", "r", "b", "n"];
    const options = promos.sort((a, b) => order.indexOf(a[4]) - order.indexOf(b[4]));
    return { kind: "promotion", from, to, options };
  }
  return { kind: "move", uci: matches[0] };
}

/** Parse "e2e4" into squares. */
export function uciSquares(uci: string | null | undefined): { from: string; to: string } | null {
  if (!uci || uci.length < 4) return null;
  const from = uci.slice(0, 2);
  const to = uci.slice(2, 4);
  return isSquare(from) && isSquare(to) ? { from, to } : null;
}

// ─────────────── Piece identity for animation ───────────────

export interface PlacedPiece {
  id: string;
  square: string;
  piece: Piece;
}

let pieceUid = 0;
export function nextPieceId(): string {
  pieceUid += 1;
  return `p${pieceUid}`;
}

function sqDistance(a: string, b: string): number {
  const df = FILES.indexOf(a[0]) - FILES.indexOf(b[0]);
  const dr = Number(a[1]) - Number(b[1]);
  return df * df + dr * dr;
}

/**
 * Carry piece identities from the previous placement to the next one so pieces animate
 * (slide) instead of popping. Stationary pieces keep their id; moved pieces are matched to the
 * nearest vanished piece of the same kind; a promoted pawn keeps its id when `hint` names the move.
 */
export function diffPieces(
  prev: readonly PlacedPiece[],
  next: Map<string, Piece>,
  hint?: { from: string; to: string } | null,
  makeId: () => string = nextPieceId,
): PlacedPiece[] {
  const result: PlacedPiece[] = [];
  const unmatchedPrev = new Map<string, PlacedPiece>();
  for (const p of prev) unmatchedPrev.set(p.square, p);

  const pending: [string, Piece][] = [];
  for (const [square, piece] of next) {
    const old = unmatchedPrev.get(square);
    if (old && old.piece.color === piece.color && old.piece.type === piece.type) {
      result.push({ id: old.id, square, piece });
      unmatchedPrev.delete(square);
    } else {
      pending.push([square, piece]);
    }
  }

  // Prefer the hinted move (handles promotion where the piece type changes).
  if (hint) {
    const idx = pending.findIndex(([sq]) => sq === hint.to);
    const mover = unmatchedPrev.get(hint.from);
    if (idx >= 0 && mover && mover.piece.color === pending[idx][1].color) {
      const [square, piece] = pending[idx];
      result.push({ id: mover.id, square, piece });
      unmatchedPrev.delete(hint.from);
      pending.splice(idx, 1);
    }
  }

  for (const [square, piece] of pending) {
    let best: PlacedPiece | null = null;
    let bestD = Infinity;
    for (const cand of unmatchedPrev.values()) {
      if (cand.piece.color !== piece.color || cand.piece.type !== piece.type) continue;
      const d = sqDistance(cand.square, square);
      if (d < bestD) {
        best = cand;
        bestD = d;
      }
    }
    if (best) {
      unmatchedPrev.delete(best.square);
      result.push({ id: best.id, square, piece });
    } else {
      result.push({ id: makeId(), square, piece });
    }
  }
  return result;
}

export function initialPieces(fen: string, makeId: () => string = nextPieceId): PlacedPiece[] {
  return diffPieces([], parseFenBoard(fen), null, makeId);
}

// ─────────────── Keyboard ───────────────

/** Move a keyboard cursor in screen space (ArrowUp = towards the top of the rendered board). */
export function moveCursor(square: string, key: string, orientation: Color): string {
  const { col, row } = squareToCoords(square, orientation);
  let c = col;
  let r = row;
  switch (key) {
    case "ArrowUp":
      r -= 1;
      break;
    case "ArrowDown":
      r += 1;
      break;
    case "ArrowLeft":
      c -= 1;
      break;
    case "ArrowRight":
      c += 1;
      break;
    case "Home":
      c = 0;
      break;
    case "End":
      c = 7;
      break;
    default:
      return square;
  }
  c = Math.max(0, Math.min(7, c));
  r = Math.max(0, Math.min(7, r));
  return coordsToSquare(c, r, orientation) ?? square;
}

// ─────────────── Arrows ───────────────

export interface ArrowGeometry {
  /** Polygon points in board units (0..8). */
  points: string;
}

/** Build an arrow polygon between square centres in a 0..8 board coordinate space. */
export function arrowPolygon(from: string, to: string, orientation: Color, width = 0.17, head = 0.42): ArrowGeometry | null {
  if (from === to) return null;
  const a = squareToCoords(from, orientation);
  const b = squareToCoords(to, orientation);
  const x1 = a.col + 0.5;
  const y1 = a.row + 0.5;
  const x2 = b.col + 0.5;
  const y2 = b.row + 0.5;
  const dx = x2 - x1;
  const dy = y2 - y1;
  const len = Math.hypot(dx, dy);
  const ux = dx / len;
  const uy = dy / len;
  const px = -uy;
  const py = ux;
  const start = 0.18;
  const sx = x1 + ux * start;
  const sy = y1 + uy * start;
  const tipX = x2 - ux * 0.08;
  const tipY = y2 - uy * 0.08;
  const baseX = tipX - ux * head;
  const baseY = tipY - uy * head;
  const hw = width / 2;
  const hh = head * 0.62;
  const pts = [
    [sx + px * hw, sy + py * hw],
    [baseX + px * hw, baseY + py * hw],
    [baseX + px * hh, baseY + py * hh],
    [tipX, tipY],
    [baseX - px * hh, baseY - py * hh],
    [baseX - px * hw, baseY - py * hw],
    [sx - px * hw, sy - py * hw],
  ];
  return { points: pts.map(([x, y]) => `${x.toFixed(3)},${y.toFixed(3)}`).join(" ") };
}
