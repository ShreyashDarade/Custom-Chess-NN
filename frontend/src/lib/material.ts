import { parseFenBoard, type PieceType } from "@/components/board/boardLogic";

const VALUE: Record<PieceType, number> = { p: 1, n: 3, b: 3, r: 5, q: 9, k: 0 };
const START: Record<Exclude<PieceType, "k">, number> = { p: 8, n: 2, b: 2, r: 2, q: 1 };

export interface MaterialBalance {
  /** Pieces White has captured (i.e. missing black pieces), most valuable first. */
  capturedByWhite: PieceType[];
  capturedByBlack: PieceType[];
  /** Positive = White ahead, in pawns. */
  diff: number;
}

/** Captured pieces and material difference from a FEN (promotions handled by clamping at 0). */
export function materialBalance(fen: string): MaterialBalance {
  const board = parseFenBoard(fen);
  const count = { w: { p: 0, n: 0, b: 0, r: 0, q: 0 }, b: { p: 0, n: 0, b: 0, r: 0, q: 0 } };
  let white = 0;
  let black = 0;
  for (const p of board.values()) {
    if (p.type === "k") continue;
    count[p.color][p.type] += 1;
    if (p.color === "w") white += VALUE[p.type];
    else black += VALUE[p.type];
  }
  const missing = (c: "w" | "b"): PieceType[] => {
    const out: PieceType[] = [];
    for (const t of ["q", "r", "b", "n", "p"] as const) {
      const n = Math.max(0, START[t] - count[c][t]);
      for (let i = 0; i < n; i++) out.push(t);
    }
    return out;
  };
  return { capturedByWhite: missing("b"), capturedByBlack: missing("w"), diff: white - black };
}
