import { describe, expect, it } from "vitest";
import {
  arrowPolygon,
  coordsToSquare,
  diffPieces,
  initialPieces,
  moveCursor,
  parseFenBoard,
  pointToSquare,
  resolveMove,
  squareToCoords,
  targetsFrom,
  uciSquares,
} from "./boardLogic";

const START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

function idGen() {
  let i = 0;
  return () => `t${++i}`;
}

describe("parseFenBoard", () => {
  it("parses the start position", () => {
    const b = parseFenBoard(START);
    expect(b.size).toBe(32);
    expect(b.get("e1")).toEqual({ color: "w", type: "k" });
    expect(b.get("d8")).toEqual({ color: "b", type: "q" });
    expect(b.get("e4")).toBeUndefined();
  });
  it("returns an empty board for garbage", () => {
    expect(parseFenBoard("not a fen").size).toBe(0);
    expect(parseFenBoard("rnbqkbnr/pppppppp/9/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1").size).toBe(0);
  });
});

describe("coordinates", () => {
  it("maps squares for both orientations and back", () => {
    expect(squareToCoords("a1", "white")).toEqual({ col: 0, row: 7 });
    expect(squareToCoords("a1", "black")).toEqual({ col: 7, row: 0 });
    expect(squareToCoords("h8", "white")).toEqual({ col: 7, row: 0 });
    for (const sq of ["a1", "e4", "h8", "c6"]) {
      for (const o of ["white", "black"] as const) {
        const { col, row } = squareToCoords(sq, o);
        expect(coordsToSquare(col, row, o)).toBe(sq);
      }
    }
  });
  it("maps pointer positions to squares (drag drop target)", () => {
    expect(pointToSquare(5, 395, 400, "white")).toBe("a1");
    expect(pointToSquare(395, 5, 400, "white")).toBe("h8");
    expect(pointToSquare(5, 395, 400, "black")).toBe("h8");
    expect(pointToSquare(225, 175, 400, "white")).toBe("e5");
    expect(pointToSquare(-1, 10, 400, "white")).toBeNull();
    expect(pointToSquare(10, 400, 400, "white")).toBeNull();
  });
});

describe("move resolution", () => {
  const legal = ["e2e4", "e2e3", "g1f3", "a7a8q", "a7a8r", "a7a8b", "a7a8n", "a7b8n", "a7b8q"];
  it("lists unique targets from a square", () => {
    expect(targetsFrom(legal, "a7").sort()).toEqual(["a8", "b8"]);
    expect(targetsFrom(legal, "h2")).toEqual([]);
  });
  it("resolves a plain move", () => {
    expect(resolveMove(legal, "e2", "e4")).toEqual({ kind: "move", uci: "e2e4" });
  });
  it("rejects illegal or null moves", () => {
    expect(resolveMove(legal, "e2", "e5")).toEqual({ kind: "none" });
    expect(resolveMove(legal, "e2", "e2")).toEqual({ kind: "none" });
  });
  it("asks for a promotion piece, queen first", () => {
    const r = resolveMove(legal, "a7", "a8");
    expect(r.kind).toBe("promotion");
    if (r.kind === "promotion") expect(r.options).toEqual(["a7a8q", "a7a8r", "a7a8b", "a7a8n"]);
    const cap = resolveMove(legal, "a7", "b8");
    if (cap.kind === "promotion") expect(cap.options).toEqual(["a7b8q", "a7b8n"]);
  });
  it("parses uci squares", () => {
    expect(uciSquares("e7e8q")).toEqual({ from: "e7", to: "e8" });
    expect(uciSquares("zz")).toBeNull();
    expect(uciSquares(null)).toBeNull();
  });
});

describe("diffPieces (animation identity)", () => {
  it("keeps the identity of a moved piece", () => {
    const gen = idGen();
    const prev = initialPieces(START, gen);
    const e2 = prev.find((p) => p.square === "e2")!;
    const next = diffPieces(prev, parseFenBoard("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"), null, gen);
    expect(next).toHaveLength(32);
    expect(next.find((p) => p.square === "e4")!.id).toBe(e2.id);
    // stationary pieces keep ids
    const g1Before = prev.find((p) => p.square === "g1")!.id;
    expect(next.find((p) => p.square === "g1")!.id).toBe(g1Before);
  });
  it("handles captures (captured piece disappears, capturer keeps id)", () => {
    const gen = idGen();
    const before = "4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1";
    const after = "4k3/8/8/3P4/8/8/8/4K3 b - - 0 1";
    const prev = initialPieces(before, gen);
    const pawn = prev.find((p) => p.square === "e4")!;
    const next = diffPieces(prev, parseFenBoard(after), { from: "e4", to: "d5" }, gen);
    expect(next).toHaveLength(3);
    expect(next.find((p) => p.square === "d5")!.id).toBe(pawn.id);
  });
  it("keeps identity through promotion when given the move hint", () => {
    const gen = idGen();
    const prev = initialPieces("8/P7/8/8/8/8/8/k6K w - - 0 1", gen);
    const pawn = prev.find((p) => p.square === "a7")!;
    const next = diffPieces(prev, parseFenBoard("Q7/8/8/8/8/8/8/k6K b - - 0 1"), { from: "a7", to: "a8" }, gen);
    const q = next.find((p) => p.square === "a8")!;
    expect(q.piece.type).toBe("q");
    expect(q.id).toBe(pawn.id);
  });
  it("moves both king and rook when castling", () => {
    const gen = idGen();
    const prev = initialPieces("4k3/8/8/8/8/8/8/4K2R w K - 0 1", gen);
    const rook = prev.find((p) => p.square === "h1")!;
    const king = prev.find((p) => p.square === "e1")!;
    const next = diffPieces(prev, parseFenBoard("4k3/8/8/8/8/8/8/5RK1 b - - 1 1"), { from: "e1", to: "g1" }, gen);
    expect(next.find((p) => p.square === "g1")!.id).toBe(king.id);
    expect(next.find((p) => p.square === "f1")!.id).toBe(rook.id);
  });
});

describe("keyboard cursor", () => {
  it("moves in screen space and clamps at edges", () => {
    expect(moveCursor("e2", "ArrowUp", "white")).toBe("e3");
    expect(moveCursor("e2", "ArrowUp", "black")).toBe("e1");
    expect(moveCursor("a1", "ArrowLeft", "white")).toBe("a1");
    expect(moveCursor("h8", "ArrowUp", "white")).toBe("h8");
    expect(moveCursor("d4", "ArrowRight", "black")).toBe("c4");
    expect(moveCursor("d4", "Home", "white")).toBe("a4");
    expect(moveCursor("d4", "x", "white")).toBe("d4");
  });
});

describe("arrowPolygon", () => {
  it("builds a 7-point polygon and nothing for a null move", () => {
    const g = arrowPolygon("e2", "e4", "white");
    expect(g?.points.split(" ")).toHaveLength(7);
    expect(arrowPolygon("e2", "e2", "white")).toBeNull();
  });
});
