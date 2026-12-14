import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import { Board } from "./Board";

const START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
const LEGAL = ["e2e4", "e2e3", "g1f3", "g1h3"];

function mockRect(el: Element, size = 400) {
  el.getBoundingClientRect = () =>
    ({ left: 0, top: 0, width: size, height: size, right: size, bottom: size, x: 0, y: 0, toJSON: () => ({}) }) as DOMRect;
}
/** Centre of a square in client coordinates for a 400px white-oriented board. */
function centre(sq: string) {
  const col = "abcdefgh".indexOf(sq[0]);
  const row = 8 - Number(sq[1]);
  return { clientX: col * 50 + 25, clientY: row * 50 + 25 };
}

function setup(onMove = vi.fn()) {
  const { container } = render(<Board fen={START} legalMoves={LEGAL} onMove={onMove} animate={false} />);
  const board = container.querySelector(".board")!;
  mockRect(board);
  // jsdom lacks pointer capture
  Object.assign(board, { setPointerCapture: vi.fn(), releasePointerCapture: vi.fn(), hasPointerCapture: () => true });
  return { board, onMove, container };
}

describe("Board interaction", () => {
  it("click-to-move: select a piece then click a target", () => {
    const { board, onMove, container } = setup();
    fireEvent.pointerDown(board, { ...centre("e2"), pointerId: 1, button: 0, pointerType: "mouse" });
    fireEvent.pointerUp(board, { ...centre("e2"), pointerId: 1 });
    expect(container.querySelectorAll(".sq__hint")).toHaveLength(2);
    fireEvent.pointerDown(board, { ...centre("e4"), pointerId: 2, button: 0, pointerType: "mouse" });
    expect(onMove).toHaveBeenCalledWith("e2e4");
  });

  it("drag-and-drop moves a piece", () => {
    const { board, onMove } = setup();
    fireEvent.pointerDown(board, { ...centre("g1"), pointerId: 1, button: 0, pointerType: "mouse" });
    fireEvent.pointerMove(board, { ...centre("f3"), pointerId: 1 });
    fireEvent.pointerUp(board, { ...centre("f3"), pointerId: 1 });
    expect(onMove).toHaveBeenCalledWith("g1f3");
  });

  it("dropping on an illegal square does nothing", () => {
    const { board, onMove } = setup();
    fireEvent.pointerDown(board, { ...centre("e2"), pointerId: 1, button: 0, pointerType: "mouse" });
    fireEvent.pointerMove(board, { ...centre("e6"), pointerId: 1 });
    fireEvent.pointerUp(board, { ...centre("e6"), pointerId: 1 });
    expect(onMove).not.toHaveBeenCalled();
  });

  it("keyboard: Enter picks up and drops", () => {
    const onMove = vi.fn();
    render(<Board fen={START} legalMoves={LEGAL} onMove={onMove} animate={false} />);
    const grid = screen.getByRole("grid");
    // cursor starts on e2 for white
    fireEvent.keyDown(grid, { key: "Enter" });
    fireEvent.keyDown(grid, { key: "ArrowUp" });
    fireEvent.keyDown(grid, { key: "ArrowUp" });
    fireEvent.keyDown(grid, { key: "Enter" });
    expect(onMove).toHaveBeenCalledWith("e2e4");
  });

  it("shows the promotion picker and submits the chosen piece", () => {
    const onMove = vi.fn();
    const fen = "4k3/P7/8/8/8/8/8/4K3 w - - 0 1";
    const { container } = render(
      <Board fen={fen} legalMoves={["a7a8q", "a7a8r", "a7a8b", "a7a8n", "e1e2"]} onMove={onMove} animate={false} />,
    );
    const board = container.querySelector(".board")!;
    mockRect(board);
    Object.assign(board, { setPointerCapture: vi.fn(), releasePointerCapture: vi.fn(), hasPointerCapture: () => true });
    fireEvent.pointerDown(board, { ...centre("a7"), pointerId: 1, button: 0, pointerType: "mouse" });
    fireEvent.pointerUp(board, { ...centre("a7"), pointerId: 1 });
    fireEvent.pointerDown(board, { ...centre("a8"), pointerId: 2, button: 0, pointerType: "mouse" });
    expect(onMove).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Promote to Knight" }));
    expect(onMove).toHaveBeenCalledWith("a7a8n");
  });

  it("is view-only without legal moves", () => {
    const onMove = vi.fn();
    const { container } = render(<Board fen={START} onMove={onMove} />);
    const board = container.querySelector(".board")!;
    mockRect(board);
    fireEvent.pointerDown(board, { ...centre("e2"), pointerId: 1, button: 0, pointerType: "mouse" });
    expect(container.querySelectorAll(".sq__hint")).toHaveLength(0);
  });
});
