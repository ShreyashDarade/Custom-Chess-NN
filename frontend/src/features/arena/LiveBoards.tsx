import { Link } from "react-router";
import { Board } from "@/components/board";
import { uciSquares } from "@/components/board/boardLogic";
import { shortId } from "@/lib/format";
import type { LiveBoard } from "./arenaTransforms";

export function LiveBoards({ boards }: { boards: LiveBoard[] }) {
  return (
    <ul className="ar-boards">
      {boards.map((b) => (
        <li key={b.gameId}>
          <Link to={`/games/${b.gameId}`} className="ar-board" aria-label={`Open game ${b.gameId}, ply ${b.ply}, last move ${b.san}`}>
            <Board fen={b.fen} lastMove={uciSquares(b.uci)} mini showCoordinates={false} label={`Game ${b.gameId}`} />
            <span className="ar-board__meta">
              <span className="mono truncate">{shortId(b.gameId)}</span>
              <span className="num faint">
                {Math.ceil(b.ply / 2)}
                {b.ply % 2 === 1 ? "." : "…"} {b.san}
              </span>
            </span>
          </Link>
        </li>
      ))}
    </ul>
  );
}
