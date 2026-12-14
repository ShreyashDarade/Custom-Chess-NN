import { Link } from "react-router";
import { Download, Microscope, RotateCcw } from "lucide-react";
import type { GameState } from "@/api/types";
import { Button, Dialog } from "@/components/ui";
import { usePlayer } from "@/app/player";
import { outcomeFor, resultHeadline } from "@/lib/gameText";

export function GameOverDialog({
  game,
  open,
  onClose,
  onRematch,
  rematching,
  onDownload,
}: {
  game: GameState;
  open: boolean;
  onClose: () => void;
  onRematch: () => void;
  rematching: boolean;
  onDownload: () => void;
}) {
  const { playerId, player } = usePlayer();
  const outcome = playerId ? outcomeFor(game, playerId) : null;
  const title =
    game.status === "aborted"
      ? "Game aborted"
      : outcome === "win"
        ? "You won"
        : outcome === "loss"
          ? "You lost"
          : outcome === "draw"
            ? "Draw"
            : resultHeadline(game.result, game.termination, game.status);
  return (
    <Dialog
      open={open}
      onClose={onClose}
      title={title}
      description={game.status === "aborted" ? "No rating change." : resultHeadline(game.result, game.termination, game.status)}
      size="sm"
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            Close
          </Button>
          <Button icon={<RotateCcw size={15} />} onClick={onRematch} loading={rematching}>
            Rematch
          </Button>
        </>
      }
    >
      <div className="stack">
        <div className="pl-result">
          <span className="pl-result__score num">{game.result === "*" ? "–" : game.result.replace("1/2", "½")}</span>
          <span className="faint">{game.moves.length} plies</span>
        </div>
        {outcome && player && (
          <p className="muted" style={{ fontSize: "var(--text-sm)" }}>
            Your rating is now <strong className="num">{Math.round(player.rating)}</strong> (±{Math.round(player.rating_deviation)}).
          </p>
        )}
        <div className="row row--wrap">
          {game.status !== "aborted" && game.moves.length > 0 && (
            <Link to={`/analysis/${game.id}`} className="btn btn--primary btn--md">
              <Microscope size={15} aria-hidden="true" /> Analyse game
            </Link>
          )}
          <Button icon={<Download size={15} />} onClick={onDownload}>
            PGN
          </Button>
        </div>
      </div>
    </Dialog>
  );
}
