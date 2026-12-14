import { useState } from "react";
import { UserRound } from "lucide-react";
import { usePlayer } from "../player";
import { PlayerDialog } from "./PlayerDialog";

export function PlayerSwitcher() {
  const { player, playerId, isLoading } = usePlayer();
  const [open, setOpen] = useState(false);
  return (
    <>
      <button type="button" className="topbar-chip topbar-chip--player" onClick={() => setOpen(true)} aria-haspopup="dialog">
        <span className="avatar" aria-hidden="true">
          {player ? player.name.slice(0, 1).toUpperCase() : <UserRound size={14} />}
        </span>
        <span className="topbar-chip__text">
          {player ? player.name : playerId && isLoading ? "Loading…" : "Choose player"}
        </span>
        {player && <span className="topbar-chip__meta num">{Math.round(player.rating)}</span>}
      </button>
      <PlayerDialog open={open} onClose={() => setOpen(false)} />
    </>
  );
}
