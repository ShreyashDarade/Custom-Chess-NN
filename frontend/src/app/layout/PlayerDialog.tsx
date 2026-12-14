import { useState, type FormEvent } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Check, Plus } from "lucide-react";
import { playersApi } from "@/api/endpoints";
import { qk } from "@/api/queryKeys";
import { Button, Dialog, ErrorState, Field, Input, LoadingState, cx } from "@/components/ui";
import { fmtInt } from "@/lib/format";
import { usePlayer } from "../player";

export function PlayerDialog({ open, onClose }: { open: boolean; onClose: () => void }) {
  const { playerId, setPlayerId } = usePlayer();
  const qc = useQueryClient();
  const players = useQuery({ queryKey: qk.players, queryFn: playersApi.list, enabled: open });
  const [name, setName] = useState("");
  const create = useMutation({
    mutationFn: (n: string) => playersApi.create({ name: n }),
    meta: { errorTitle: "Couldn't create player" },
    onSuccess: (p) => {
      qc.setQueryData(qk.player(p.id), p);
      qc.invalidateQueries({ queryKey: qk.players });
      setPlayerId(p.id);
      setName("");
      onClose();
    },
  });
  const submit = (e: FormEvent) => {
    e.preventDefault();
    const n = name.trim();
    if (n) create.mutate(n);
  };
  return (
    <Dialog open={open} onClose={onClose} title="Player" description="Your games, ratings and puzzle progress are tracked per player." size="sm">
      <div className="stack">
        <form onSubmit={submit} className="row" style={{ alignItems: "flex-end" }}>
          <Field label="New player" htmlFor="new-player-name" className="grow">
            <Input
              id="new-player-name"
              placeholder="Name"
              value={name}
              maxLength={40}
              onChange={(e) => setName(e.target.value)}
              autoComplete="nickname"
            />
          </Field>
          <Button type="submit" variant="primary" icon={<Plus size={15} />} loading={create.isPending} disabled={!name.trim()}>
            Create
          </Button>
        </form>
        <div>
          <p className="section-label" style={{ marginBottom: 6 }}>
            Existing players
          </p>
          {players.isPending ? (
            <LoadingState compact label="Loading players" />
          ) : players.isError ? (
            <ErrorState compact error={players.error} onRetry={() => players.refetch()} />
          ) : players.data.length === 0 ? (
            <p className="muted" style={{ fontSize: "var(--text-sm)" }}>
              No players yet. Create one above.
            </p>
          ) : (
            <ul className="player-list">
              {players.data.map((p) => (
                <li key={p.id}>
                  <button
                    type="button"
                    className={cx("player-list__item", p.id === playerId && "is-active")}
                    onClick={() => {
                      setPlayerId(p.id);
                      onClose();
                    }}
                    aria-pressed={p.id === playerId}
                  >
                    <span className="avatar" aria-hidden="true">
                      {p.name.slice(0, 1).toUpperCase()}
                    </span>
                    <span className="player-list__name truncate">{p.name}</span>
                    <span className="player-list__meta num">
                      {fmtInt(p.rating)} · {fmtInt(p.games_played)} games
                    </span>
                    {p.id === playerId && <Check size={15} className="player-list__check" />}
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>
    </Dialog>
  );
}
