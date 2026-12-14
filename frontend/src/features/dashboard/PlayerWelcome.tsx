import { useState, type FormEvent } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowRight, Plus } from "lucide-react";
import { playersApi } from "@/api/endpoints";
import { qk } from "@/api/queryKeys";
import { usePlayer } from "@/app/player";
import { Button, ErrorState, Field, Input, LoadingState, Panel } from "@/components/ui";
import { fmtInt, fmtRelative } from "@/lib/format";
import { APP_NAME, APP_TAGLINE } from "@/lib/app";

/** Shown on the dashboard when no player is selected: create one or pick an existing one. */
export function PlayerWelcome({ now }: { now: number }) {
  const { setPlayerId } = usePlayer();
  const qc = useQueryClient();
  const players = useQuery({ queryKey: qk.players, queryFn: playersApi.list });
  const [name, setName] = useState("");
  const create = useMutation({
    mutationFn: (n: string) => playersApi.create({ name: n }),
    meta: { errorTitle: "Couldn't create player" },
    onSuccess: (p) => {
      qc.setQueryData(qk.player(p.id), p);
      qc.invalidateQueries({ queryKey: qk.players });
      setPlayerId(p.id);
    },
  });
  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (name.trim()) create.mutate(name.trim());
  };

  return (
    <div className="db-welcome">
      <div className="db-welcome__intro">
        <p className="section-label">{APP_NAME}</p>
        <h1 className="db-welcome__title">{APP_TAGLINE}</h1>
        <p className="muted">
          Play neural opponents that move like people at your level, review every game with Stockfish and a human-likeness model,
          and track your rating over time. Create a player to start; everything you play is saved to it.
        </p>
      </div>
      <div className="db-welcome__grid">
        <Panel title="Create a player">
          <form onSubmit={submit} className="stack">
            <Field label="Name" htmlFor="db-new-player" hint="Shown on your games and in PGN exports.">
              <Input
                id="db-new-player"
                value={name}
                maxLength={40}
                placeholder="Your name"
                autoComplete="nickname"
                onChange={(e) => setName(e.target.value)}
              />
            </Field>
            <Button type="submit" variant="primary" icon={<Plus size={15} />} loading={create.isPending} disabled={!name.trim()}>
              Create player
            </Button>
          </form>
        </Panel>
        <Panel title="Continue as" flush>
          {players.isPending ? (
            <LoadingState compact label="Loading players" />
          ) : players.isError ? (
            <ErrorState compact error={players.error} onRetry={() => players.refetch()} />
          ) : players.data.length === 0 ? (
            <p className="db-welcome__none muted">No players yet.</p>
          ) : (
            <ul className="db-players">
              {[...players.data]
                .sort((a, b) => b.games_played - a.games_played)
                .map((p) => (
                  <li key={p.id}>
                    <button type="button" className="db-players__item" onClick={() => setPlayerId(p.id)}>
                      <span className="avatar" aria-hidden="true">
                        {p.name.slice(0, 1).toUpperCase()}
                      </span>
                      <span className="db-players__name truncate">{p.name}</span>
                      <span className="db-players__meta num">
                        {fmtInt(p.rating)} · {fmtInt(p.games_played)} games · joined {fmtRelative(p.created_at, now)}
                      </span>
                      <ArrowRight size={15} aria-hidden="true" className="db-players__go" />
                    </button>
                  </li>
                ))}
            </ul>
          )}
        </Panel>
      </div>
    </div>
  );
}
