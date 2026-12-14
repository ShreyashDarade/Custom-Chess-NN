import { Link } from "react-router";
import { useQuery } from "@tanstack/react-query";
import { gamesApi } from "@/api/endpoints";
import { qk } from "@/api/queryKeys";
import type { GameListQuery } from "@/api/types";
import { usePlayer } from "@/app/player";
import { Badge, EmptyState, ErrorState, LoadingState, Panel } from "@/components/ui";
import { fmtRelative } from "@/lib/format";
import { MODE_LABEL, outcomeFor, sideLabel } from "@/lib/gameText";

/** The current player's finished games, newest first, with an Analyse link. */
export function RecentGamesPanel() {
  const { player } = usePlayer();
  const query: GameListQuery = { player_id: player?.id, status: "finished", limit: 15, offset: 0 };
  const games = useQuery({ queryKey: qk.games(query), queryFn: () => gamesApi.list(query), enabled: !!player });

  if (!player) {
    return (
      <Panel title="Your recent games">
        <EmptyState compact title="No player selected">
          Choose a player from the top bar to see games to analyse.
        </EmptyState>
      </Panel>
    );
  }
  return (
    <Panel title="Your recent games" subtitle={`Finished games for ${player.name}`} flush>
      {games.isPending ? (
        <LoadingState compact label="Loading games" />
      ) : games.isError ? (
        <ErrorState compact error={games.error} onRetry={() => games.refetch()} />
      ) : games.data.games.length === 0 ? (
        <EmptyState compact title="No finished games yet">
          Play a game or import a PGN to analyse it.
        </EmptyState>
      ) : (
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th scope="col">Game</th>
                <th scope="col">Result</th>
                <th scope="col">When</th>
                <th scope="col">
                  <span className="sr-only">Actions</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {games.data.games.map((g) => {
                const o = outcomeFor(g, player.id);
                return (
                  <tr key={g.id}>
                    <td>
                      <div className="truncate an-game-name">
                        {sideLabel(g.white)} <span className="faint">vs</span> {sideLabel(g.black)}
                      </div>
                      <div className="faint an-small">
                        {MODE_LABEL[g.mode]} · {Math.ceil(g.ply_count / 2)} moves{g.opening ? ` · ${g.opening.name}` : ""}
                      </div>
                    </td>
                    <td>
                      <Badge tone={o === "win" ? "success" : o === "loss" ? "danger" : "neutral"}>{g.result}</Badge>
                    </td>
                    <td className="faint">{fmtRelative(g.updated_at)}</td>
                    <td className="r">
                      <Link to={`/analysis/${g.id}`}>{g.has_analysis ? "View analysis" : "Analyse"}</Link>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </Panel>
  );
}
