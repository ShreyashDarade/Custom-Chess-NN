import { useState } from "react";
import { Link, useNavigate } from "react-router";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { ChevronLeft, ChevronRight, History, Microscope } from "lucide-react";
import { gamesApi } from "@/api/endpoints";
import { qk } from "@/api/queryKeys";
import type { GameListQuery, GameMode, GameStatus } from "@/api/types";
import { Badge, Button, EmptyState, ErrorState, IconButton, LoadingState, Panel, Segmented, Select } from "@/components/ui";
import { fmtDate, humanize } from "@/lib/format";
import { MODE_LABEL, TERMINATION_TEXT, sideLabel } from "@/lib/gameText";
import { historyRows, pageInfo } from "./dashboardTransforms";

const LIMIT = 15;
type StatusFilter = "all" | GameStatus;

const OUTCOME = {
  win: { text: "Win", tone: "success" },
  draw: { text: "Draw", tone: "neutral" },
  loss: { text: "Loss", tone: "danger" },
} as const;

export function GameHistory({ playerId }: { playerId: string }) {
  const navigate = useNavigate();
  const [status, setStatus] = useState<StatusFilter>("all");
  const [mode, setMode] = useState<"" | GameMode>("");
  const [offset, setOffset] = useState(0);
  const query: GameListQuery = {
    player_id: playerId,
    status: status === "all" ? undefined : status,
    mode: mode || undefined,
    limit: LIMIT,
    offset,
  };
  const q = useQuery({
    queryKey: qk.games(query),
    queryFn: () => gamesApi.list(query),
    placeholderData: keepPreviousData,
  });
  const rows = q.data ? historyRows(q.data.games, playerId) : [];
  const total = q.data?.total ?? 0;
  const info = pageInfo(offset, LIMIT, total, rows.length);
  const filtered = status !== "all" || mode !== "";

  return (
    <Panel
      title="Game history"
      subtitle={q.data ? `${total} game${total === 1 ? "" : "s"}` : undefined}
      flush
      actions={
        <div className="db-filters">
          <Segmented<StatusFilter>
            label="Status"
            size="sm"
            value={status}
            onChange={(v) => {
              setStatus(v);
              setOffset(0);
            }}
            options={[
              { value: "all", label: "All" },
              { value: "active", label: "Active" },
              { value: "finished", label: "Finished" },
              { value: "aborted", label: "Aborted" },
            ]}
          />
          <label className="sr-only" htmlFor="db-mode-filter">
            Mode
          </label>
          <Select
            id="db-mode-filter"
            className="db-mode-select"
            value={mode}
            onChange={(e) => {
              setMode(e.target.value as "" | GameMode);
              setOffset(0);
            }}
          >
            <option value="">All modes</option>
            {(["human_vs_ai", "ai_vs_ai", "human_vs_human", "imported"] as const).map((m) => (
              <option key={m} value={m}>
                {MODE_LABEL[m]}
              </option>
            ))}
          </Select>
        </div>
      }
    >
      {q.isPending ? (
        <LoadingState label="Loading games" />
      ) : q.isError ? (
        <ErrorState error={q.error} onRetry={() => q.refetch()} />
      ) : rows.length === 0 ? (
        <EmptyState
          icon={<History size={18} />}
          title={filtered ? "No games match these filters" : "No games yet"}
          action={
            filtered ? (
              <Button
                size="sm"
                onClick={() => {
                  setStatus("all");
                  setMode("");
                  setOffset(0);
                }}
              >
                Clear filters
              </Button>
            ) : (
              <Link to="/play">Play your first game</Link>
            )
          }
        />
      ) : (
        <>
          <div className="table-wrap">
            <table className="table" aria-busy={q.isFetching}>
              <thead>
                <tr>
                  <th>Date</th>
                  <th>Opponent</th>
                  <th>Colour</th>
                  <th>Result</th>
                  <th>Termination</th>
                  <th className="r">Moves</th>
                  <th>Opening</th>
                  <th className="r">
                    <span className="sr-only">Actions</span>
                  </th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => {
                  const g = r.game;
                  const o = r.outcome ? OUTCOME[r.outcome] : null;
                  return (
                    <tr key={r.id} className="is-clickable" onClick={() => navigate(`/games/${r.id}`)}>
                      <td className="faint">{fmtDate(r.createdAt)}</td>
                      <td className="db-opp">
                        <Link to={`/games/${r.id}`} className="row-link" onClick={(e) => e.stopPropagation()}>
                          <span className="db-opp__name truncate">{sideLabel(r.opponent)}</span>
                          <span className="db-opp__meta truncate">
                            {r.opponent.kind === "ai"
                              ? [humanize(r.opponent.profile_id), r.opponent.personality ? humanize(r.opponent.personality) : null]
                                  .filter(Boolean)
                                  .join(" · ")
                              : MODE_LABEL[g.mode]}
                            {r.opponent.elo > 0 ? ` · ${Math.round(r.opponent.elo)}` : ""}
                          </span>
                        </Link>
                      </td>
                      <td>
                        {r.color ? (
                          <span className="db-color">
                            <span className={`db-color__dot db-color__dot--${r.color}`} aria-hidden="true" />
                            {r.color === "white" ? "White" : "Black"}
                          </span>
                        ) : (
                          <span className="faint">—</span>
                        )}
                      </td>
                      <td>
                        {o ? (
                          <Badge tone={o.tone}>{o.text}</Badge>
                        ) : g.status === "active" ? (
                          <Badge tone="accent" dot>
                            Live
                          </Badge>
                        ) : g.status === "aborted" ? (
                          <Badge>Aborted</Badge>
                        ) : (
                          <span className="num">{g.result}</span>
                        )}
                      </td>
                      <td className="faint">{g.termination ? TERMINATION_TEXT[g.termination] : "—"}</td>
                      <td className="r">{Math.ceil(g.ply_count / 2)}</td>
                      <td className="db-opening">
                        {g.opening ? (
                          <span className="truncate" title={`${g.opening.eco} ${g.opening.name}`}>
                            <span className="mono faint">{g.opening.eco}</span> {g.opening.name}
                          </span>
                        ) : (
                          <span className="faint">—</span>
                        )}
                      </td>
                      <td className="r">
                        <span className="db-row-actions" onClick={(e) => e.stopPropagation()}>
                          {g.has_analysis && <Badge tone="accent">Analysed</Badge>}
                          <Link
                            to={`/analysis/${r.id}`}
                            className="icon-btn icon-btn--sm"
                            aria-label={g.has_analysis ? "Open analysis" : "Analyse game"}
                            title={g.has_analysis ? "Open analysis" : "Analyse game"}
                          >
                            <Microscope size={15} />
                          </Link>
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <div className="db-pager">
            <span className="faint num">
              {info.from}–{info.to} of {total}
            </span>
            <div className="row">
              <IconButton
                size="sm"
                variant="secondary"
                label="Previous page"
                icon={<ChevronLeft size={15} />}
                disabled={offset === 0}
                onClick={() => setOffset(Math.max(0, offset - LIMIT))}
              />
              <span className="num db-pager__page">
                {info.page + 1} / {info.pages}
              </span>
              <IconButton
                size="sm"
                variant="secondary"
                label="Next page"
                icon={<ChevronRight size={15} />}
                disabled={offset + LIMIT >= total}
                onClick={() => setOffset(offset + LIMIT)}
              />
            </div>
          </div>
        </>
      )}
    </Panel>
  );
}
