import { useCallback, useEffect, useMemo, useState, type KeyboardEvent } from "react";
import { Link, useSearchParams } from "react-router";
import { useQuery } from "@tanstack/react-query";
import { ChevronLeft, FlipVertical2, Home, Microscope } from "lucide-react";
import { openingsApi } from "@/api/endpoints";
import { qk } from "@/api/queryKeys";
import type { Color } from "@/api/types";
import { useSettings } from "@/app/settings";
import { Board } from "@/components/board";
import {
  Badge,
  ErrorState,
  IconButton,
  KpiTile,
  LoadingState,
  PageHeader,
  Panel,
  Spinner,
  WdlBar,
  cx,
} from "@/components/ui";
import { isCheckFen, kingSquare, legalMovesUci, turnFromFen } from "@/lib/chess";
import { fmtCompact, fmtInt, fmtPct } from "@/lib/format";
import { useDocumentTitle } from "@/lib/hooks";
import { EngineContinuations } from "./EngineContinuations";
import { breadcrumbs, explorerRows, parseLine, positionWdl, replayLine, serializeLine } from "./explorerTransforms";
import "./openings.css";

export default function OpeningsPage() {
  useDocumentTitle("Opening explorer");
  const { showCoords } = useSettings();
  const [params, setParams] = useSearchParams();
  const requested = useMemo(() => parseLine(params.get("line")), [params]);
  const replay = useMemo(() => replayLine(requested), [requested]);
  const line = replay.line;
  const fen = replay.fens[replay.fens.length - 1];
  const [orientation, setOrientation] = useState<Color>("white");

  const setLine = useCallback(
    (next: string[]) => setParams(next.length ? { line: serializeLine(next) } : {}),
    [setParams],
  );

  const explorer = useQuery({
    queryKey: qk.explorer(fen),
    queryFn: () => openingsApi.explore(fen),
    staleTime: 5 * 60_000,
  });
  const data = explorer.data;
  const rows = useMemo(() => explorerRows(data), [data]);
  const wdl = positionWdl(rows);
  const crumbs = breadcrumbs(replay.sans);
  const legal = useMemo(() => legalMovesUci(fen), [fen]);
  const lastUci = line[line.length - 1];
  const check = isCheckFen(fen) ? kingSquare(fen, turnFromFen(fen)) : null;

  // Remember the last named opening along the line so transpositions out of the book keep context.
  const [named, setNamed] = useState<{ eco: string; name: string; depth: number } | null>(null);
  const opening = data?.opening ?? null;
  if (opening && (named?.name !== opening.name || named.depth !== line.length)) {
    setNamed({ ...opening, depth: line.length });
  }
  const shownOpening = opening ?? (named && named.depth <= line.length ? named : null);

  const descend = (uci: string) => setLine([...line, uci]);
  const back = () => setLine(line.slice(0, -1));

  useEffect(() => {
    const onKey = (e: globalThis.KeyboardEvent) => {
      const t = e.target as HTMLElement | null;
      if (t?.closest("input, textarea, select, [role=grid], dialog[open]")) return;
      if (e.key === "ArrowLeft" && line.length > 0) {
        e.preventDefault();
        setLine(line.slice(0, -1));
      } else if (e.key === "Home" && line.length > 0) {
        e.preventDefault();
        setLine([]);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [line, setLine]);

  const onRowKey = (e: KeyboardEvent<HTMLTableRowElement>, uci: string) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      descend(uci);
    }
  };

  const totalGames = data ? Math.max(data.total_games, rows.reduce((s, r) => s + r.games, 0)) : 0;

  return (
    <div className="op-page">
      <PageHeader
        title="Opening explorer"
        description="What humans actually play, from the opening tree built on CC0 Lichess games. Click a move or play it on the board."
      />

      <nav className="op-crumbs" aria-label="Current line">
        <ol>
          <li>
            <button type="button" className={cx("op-crumb", line.length === 0 && "is-current")} onClick={() => setLine([])} aria-current={line.length === 0 ? "step" : undefined}>
              <Home size={13} aria-hidden="true" /> Start
            </button>
          </li>
          {crumbs.map((c) => (
            <li key={c.depth}>
              <span className="op-crumb__sep" aria-hidden="true">
                ›
              </span>
              <button
                type="button"
                className={cx("op-crumb mono", c.depth === line.length && "is-current")}
                onClick={() => setLine(line.slice(0, c.depth))}
                aria-current={c.depth === line.length ? "step" : undefined}
              >
                {c.label}
              </button>
            </li>
          ))}
        </ol>
      </nav>

      <div className="board-layout">
        <div className="board-layout__board">
          <Board
            fen={fen}
            orientation={orientation}
            legalMoves={legal}
            onMove={descend}
            lastMove={lastUci ? { from: lastUci.slice(0, 2), to: lastUci.slice(2, 4) } : null}
            checkSquare={check}
            arrows={rows.slice(0, 3).map((r, i) => ({
              from: r.uci.slice(0, 2),
              to: r.uci.slice(2, 4),
              tone: i === 0 ? ("primary" as const) : ("alt" as const),
              weight: rows[0] ? r.games / rows[0].games : 1,
            }))}
            showCoordinates={showCoords}
            label="Opening explorer board"
          />
          <div className="op-board-foot">
            <div className="row">
              <IconButton label="Back one move (←)" icon={<ChevronLeft size={17} />} onClick={back} disabled={line.length === 0} />
              <IconButton label="Back to start (Home)" icon={<Home size={16} />} onClick={() => setLine([])} disabled={line.length === 0} />
              <IconButton label="Flip board" icon={<FlipVertical2 size={16} />} onClick={() => setOrientation((o) => (o === "white" ? "black" : "white"))} />
            </div>
            <Link className="btn btn--ghost btn--sm" to="/analysis">
              <Microscope size={14} aria-hidden="true" />
              <span className="btn__label">Analyse positions</span>
            </Link>
          </div>
        </div>

        <div className="board-layout__side">
          <div className="op-opening">
            <div className="op-opening__eco mono">{shownOpening?.eco ?? "—"}</div>
            <div className="op-opening__name">
              {shownOpening?.name ?? (line.length === 0 ? "Starting position" : "Unnamed line")}
              {!opening && shownOpening && <Badge>transposed</Badge>}
            </div>
          </div>

          <div className="kpi-grid op-kpis">
            <KpiTile label="Games" value={data ? fmtCompact(totalGames) : "—"} />
            <KpiTile label="Candidate moves" value={data ? fmtInt(rows.length) : "—"} />
            <KpiTile label="To move" value={turnFromFen(fen) === "white" ? "White" : "Black"} />
          </div>

          {wdl && (
            <div className="op-wdl">
              <div className="op-wdl__labels faint">
                <span>White {fmtPct(wdl.white)}</span>
                <span>Draw {fmtPct(wdl.draw)}</span>
                <span>Black {fmtPct(wdl.black)}</span>
              </div>
              <WdlBar win={wdl.white} draw={wdl.draw} loss={wdl.black} />
            </div>
          )}

          <Panel title="Moves" actions={explorer.isFetching ? <Spinner size={14} label="Loading" /> : undefined} flush>
            {explorer.isPending ? (
              <LoadingState compact label="Loading moves" />
            ) : explorer.isError && !data ? (
              <ErrorState compact error={explorer.error} onRetry={() => explorer.refetch()} />
            ) : rows.length === 0 ? (
              <EngineContinuations fen={fen} onPick={descend} />
            ) : (
              <div className="table-wrap">
                <table className="table op-table">
                  <thead>
                    <tr>
                      <th scope="col">Move</th>
                      <th scope="col" className="r">
                        Games
                      </th>
                      <th scope="col" className="op-col-wdl">
                        White · Draw · Black
                      </th>
                      <th scope="col" className="r">
                        Avg Elo
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((r) => (
                      <tr
                        key={r.uci}
                        className="is-clickable"
                        tabIndex={0}
                        onClick={() => descend(r.uci)}
                        onKeyDown={(e) => onRowKey(e, r.uci)}
                        aria-label={`${r.san}: ${fmtInt(r.games)} games, White ${fmtPct(r.white_win_rate)}, draw ${fmtPct(r.draw_rate)}, Black ${fmtPct(r.black_win_rate)}`}
                      >
                        <td className="mono op-san">{r.san}</td>
                        <td className="r">
                          <div>{fmtCompact(r.games)}</div>
                          <div className="faint op-share">{fmtPct(r.share)}</div>
                        </td>
                        <td className="op-col-wdl">
                          <WdlBar win={r.white_win_rate} draw={r.draw_rate} loss={r.black_win_rate} showText />
                        </td>
                        <td className="r">{r.avg_elo ? fmtInt(r.avg_elo) : "—"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Panel>
        </div>
      </div>
    </div>
  );
}
