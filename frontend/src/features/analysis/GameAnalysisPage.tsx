import { useCallback, useMemo, useState } from "react";
import { Link, useParams } from "react-router";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Download, ExternalLink, Microscope, RotateCw } from "lucide-react";
import { analysisApi, gamesApi } from "@/api/endpoints";
import { errorMessage, isApiError } from "@/api/client";
import { qk } from "@/api/queryKeys";
import type { Color } from "@/api/types";
import { useHealth } from "@/app/health";
import { useSettings } from "@/app/settings";
import { Board, EvalBar } from "@/components/board";
import { HistoryControls, MoveList, PlayerStrip } from "@/components/game";
import {
  Badge,
  Button,
  ErrorState,
  LoadingState,
  NumberField,
  PageHeader,
  Panel,
  Spinner,
} from "@/components/ui";
import { isCheckFen, kingSquare, turnFromFen } from "@/lib/chess";
import { fmtDateTime } from "@/lib/format";
import { humanColor, resultHeadline, sideLabel } from "@/lib/gameText";
import { useDocumentTitle, useNow } from "@/lib/hooks";
import { materialBalance } from "@/lib/material";
import {
  annotationsFor,
  arrowsForPly,
  badgesForPly,
  evalGraphRows,
  moveAtPly,
} from "./analysisTransforms";
import { EvalGraph } from "./EvalGraph";
import { MoveDetail } from "./MoveDetail";
import { SummaryTable } from "./SummaryTable";
import { PositionAnalysisPanel } from "./PositionAnalysisPanel";
import "./analysis.css";

function barLabel(rawCp: number | null): string | undefined {
  if (rawCp === null) return undefined;
  if (Math.abs(rawCp) >= 10000) return "M";
  return (Math.abs(rawCp) / 100).toFixed(1);
}

export default function GameAnalysisPage() {
  const { gameId = "" } = useParams();
  const qc = useQueryClient();
  const { showCoords } = useSettings();
  const { stockfishUp, mlUp } = useHealth();

  const game = useQuery({ queryKey: qk.game(gameId), queryFn: () => gamesApi.get(gameId), enabled: !!gameId });
  const analysis = useQuery({
    queryKey: qk.gameAnalysis(gameId),
    queryFn: () => analysisApi.getGameAnalysis(gameId),
    enabled: !!gameId,
    retry: false,
    staleTime: Infinity,
    meta: { silent: true },
  });
  const notAnalysed = isApiError(analysis.error) && analysis.error.isNotFound;

  const [depth, setDepth] = useState(12);
  const [startedAt, setStartedAt] = useState<number | null>(null);
  const run = useMutation({
    mutationFn: () => analysisApi.analyseGame(gameId, depth),
    meta: { silent: true },
    onMutate: () => setStartedAt(Date.now()),
    onSuccess: (a) => {
      qc.setQueryData(qk.gameAnalysis(gameId), a);
      qc.invalidateQueries({ queryKey: qk.game(gameId) });
      qc.invalidateQueries({ queryKey: qk.gamesAll });
    },
  });
  const now = useNow(1000, run.isPending);
  const elapsed = run.isPending && startedAt ? Math.max(0, Math.round((now - startedAt) / 1000)) : 0;

  const [ply, setPly] = useState(0);
  const [flipped, setFlipped] = useState(false);
  const onFlip = useCallback(() => setFlipped((f) => !f), []);

  const g = game.data;
  useDocumentTitle(g ? `Analysis · ${sideLabel(g.white, "white")} vs ${sideLabel(g.black, "black")}` : "Game analysis");

  const a = analysis.data;
  const rows = useMemo(() => (a && g ? evalGraphRows(a, g.start_fen) : []), [a, g]);
  const annotations = useMemo(() => (a ? annotationsFor(a) : undefined), [a]);
  const sans = useMemo(() => g?.moves.map((m) => m.san) ?? [], [g]);

  if (game.isPending) return <LoadingState label="Loading game" />;
  if (game.isError) return <ErrorState error={game.error} onRetry={() => game.refetch()} />;
  if (!g) return null;

  const maxPly = g.moves.length;
  const cur = Math.min(ply, maxPly);
  const fen = cur === 0 ? g.start_fen : g.moves[cur - 1].fen_after;
  const last = cur > 0 ? g.moves[cur - 1].uci : null;
  const lastMove = last ? { from: last.slice(0, 2), to: last.slice(2, 4) } : null;
  const check = isCheckFen(fen) ? kingSquare(fen, turnFromFen(fen)) : null;
  const baseOrientation: Color = humanColor(g) ?? "white";
  const orientation: Color = flipped ? (baseOrientation === "white" ? "black" : "white") : baseOrientation;
  const top: Color = orientation === "white" ? "black" : "white";
  const mat = materialBalance(fen);
  const row = rows.find((r) => r.ply === cur);
  const selectedMove = moveAtPly(a, cur);

  const strip = (c: Color) => (
    <PlayerStrip
      side={g[c]}
      color={c}
      captured={c === "white" ? mat.capturedByWhite : mat.capturedByBlack}
      advantage={c === "white" ? mat.diff : -mat.diff}
    />
  );

  const runPanel = (
    <Panel title="Analyse this game" subtitle={`Stockfish depth per move${mlUp ? " + neural human-likeness" : ""}`}>
      <div className="stack">
        {!stockfishUp && (
          <div className="banner banner--warning" role="status">
            <span className="banner__text">Stockfish isn't available on the server, so analysis can't run right now.</span>
          </div>
        )}
        {!mlUp && stockfishUp && (
          <p className="faint an-small">ML service offline: human-likeness will be missing from this analysis.</p>
        )}
        <NumberField label="Depth" value={depth} onChange={setDepth} min={6} max={22} step={1} slider hint="Higher is slower but more precise." />
        {run.isError && (
          <div className="banner banner--danger" role="alert">
            <span className="banner__text">{errorMessage(run.error)}</span>
          </div>
        )}
        <Button
          variant="primary"
          icon={run.isPending ? <Spinner size={14} /> : <Microscope size={15} />}
          onClick={() => run.mutate()}
          disabled={run.isPending || !stockfishUp || maxPly === 0}
          block
        >
          {run.isPending ? `Analysing ${maxPly} moves… ${elapsed}s` : a ? "Re-run analysis" : "Run analysis"}
        </Button>
        {run.isPending && (
          <p className="faint an-small" aria-live="polite">
            Analysis runs on the server and finishes in one go; long games at high depth can take a minute.
          </p>
        )}
      </div>
    </Panel>
  );

  const header = (
      <PageHeader
        eyebrow={
          <>
            <Link to="/analysis">Analysis</Link>
            <span aria-hidden="true">/</span>
            <span>{fmtDateTime(g.created_at)}</span>
          </>
        }
        title={
          <>
            {sideLabel(g.white, "white")} <span className="faint">vs</span> {sideLabel(g.black, "black")}
            <Badge tone={g.status === "active" ? "accent" : "neutral"}>
              {g.status === "active" ? "In progress" : `${g.result} · ${resultHeadline(g.result, g.termination, g.status)}`}
            </Badge>
          </>
        }
        description={g.opening ? `${g.opening.eco} · ${g.opening.name}` : undefined}
        actions={
          <>
            <Link className="btn btn--secondary btn--md" to={`/games/${g.id}`}>
              <ExternalLink size={15} aria-hidden="true" />
              <span className="btn__label">Open game</span>
            </Link>
            <a className="btn btn--secondary btn--md" href={gamesApi.pgnUrl(g.id)} download={`game-${g.id}.pgn`}>
              <Download size={15} aria-hidden="true" />
              <span className="btn__label">PGN</span>
            </a>
            {a && (
              <Button icon={<RotateCw size={15} />} onClick={() => run.mutate()} loading={run.isPending} disabled={!stockfishUp}>
                Re-run
              </Button>
            )}
          </>
        }
      />
  );

  // A position with no moves (e.g. a PGN with only a FEN): there is no game to analyse move by
  // move, so analyse and explore the position itself instead of dead-ending.
  if (maxPly === 0)
    return (
      <div className="an-page">
        {header}
        <div className="banner banner--info" role="status">
          <span className="banner__text">
            This game has no moves yet, so there is nothing to analyse move by move. Below is the starting position with
            Stockfish and neural analysis — play moves on the board to explore.
          </span>
        </div>
        <PositionAnalysisPanel initialFen={g.start_fen} />
      </div>
    );

  return (
    <div className="an-page">
      {header}

      <div className="board-layout">
        <div className="board-layout__board">
          {strip(top)}
          <div className="board-with-eval">
            <EvalBar
              whiteScore={row && row.win !== null ? row.win / 100 : null}
              label={row ? barLabel(row.rawCp) : undefined}
              orientation={orientation}
            />
            <Board
              fen={fen}
              orientation={orientation}
              lastMove={lastMove}
              checkSquare={check}
              arrows={arrowsForPly(a, cur)}
              badges={badgesForPly(a, cur)}
              showCoordinates={showCoords}
              label={`Board after ${cur === 0 ? "the start" : `move ${g.moves[cur - 1].san}`}`}
            />
          </div>
          {strip(orientation)}
          <div className="an-board-foot">
            <HistoryControls ply={cur} maxPly={maxPly} onChange={setPly} onFlip={onFlip} />
            <span className="faint an-small num">
              {cur}/{maxPly}
            </span>
          </div>
        </div>

        <div className="board-layout__side">
          {analysis.isPending ? (
            <Panel title="Summary">
              <LoadingState compact label="Loading analysis" />
            </Panel>
          ) : a ? (
            <>
              <Panel title="Summary" subtitle={`Depth ${a.depth} · analysed ${fmtDateTime(a.created_at)}`} flush>
                <SummaryTable analysis={a} game={g} />
              </Panel>
              <Panel title="Selected move">
                <MoveDetail move={selectedMove} startFen={g.start_fen} />
              </Panel>
            </>
          ) : notAnalysed ? (
            runPanel
          ) : (
            <Panel title="Summary">
              <ErrorState compact error={analysis.error} onRetry={() => analysis.refetch()} />
            </Panel>
          )}
          <Panel title="Moves" flush>
            <MoveList sans={sans} startFen={g.start_fen} currentPly={cur} onSelect={setPly} annotations={annotations} maxHeight={300} />
          </Panel>
        </div>
      </div>

      {a && rows.length > 1 && (
        <div className="an-graph">
          <EvalGraph rows={rows} currentPly={cur} onSelectPly={setPly} />
        </div>
      )}
      {a && run.isPending && (
        <p className="faint an-small" role="status">
          Re-analysing… {elapsed}s
        </p>
      )}
    </div>
  );
}
