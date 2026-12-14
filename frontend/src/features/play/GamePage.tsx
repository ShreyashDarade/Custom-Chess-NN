import { useMemo, useState } from "react";
import { Link, useNavigate, useParams } from "react-router";
import { useMutation, useQuery } from "@tanstack/react-query";
import { Download, Flag, Handshake, Microscope, Radio, RotateCcw, X } from "lucide-react";
import { analysisApi, catalogApi, gamesApi } from "@/api/endpoints";
import { qk } from "@/api/queryKeys";
import { errorMessage, isApiError } from "@/api/client";
import type { Color, GameState } from "@/api/types";
import { useHealth } from "@/app/health";
import { useSettings } from "@/app/settings";
import { Board, EvalBar } from "@/components/board";
import { uciSquares } from "@/components/board/boardLogic";
import { HistoryControls, MoveList, PlayerStrip } from "@/components/game";
import { Badge, Button, Dialog, EmptyState, ErrorState, LoadingState, PageHeader, Panel, useToast } from "@/components/ui";
import { isCheckFen, kingSquare, opposite } from "@/lib/chess";
import { timeControlLabel } from "@/lib/clock";
import { downloadText } from "@/lib/download";
import { humanize } from "@/lib/format";
import { MODE_LABEL, resultHeadline, sideLabel } from "@/lib/gameText";
import { materialBalance } from "@/lib/material";
import { useDocumentTitle } from "@/lib/hooks";
import { suggestionArrows, suggestionKey, suggestionRequest, useCoachSettings } from "./coach";
import { AiInsightPanel } from "./components/AiInsightPanel";
import { CoachPanel } from "./components/CoachPanel";
import { GameClock } from "./components/GameClock";
import { GameOverDialog } from "./components/GameOverDialog";
import { canAbort, defaultOrientation, fenAtPly, humanCanMove, insightColor, insightWhitePov, rematchRequest } from "./gameLogic";
import { useGame } from "./useGame";
import "./play.css";

function GameView({ game, ctl }: { game: GameState; ctl: ReturnType<typeof useGame> }) {
  const navigate = useNavigate();
  const toast = useToast();
  const { showCoords } = useSettings();
  const [flipped, setFlipped] = useState(false);
  /** null = follow the live position. */
  const [viewPly, setViewPly] = useState<number | null>(null);
  const [confirmResign, setConfirmResign] = useState(false);
  const [dismissedOver, setDismissedOver] = useState(false);
  const [sawActive, setSawActive] = useState(game.status === "active");
  if (game.status === "active" && !sawActive) setSawActive(true);

  const pending = ctl.pending;
  const liveSans = useMemo(() => {
    const s = game.moves.map((m) => m.san);
    if (pending) s.push(pending.san);
    return s;
  }, [game.moves, pending]);
  const livePly = liveSans.length;
  const ply = viewPly === null ? livePly : Math.min(viewPly, livePly);
  const isLive = ply === livePly;

  const fen = isLive ? (pending ? pending.fen : game.fen) : fenAtPly(game, ply);
  const lastUci = isLive && pending ? pending.uci : ply > 0 ? game.moves[ply - 1]?.uci : null;
  const lastMove = uciSquares(lastUci);
  const sideToMove: Color = fen.split(" ")[1] === "b" ? "black" : "white";
  const inCheck = isLive && !pending ? game.in_check : isCheckFen(fen);
  const checkSquare = inCheck ? kingSquare(fen, sideToMove) : null;

  const baseOrientation = defaultOrientation(game);
  const orientation: Color = flipped ? opposite(baseOrientation) : baseOrientation;
  const interactive = isLive && !pending && humanCanMove(game) && !ctl.moving;
  const active = game.status === "active";

  const material = useMemo(() => materialBalance(fen), [fen]);
  const aiColor = insightColor(game);

  // two-player games: the AI coach suggests a move for whoever is to move
  const { mlUp } = useHealth();
  const twoPlayer = game.mode === "human_vs_human";
  const [coach, setCoach] = useCoachSettings();
  const catalog = useQuery({ queryKey: qk.opponents, queryFn: catalogApi.opponents, staleTime: 60_000, enabled: twoPlayer });
  const coachIdle = !active
    ? "The game is over."
    : !isLive
      ? "Suggestions follow the live position. Go back to live to see the next one."
      : !mlUp
        ? "The ML service is offline, so the coach can't suggest moves right now."
        : null;
  const suggestReq = suggestionRequest(game.fen, coach, game.start_fen, game.moves.map((m) => m.uci));
  const suggestion = useQuery({
    queryKey: qk.suggestion(suggestionKey(suggestReq)),
    queryFn: () => analysisApi.suggest(suggestReq),
    enabled: twoPlayer && coach.enabled && !coachIdle && !pending,
    staleTime: Infinity,
    retry: 1,
    meta: { silent: true },
  });
  const coachArrows =
    twoPlayer && coach.enabled && !coachIdle && !pending && suggestion.data?.fen.split(" ")[0] === game.fen.split(" ")[0]
      ? suggestionArrows(suggestion.data)
      : undefined;

  const coachEval =
    coachArrows && suggestion.data ? insightWhitePov(suggestion.data.insight, sideToMove).expected : null;
  const evalWhite = game.last_ai ? insightWhitePov(game.last_ai, aiColor).expected : coachEval;

  const humanSideColor: Color | null =
    game.mode === "human_vs_ai" ? (game.white.kind === "human" ? "white" : "black") : null;

  const rematch = useMutation({
    mutationFn: () => gamesApi.create(rematchRequest(game)),
    meta: { errorTitle: "Couldn't start a rematch" },
    onSuccess: (g) => navigate(g.mode === "ai_vs_ai" ? `/games/${g.id}` : `/play/${g.id}`),
  });

  const downloadPgn = async () => {
    try {
      const pgn = await gamesApi.pgn(game.id);
      downloadText(`game-${game.id}.pgn`, pgn, "application/x-chess-pgn");
    } catch (e) {
      toast.error("Couldn't download PGN", errorMessage(e));
    }
  };

  const over = game.status !== "active";
  const showOver = over && sawActive && !dismissedOver;

  const strip = (color: Color) => {
    const side = color === "white" ? game.white : game.black;
    const captured = color === "white" ? material.capturedByWhite : material.capturedByBlack;
    const adv = color === "white" ? material.diff : -material.diff;
    return (
      <PlayerStrip
        side={side}
        color={color}
        captured={captured}
        advantage={adv}
        active={active && game.turn === color}
        thinking={active && game.ai_thinking && game.turn === color && side.kind === "ai"}
        clock={
          game.clock ? <GameClock clock={game.clock} color={color} receivedAt={ctl.receivedAt} live={active} /> : undefined
        }
      />
    );
  };

  const top = opposite(orientation);
  const bottom = orientation;

  return (
    <div className="pl-game">
      <PageHeader
        eyebrow={
          <>
            <Link to={game.mode === "ai_vs_ai" ? "/arena" : "/play"}>{game.mode === "ai_vs_ai" ? "Arena" : "Play"}</Link>
            <span aria-hidden="true">/</span>
            <span>{MODE_LABEL[game.mode] ?? game.mode}</span>
          </>
        }
        title={
          <>
            <span className="truncate">
              {sideLabel(game.white)} <span className="faint">vs</span> {sideLabel(game.black)}
            </span>
            {active ? (
              <Badge tone="success" dot>
                Live
              </Badge>
            ) : (
              <Badge tone={game.status === "aborted" ? "neutral" : "brass"}>{resultHeadline(game.result, game.termination, game.status)}</Badge>
            )}
          </>
        }
        description={
          <>
            {game.clock ? timeControlLabel(game.clock.base_ms, game.clock.increment_ms) : "Untimed"}
            {game.opening && (
              <>
                {" · "}
                <span className="mono">{game.opening.eco}</span> {game.opening.name}
              </>
            )}
            {game.tournament_id && (
              <>
                {" · "}
                <Link to={`/arena/${game.tournament_id}`}>Tournament</Link>
              </>
            )}
          </>
        }
        actions={
          <span className={`pl-live ${ctl.socketStatus === "open" ? "is-on" : ""}`} title="Live connection">
            <Radio size={13} aria-hidden="true" />
            {ctl.socketStatus === "open" ? "Connected" : active ? "Reconnecting…" : "Offline"}
          </span>
        }
      />

      <div className="board-layout">
        <div className="board-layout__board">
          {strip(top)}
          <div className="board-with-eval">
            <EvalBar whiteScore={evalWhite} orientation={orientation} />
            <Board
              fen={fen}
              orientation={orientation}
              legalMoves={interactive ? game.legal_moves : undefined}
              onMove={ctl.sendMove}
              lastMove={lastMove}
              checkSquare={checkSquare}
              arrows={coachArrows}
              showCoordinates={showCoords}
              label={`Board, ${sideToMove} to move`}
            />
          </div>
          {strip(bottom)}
          {!isLive && (
            <div className="banner banner--info pl-history-banner">
              <span className="banner__text">
                Viewing move {ply} of {livePly}
              </span>
              <Button size="sm" onClick={() => setViewPly(null)}>
                Back to live
              </Button>
            </div>
          )}
        </div>

        <div className="board-layout__side">
          <Panel
            title="Moves"
            actions={
              <HistoryControls
                ply={ply}
                maxPly={livePly}
                onChange={(p) => setViewPly(p >= livePly ? null : p)}
                onFlip={() => setFlipped((f) => !f)}
              />
            }
            flush
          >
            <MoveList
              sans={liveSans}
              startFen={game.start_fen}
              currentPly={ply}
              onSelect={(p) => setViewPly(p >= livePly ? null : p)}
              maxHeight={260}
              emptyText={active ? (humanCanMove(game) ? "Your move." : "Waiting for the first move…") : "No moves were played."}
            />
            <div className="pl-actions">
              {active && game.mode !== "ai_vs_ai" && (
                <>
                  {canAbort(game) ? (
                    <Button size="sm" icon={<X size={14} />} onClick={() => ctl.abort.mutate()} loading={ctl.abort.isPending}>
                      Abort
                    </Button>
                  ) : (
                    <Button size="sm" variant="danger" icon={<Flag size={14} />} onClick={() => setConfirmResign(true)}>
                      Resign
                    </Button>
                  )}
                  {game.mode === "human_vs_ai" && (
                    <Button
                      size="sm"
                      icon={<Handshake size={14} />}
                      onClick={() => ctl.offerDraw.mutate()}
                      loading={ctl.offerDraw.isPending}
                      disabled={canAbort(game)}
                      title="The AI accepts when the position is balanced after move 20"
                    >
                      Offer draw
                    </Button>
                  )}
                </>
              )}
              {over && (
                <>
                  {game.moves.length > 0 && (
                    <Link to={`/analysis/${game.id}`} className="btn btn--primary btn--sm">
                      <Microscope size={14} aria-hidden="true" /> {game.has_analysis ? "View analysis" : "Analyse"}
                    </Link>
                  )}
                  <Button size="sm" icon={<RotateCcw size={14} />} onClick={() => rematch.mutate()} loading={rematch.isPending}>
                    Rematch
                  </Button>
                </>
              )}
              <Button size="sm" variant="ghost" icon={<Download size={14} />} onClick={downloadPgn}>
                PGN
              </Button>
            </div>
          </Panel>
          <AiInsightPanel game={game} />
          {twoPlayer && (
            <CoachPanel
              coach={coach}
              onCoachChange={setCoach}
              catalog={catalog.data}
              suggestion={suggestion}
              sideToMove={sideToMove}
              canPlay={interactive}
              onPlay={ctl.sendMove}
              idle={coachIdle}
            />
          )}
          {game.mode !== "human_vs_ai" && (
            <Panel title="Players">
              <dl className="kv">
                {(["white", "black"] as const).map((c) => {
                  const s = c === "white" ? game.white : game.black;
                  return (
                    <div key={c} style={{ display: "contents" }}>
                      <dt>{humanize(c)}</dt>
                      <dd>
                        {s.kind === "ai"
                          ? `${humanize(s.profile_id)}${s.personality ? ` · ${humanize(s.personality)}` : ""} · ${Math.round(s.elo)}`
                          : s.name}
                      </dd>
                    </div>
                  );
                })}
              </dl>
            </Panel>
          )}
        </div>
      </div>

      <Dialog
        open={confirmResign}
        onClose={() => setConfirmResign(false)}
        title="Resign this game?"
        description="The game ends immediately and counts as a loss."
        size="sm"
        footer={
          <>
            <Button variant="ghost" onClick={() => setConfirmResign(false)}>
              Keep playing
            </Button>
            <Button
              variant="danger"
              icon={<Flag size={14} />}
              loading={ctl.resign.isPending}
              onClick={() =>
                ctl.resign.mutate(humanSideColor ?? (game.turn as Color), { onSettled: () => setConfirmResign(false) })
              }
            >
              Resign
            </Button>
          </>
        }
      />

      <GameOverDialog
        game={game}
        open={showOver}
        onClose={() => setDismissedOver(true)}
        onRematch={() => rematch.mutate()}
        rematching={rematch.isPending}
        onDownload={downloadPgn}
      />
    </div>
  );
}

export default function GamePage() {
  const { gameId = "" } = useParams();
  useDocumentTitle("Game");
  const ctl = useGame(gameId);
  if (ctl.query.isPending) return <LoadingState label="Loading game" />;
  if (ctl.query.isError) {
    if (isApiError(ctl.query.error) && ctl.query.error.isNotFound)
      return (
        <EmptyState title="Game not found" action={<Link to="/play">Start a new game</Link>}>
          This game doesn't exist or was deleted.
        </EmptyState>
      );
    return <ErrorState error={ctl.query.error} onRetry={() => ctl.query.refetch()} />;
  }
  return <GameView key={ctl.query.data.id} game={ctl.query.data} ctl={ctl} />;
}
