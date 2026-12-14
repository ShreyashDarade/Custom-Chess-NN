import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { CheckCircle2, Eye, Flame, Lightbulb, SkipForward, UserRound, XCircle } from "lucide-react";
import { puzzlesApi } from "@/api/endpoints";
import { isApiError } from "@/api/client";
import { qk } from "@/api/queryKeys";
import type { Player, Puzzle } from "@/api/types";
import { PlayerDialog } from "@/app/layout/PlayerDialog";
import { usePlayer } from "@/app/player";
import { useSettings } from "@/app/settings";
import { Board, type BoardArrow, type SquareBadge } from "@/components/board";
import { parseFenBoard, pieceName } from "@/components/board/boardLogic";
import {
  Badge,
  Button,
  EmptyState,
  ErrorState,
  Field,
  KpiTile,
  LoadingState,
  PageHeader,
  Panel,
  Select,
  cx,
} from "@/components/ui";
import { applyUci, isCheckFen, kingSquare, legalMovesUci, turnFromFen } from "@/lib/chess";
import { fmtInt, fmtSigned, humanize } from "@/lib/format";
import { useDocumentTitle } from "@/lib/hooks";
import { readStorage, STORAGE_KEYS, writeStorage } from "@/lib/storage";
import {
  applyReply,
  applySetup,
  createPuzzleState,
  currentFen,
  expectedMove,
  giveUp,
  isFinished,
  lastMove,
  requestHint,
  revealDone,
  revealNext,
  solverColor,
  solverMoveCount,
  solverMovesFound,
  submitMove,
  type PuzzleState,
} from "./puzzleEngine";
import "./puzzles.css";

const SETUP_DELAY = 700;
const REPLY_DELAY = 450;
const REVEAL_DELAY = 850;

interface HistoryItem {
  key: string;
  id: string;
  rating: number;
  solved: boolean;
  delta: number | null;
}

const isNum = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);

export default function PuzzlesPage() {
  useDocumentTitle("Puzzles");
  const { showCoords } = useSettings();
  const { player, playerId } = usePlayer();
  const qc = useQueryClient();
  const [playerOpen, setPlayerOpen] = useState(false);

  const [theme, setTheme] = useState("");
  const [nonce, setNonce] = useState(0);
  const themes = useQuery({ queryKey: qk.puzzleThemes, queryFn: puzzlesApi.themes, staleTime: 10 * 60_000, meta: { silent: true } });
  const puzzleQ = useQuery({
    queryKey: ["puzzles", "next", playerId ?? "", theme, nonce],
    queryFn: () => puzzlesApi.next(playerId ?? undefined, theme || undefined),
    staleTime: Infinity,
    gcTime: 0,
    retry: false,
    meta: { silent: true },
  });
  const puzzle: Puzzle | undefined = puzzleQ.data;
  const attemptKey = puzzle ? `${puzzle.id}:${nonce}` : "";

  // Engine state follows the loaded puzzle object (derived during render, not in an effect).
  const [state, setState] = useState<PuzzleState | null>(null);
  const [stateFor, setStateFor] = useState<Puzzle | null>(null);
  let s = state;
  if (puzzle && stateFor !== puzzle) {
    s = createPuzzleState(puzzle);
    setStateFor(puzzle);
    setState(s);
  }

  const startRef = useRef<number>(0);
  const finishedRef = useRef<Set<string>>(new Set());
  const [streak, setStreak] = useState<number>(() => readStorage(STORAGE_KEYS.puzzleStreak, 0, isNum));
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [result, setResult] = useState<{ key: string; delta: number; rating: number } | null>(null);

  const { mutate: recordAttempt } = useMutation({
    mutationFn: (v: { id: string; key: string; solved: boolean; time_ms: number; player_id: string }) =>
      puzzlesApi.attempt(v.id, { player_id: v.player_id, solved: v.solved, time_ms: v.time_ms }),
    meta: { errorTitle: "Couldn't record the attempt" },
    onSuccess: (r, v) => {
      setResult({ key: v.key, delta: r.delta, rating: r.player_puzzle_rating });
      setHistory((h) => h.map((i) => (i.key === v.key ? { ...i, delta: r.delta } : i)));
      qc.setQueryData<Player>(qk.player(v.player_id), (old) => (old ? { ...old, puzzle_rating: r.player_puzzle_rating } : old));
      qc.invalidateQueries({ queryKey: qk.playerStats(v.player_id) });
      qc.invalidateQueries({ queryKey: qk.ratingHistory(v.player_id) });
    },
  });

  const finish = useCallback(
    (p: Puzzle, key: string, solved: boolean) => {
      if (!key || finishedRef.current.has(key)) return;
      finishedRef.current.add(key);
      const next = solved ? streak + 1 : 0;
      setStreak(next);
      writeStorage(STORAGE_KEYS.puzzleStreak, next);
      setHistory((h) => [{ key, id: p.id, rating: p.rating, solved, delta: null }, ...h].slice(0, 30));
      if (playerId) {
        const time_ms = Math.max(0, Date.now() - (startRef.current || Date.now()));
        recordAttempt({ id: p.id, key, solved, time_ms, player_id: playerId });
      }
    },
    [recordAttempt, playerId, streak],
  );

  // Timed transitions: setup move, opponent replies and solution reveal.
  const status = s?.status;
  const revealing = s?.revealing ?? false;
  const doneRevealing = s ? revealDone(s) : true;
  useEffect(() => {
    if (status === "setup") {
      const t = setTimeout(() => {
        startRef.current = Date.now();
        setState((cur) => (cur ? applySetup(cur) : cur));
      }, SETUP_DELAY);
      return () => clearTimeout(t);
    }
    if (status === "opponent") {
      const t = setTimeout(() => setState((cur) => (cur ? applyReply(cur) : cur)), REPLY_DELAY);
      return () => clearTimeout(t);
    }
    if (revealing && !doneRevealing) {
      const t = setTimeout(() => setState((cur) => (cur ? revealNext(cur) : cur)), REVEAL_DELAY);
      return () => clearTimeout(t);
    }
  }, [status, revealing, doneRevealing, s?.index]);

  // Solved after an opponent reply ends the line (applyReply can complete the puzzle).
  const solvedNow = s?.status === "solved";
  useEffect(() => {
    if (solvedNow && puzzle) {
      const t = setTimeout(() => finish(puzzle, attemptKey, true), 0);
      return () => clearTimeout(t);
    }
  }, [solvedNow, puzzle, attemptKey, finish]);

  const onMove = useCallback(
    (uci: string) => {
      if (!s || !puzzle) return;
      const r = submitMove(s, uci);
      setState(r.state);
      if (r.verdict === "wrong") finish(puzzle, attemptKey, false);
    },
    [s, puzzle, attemptKey, finish],
  );

  const next = () => {
    setResult(null);
    setNonce((n) => n + 1);
  };

  const fen = s ? currentFen(s) : (puzzle?.fen ?? "8/8/8/8/8/8/8/8 w - - 0 1");
  const solving = s?.status === "solving";
  const legal = useMemo(() => (solving ? legalMovesUci(fen) : []), [solving, fen]);
  const orientation = puzzle ? solverColor(puzzle) : "white";
  const check = isCheckFen(fen) ? kingSquare(fen, turnFromFen(fen)) : null;
  const exp = s && solving ? expectedMove(s) : null;

  const arrows: BoardArrow[] = exp && s && s.hintLevel >= 2 ? [{ from: exp.from, to: exp.to, tone: "primary" }] : [];
  const badges: SquareBadge[] = exp && s && s.hintLevel === 1 ? [{ square: exp.from, label: "?", tone: "best" }] : [];
  const hintPiece = exp ? parseFenBoard(fen).get(exp.from) : undefined;

  const wrongSan = s?.wrongMove ? applyUci(s.fens[s.fens.length - 1], s.wrongMove)?.san : null;
  const found = s ? solverMovesFound(s) : 0;
  const total = puzzle ? solverMoveCount(puzzle) : 0;
  const thisResult = result && result.key === attemptKey ? result : null;
  const solvedCount = history.filter((h) => h.solved).length;
  const notFound = isApiError(puzzleQ.error) && puzzleQ.error.isNotFound;
  const colorName = orientation === "white" ? "White" : "Black";

  let feedback: { tone: "neutral" | "good" | "bad"; title: string; body?: string };
  if (!s || s.status === "setup") feedback = { tone: "neutral", title: "Get ready", body: "Watch your opponent's move." };
  else if (s.status === "opponent") feedback = { tone: "good", title: "Correct!", body: "Your opponent replies…" };
  else if (s.status === "solving")
    feedback = {
      tone: found > 0 ? "good" : "neutral",
      title: found > 0 ? "Correct, keep going" : `Your turn: find the best move for ${colorName}`,
      body:
        s.hintLevel === 1 && hintPiece
          ? `Hint: move your ${pieceName(hintPiece).split(" ")[1]} on ${exp?.from}.`
          : s.hintLevel === 2 && exp
            ? `Hint: play ${applyUci(fen, exp.uci)?.san ?? exp.uci}.`
            : undefined,
    };
  else if (s.status === "solved") feedback = { tone: "good", title: "Solved!", body: "Nicely done." };
  else
    feedback = {
      tone: "bad",
      title: wrongSan ? `${wrongSan} isn't the move` : "Puzzle failed",
      body: s.revealing ? (revealDone(s) ? "That was the full solution." : "Showing the solution…") : "View the solution or move on to the next puzzle.",
    };

  const themeOptions = themes.data ?? [];

  return (
    <div className="pz-page">
      <PageHeader
        title="Puzzles"
        description="Tactics from real games, matched to your puzzle rating."
        actions={
          <Field label="Theme" htmlFor="pz-theme" inline className="pz-theme">
            <Select
              id="pz-theme"
              value={theme}
              onChange={(e) => {
                setTheme(e.target.value);
                setResult(null);
              }}
            >
              <option value="">Any theme</option>
              {themeOptions.map((t) => (
                <option key={t.theme} value={t.theme}>
                  {humanize(t.theme)} ({fmtInt(t.count)})
                </option>
              ))}
            </Select>
          </Field>
        }
      />

      {!player && (
        <div className="banner banner--info pz-banner" role="status">
          <UserRound size={16} aria-hidden="true" />
          <span className="banner__text">Choose a player to track your puzzle rating. You can still solve puzzles without one.</span>
          <Button size="sm" onClick={() => setPlayerOpen(true)}>
            Choose player
          </Button>
        </div>
      )}
      <PlayerDialog open={playerOpen} onClose={() => setPlayerOpen(false)} />

      {puzzleQ.isPending ? (
        <LoadingState label="Finding a puzzle" />
      ) : notFound ? (
        <EmptyState
          title="No puzzles left"
          action={theme ? <Button onClick={() => setTheme("")}>Try any theme</Button> : <Button onClick={next}>Try again</Button>}
        >
          {theme ? `You've cleared every ${humanize(theme)} puzzle near your rating.` : "The puzzle set is empty or fully solved. Import puzzles into the database to continue."}
        </EmptyState>
      ) : puzzleQ.isError ? (
        <ErrorState error={puzzleQ.error} onRetry={() => puzzleQ.refetch()} />
      ) : puzzle && s ? (
        <div className="board-layout">
          <div className="board-layout__board">
            <div className={cx("pz-status", `pz-status--${feedback.tone}`)} role="status" aria-live="polite">
              <span className={`pz-turn pz-turn--${orientation}`} aria-hidden="true" />
              <span className="pz-status__title">{feedback.title}</span>
            </div>
            <Board
              fen={fen}
              orientation={orientation}
              legalMoves={legal}
              onMove={onMove}
              lastMove={lastMove(s)}
              checkSquare={check}
              arrows={arrows}
              badges={badges}
              showCoordinates={showCoords}
              label={`Puzzle board, you play ${colorName}`}
            />
          </div>

          <div className="board-layout__side">
            <Panel title="Puzzle" subtitle={`#${puzzle.id}`} actions={<Badge tone="brass">{fmtInt(puzzle.rating)}</Badge>}>
              <div className="stack stack--sm">
                <div className={cx("pz-feedback", `pz-feedback--${feedback.tone}`)}>
                  <span className="pz-feedback__icon" aria-hidden="true">
                    {feedback.tone === "good" ? <CheckCircle2 size={18} /> : feedback.tone === "bad" ? <XCircle size={18} /> : <Lightbulb size={18} />}
                  </span>
                  <div>
                    <p className="pz-feedback__title">{feedback.title}</p>
                    {feedback.body && <p className="pz-feedback__body">{feedback.body}</p>}
                    {thisResult && (
                      <p className={cx("pz-feedback__delta num", thisResult.delta >= 0 ? "text-success" : "text-danger")}>
                        Puzzle rating {fmtInt(thisResult.rating)} ({fmtSigned(thisResult.delta)})
                      </p>
                    )}
                    {isFinished(s) && !playerId && <p className="pz-feedback__body faint">Not rated: no player selected.</p>}
                  </div>
                </div>
                <div className="pz-progress" aria-label={`Moves found ${found} of ${total}`}>
                  {Array.from({ length: total }, (_, i) => (
                    <span
                      key={i}
                      className={cx(
                        "pz-progress__step",
                        i < found && "is-done",
                        s.status === "failed" && i === found && !s.revealing && "is-failed",
                      )}
                    />
                  ))}
                </div>
                <div className="pz-themes">
                  {puzzle.themes.map((t) => (
                    <Badge key={t}>{humanize(t)}</Badge>
                  ))}
                </div>
              </div>
            </Panel>

            <div className="pz-actions">
              <Button
                icon={<Lightbulb size={15} />}
                onClick={() => setState((cur) => (cur ? requestHint(cur) : cur))}
                disabled={!solving || s.hintLevel >= 2}
              >
                {s.hintLevel === 0 ? "Hint" : "More hint"}
              </Button>
              <Button
                icon={<Eye size={15} />}
                onClick={() => {
                  if (s.status === "solving" || s.status === "opponent") finish(puzzle, attemptKey, false);
                  setState((cur) => (cur ? giveUp(cur) : cur));
                }}
                disabled={s.status === "setup" || s.status === "solved" || (s.revealing && revealDone(s))}
              >
                View solution
              </Button>
              <Button variant={isFinished(s) ? "primary" : "secondary"} icon={<SkipForward size={15} />} onClick={next}>
                {isFinished(s) ? "Next puzzle" : "Skip"}
              </Button>
            </div>

            <div className="kpi-grid pz-kpis">
              <KpiTile label="Streak" icon={<Flame size={14} />} value={fmtInt(streak)} tone={streak >= 3 ? "brass" : "default"} />
              <KpiTile label="Your rating" value={player ? fmtInt(player.puzzle_rating) : "—"} />
              <KpiTile label="Session" value={`${solvedCount}/${history.length}`} sub="solved" />
            </div>

            <Panel title="This session" flush>
              {history.length === 0 ? (
                <p className="pz-empty">Finished puzzles show up here.</p>
              ) : (
                <ul className="pz-history">
                  {history.map((h) => (
                    <li key={h.key} className="pz-history__item">
                      {h.solved ? (
                        <CheckCircle2 size={15} className="text-success" aria-label="Solved" />
                      ) : (
                        <XCircle size={15} className="text-danger" aria-label="Failed" />
                      )}
                      <span className="mono pz-history__id">#{h.id}</span>
                      <span className="faint num">{fmtInt(h.rating)}</span>
                      <span className={cx("num pz-history__delta", h.delta !== null && (h.delta >= 0 ? "text-success" : "text-danger"))}>
                        {h.delta === null ? "" : fmtSigned(h.delta)}
                      </span>
                    </li>
                  ))}
                </ul>
              )}
            </Panel>
          </div>
        </div>
      ) : null}
    </div>
  );
}
