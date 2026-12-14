import { useCallback, useMemo, useState, type FormEvent } from "react";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { BrainCircuit, Cpu, RotateCcw, Undo2, Upload } from "lucide-react";
import { analysisApi, catalogApi } from "@/api/endpoints";
import { errorMessage, isApiError } from "@/api/client";
import { qk } from "@/api/queryKeys";
import type { Color, PositionAnalysis, PositionAnalysisRequest } from "@/api/types";
import { useHealth } from "@/app/health";
import { useSettings } from "@/app/settings";
import { Board, EvalBar } from "@/components/board";
import { HistoryControls, MoveList } from "@/components/game";
import {
  Badge,
  Button,
  Field,
  Input,
  NumberField,
  Panel,
  Select,
  Skeleton,
  Spinner,
  Switch,
  WdlBar,
} from "@/components/ui";
import { applyUci, isCheckFen, kingSquare, legalMovesUci, START_FEN, turnFromFen, validateFen } from "@/lib/chess";
import { fmtEval, fmtInt, fmtPct, humanize } from "@/lib/format";
import { useDebounced } from "@/lib/hooks";
import {
  neuralWhitePov,
  positionArrows,
  positionEvalLabel,
  positionWhiteScore,
  sameFenPosition,
} from "./analysisTransforms";

interface Explored {
  startFen: string;
  moves: { uci: string; san: string; fen: string }[];
}

/** Numbered PV text from a FEN ("12… Nf6 13. e5 Nd5"). */
function pvText(fen: string, sans: string[], max = 10): string {
  const parts = fen.split(" ");
  let num = Number(parts[5]) || 1;
  let white = parts[1] !== "b";
  const out: string[] = [];
  sans.slice(0, max).forEach((san, i) => {
    if (white) out.push(`${num}. ${san}`);
    else out.push(i === 0 ? `${num}… ${san}` : san);
    if (!white) num++;
    white = !white;
  });
  return out.join(" ") + (sans.length > max ? " …" : "");
}

/** `initialFen`: start from this position (e.g. an imported game that has no moves). */
export function PositionAnalysisPanel({ initialFen }: { initialFen?: string } = {}) {
  const { showCoords } = useSettings();
  const { mlUp, stockfishUp } = useHealth();

  const [pos, setPos] = useState<Explored>({ startFen: initialFen ?? START_FEN, moves: [] });
  const [ply, setPly] = useState(0);
  const [orientation, setOrientation] = useState<Color>(() => (initialFen ? turnFromFen(initialFen) : "white"));
  const [fenInput, setFenInput] = useState("");
  const [fenError, setFenError] = useState<string | null>(null);

  // Options
  const [depth, setDepth] = useState(14);
  const [multipv, setMultipv] = useState(3);
  const [elo, setElo] = useState<string>("");
  const [personality, setPersonality] = useState("");
  const [modelId, setModelId] = useState("");
  const [auto, setAuto] = useState(true);
  const [manualKey, setManualKey] = useState<string | null>(null);

  const catalog = useQuery({ queryKey: qk.opponents, queryFn: catalogApi.opponents, enabled: mlUp, meta: { silent: true } });
  const models = useQuery({ queryKey: qk.models, queryFn: catalogApi.models, enabled: mlUp, meta: { silent: true } });

  const cur = Math.min(ply, pos.moves.length);
  const fen = cur === 0 ? pos.startFen : pos.moves[cur - 1].fen;
  const legal = useMemo(() => legalMovesUci(fen), [fen]);
  const turn = turnFromFen(fen);
  const check = isCheckFen(fen) ? kingSquare(fen, turn) : null;
  const lastUci = cur > 0 ? pos.moves[cur - 1].uci : null;

  const body: PositionAnalysisRequest = useMemo(
    () => ({
      fen,
      depth,
      multipv,
      elo: elo ? Number(elo) : undefined,
      personality: personality || undefined,
      model_id: modelId || undefined,
    }),
    [fen, depth, multipv, elo, personality, modelId],
  );
  const key = JSON.stringify(body);
  const debouncedKey = useDebounced(key, 350);
  const requestKey = auto ? debouncedKey : manualKey;
  const analysis = useQuery({
    queryKey: qk.positionAnalysis(requestKey ?? ""),
    queryFn: () => analysisApi.position(JSON.parse(requestKey!) as PositionAnalysisRequest),
    enabled: !!requestKey && legal.length > 0,
    staleTime: Infinity,
    retry: false,
    placeholderData: keepPreviousData,
    meta: { silent: true },
  });
  const data: PositionAnalysis | undefined = analysis.data;
  const fresh = !!data && sameFenPosition(data.fen, fen);
  const shown = fresh ? data : undefined;
  const loading = analysis.isFetching || (auto && debouncedKey !== key);

  const play = useCallback(
    (uci: string) => {
      const r = applyUci(fen, uci);
      if (!r) return;
      setPos((p) => ({ ...p, moves: [...p.moves.slice(0, cur), { uci, san: r.san, fen: r.fen }] }));
      setPly(cur + 1);
    },
    [fen, cur],
  );

  const loadFen = (e: FormEvent) => {
    e.preventDefault();
    const f = fenInput.trim();
    const err = validateFen(f);
    setFenError(err);
    if (err) return;
    setPos({ startFen: f, moves: [] });
    setPly(0);
    setOrientation(turnFromFen(f));
  };

  const reset = () => {
    setPos({ startFen: initialFen ?? START_FEN, moves: [] });
    setPly(0);
    setFenInput("");
    setFenError(null);
  };

  const sfError = analysis.isError && !shown ? analysis.error : null;
  const sfErrorText =
    sfError && isApiError(sfError) && sfError.code === "stockfish_unavailable"
      ? "Stockfish is unavailable on the server."
      : sfError
        ? errorMessage(sfError)
        : null;
  const wdl = neuralWhitePov(shown, fen);
  const tiers = catalog.data?.tiers ?? [];

  return (
    <div className="board-layout">
      <div className="board-layout__board">
        <div className="an-turn" aria-live="polite">
          <span className={`an-side-dot an-side-dot--${turn}`} aria-hidden="true" />
          {legal.length === 0 ? (check ? "Checkmate" : "No legal moves") : `${turn === "white" ? "White" : "Black"} to move`}
        </div>
        <div className="board-with-eval">
          <EvalBar whiteScore={positionWhiteScore(shown, fen)} label={positionEvalLabel(shown)} orientation={orientation} />
          <Board
            fen={fen}
            orientation={orientation}
            legalMoves={legal}
            onMove={play}
            lastMove={lastUci ? { from: lastUci.slice(0, 2), to: lastUci.slice(2, 4) } : null}
            checkSquare={check}
            arrows={positionArrows(shown)}
            showCoordinates={showCoords}
            label="Analysis board"
          />
        </div>
        <div className="an-board-foot">
          <HistoryControls
            ply={cur}
            maxPly={pos.moves.length}
            onChange={setPly}
            onFlip={() => setOrientation((o) => (o === "white" ? "black" : "white"))}
          />
          <div className="row">
            <Button
              size="sm"
              variant="ghost"
              icon={<Undo2 size={14} />}
              disabled={cur === 0}
              onClick={() => {
                setPos((p) => ({ ...p, moves: p.moves.slice(0, cur - 1) }));
                setPly(cur - 1);
              }}
            >
              Undo
            </Button>
            <Button size="sm" variant="ghost" icon={<RotateCcw size={14} />} onClick={reset}>
              Reset
            </Button>
          </div>
        </div>
        <form className="an-fen" onSubmit={loadFen}>
          <Field label="Load position (FEN)" htmlFor="an-fen-input" error={fenError}>
            <div className="row">
              <Input
                id="an-fen-input"
                className="mono"
                placeholder={START_FEN}
                value={fenInput}
                onChange={(e) => {
                  setFenInput(e.target.value);
                  if (fenError) setFenError(null);
                }}
                spellCheck={false}
                autoComplete="off"
              />
              <Button type="submit" icon={<Upload size={14} />} disabled={!fenInput.trim()}>
                Load
              </Button>
            </div>
          </Field>
          <p className="an-fen__current mono faint" title="Current FEN">
            {fen}
          </p>
        </form>
      </div>

      <div className="board-layout__side">
        <Panel
          title={
            <>
              <Cpu size={15} aria-hidden="true" /> Stockfish
            </>
          }
          subtitle={shown?.stockfish ? `Depth ${shown.stockfish.depth} · White's point of view` : "Engine lines"}
          actions={loading ? <Spinner size={14} label="Analysing" /> : undefined}
          flush
        >
          {!stockfishUp ? (
            <p className="an-unavail">Stockfish is unavailable on the server. Neural analysis still works.</p>
          ) : sfError ? (
            <p className="an-unavail" role="alert">
              {sfErrorText}
            </p>
          ) : !requestKey ? (
            <p className="an-unavail">Press Analyse to evaluate this position.</p>
          ) : legal.length === 0 ? (
            <p className="an-unavail">The game is over in this position.</p>
          ) : !shown ? (
            <div className="an-lines-skel">
              <Skeleton height={18} />
              <Skeleton height={18} width="80%" />
              <Skeleton height={18} width="60%" />
            </div>
          ) : !shown.stockfish ? (
            <p className="an-unavail">Stockfish returned no lines for this position.</p>
          ) : (
            <ol className={`an-lines ${loading ? "is-stale" : ""}`}>
              {shown.stockfish.lines.map((l) => (
                <li key={l.multipv}>
                  <button
                    type="button"
                    className="an-line"
                    onClick={() => l.pv_uci[0] && play(l.pv_uci[0])}
                    disabled={!l.pv_uci[0]}
                    title="Play the first move of this line"
                  >
                    <span className={`an-line__eval mono ${(l.mate ?? l.cp ?? 0) >= 0 ? "is-white" : "is-black"}`}>
                      {fmtEval(l.cp, l.mate)}
                    </span>
                    <span className="an-line__pv mono">{pvText(fen, l.pv_san)}</span>
                  </button>
                </li>
              ))}
            </ol>
          )}
        </Panel>

        <Panel
          title={
            <>
              <BrainCircuit size={15} aria-hidden="true" /> Neural network
            </>
          }
          subtitle="Human move prediction at the chosen Elo"
          actions={shown?.neural ? <Badge tone="accent">≈ {fmtInt(shown.neural.predicted_elo)} Elo</Badge> : undefined}
        >
          {!mlUp ? (
            <p className="an-unavail an-unavail--inset">ML service unavailable. Neural predictions are paused.</p>
          ) : !shown && analysis.isError ? (
            <p className="an-unavail an-unavail--inset" role="alert">
              {sfErrorText}
            </p>
          ) : !shown ? (
            requestKey && legal.length > 0 ? (
              <div className="stack stack--sm">
                <Skeleton height={12} />
                <Skeleton height={28} />
                <Skeleton height={28} />
              </div>
            ) : (
              <p className="an-unavail an-unavail--inset">No analysis yet.</p>
            )
          ) : !shown.neural ? (
            <p className="an-unavail an-unavail--inset">The neural model returned nothing for this position.</p>
          ) : (
            <div className="stack">
              {wdl && (
                <div>
                  <div className="an-wdl-labels faint">
                    <span>White {fmtPct(wdl.white)}</span>
                    <span>Draw {fmtPct(wdl.draw)}</span>
                    <span>Black {fmtPct(wdl.black)}</span>
                  </div>
                  <WdlBar win={wdl.white} draw={wdl.draw} loss={wdl.black} size="md" />
                </div>
              )}
              <ul className="an-probs">
                {shown.neural.top_moves.map((m) => (
                  <li key={m.uci}>
                    <button type="button" className="an-prob" onClick={() => play(m.uci)} title="Play this move">
                      <span className="an-prob__san mono">{m.san}</span>
                      <span className="an-prob__bar" aria-hidden="true">
                        <span style={{ width: `${Math.max(2, m.probability * 100)}%` }} />
                      </span>
                      <span className="an-prob__pct num">{fmtPct(m.probability, 1)}</span>
                    </button>
                  </li>
                ))}
              </ul>
              <p className="faint an-small truncate">
                Model <span className="mono">{shown.neural.model_id || "default"}</span>
              </p>
            </div>
          )}
        </Panel>

        <Panel title="Options">
          <div className="stack">
            <div className="an-opts">
              <NumberField label="Depth" value={depth} onChange={setDepth} min={4} max={30} />
              <NumberField label="Lines" value={multipv} onChange={setMultipv} min={1} max={5} />
            </div>
            <div className="an-opts">
              <Field label="Human Elo" htmlFor="an-elo">
                <Select id="an-elo" value={elo} onChange={(e) => setElo(e.target.value)} disabled={!mlUp}>
                  <option value="">Model default</option>
                  {tiers.map((t) => {
                    const v = t.conditioning_elo || t.default_elo;
                    return (
                      <option key={t.id} value={v}>
                        {t.label} · {v}
                      </option>
                    );
                  })}
                </Select>
              </Field>
              <Field label="Personality" htmlFor="an-pers">
                <Select id="an-pers" value={personality} onChange={(e) => setPersonality(e.target.value)} disabled={!mlUp}>
                  <option value="">Balanced</option>
                  {(catalog.data?.personalities ?? []).map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.label || humanize(p.id)}
                    </option>
                  ))}
                </Select>
              </Field>
            </div>
            <Field label="Model" htmlFor="an-model">
              <Select id="an-model" value={modelId} onChange={(e) => setModelId(e.target.value)} disabled={!mlUp}>
                <option value="">Default model</option>
                {(models.data?.models ?? []).map((m) => (
                  <option key={m.model_id} value={m.model_id}>
                    {m.display_name || m.model_id}
                  </option>
                ))}
              </Select>
            </Field>
            <div className="row row--between">
              <Switch checked={auto} onChange={setAuto} label="Analyse automatically" />
              {!auto && (
                <Button size="sm" variant="primary" onClick={() => setManualKey(key)} disabled={manualKey === key || legal.length === 0}>
                  Analyse
                </Button>
              )}
            </div>
          </div>
        </Panel>

        <Panel title="Explored line" flush>
          <MoveList
            sans={pos.moves.map((m) => m.san)}
            startFen={pos.startFen}
            currentPly={cur}
            onSelect={setPly}
            emptyText="Play moves on the board to explore"
            maxHeight={200}
          />
        </Panel>
      </div>
    </div>
  );
}
