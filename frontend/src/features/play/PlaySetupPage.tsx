import { useId, useMemo, useState, type FormEvent } from "react";
import { useNavigate } from "react-router";
import { useMutation, useQuery } from "@tanstack/react-query";
import { Bot, Dices, Lightbulb, Play, Swords, UserRound, Users } from "lucide-react";
import { catalogApi, gamesApi } from "@/api/endpoints";
import { qk } from "@/api/queryKeys";
import type { AiSpec, Color, CreateGameRequest, OpponentCatalog } from "@/api/types";
import { useHealth } from "@/app/health";
import { usePlayer } from "@/app/player";
import { PlayerDialog } from "@/app/layout/PlayerDialog";
import {
  Button,
  ErrorState,
  Field,
  Input,
  LoadingState,
  PageHeader,
  Panel,
  Segmented,
  Skeleton,
  Switch,
  Tabs,
  tabPanelProps,
} from "@/components/ui";
import { validateFen } from "@/lib/chess";
import { useDocumentTitle } from "@/lib/hooks";
import { readStorage, STORAGE_KEYS, writeStorage } from "@/lib/storage";
import { EloField, ModelSelect, PersonalityPicker, TierPicker, type AiChoice } from "./components/OpponentFields";
import { TimeControlPicker, timeChoiceToControl, type TimeChoice } from "./components/TimeControlPicker";
import { readCoach, writeCoach, type CoachSettings } from "./coach";
import "./play.css";

type Mode = "human_vs_ai" | "ai_vs_ai" | "human_vs_human";
type ColorChoice = Color | "random";

interface SavedSetup {
  ai: AiChoice;
  whiteAi: AiChoice;
  blackAi: AiChoice;
  time: TimeChoice;
  color: ColorChoice;
}

const DEFAULT_AI: AiChoice = { profile_id: "intermediate", personality: "", model_id: "", elo: null };
const DEFAULT_SETUP: SavedSetup = {
  ai: DEFAULT_AI,
  whiteAi: { ...DEFAULT_AI, profile_id: "advanced" },
  blackAi: { ...DEFAULT_AI, profile_id: "intermediate" },
  time: { kind: "preset", id: "5+3" },
  color: "random",
};

function isSetup(v: unknown): v is SavedSetup {
  return typeof v === "object" && v !== null && "ai" in v && "time" in v && "color" in v;
}

function toSpec(a: AiChoice): AiSpec {
  return {
    profile_id: a.profile_id,
    personality: a.personality || undefined,
    model_id: a.model_id || undefined,
    elo: a.elo ?? undefined,
  };
}

/** Make a stored choice valid for the current catalog (tiers can change between sessions). */
function normalise(a: AiChoice, catalog: OpponentCatalog | undefined): AiChoice {
  if (!catalog || catalog.tiers.length === 0) return a;
  const tier = catalog.tiers.find((t) => t.id === a.profile_id) ?? catalog.tiers[Math.floor(catalog.tiers.length / 2)];
  const personality = catalog.personalities.some((p) => p.id === a.personality)
    ? a.personality
    : (catalog.personalities[0]?.id ?? "");
  const elo = a.elo !== null && a.elo >= tier.elo_min && a.elo <= tier.elo_max ? a.elo : null;
  return { ...a, profile_id: tier.id, personality, elo };
}

function AiSpecEditor({
  catalog,
  value,
  onChange,
  models,
  idPrefix,
}: {
  catalog: OpponentCatalog;
  value: AiChoice;
  onChange: (v: AiChoice) => void;
  models: ReturnType<typeof useModels>["data"];
  idPrefix: string;
}) {
  const tier = catalog.tiers.find((t) => t.id === value.profile_id);
  return (
    <div className="stack">
      <div>
        <p className="section-label pl-label">Skill tier</p>
        <TierPicker
          tiers={catalog.tiers}
          value={value.profile_id}
          onChange={(id) => onChange({ ...value, profile_id: id, elo: null })}
          name={`${idPrefix}-tier`}
        />
      </div>
      <div>
        <p className="section-label pl-label">Personality</p>
        <PersonalityPicker
          catalog={catalog}
          value={value.personality}
          onChange={(id) => onChange({ ...value, personality: id })}
          name={`${idPrefix}-persona`}
        />
      </div>
      <div className="grid-2">
        <ModelSelect models={models} value={value.model_id} onChange={(id) => onChange({ ...value, model_id: id })} />
        <EloField tier={tier} value={value.elo} onChange={(elo) => onChange({ ...value, elo })} />
      </div>
    </div>
  );
}

function useModels() {
  return useQuery({ queryKey: qk.models, queryFn: catalogApi.models, meta: { silent: true } });
}

export default function PlaySetupPage() {
  useDocumentTitle("Play");
  const navigate = useNavigate();
  const { mlUp } = useHealth();
  const { player, playerId } = usePlayer();
  const [playerDialog, setPlayerDialog] = useState(false);
  const [mode, setMode] = useState<Mode>("human_vs_ai");
  const [setup, setSetup] = useState<SavedSetup>(() => readStorage(STORAGE_KEYS.lastGameSetup, DEFAULT_SETUP, isSetup));
  const [fen, setFen] = useState("");
  const [coach, setCoachState] = useState<CoachSettings>(readCoach);
  const setCoach = (patch: Partial<CoachSettings>) => {
    const next = { ...coach, ...patch };
    setCoachState(next);
    writeCoach(next);
  };
  const fenId = useId();

  const catalog = useQuery({ queryKey: qk.opponents, queryFn: catalogApi.opponents, staleTime: 60_000 });
  const models = useModels();

  const ai = useMemo(() => normalise(setup.ai, catalog.data), [setup.ai, catalog.data]);
  const whiteAi = useMemo(() => normalise(setup.whiteAi, catalog.data), [setup.whiteAi, catalog.data]);
  const blackAi = useMemo(() => normalise(setup.blackAi, catalog.data), [setup.blackAi, catalog.data]);

  const update = (patch: Partial<SavedSetup>) => {
    const next = { ...setup, ...patch };
    setSetup(next);
    writeStorage(STORAGE_KEYS.lastGameSetup, next);
  };

  const fenError = fen.trim() ? validateFen(fen) : null;

  const create = useMutation({
    mutationFn: (body: CreateGameRequest) => gamesApi.create(body),
    meta: { errorTitle: "Couldn't start the game" },
    onSuccess: (g) => navigate(g.mode === "ai_vs_ai" ? `/games/${g.id}` : `/play/${g.id}`),
  });

  const coachChoice = useMemo(
    () => normalise({ profile_id: coach.profile_id, personality: coach.personality, model_id: coach.model_id, elo: coach.elo }, catalog.data),
    [coach.profile_id, coach.personality, coach.model_id, coach.elo, catalog.data],
  );

  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (fenError) return;
    const base = { time_control: timeChoiceToControl(setup.time), start_fen: fen.trim() || undefined };
    if (mode === "human_vs_ai") {
      if (!playerId) {
        setPlayerDialog(true);
        return;
      }
      create.mutate({ mode, player_id: playerId, human_color: setup.color, ai: toSpec(ai), ...base });
    } else if (mode === "human_vs_human") {
      writeCoach({ ...coach, ...coachChoice });
      create.mutate({ mode, player_id: playerId ?? undefined, ...base });
    } else {
      create.mutate({ mode, white_ai: toSpec(whiteAi), black_ai: toSpec(blackAi), ...base });
    }
  };

  const tabs = [
    { id: "human_vs_ai" as const, label: "Play the AI" },
    { id: "human_vs_human" as const, label: "Two players" },
    { id: "ai_vs_ai" as const, label: "AI vs AI" },
  ];

  return (
    <div className="pl-setup">
      <PageHeader
        title="New game"
        description="Human-like neural opponents: each tier imitates real players of that strength, mistakes included."
      />
      <Tabs tabs={tabs} value={mode} onChange={setMode} label="Game type" idPrefix="play" />
      <form onSubmit={submit} className="pl-setup__grid" {...tabPanelProps("play", mode)}>
        <div className="stack stack--lg">
          {catalog.isPending ? (
            <Panel title="Opponent">
              <div className="stack">
                <Skeleton height={88} />
                <Skeleton height={140} />
              </div>
            </Panel>
          ) : catalog.isError ? (
            <Panel title="Opponent">
              <ErrorState error={catalog.error} title="Couldn't load opponents" onRetry={() => catalog.refetch()} />
            </Panel>
          ) : catalog.data.tiers.length === 0 ? (
            <Panel title="Opponent">
              <LoadingState label="The ML service has no skill tiers yet" />
            </Panel>
          ) : mode === "human_vs_human" ? (
            <Panel
              title={<><Lightbulb size={15} aria-hidden="true" /> AI coach</>}
              subtitle="Two people play on this board. For every move, the coach shows what this tier's neural network would play."
            >
              <div className="stack">
                <Switch
                  checked={coach.enabled}
                  onChange={(v) => setCoach({ enabled: v })}
                  label="Suggest a move every turn"
                  description="You can switch it off or change the coach during the game."
                />
                <AiSpecEditor
                  catalog={catalog.data}
                  value={coachChoice}
                  onChange={(v) => setCoach(v)}
                  models={models.data}
                  idPrefix="coach"
                />
              </div>
            </Panel>
          ) : mode === "human_vs_ai" ? (
            <Panel title={<><Bot size={15} aria-hidden="true" /> Opponent</>}>
              <AiSpecEditor catalog={catalog.data} value={ai} onChange={(v) => update({ ai: v })} models={models.data} idPrefix="ai" />
            </Panel>
          ) : (
            <>
              <Panel title={<><span className="pl-swatch pl-swatch--w" aria-hidden="true" /> White</>}>
                <AiSpecEditor
                  catalog={catalog.data}
                  value={whiteAi}
                  onChange={(v) => update({ whiteAi: v })}
                  models={models.data}
                  idPrefix="wai"
                />
              </Panel>
              <Panel title={<><span className="pl-swatch pl-swatch--b" aria-hidden="true" /> Black</>}>
                <AiSpecEditor
                  catalog={catalog.data}
                  value={blackAi}
                  onChange={(v) => update({ blackAi: v })}
                  models={models.data}
                  idPrefix="bai"
                />
              </Panel>
            </>
          )}
        </div>

        <div className="stack stack--lg pl-setup__side">
          {mode === "human_vs_ai" && (
            <Panel title={<><UserRound size={15} aria-hidden="true" /> You</>}>
              <div className="stack">
                <div className="row row--between">
                  <div className="stack stack--sm" style={{ gap: 2 }}>
                    <span className="pl-you">{player ? player.name : "No player selected"}</span>
                    <span className="faint" style={{ fontSize: "var(--text-xs)" }}>
                      {player
                        ? `${Math.round(player.rating)} ± ${Math.round(player.rating_deviation)} · ${player.games_played} games`
                        : "Choose who is playing so ratings are tracked."}
                    </span>
                  </div>
                  <Button size="sm" onClick={() => setPlayerDialog(true)}>
                    {player ? "Switch" : "Choose"}
                  </Button>
                </div>
                <div>
                  <p className="section-label pl-label">Play as</p>
                  <Segmented<ColorChoice>
                    label="Play as"
                    value={setup.color}
                    onChange={(c) => update({ color: c })}
                    block
                    options={[
                      { value: "white", label: <><span className="pl-swatch pl-swatch--w" aria-hidden="true" /> White</> },
                      { value: "random", label: <><Dices size={14} aria-hidden="true" /> Random</> },
                      { value: "black", label: <><span className="pl-swatch pl-swatch--b" aria-hidden="true" /> Black</> },
                    ]}
                  />
                </div>
              </div>
            </Panel>
          )}
          <Panel title="Time control">
            <TimeControlPicker value={setup.time} onChange={(t) => update({ time: t })} />
          </Panel>
          <Panel title="Starting position" subtitle="Optional. Leave empty for the standard start.">
            <Field label="FEN" htmlFor={fenId} error={fenError ?? undefined}>
              <Input
                id={fenId}
                className="mono"
                placeholder="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
                value={fen}
                onChange={(e) => setFen(e.target.value)}
                spellCheck={false}
                autoComplete="off"
              />
            </Field>
          </Panel>
          <div className="pl-submit">
            {!mlUp && (
              <p className="text-warning pl-submit__note">
                {mode === "human_vs_human"
                  ? "The ML service is offline: you can play, but the coach can't suggest moves until it is back."
                  : "The ML service is offline, so AI games can't start right now."}
              </p>
            )}
            <Button
              type="submit"
              variant="primary"
              size="lg"
              block
              icon={mode === "human_vs_ai" ? <Play size={16} /> : mode === "human_vs_human" ? <Users size={16} /> : <Swords size={16} />}
              loading={create.isPending}
              disabled={(mode !== "human_vs_human" && !mlUp) || !!fenError || (mode !== "human_vs_human" && !catalog.data)}
            >
              {mode === "human_vs_ai"
                ? playerId
                  ? "Start game"
                  : "Choose a player to start"
                : mode === "human_vs_human"
                  ? "Start two-player game"
                  : "Start AI vs AI"}
            </Button>
          </div>
        </div>
      </form>
      <PlayerDialog open={playerDialog} onClose={() => setPlayerDialog(false)} />
    </div>
  );
}
