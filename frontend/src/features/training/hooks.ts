import { useCallback, useEffect, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { trainingApi, type RunAction } from "@/api/endpoints";
import { qk } from "@/api/queryKeys";
import { useSocket } from "@/api/useSocket";
import type { SocketStatus } from "@/api/ws";
import type { RunDetail, RunEvent, RunStatus, TrainingSocketMessage } from "@/api/types";
import { useToast } from "@/components/ui";
import { applyRunEvent, isRunActive, STRUCTURAL_EVENTS } from "./transforms";

const MAX_EVENTS = 80;

/**
 * Run detail with live updates: WebSocket events are merged into the react-query cache, structural
 * events trigger a debounced refetch, and polling takes over while the socket is down.
 */
export function useLiveRun(runId: string) {
  const qc = useQueryClient();
  const [events, setEvents] = useState<RunEvent[]>([]);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);

  const onMessage = useCallback(
    (msg: TrainingSocketMessage) => {
      if (msg.type !== "run_event" || !msg.event) return;
      const ev = msg.event;
      setEvents((prev) => [ev, ...prev].slice(0, MAX_EVENTS));
      qc.setQueryData<RunDetail>(qk.run(runId), (old) => (old ? applyRunEvent(old, ev) : old));
      if (ev.status) {
        qc.setQueryData<{ runs: RunStatus[] }>(qk.runs, (old) =>
          old ? { runs: old.runs.map((r) => (r.run_id === ev.status!.run_id ? ev.status! : r)) } : old,
        );
      }
      if (STRUCTURAL_EVENTS.has(ev.kind)) {
        if (timer.current) clearTimeout(timer.current);
        timer.current = setTimeout(() => {
          qc.invalidateQueries({ queryKey: qk.run(runId) });
        }, 1200);
      }
    },
    [qc, runId],
  );

  useEffect(
    () => () => {
      if (timer.current) clearTimeout(timer.current);
    },
    [],
  );

  const socket: SocketStatus = useSocket<TrainingSocketMessage>(
    runId ? `/api/ws/training/${encodeURIComponent(runId)}` : null,
    onMessage,
  );

  const query = useQuery({
    queryKey: qk.run(runId),
    queryFn: () => trainingApi.run(runId),
    enabled: !!runId,
    refetchInterval: (q) => {
      const active = isRunActive(q.state.data?.status?.state);
      if (socket === "open") return active ? 20_000 : 60_000;
      return active ? 4_000 : 30_000;
    },
  });

  return { query, events, socket };
}

export function useHardware(enabled = true, intervalMs = 4000) {
  return useQuery({
    queryKey: qk.hardware,
    queryFn: trainingApi.hardware,
    enabled,
    refetchInterval: intervalMs,
    refetchIntervalInBackground: false,
    retry: false,
    meta: { silent: true },
  });
}

const ACTION_DONE: Record<RunAction, string> = {
  pause: "Run paused",
  resume: "Run resumed",
  stop: "Stop requested",
  save: "Checkpoint saved",
};

export function useRunAction(runId: string) {
  const qc = useQueryClient();
  const toast = useToast();
  return useMutation({
    mutationFn: (action: RunAction) => trainingApi.runAction(runId, action),
    meta: { errorTitle: "Run control failed" },
    onSuccess: (st, action) => {
      qc.setQueryData<RunDetail>(qk.run(runId), (old) => (old ? { ...old, status: st } : old));
      qc.invalidateQueries({ queryKey: qk.runs });
      qc.invalidateQueries({ queryKey: qk.run(runId) });
      toast.success(ACTION_DONE[action], st.message || undefined);
    },
  });
}
