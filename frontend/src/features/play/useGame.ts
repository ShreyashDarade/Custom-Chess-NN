import { useCallback, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { gamesApi } from "@/api/endpoints";
import { qk } from "@/api/queryKeys";
import { errorMessage, isApiError } from "@/api/client";
import { useSocket } from "@/api/useSocket";
import type { GameSocketMessage, GameState } from "@/api/types";
import { useToast } from "@/components/ui";
import { applyUci } from "@/lib/chess";
import { mergeGameState } from "./gameLogic";

export interface PendingMove {
  uci: string;
  san: string;
  fen: string;
  /** Number of moves in the game when the move was sent. */
  baseLen: number;
}

/**
 * Game state for one game id: REST snapshot + live WebSocket updates (with polling fallback),
 * optimistic move display while the server validates, and game actions.
 */
export function useGame(gameId: string) {
  const qc = useQueryClient();
  const toast = useToast();
  const key = qk.game(gameId);
  const [socketOpen, setSocketOpen] = useState(false);

  const query = useQuery({
    queryKey: key,
    queryFn: () => gamesApi.get(gameId),
    refetchInterval: (q) => {
      const g = q.state.data;
      if (!g || g.status !== "active") return false;
      return socketOpen ? false : 2000;
    },
  });

  const onMessage = useCallback(
    (msg: GameSocketMessage) => {
      if (msg.type === "state") {
        qc.setQueryData<GameState>(key, (prev) => mergeGameState(prev, msg.game));
      } else if (msg.type === "ai_thinking") {
        qc.setQueryData<GameState>(key, (prev) => (prev ? { ...prev, ai_thinking: true } : prev));
      } else if (msg.type === "error") {
        toast.error("Game error", msg.message);
      }
    },
    // key is derived from gameId
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [qc, gameId, toast],
  );
  const socketStatus = useSocket<GameSocketMessage>(
    query.data ? `/api/ws/games/${encodeURIComponent(gameId)}` : null,
    onMessage,
  );
  if ((socketStatus === "open") !== socketOpen) setSocketOpen(socketStatus === "open");

  const [pending, setPending] = useState<PendingMove | null>(null);

  const setGame = (g: GameState) => qc.setQueryData<GameState>(key, (prev) => mergeGameState(prev, g));

  const move = useMutation({
    mutationFn: (uci: string) => gamesApi.move(gameId, uci),
    meta: { silent: true },
    onMutate: (uci) => {
      const g = qc.getQueryData<GameState>(key);
      if (!g) return;
      const applied = applyUci(g.fen, uci);
      if (applied) setPending({ uci, san: applied.san, fen: applied.fen, baseLen: g.moves.length });
    },
    onSuccess: (g) => setGame(g),
    onError: (e) => {
      const illegal = isApiError(e) && (e.code === "illegal_move" || e.code === "not_your_turn" || e.code === "game_over");
      toast.error(illegal ? "Move rejected" : "Couldn't send move", errorMessage(e));
      void qc.invalidateQueries({ queryKey: key });
    },
    onSettled: () => setPending(null),
  });

  const resign = useMutation({
    mutationFn: (color?: "white" | "black") => gamesApi.resign(gameId, color),
    meta: { errorTitle: "Couldn't resign" },
    onSuccess: setGame,
  });
  const abort = useMutation({
    mutationFn: () => gamesApi.abort(gameId),
    meta: { errorTitle: "Couldn't abort" },
    onSuccess: setGame,
  });
  const offerDraw = useMutation({
    mutationFn: () => gamesApi.offerDraw(gameId),
    meta: { silent: true },
    onSuccess: (g) => {
      setGame(g);
      if (g.status === "finished") toast.success("Draw agreed");
    },
    onError: (e) => {
      if (isApiError(e) && e.code === "conflict") toast.info("Draw declined", "The AI wants to play on.");
      else toast.error("Couldn't offer a draw", errorMessage(e));
    },
  });

  const game = query.data;
  // Optimistic move is only meaningful while the server hasn't produced a newer position.
  const activePending = game && pending && game.moves.length === pending.baseLen ? pending : null;

  return {
    query,
    game,
    receivedAt: query.dataUpdatedAt,
    socketStatus,
    pending: activePending,
    sendMove: move.mutate,
    moving: move.isPending,
    resign,
    abort,
    offerDraw,
  };
}
