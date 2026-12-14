import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { useQuery } from "@tanstack/react-query";
import { playersApi } from "@/api/endpoints";
import { qk } from "@/api/queryKeys";
import { isApiError } from "@/api/client";
import type { Player } from "@/api/types";
import { readStorage, STORAGE_KEYS, writeStorage } from "@/lib/storage";

interface PlayerCtx {
  playerId: string | null;
  player: Player | null;
  isLoading: boolean;
  setPlayerId: (id: string | null) => void;
}

const Ctx = createContext<PlayerCtx | null>(null);

export function PlayerProvider({ children }: { children: ReactNode }) {
  const [playerId, setId] = useState<string | null>(() =>
    readStorage<string | null>(STORAGE_KEYS.playerId, null, (v): v is string => typeof v === "string"),
  );
  const setPlayerId = useCallback((id: string | null) => {
    setId(id);
    writeStorage(STORAGE_KEYS.playerId, id);
  }, []);

  const q = useQuery({
    queryKey: qk.player(playerId ?? ""),
    queryFn: () => playersApi.get(playerId!),
    enabled: !!playerId,
    retry: (count, err) => !(isApiError(err) && err.isNotFound) && count < 2,
  });

  // Forget a stored player that no longer exists on the server.
  const notFound = isApiError(q.error) && q.error.isNotFound;
  useEffect(() => {
    if (notFound) writeStorage(STORAGE_KEYS.playerId, null);
  }, [notFound]);
  const effectiveId = notFound ? null : playerId;

  const value = useMemo(
    () => ({
      playerId: effectiveId,
      player: effectiveId ? (q.data ?? null) : null,
      isLoading: !!effectiveId && q.isLoading,
      setPlayerId,
    }),
    [effectiveId, q.data, q.isLoading, setPlayerId],
  );
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function usePlayer(): PlayerCtx {
  const ctx = useContext(Ctx);
  if (!ctx) throw new Error("usePlayer must be used inside PlayerProvider");
  return ctx;
}
