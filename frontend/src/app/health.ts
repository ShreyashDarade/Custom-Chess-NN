import { useQuery } from "@tanstack/react-query";
import { systemApi } from "@/api/endpoints";
import { qk } from "@/api/queryKeys";
import type { Health } from "@/api/types";

export interface HealthView {
  health: Health | undefined;
  /** Server reachable at all. */
  serverUp: boolean;
  /** Still waiting for the first answer. */
  pending: boolean;
  mlUp: boolean;
  stockfishUp: boolean;
  /** Public demo: admin actions (training, tournaments, default model) are refused by the server. */
  publicMode: boolean;
  /** Admin actions are usable: ML is up and this is not a public demo. */
  canAdmin: boolean;
}

export function useHealth(): HealthView {
  const q = useQuery({
    queryKey: qk.health,
    queryFn: ({ signal }) => systemApi.health(signal),
    refetchInterval: (query) => (query.state.status === "error" ? 5000 : 15000),
    retry: false,
    meta: { silent: true },
  });
  const h = q.data;
  const serverUp = !!h && !q.isError;
  return {
    health: h,
    serverUp,
    pending: q.isPending,
    // Optimistic while loading so the UI doesn't flash degraded banners.
    mlUp: q.isPending ? true : serverUp && h?.ml_service.status === "up",
    stockfishUp: q.isPending ? true : serverUp && !!h?.stockfish.available,
    publicMode: !!h?.public_mode,
    canAdmin: !h?.public_mode && (q.isPending ? true : serverUp && h?.ml_service.status === "up"),
  };
}
