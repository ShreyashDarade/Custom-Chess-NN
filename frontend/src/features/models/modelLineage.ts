import type { ModelInfo } from "@/api/types";

/** Ancestor chain following the first parent: [model, parent, grandparent, …]. Cycle-safe. */
export function derivationChain(modelId: string, models: readonly ModelInfo[], maxDepth = 12): ModelInfo[] {
  const byId = new Map(models.map((m) => [m.model_id, m]));
  const chain: ModelInfo[] = [];
  const seen = new Set<string>();
  let cur = byId.get(modelId);
  while (cur && !seen.has(cur.model_id) && chain.length < maxDepth) {
    chain.push(cur);
    seen.add(cur.model_id);
    const next = cur.parent_ids.find((p) => byId.has(p));
    cur = next ? byId.get(next) : undefined;
  }
  return chain;
}

/** Models whose parent list includes `modelId`. */
export function childrenOf(modelId: string, models: readonly ModelInfo[]): ModelInfo[] {
  return models.filter((m) => m.parent_ids.includes(modelId));
}

export type SourceFilter = "all" | string;

export function filterModels(models: readonly ModelInfo[], source: SourceFilter, query: string): ModelInfo[] {
  const q = query.trim().toLowerCase();
  return models.filter(
    (m) =>
      (source === "all" || m.source === source) &&
      (!q ||
        m.model_id.toLowerCase().includes(q) ||
        m.display_name.toLowerCase().includes(q) ||
        m.architecture.toLowerCase().includes(q)),
  );
}

/** Default model first, then newest. */
export function sortModels(models: readonly ModelInfo[], defaultId: string): ModelInfo[] {
  return [...models].sort(
    (a, b) =>
      Number(b.is_default || b.model_id === defaultId) - Number(a.is_default || a.model_id === defaultId) ||
      b.created_at_ms - a.created_at_ms,
  );
}

export function sourcesOf(models: readonly ModelInfo[]): string[] {
  return [...new Set(models.map((m) => m.source).filter(Boolean))].sort();
}
