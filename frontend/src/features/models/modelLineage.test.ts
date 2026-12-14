import { describe, expect, it } from "vitest";
import type { ModelInfo } from "@/api/types";
import { childrenOf, derivationChain, filterModels, sortModels, sourcesOf } from "./modelLineage";

const model = (over: Partial<ModelInfo> & { model_id: string }): ModelInfo => ({
  display_name: over.model_id,
  architecture: "transformer",
  parameters: 650000,
  source: "human_supervised",
  run_id: "",
  generation: 0,
  elo: 0,
  human_top1: 0,
  is_default: false,
  created_at_ms: 0,
  parent_ids: [],
  ...over,
});

const ms = [
  model({ model_id: "base", created_at_ms: 1 }),
  model({ model_id: "g1", parent_ids: ["base"], source: "evolution_member", created_at_ms: 2 }),
  model({ model_id: "g2", parent_ids: ["missing", "g1"], source: "evolution_champion", created_at_ms: 3, display_name: "Champion" }),
];

describe("model lineage", () => {
  it("follows the first known parent to the root", () => {
    expect(derivationChain("g2", ms).map((m) => m.model_id)).toEqual(["g2", "g1", "base"]);
    expect(derivationChain("nope", ms)).toEqual([]);
  });
  it("is cycle-safe", () => {
    const cyc = [model({ model_id: "a", parent_ids: ["b"] }), model({ model_id: "b", parent_ids: ["a"] })];
    expect(derivationChain("a", cyc).map((m) => m.model_id)).toEqual(["a", "b"]);
  });
  it("finds children", () => {
    expect(childrenOf("g1", ms).map((m) => m.model_id)).toEqual(["g2"]);
  });
  it("filters by source and text", () => {
    expect(filterModels(ms, "evolution_member", "").map((m) => m.model_id)).toEqual(["g1"]);
    expect(filterModels(ms, "all", "champ").map((m) => m.model_id)).toEqual(["g2"]);
    expect(sourcesOf(ms)).toEqual(["evolution_champion", "evolution_member", "human_supervised"]);
  });
  it("sorts the default first, then newest", () => {
    expect(sortModels(ms, "base").map((m) => m.model_id)).toEqual(["base", "g2", "g1"]);
  });
});
