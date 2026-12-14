import { describe, expect, it } from "vitest";
import { ancestorsOf, layoutLineage, lineageEdgeKeys } from "./lineageLayout";
import { member } from "./testFixtures";

describe("layoutLineage", () => {
  it("returns an empty layout for no members", () => {
    const l = layoutLineage([]);
    expect(l.nodes).toEqual([]);
    expect(l.edges).toEqual([]);
    expect(l.width).toBe(0);
  });

  it("places one column per generation, in generation order", () => {
    const l = layoutLineage(
      [
        member({ member_id: "c", generation: 2, parent_ids: ["b"] }),
        member({ member_id: "a", generation: 0 }),
        member({ member_id: "b", generation: 1, parent_ids: ["a"] }),
      ],
      [],
      { colWidth: 100, padX: 10 },
    );
    expect(l.columns.map((c) => c.generation)).toEqual([0, 1, 2]);
    const x = Object.fromEntries(l.nodes.map((n) => [n.id, n.x]));
    expect(x).toEqual({ a: 10, b: 110, c: 210 });
    expect(l.width).toBe(10 * 2 + 2 * 100);
  });

  it("orders children by the barycentre of their parents to avoid crossings", () => {
    const l = layoutLineage([
      member({ member_id: "top", generation: 0, fitness: 2 }),
      member({ member_id: "bottom", generation: 0, fitness: 1 }),
      // child of bottom has higher fitness but must stay below child of top
      member({ member_id: "kidB", generation: 1, parent_ids: ["bottom"], fitness: 9 }),
      member({ member_id: "kidT", generation: 1, parent_ids: ["top"], fitness: 0 }),
    ]);
    const row = Object.fromEntries(l.nodes.map((n) => [n.id, n.row]));
    expect(row.top).toBeLessThan(row.bottom);
    expect(row.kidT).toBeLessThan(row.kidB);
  });

  it("creates one edge per parent, including crossover children", () => {
    const l = layoutLineage([
      member({ member_id: "p1" }),
      member({ member_id: "p2" }),
      member({ member_id: "x", generation: 1, origin: "crossover", parent_ids: ["p1", "p2", "p2"] }),
    ]);
    const e = l.edges.filter((ed) => ed.to === "x");
    expect(e.map((ed) => ed.from).sort()).toEqual(["p1", "p2"]);
    expect(e.every((ed) => ed.origin === "crossover" && ed.path.startsWith("M"))).toBe(true);
    // crossover child sits between its parents
    const row = Object.fromEntries(l.nodes.map((n) => [n.id, n.row]));
    expect(row.x).toBeCloseTo((row.p1 + row.p2) / 2, 5);
  });

  it("flags champions and records missing parents", () => {
    const l = layoutLineage(
      [member({ member_id: "a", is_champion: true }), member({ member_id: "b", generation: 1, parent_ids: ["gone"] })],
      ["b"],
    );
    expect(l.nodes.find((n) => n.id === "a")!.champion).toBe(true);
    expect(l.nodes.find((n) => n.id === "b")!.champion).toBe(true);
    expect(l.missingParents).toEqual(["gone"]);
    expect(l.edges).toHaveLength(0);
  });

  it("vertically centres shorter columns", () => {
    const l = layoutLineage([
      member({ member_id: "a" }),
      member({ member_id: "b" }),
      member({ member_id: "c" }),
      member({ member_id: "k", generation: 1, parent_ids: ["b"] }),
    ]);
    expect(l.nodes.find((n) => n.id === "k")!.row).toBe(1);
  });
});

describe("ancestry", () => {
  const ms = [
    member({ member_id: "a" }),
    member({ member_id: "b" }),
    member({ member_id: "c", generation: 1, parent_ids: ["a", "b"] }),
    member({ member_id: "d", generation: 2, parent_ids: ["c"] }),
    member({ member_id: "e", generation: 2, parent_ids: ["b"] }),
  ];
  it("walks all ancestors", () => {
    expect([...ancestorsOf("d", ms)].sort()).toEqual(["a", "b", "c"]);
    expect(ancestorsOf("a", ms).size).toBe(0);
  });
  it("is cycle-safe", () => {
    const cyc = [member({ member_id: "x", parent_ids: ["y"] }), member({ member_id: "y", parent_ids: ["x"] })];
    expect([...ancestorsOf("x", cyc)]).toEqual(["y"]);
  });
  it("selects edges on the lineage path only", () => {
    const l = layoutLineage(ms);
    const keys = lineageEdgeKeys("d", ms, l.edges);
    expect([...keys].sort()).toEqual(["a>c", "b>c", "c>d"]);
  });
});
