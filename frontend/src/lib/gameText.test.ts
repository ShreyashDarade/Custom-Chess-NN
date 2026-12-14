import { describe, expect, it } from "vitest";
import type { Side } from "@/api/types";
import { knownName, sideLabel } from "./gameText";

const human = (name: string): Side => ({ kind: "human", name, player_id: null, profile_id: null }) as Side;
const ai = (name: string, profile_id = "master"): Side => ({ kind: "ai", name, player_id: null, profile_id }) as Side;

describe("knownName", () => {
  it("treats PGN placeholders and blanks as unknown", () => {
    expect(knownName("?")).toBeNull();
    expect(knownName("??")).toBeNull();
    expect(knownName("  ")).toBeNull();
    expect(knownName("")).toBeNull();
    expect(knownName(undefined)).toBeNull();
    expect(knownName(" Magnus ")).toBe("Magnus");
  });
});

describe("sideLabel", () => {
  it("uses the colour for unnamed humans when it is known", () => {
    expect(sideLabel(human("?"), "white")).toBe("White");
    expect(sideLabel(human("?"), "black")).toBe("Black");
    expect(sideLabel(human("?"))).toBe("Player");
  });
  it("keeps real names and names unnamed AIs by tier", () => {
    expect(sideLabel(human("SSD"), "white")).toBe("SSD");
    expect(sideLabel(ai(""))).toBe("Master AI");
    expect(sideLabel(ai("Ultimate v1"))).toBe("Ultimate v1");
  });
});
