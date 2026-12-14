import { describe, expect, it } from "vitest";
import type { GameClock } from "@/api/types";
import { clockAnchor, clockUrgency, formatClock, remainingMs, timeControlLabel } from "./clock";

const base: GameClock = { base_ms: 300000, increment_ms: 3000, white_ms: 120000, black_ms: 90000, running: "white", server_ts: 1_000_000 };

describe("remainingMs", () => {
  it("counts down only the running side from server_ts", () => {
    expect(remainingMs(base, "white", 1_005_000, 1_000_100)).toBe(115000);
    expect(remainingMs(base, "black", 1_005_000, 1_000_100)).toBe(90000);
  });
  it("never goes negative", () => {
    expect(remainingMs(base, "white", 1_000_000 + 500_000, 1_000_000)).toBe(0);
  });
  it("doesn't count before the anchor", () => {
    expect(remainingMs(base, "white", 999_000, 1_000_000)).toBe(120000);
  });
  it("falls back to receive time when clocks are skewed", () => {
    // server says ts=1_000_000 but we received it at local 2_000_000 → anchor on receipt
    expect(clockAnchor(base, 2_000_000)).toBe(2_000_000);
    expect(remainingMs(base, "white", 2_003_000, 2_000_000)).toBe(117000);
    expect(clockAnchor(base, 1_001_500)).toBe(1_000_000);
  });
  it("stops when nothing is running", () => {
    const stopped = { ...base, running: null };
    expect(remainingMs(stopped, "white", 9_999_999, 1_000_000)).toBe(120000);
  });
});

describe("formatClock", () => {
  it("formats minutes, hours and tenths", () => {
    expect(formatClock(300000)).toBe("5:00");
    expect(formatClock(65000)).toBe("1:05");
    expect(formatClock(3_725_000)).toBe("1:02:05");
    expect(formatClock(9_400)).toBe("0:09.4");
    expect(formatClock(950)).toBe("0:00.9");
    expect(formatClock(-5)).toBe("0:00.0");
    expect(formatClock(10_000)).toBe("0:10");
  });
});

describe("clock helpers", () => {
  it("classifies urgency", () => {
    expect(clockUrgency(200000, 300000)).toBe("normal");
    expect(clockUrgency(25000, 300000)).toBe("low");
    expect(clockUrgency(9000, 300000)).toBe("critical");
  });
  it("labels time controls", () => {
    expect(timeControlLabel(300000, 3000)).toBe("5+3");
    expect(timeControlLabel(90000, 0)).toBe("1.5+0");
  });
});
