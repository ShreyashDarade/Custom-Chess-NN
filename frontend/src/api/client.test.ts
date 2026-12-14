import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, buildUrl, errorMessage, request } from "./client";
import { backoffDelay, wsUrl } from "./ws";

function mockFetch(impl: () => Promise<Response>) {
  vi.stubGlobal("fetch", vi.fn(impl));
}

afterEach(() => vi.unstubAllGlobals());

describe("request", () => {
  it("returns parsed JSON on success", async () => {
    mockFetch(async () => new Response(JSON.stringify({ ok: 1 }), { status: 200 }));
    await expect(request<{ ok: number }>("/api/x")).resolves.toEqual({ ok: 1 });
  });

  it("maps the server error envelope to ApiError", async () => {
    mockFetch(
      async () =>
        new Response(JSON.stringify({ error: { code: "illegal_move", message: "e2e5 is not legal" } }), { status: 422 }),
    );
    const err = (await request("/api/games/1/moves", { method: "POST", body: { uci: "e2e5" } }).catch((e) => e)) as ApiError;
    expect(err).toBeInstanceOf(ApiError);
    expect(err.status).toBe(422);
    expect(err.code).toBe("illegal_move");
    expect(err.message).toBe("e2e5 is not legal");
  });

  it("flags 502 as ML unavailable even without a JSON body", async () => {
    mockFetch(async () => new Response("<html>Bad gateway</html>", { status: 502, statusText: "Bad Gateway" }));
    const err = (await request("/api/opponents").catch((e) => e)) as ApiError;
    expect(err.code).toBe("ml_unavailable");
    expect(err.isMlUnavailable).toBe(true);
    expect(err.message).toBe("Bad Gateway");
  });

  it("turns network failures into a 'network' error", async () => {
    mockFetch(async () => {
      throw new TypeError("Failed to fetch");
    });
    const err = (await request("/api/health").catch((e) => e)) as ApiError;
    expect(err.code).toBe("network");
    expect(err.status).toBe(0);
    expect(errorMessage(err)).toMatch(/Can't reach the server/);
  });

  it("returns text for text endpoints and handles empty bodies", async () => {
    mockFetch(async () => new Response("[Event \"x\"]", { status: 200 }));
    await expect(request("/api/games/1/pgn", { responseType: "text" })).resolves.toBe('[Event "x"]');
    mockFetch(async () => new Response(null, { status: 204 }));
    await expect(request("/api/x")).resolves.toBeUndefined();
  });

  it("reports invalid JSON", async () => {
    mockFetch(async () => new Response("{nope", { status: 200 }));
    const err = (await request("/api/x").catch((e) => e)) as ApiError;
    expect(err.code).toBe("internal");
  });

  it("sends JSON bodies with a content type", async () => {
    const f = vi.fn(async () => new Response("{}", { status: 201 }));
    vi.stubGlobal("fetch", f);
    await request("/api/players", { method: "POST", body: { name: "A" } });
    const [, init] = f.mock.calls[0] as unknown as [string, RequestInit];
    expect(init.method).toBe("POST");
    expect(init.body).toBe('{"name":"A"}');
    expect((init.headers as Record<string, string>)["Content-Type"]).toBe("application/json");
  });
});

describe("buildUrl", () => {
  it("skips empty params and encodes values", () => {
    expect(buildUrl("/api/games", { player_id: "p 1", status: undefined, limit: 50, mode: "" })).toBe(
      "/api/games?player_id=p+1&limit=50",
    );
    expect(buildUrl("/api/x")).toBe("/api/x");
  });
});

describe("websocket helpers", () => {
  it("builds ws/wss urls from the page location", () => {
    expect(wsUrl("/api/ws/games/1", { protocol: "http:", host: "localhost:5173" })).toBe("ws://localhost:5173/api/ws/games/1");
    expect(wsUrl("/api/ws/x", { protocol: "https:", host: "a.b" })).toBe("wss://a.b/api/ws/x");
  });
  it("backs off exponentially with a cap", () => {
    const mid = () => 0.5;
    expect(backoffDelay(0, 500, 15000, mid)).toBe(375);
    expect(backoffDelay(3, 500, 15000, mid)).toBe(3000);
    expect(backoffDelay(20, 500, 15000, mid)).toBe(11250);
  });
});
