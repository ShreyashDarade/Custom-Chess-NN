/**
 * Minimal reconnecting WebSocket for the server's JSON text-frame protocol.
 * - exponential backoff with jitter (capped)
 * - keepalive {type:"ping"} every 25s
 * - status callbacks so UIs can fall back to polling
 */
export type SocketStatus = "connecting" | "open" | "closed";

export interface ReconnectingSocketOptions<M> {
  path: string;
  onMessage: (msg: M) => void;
  onStatus?: (status: SocketStatus) => void;
  /** Override for tests. */
  createSocket?: (url: string) => WebSocket;
  baseDelayMs?: number;
  maxDelayMs?: number;
  pingIntervalMs?: number;
}

export function wsUrl(path: string, loc: Pick<Location, "protocol" | "host"> = window.location): string {
  const proto = loc.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${loc.host}${path}`;
}

export function backoffDelay(attempt: number, base = 500, max = 15000, rand: () => number = Math.random): number {
  const exp = Math.min(max, base * 2 ** Math.max(0, attempt));
  return Math.round(exp / 2 + (rand() * exp) / 2);
}

export class ReconnectingSocket<M extends { type: string }> {
  private ws: WebSocket | null = null;
  private attempt = 0;
  private retryTimer: ReturnType<typeof setTimeout> | null = null;
  private pingTimer: ReturnType<typeof setInterval> | null = null;
  private stopped = false;
  private readonly opts: ReconnectingSocketOptions<M>;

  constructor(opts: ReconnectingSocketOptions<M>) {
    this.opts = opts;
  }

  start(): void {
    this.stopped = false;
    this.connect();
  }

  stop(): void {
    this.stopped = true;
    if (this.retryTimer) clearTimeout(this.retryTimer);
    if (this.pingTimer) clearInterval(this.pingTimer);
    this.retryTimer = null;
    this.pingTimer = null;
    const ws = this.ws;
    this.ws = null;
    if (ws) {
      ws.onopen = ws.onclose = ws.onerror = ws.onmessage = null;
      if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) ws.close();
    }
    this.opts.onStatus?.("closed");
  }

  private connect(): void {
    if (this.stopped) return;
    this.opts.onStatus?.("connecting");
    const url = wsUrl(this.opts.path);
    let ws: WebSocket;
    try {
      ws = this.opts.createSocket ? this.opts.createSocket(url) : new WebSocket(url);
    } catch {
      this.scheduleReconnect();
      return;
    }
    this.ws = ws;
    ws.onopen = () => {
      this.attempt = 0;
      this.opts.onStatus?.("open");
      if (this.pingTimer) clearInterval(this.pingTimer);
      this.pingTimer = setInterval(() => {
        if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: "ping" }));
      }, this.opts.pingIntervalMs ?? 25000);
    };
    ws.onmessage = (ev: MessageEvent) => {
      if (typeof ev.data !== "string") return;
      let parsed: unknown;
      try {
        parsed = JSON.parse(ev.data);
      } catch {
        return;
      }
      if (typeof parsed === "object" && parsed !== null && "type" in parsed) {
        this.opts.onMessage(parsed as M);
      }
    };
    ws.onclose = () => {
      if (this.pingTimer) clearInterval(this.pingTimer);
      this.pingTimer = null;
      this.ws = null;
      if (!this.stopped) {
        this.opts.onStatus?.("closed");
        this.scheduleReconnect();
      }
    };
    ws.onerror = () => {
      // onclose follows; nothing else to do.
    };
  }

  private scheduleReconnect(): void {
    if (this.stopped) return;
    const delay = backoffDelay(this.attempt++, this.opts.baseDelayMs, this.opts.maxDelayMs);
    this.retryTimer = setTimeout(() => this.connect(), delay);
  }
}
