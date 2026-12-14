import type { ApiErrorBody } from "./types";

/** Error thrown for every failed API call. `code` mirrors the server error code, or a client-side code. */
export class ApiError extends Error {
  readonly status: number;
  readonly code: string;

  constructor(status: number, code: string, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }

  /** True when the failure is caused by the ML service being down. */
  get isMlUnavailable(): boolean {
    return this.code === "ml_unavailable" || this.status === 502;
  }

  get isNotFound(): boolean {
    return this.status === 404 || this.code === "not_found";
  }
}

export function isApiError(e: unknown): e is ApiError {
  return e instanceof ApiError;
}

/** Human-readable message for any thrown value. */
export function errorMessage(e: unknown): string {
  if (e instanceof ApiError) {
    if (e.code === "network") return "Can't reach the server. Check that chess-server is running.";
    if (e.isMlUnavailable && !e.message) return "The ML service is unavailable.";
    return e.message || `Request failed (${e.status})`;
  }
  if (e instanceof Error) return e.message;
  return "Something went wrong";
}

function isErrorBody(v: unknown): v is ApiErrorBody {
  if (typeof v !== "object" || v === null || !("error" in v)) return false;
  const err = (v as { error: unknown }).error;
  return typeof err === "object" && err !== null && "message" in err;
}

const DEFAULT_CODES: Record<number, string> = {
  400: "bad_request",
  404: "not_found",
  409: "conflict",
  422: "bad_request",
  502: "ml_unavailable",
};

/** Build an ApiError from a non-2xx response, tolerating non-JSON bodies (proxies, HTML error pages). */
export async function errorFromResponse(res: Response): Promise<ApiError> {
  let text = "";
  try {
    text = await res.text();
  } catch {
    /* ignore body read failures */
  }
  if (text) {
    try {
      const parsed: unknown = JSON.parse(text);
      if (isErrorBody(parsed)) {
        return new ApiError(res.status, String(parsed.error.code ?? "internal"), String(parsed.error.message));
      }
    } catch {
      /* not JSON */
    }
  }
  const code = DEFAULT_CODES[res.status] ?? "internal";
  const fallback = text && text.length < 200 && !text.trimStart().startsWith("<") ? text : res.statusText;
  return new ApiError(res.status, code, fallback || `Request failed (${res.status})`);
}

export type QueryValue = string | number | boolean | undefined | null;

export function buildUrl(path: string, query?: Record<string, QueryValue>): string {
  if (!query) return path;
  const params = new URLSearchParams();
  for (const [k, v] of Object.entries(query)) {
    if (v === undefined || v === null || v === "") continue;
    params.set(k, String(v));
  }
  const qs = params.toString();
  return qs ? `${path}?${qs}` : path;
}

export interface RequestOptions {
  method?: "GET" | "POST" | "PUT" | "DELETE";
  body?: unknown;
  query?: Record<string, QueryValue>;
  signal?: AbortSignal;
  /** "json" (default) or "text" for text/plain endpoints like PGN. */
  responseType?: "json" | "text";
}

export async function request<T>(path: string, opts: RequestOptions = {}): Promise<T> {
  const { method = "GET", body, query, signal, responseType = "json" } = opts;
  const headers: Record<string, string> = { Accept: responseType === "json" ? "application/json" : "text/plain" };
  if (body !== undefined) headers["Content-Type"] = "application/json";

  let res: Response;
  try {
    res = await fetch(buildUrl(path, query), {
      method,
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
      signal,
    });
  } catch (e) {
    if (e instanceof DOMException && e.name === "AbortError") throw e;
    throw new ApiError(0, "network", "Can't reach the server");
  }

  if (!res.ok) throw await errorFromResponse(res);
  if (responseType === "text") return (await res.text()) as T;
  if (res.status === 204) return undefined as T;
  const text = await res.text();
  if (!text) return undefined as T;
  try {
    return JSON.parse(text) as T;
  } catch {
    throw new ApiError(res.status, "internal", "The server returned an invalid response");
  }
}

export const http = {
  get: <T>(path: string, query?: Record<string, QueryValue>, signal?: AbortSignal) =>
    request<T>(path, { query, signal }),
  post: <T>(path: string, body?: unknown) => request<T>(path, { method: "POST", body: body ?? {} }),
  text: (path: string, signal?: AbortSignal) => request<string>(path, { responseType: "text", signal }),
};
