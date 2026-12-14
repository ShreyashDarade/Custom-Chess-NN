//! Public-mode access control.
//!
//! With `PUBLIC_MODE=1` the server is safe to expose on the internet as a play-and-analyse demo:
//! anything that starts long-running CPU work for everyone (evolution runs, Track A jobs, arena
//! tournaments) or changes shared state (the default model) is refused with `403 public_mode`,
//! unless the request carries the owner's `x-admin-token`. Reads, games, analysis and puzzles
//! stay open.
//!
//! The owner's own browser on this machine keeps the full app: a request whose TCP peer is a
//! loopback address *and* that carries no proxy-forwarding header (`cf-connecting-ip`, `cf-ray`,
//! `x-forwarded-for`, `forwarded`) is local. Cloudflare Tunnel always adds `cf-connecting-ip`
//! (visitors cannot remove it), so tunnelled visitors get public mode.

use std::net::SocketAddr;

use axum::extract::{ConnectInfo, Request, State};
use axum::http::{Method, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};

use crate::app::AppState;
use crate::error::ApiError;

/// True for the admin endpoints. `path` may or may not carry the `/api` prefix.
pub fn is_admin_endpoint(method: &Method, path: &str) -> bool {
    if method != Method::POST {
        return false;
    }
    let p = path.strip_prefix("/api").unwrap_or(path).trim_end_matches('/');
    match p {
        "/models/default" | "/training/runs" | "/training/human-jobs" | "/arena/tournaments" => true,
        _ => {
            (p.starts_with("/training/runs/")
                && ["/pause", "/resume", "/stop", "/save"].iter().any(|a| p.ends_with(a)))
                || (p.starts_with("/arena/tournaments/") && p.ends_with("/cancel"))
        }
    }
}

fn has_admin_token(app: &AppState, req: &Request) -> bool {
    let Some(expected) = app.config.admin_token.as_deref() else {
        return false;
    };
    req.headers()
        .get("x-admin-token")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|given| constant_time_eq(given.as_bytes(), expected.as_bytes()))
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// Whether public-mode restrictions apply to this request (stored as a request extension so
/// `/health` can tell the UI).
#[derive(Debug, Clone, Copy)]
pub struct PublicView(pub bool);

const PROXY_HEADERS: [&str; 4] = ["cf-connecting-ip", "cf-ray", "x-forwarded-for", "forwarded"];

/// Loopback peer and no proxy headers: the owner on this machine.
pub fn is_local_request(req: &Request) -> bool {
    let loopback = req
        .extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .is_some_and(|ConnectInfo(addr)| addr.ip().is_loopback());
    loopback && !PROXY_HEADERS.iter().any(|h| req.headers().contains_key(*h))
}

pub async fn public_mode_guard(State(app): State<AppState>, mut req: Request, next: Next) -> Response {
    let restricted = app.config.public_mode && !is_local_request(&req);
    req.extensions_mut().insert(PublicView(restricted));
    if restricted && is_admin_endpoint(req.method(), req.uri().path()) && !has_admin_token(&app, &req) {
        return ApiError::new(
            StatusCode::FORBIDDEN,
            "public_mode",
            "this is a public demo: training, tournaments and model changes are disabled",
        )
        .into_response();
    }
    next.run(req).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admin_endpoints_are_recognised() {
        let post = Method::POST;
        for p in [
            "/api/models/default",
            "/api/training/runs",
            "/training/runs",
            "/api/training/runs/run-1/pause",
            "/api/training/runs/run-1/resume",
            "/api/training/runs/run-1/stop",
            "/api/training/runs/run-1/save",
            "/api/training/human-jobs",
            "/api/arena/tournaments",
            "/api/arena/tournaments/t1/cancel",
        ] {
            assert!(is_admin_endpoint(&post, p), "{p}");
        }
        for p in ["/api/games", "/api/games/g1/moves", "/api/analysis/suggest", "/api/puzzles/p1/attempt",
                  "/api/players", "/api/analysis/position", "/api/games/import"] {
            assert!(!is_admin_endpoint(&post, p), "{p}");
        }
        assert!(!is_admin_endpoint(&Method::GET, "/api/training/runs"));
        assert!(!is_admin_endpoint(&Method::GET, "/api/arena/tournaments"));
    }

    #[test]
    fn token_comparison() {
        assert!(constant_time_eq(b"secret", b"secret"));
        assert!(!constant_time_eq(b"secret", b"secreT"));
        assert!(!constant_time_eq(b"secret", b"secret!"));
    }
}
