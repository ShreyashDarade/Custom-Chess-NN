//! WebSocket endpoints: game state, arena live feed and training run events.

use std::time::Duration;

use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path, State};
use axum::response::Response;
use ml_client::StreamItem;
use serde_json::{Value, json};
use tokio::sync::broadcast::error::RecvError;
use tokio::sync::mpsc;

use crate::app::AppState;
use crate::hub::{arena_topic, game_topic};
use crate::util::now_ms;

async fn send_json(socket: &mut WebSocket, v: &Value) -> bool {
    socket
        .send(Message::Text(v.to_string().into()))
        .await
        .is_ok()
}

/// Handles a client frame. Returns false when the socket should close.
async fn handle_incoming(socket: &mut WebSocket, msg: Option<Result<Message, axum::Error>>) -> bool {
    match msg {
        Some(Ok(Message::Text(t))) => {
            if let Ok(v) = serde_json::from_str::<Value>(t.as_str())
                && v.get("type").and_then(Value::as_str) == Some("ping")
            {
                return send_json(socket, &json!({ "type": "pong" })).await;
            }
            true
        }
        Some(Ok(Message::Close(_))) | None | Some(Err(_)) => false,
        Some(Ok(_)) => true,
    }
}

pub async fn game_ws(ws: WebSocketUpgrade, Path(id): Path<String>, State(app): State<AppState>) -> Response {
    ws.on_upgrade(move |socket| game_socket(app, id, socket))
}

async fn game_snapshot(app: &AppState, id: &str) -> Value {
    match app.game_state(id).await {
        Ok(s) => json!({ "type": "state", "game": s }),
        Err(e) => json!({ "type": "error", "message": e.message }),
    }
}

async fn game_socket(app: AppState, id: String, mut socket: WebSocket) {
    let topic = game_topic(&id);
    let mut rx = app.hub.subscribe(&topic);
    let snapshot = game_snapshot(&app, &id).await;
    let found = snapshot["type"] == "state";
    if !send_json(&mut socket, &snapshot).await || !found {
        let _ = socket.send(Message::Close(None)).await;
        drop(rx);
        app.hub.release(&topic);
        return;
    }
    loop {
        tokio::select! {
            msg = rx.recv() => match msg {
                Ok(text) => {
                    if socket.send(Message::Text(text.as_ref().into())).await.is_err() {
                        break;
                    }
                }
                Err(RecvError::Lagged(_)) => {
                    let snap = game_snapshot(&app, &id).await;
                    if !send_json(&mut socket, &snap).await {
                        break;
                    }
                }
                Err(RecvError::Closed) => break,
            },
            incoming = socket.recv() => {
                if !handle_incoming(&mut socket, incoming).await {
                    break;
                }
            }
        }
    }
    drop(rx);
    app.hub.release(&topic);
}

pub async fn arena_ws(ws: WebSocketUpgrade, Path(id): Path<String>, State(app): State<AppState>) -> Response {
    ws.on_upgrade(move |socket| arena_socket(app, id, socket))
}

async fn arena_snapshot(app: &AppState, id: &str) -> Value {
    match app.get_tournament_value(id).await {
        Ok(t) => json!({ "type": "tournament", "tournament": t }),
        Err(e) => json!({ "type": "error", "message": e.message }),
    }
}

async fn arena_socket(app: AppState, id: String, mut socket: WebSocket) {
    let topic = arena_topic(&id);
    let mut rx = app.hub.subscribe(&topic);
    let snapshot = arena_snapshot(&app, &id).await;
    let found = snapshot["type"] == "tournament";
    if !send_json(&mut socket, &snapshot).await || !found {
        let _ = socket.send(Message::Close(None)).await;
        drop(rx);
        app.hub.release(&topic);
        return;
    }
    loop {
        tokio::select! {
            msg = rx.recv() => match msg {
                Ok(text) => {
                    if socket.send(Message::Text(text.as_ref().into())).await.is_err() {
                        break;
                    }
                }
                Err(RecvError::Lagged(_)) => {
                    // live move feed overflowed: resync with a fresh snapshot
                    let snap = arena_snapshot(&app, &id).await;
                    if !send_json(&mut socket, &snap).await {
                        break;
                    }
                }
                Err(RecvError::Closed) => break,
            },
            incoming = socket.recv() => {
                if !handle_incoming(&mut socket, incoming).await {
                    break;
                }
            }
        }
    }
    drop(rx);
    app.hub.release(&topic);
}

pub async fn training_ws(ws: WebSocketUpgrade, Path(run_id): Path<String>, State(app): State<AppState>) -> Response {
    ws.on_upgrade(move |socket| training_socket(app, run_id, socket))
}

fn status_event(run_id: &str, status: ml_client::RunStatus) -> Value {
    let ev = ml_client::RunEvent {
        run_id: run_id.to_string(),
        kind: "status".into(),
        ts_ms: now_ms(),
        message: String::new(),
        status: Some(status),
        generation: None,
        member: None,
    };
    json!({ "type": "run_event", "event": ev })
}

async fn training_socket(app: AppState, run_id: String, mut socket: WebSocket) {
    // snapshot
    let snapshot = match app.ml.run_status(&run_id).await {
        Ok(s) => status_event(&run_id, s),
        Err(e) => json!({ "type": "error", "message": e.to_string() }),
    };
    if !send_json(&mut socket, &snapshot).await {
        return;
    }
    // upstream forwarder with automatic reconnection
    let (tx, mut rx) = mpsc::channel::<Value>(256);
    let ml = app.ml.clone();
    let rid = run_id.clone();
    let upstream = tokio::spawn(async move {
        let mut stream = ml.run_event_stream(&rid);
        let mut reported_down = false;
        loop {
            match stream.next().await {
                StreamItem::Event(ev) => {
                    reported_down = false;
                    if tx.send(json!({ "type": "run_event", "event": *ev })).await.is_err() {
                        return;
                    }
                }
                StreamItem::Connected => {}
                StreamItem::Disconnected { error, retry_in } => {
                    if !reported_down && error.is_unavailable() && !error.to_string().contains("stream ended") {
                        reported_down = true;
                        if tx
                            .send(json!({ "type": "error", "message": format!("training stream interrupted: {error}; reconnecting") }))
                            .await
                            .is_err()
                        {
                            return;
                        }
                    }
                    tokio::time::sleep(retry_in.max(Duration::from_millis(250))).await;
                    if tx.is_closed() {
                        return;
                    }
                }
            }
        }
    });
    loop {
        tokio::select! {
            out = rx.recv() => match out {
                Some(v) => {
                    if !send_json(&mut socket, &v).await {
                        break;
                    }
                }
                None => break,
            },
            incoming = socket.recv() => {
                if !handle_incoming(&mut socket, incoming).await {
                    break;
                }
            }
        }
    }
    upstream.abort();
}
