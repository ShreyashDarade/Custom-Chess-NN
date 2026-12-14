//! End-to-end API tests against a temp SQLite DB and an in-process mock ML gRPC server.

mod common;

use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use common::*;
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio_tungstenite::tungstenite::Message;

type Ws = tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

async fn ws_connect(url: &str) -> Ws {
    let (ws, _) = tokio_tungstenite::connect_async(url).await.expect("ws connect");
    ws
}

async fn ws_next(ws: &mut Ws, timeout: Duration) -> Option<Value> {
    loop {
        let msg = tokio::time::timeout(timeout, ws.next()).await.ok()??.ok()?;
        if let Message::Text(t) = msg {
            return serde_json::from_str(t.as_str()).ok();
        }
    }
}

/// Reads WS messages until `pred` matches (or the deadline passes).
async fn ws_until(ws: &mut Ws, deadline: Duration, pred: impl Fn(&Value) -> bool) -> Option<Value> {
    let end = Instant::now() + deadline;
    while Instant::now() < end {
        let left = end.saturating_duration_since(Instant::now());
        match ws_next(ws, left).await {
            Some(v) if pred(&v) => return Some(v),
            Some(_) => continue,
            None => return None,
        }
    }
    None
}

async fn wait_for<F, Fut>(deadline: Duration, mut f: F) -> bool
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = bool>,
{
    let end = Instant::now() + deadline;
    while Instant::now() < end {
        if f().await {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    false
}

fn ucis(state: &Value) -> Vec<String> {
    state["moves"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["uci"].as_str().unwrap().to_string())
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn full_flow_with_mock_ml() {
    let inference = MockInference::default();
    let ml_url = start_mock_ml(inference.clone()).await;
    let srv = start_server(&ml_url).await;

    // ---------------------------------------------------------------- health / catalog
    let (s, health) = srv.get("/health").await;
    assert_eq!(s, 200);
    assert_eq!(health["ml_service"]["status"], "up");
    assert_eq!(health["ml_service"]["device"], "cpu");
    assert_eq!(health["database"], "sqlite");
    let sf_available = health["stockfish"]["available"].as_bool().unwrap();
    assert_eq!(health["status"], if sf_available { "ok" } else { "degraded" });
    let (s, cat) = srv.get("/opponents").await;
    assert_eq!(s, 200);
    assert_eq!(cat["tiers"].as_array().unwrap().len(), 6);
    assert_eq!(cat["tiers"][0]["calibrated_elo"], 0.0);
    let (s, models) = srv.get("/models").await;
    assert_eq!(s, 200);
    assert_eq!(models["default_model_id"], "mock-model");
    assert_eq!(models["models"][0]["parent_ids"], json!([]));
    let (s, _) = srv.post("/models/default", json!({"model_id": "mock-model"})).await;
    assert_eq!(s, 200);
    let (s, e) = srv.post("/models/default", json!({"model_id": "nope"})).await;
    assert_eq!((s, e["error"]["code"].as_str()), (404, Some("not_found")));

    // ---------------------------------------------------------------- players
    let (s, player) = srv.post("/players", json!({"name": "Alice"})).await;
    assert_eq!(s, 201, "{player}");
    let pid = player["id"].as_str().unwrap().to_string();
    assert_eq!(player["rating"], 1500.0);
    assert_eq!(player["puzzle_rating"], 1500.0);
    let (s, e) = srv.post("/players", json!({"name": "  "})).await;
    assert_eq!((s, e["error"]["code"].as_str()), (400, Some("bad_request")));
    let (s, list) = srv.get("/players").await;
    assert_eq!(s, 200);
    assert_eq!(list.as_array().unwrap().len(), 1);
    let (s, _) = srv.get("/players/does-not-exist").await;
    assert_eq!(s, 404);

    // ---------------------------------------------------------------- human vs AI game
    let (s, game) = srv
        .post(
            "/games",
            json!({
                "mode": "human_vs_ai", "player_id": pid, "human_color": "white",
                "ai": {"profile_id": "casual", "personality": "aggressive_attacker"},
                "time_control": {"base_ms": 300000, "increment_ms": 2000}
            }),
        )
        .await;
    assert_eq!(s, 201, "{game}");
    let gid = game["id"].as_str().unwrap().to_string();
    assert_eq!(game["status"], "active");
    assert_eq!(game["turn"], "white");
    assert_eq!(game["legal_moves"].as_array().unwrap().len(), 20);
    assert_eq!(game["black"]["kind"], "ai");
    assert_eq!(game["black"]["elo"], 1000);
    assert_eq!(game["white"]["player_id"], pid.as_str());
    assert_eq!(game["clock"]["base_ms"], 300000);
    assert!(game["clock"]["running"].is_null());

    let mut ws = ws_connect(&format!("{}/games/{gid}", srv.ws)).await;
    let snap = ws_next(&mut ws, Duration::from_secs(5)).await.unwrap();
    assert_eq!(snap["type"], "state");
    assert_eq!(snap["game"]["id"], gid.as_str());
    ws.send(Message::Text(r#"{"type":"ping"}"#.into())).await.unwrap();
    let pong = ws_until(&mut ws, Duration::from_secs(5), |v| v["type"] == "pong").await;
    assert!(pong.is_some());

    let (s, after) = srv.post(&format!("/games/{gid}/moves"), json!({"uci": "e2e4"})).await;
    assert_eq!(s, 200, "{after}");
    assert_eq!(after["ai_thinking"], true);
    assert_eq!(after["moves"][0]["san"], "e4");
    assert_eq!(after["moves"][0]["color"], "white");
    // AI is thinking (≥250 ms human-like delay): human cannot move
    let (s, e) = srv.post(&format!("/games/{gid}/moves"), json!({"uci": "d2d4"})).await;
    assert_eq!((s, e["error"]["code"].as_str()), (409, Some("not_your_turn")));

    // AI reply arrives over the WebSocket...
    let ai_state = ws_until(&mut ws, Duration::from_secs(10), |v| {
        v["type"] == "state" && v["game"]["moves"].as_array().map(|m| m.len()) == Some(2)
    })
    .await
    .expect("AI reply over WS");
    assert_eq!(ai_state["game"]["ai_thinking"], false);
    assert_eq!(ai_state["game"]["last_ai"]["model_id"], "mock-model");
    assert_eq!(ai_state["game"]["clock"]["running"], "white");
    // ...and via GET
    let (s, st) = srv.get(&format!("/games/{gid}")).await;
    assert_eq!(s, 200);
    assert_eq!(st["moves"].as_array().unwrap().len(), 2);
    assert_eq!(st["turn"], "white");
    assert!(st["moves"][1]["think_ms"].as_i64().unwrap() >= 200);

    // illegal move
    let (s, e) = srv.post(&format!("/games/{gid}/moves"), json!({"uci": "e4e6"})).await;
    assert_eq!((s, e["error"]["code"].as_str()), (422, Some("illegal_move")), "{e}");
    let (s, e) = srv.post(&format!("/games/{gid}/moves"), json!({"uci": "garbage"})).await;
    assert_eq!((s, e["error"]["code"].as_str()), (422, Some("illegal_move")));
    let (s, e) = srv.post(&format!("/games/{gid}/moves"), json!({"nope": 1})).await;
    assert_eq!((s, e["error"]["code"].as_str()), (400, Some("bad_request")));

    // play one more legal move and get the reply
    let legal = st["legal_moves"].as_array().unwrap()[0].as_str().unwrap().to_string();
    let (s, _) = srv.post(&format!("/games/{gid}/moves"), json!({"uci": legal})).await;
    assert_eq!(s, 200);
    let st4 = ws_until(&mut ws, Duration::from_secs(10), |v| {
        v["type"] == "state" && v["game"]["moves"].as_array().map(|m| m.len()) == Some(4)
    })
    .await
    .expect("second AI reply");
    let played = ucis(&st4["game"]);

    // draw offer too early -> conflict
    let (s, e) = srv.post_empty(&format!("/games/{gid}/draw")).await;
    assert_eq!((s, e["error"]["code"].as_str()), (409, Some("conflict")));
    // abort after ply 2 -> conflict
    let (s, e) = srv.post_empty(&format!("/games/{gid}/abort")).await;
    assert_eq!((s, e["error"]["code"].as_str()), (409, Some("conflict")));

    // resign
    let (s, fin) = srv.post_empty(&format!("/games/{gid}/resign")).await;
    assert_eq!(s, 200, "{fin}");
    assert_eq!(fin["status"], "finished");
    assert_eq!(fin["result"], "0-1");
    assert_eq!(fin["termination"], "resignation");
    assert_eq!(fin["legal_moves"], json!([]));
    let (s, e) = srv.post(&format!("/games/{gid}/moves"), json!({"uci": "a2a3"})).await;
    assert_eq!((s, e["error"]["code"].as_str()), (409, Some("game_over")));

    // Glicko-2 updated + rating history
    let (_, p) = srv.get(&format!("/players/{pid}")).await;
    assert!(p["rating"].as_f64().unwrap() < 1500.0, "{p}");
    assert!(p["rating_deviation"].as_f64().unwrap() < 350.0);
    assert_eq!(p["games_played"], 1);
    let (_, hist) = srv.get(&format!("/players/{pid}/rating-history")).await;
    let hist = hist.as_array().unwrap().clone();
    assert_eq!(hist.len(), 2);
    assert_eq!(hist[0]["kind"], "initial");
    assert_eq!(hist[1]["kind"], "game");
    assert_eq!(hist[1]["game_id"], gid.as_str());
    assert!(wait_for(Duration::from_secs(5), || async { inference.reports.load(Ordering::SeqCst) == 1 }).await);
    let (_, stats) = srv.get(&format!("/players/{pid}/stats")).await;
    assert_eq!(stats["games"], 1);
    assert_eq!(stats["losses"], 1);
    assert_eq!(stats["recent_form"], json!(["loss"]));
    assert_eq!(stats["by_profile"][0]["profile_id"], "casual");
    assert_eq!(stats["by_personality"][0]["personality"], "aggressive_attacker");
    assert_eq!(stats["as_white"]["games"], 1);

    // ---------------------------------------------------------------- PGN export / import
    let resp = srv.client.get(format!("{}/games/{gid}/pgn", srv.base)).send().await.unwrap();
    assert_eq!(resp.status().as_u16(), 200);
    assert!(
        resp.headers()["content-disposition"].to_str().unwrap().starts_with("attachment"),
        "missing attachment header"
    );
    let pgn = resp.text().await.unwrap();
    assert!(pgn.contains("[Result \"0-1\"]"), "{pgn}");
    assert!(pgn.contains("[White \"Alice\"]"));
    assert!(pgn.contains("1. e4"));
    assert!(pgn.contains("[%clk"));
    let (s, imported) = srv.post("/games/import", json!({"pgn": pgn, "player_id": pid})).await;
    assert_eq!(s, 201, "{imported}");
    let imported = imported.as_array().unwrap();
    assert_eq!(imported.len(), 1);
    assert_eq!(imported[0]["mode"], "imported");
    assert_eq!(imported[0]["result"], "0-1");
    assert_eq!(ucis(&imported[0]), played);
    assert_eq!(imported[0]["white"]["player_id"], pid.as_str());
    let (s, e) = srv.post("/games/import", json!({"pgn": "this is not pgn 1. Zz9"})).await;
    assert_eq!((s, e["error"]["code"].as_str()), (400, Some("bad_request")));

    // ---------------------------------------------------------------- games list / filters
    let (_, all) = srv.get("/games").await;
    assert_eq!(all["total"], 2);
    let (_, mine) = srv.get(&format!("/games?player_id={pid}&status=finished")).await;
    assert_eq!(mine["total"], 2);
    let (_, imp) = srv.get("/games?mode=imported").await;
    assert_eq!(imp["total"], 1);
    assert_eq!(imp["games"][0]["ply_count"], played.len());
    let (_, page) = srv.get("/games?limit=1&offset=1").await;
    assert_eq!(page["games"].as_array().unwrap().len(), 1);
    assert_eq!(page["total"], 2);
    let (s, _) = srv.get("/games?status=bogus").await;
    assert_eq!(s, 400);
    let (s, _) = srv.get("/games/nope").await;
    assert_eq!(s, 404);

    // ---------------------------------------------------------------- abort + ai_vs_ai + hotseat
    let (_, g2) = srv
        .post("/games", json!({"mode": "human_vs_ai", "player_id": pid, "human_color": "white", "ai": {"profile_id": "beginner"}}))
        .await;
    let g2id = g2["id"].as_str().unwrap();
    let (s, ab) = srv.post_empty(&format!("/games/{g2id}/abort")).await;
    assert_eq!(s, 200);
    assert_eq!(ab["status"], "aborted");
    assert_eq!(ab["termination"], "aborted");
    let (_, p2) = srv.get(&format!("/players/{pid}")).await;
    assert_eq!(p2["games_played"], 1, "abort must not change ratings");

    let (s, e) = srv.post("/games", json!({"mode": "human_vs_ai", "player_id": pid, "ai": {"profile_id": "grandmaster"}})).await;
    assert_eq!((s, e["error"]["code"].as_str()), (400, Some("bad_request")));
    let (s, e) = srv.post("/games", json!({"mode": "human_vs_ai", "player_id": pid, "start_fen": "bad fen"})).await;
    assert_eq!((s, e["error"]["code"].as_str()), (400, Some("bad_request")));

    let (s, aa) = srv
        .post("/games", json!({"mode": "ai_vs_ai", "white_ai": {"profile_id": "master"}, "black_ai": {"profile_id": "beginner", "elo": 700}}))
        .await;
    assert_eq!(s, 201, "{aa}");
    let aaid = aa["id"].as_str().unwrap().to_string();
    assert_eq!(aa["ai_thinking"], true);
    assert!(
        wait_for(Duration::from_secs(10), || async {
            let (_, st) = srv.get(&format!("/games/{aaid}")).await;
            st["moves"].as_array().map(|m| m.len()).unwrap_or(0) >= 2
        })
        .await
    );
    let (s, r) = srv.post(&format!("/games/{aaid}/resign"), json!({"color": "black"})).await;
    assert_eq!(s, 200);
    assert_eq!(r["result"], "1-0");

    let (s, hh) = srv.post("/games", json!({"mode": "human_vs_human"})).await;
    assert_eq!(s, 201);
    let hhid = hh["id"].as_str().unwrap();
    for (i, u) in ["f2f3", "e7e5", "g2g4", "d8h4"].iter().enumerate() {
        let (s, st) = srv.post(&format!("/games/{hhid}/moves"), json!({"uci": u})).await;
        assert_eq!(s, 200, "move {i}: {st}");
        if i == 3 {
            assert_eq!(st["status"], "finished");
            assert_eq!(st["result"], "0-1");
            assert_eq!(st["termination"], "checkmate");
            assert_eq!(st["in_check"], true);
        }
    }

    // ---------------------------------------------------------------- puzzles
    let (s, themes) = srv.get("/puzzles/themes").await;
    assert_eq!(s, 200);
    assert!(!themes.as_array().unwrap().is_empty());
    let (s, pz) = srv.get(&format!("/puzzles/next?player_id={pid}")).await;
    assert_eq!(s, 200, "{pz}");
    assert!(pz["moves"].as_array().unwrap().len() >= 2);
    assert!((pz["rating"].as_i64().unwrap() - 1500).abs() < 400);
    let pzid = pz["id"].as_str().unwrap();
    let (s, att) = srv
        .post(&format!("/puzzles/{pzid}/attempt"), json!({"player_id": pid, "solved": true, "time_ms": 12000}))
        .await;
    assert_eq!(s, 200, "{att}");
    assert!(att["delta"].as_f64().unwrap() > 0.0);
    assert!(att["player_puzzle_rating"].as_f64().unwrap() > 1500.0);
    let theme = themes[0]["theme"].as_str().unwrap();
    let (s, tp) = srv.get(&format!("/puzzles/next?theme={theme}")).await;
    assert_eq!(s, 200);
    assert!(tp["themes"].as_array().unwrap().iter().any(|t| t == theme));
    let (_, stats) = srv.get(&format!("/players/{pid}/stats")).await;
    assert_eq!(stats["puzzles"]["attempted"], 1);
    assert_eq!(stats["puzzles"]["solved"], 1);
    let (s, _) = srv.post("/puzzles/nope/attempt", json!({"player_id": pid, "solved": false, "time_ms": 1})).await;
    assert_eq!(s, 404);

    // ---------------------------------------------------------------- openings
    let start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    let url = format!("{}/openings/explore", srv.base);
    let ex: Value = srv.client.get(&url).query(&[("fen", start)]).send().await.unwrap().json().await.unwrap();
    assert_eq!(ex["fen"], start);
    assert!(ex["total_games"].as_u64().unwrap() > 0, "{ex}");
    assert!(ex["moves"].as_array().unwrap().iter().any(|m| m["uci"] == "e2e4"));
    let bad = srv.client.get(&url).query(&[("fen", "xx")]).send().await.unwrap();
    assert_eq!(bad.status().as_u16(), 400);

    // ---------------------------------------------------------------- arena tournament
    let (s, t) = srv
        .post(
            "/arena/tournaments",
            json!({
                "name": "Test Cup",
                "participants": [
                    {"label": "A", "profile_id": "casual"},
                    {"label": "B", "profile_id": "advanced", "personality": "aggressive_attacker"},
                    {"label": "C", "profile_id": "master", "elo": 2200}
                ],
                "games_per_pair": 2, "max_concurrency": 4, "opening_variety": true, "max_plies": 40
            }),
        )
        .await;
    assert_eq!(s, 201, "{t}");
    let tid = t["id"].as_str().unwrap().to_string();
    assert_eq!(t["games_total"], 6);
    let mut tws = ws_connect(&format!("{}/arena/{tid}", srv.ws)).await;
    let first = ws_next(&mut tws, Duration::from_secs(5)).await.unwrap();
    assert_eq!(first["type"], "tournament");
    if first["tournament"]["status"] == "running" {
        let mv = ws_until(&mut tws, Duration::from_secs(30), |v| {
            v["type"] == "move" || v["tournament"]["status"] == "finished"
        })
        .await;
        assert!(mv.is_some(), "no live arena feed");
    }
    let mut final_t = Value::Null;
    let end = Instant::now() + Duration::from_secs(60);
    while Instant::now() < end {
        let (_, t) = srv.get(&format!("/arena/tournaments/{tid}")).await;
        let done = t["status"] != "running";
        final_t = t;
        if done {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert_eq!(final_t["status"], "finished", "{final_t}");
    assert_eq!(final_t["games_finished"], 6);
    assert_eq!(final_t["crosstable"].as_array().unwrap().len(), 6);
    let st = final_t["standings"].as_array().unwrap();
    assert_eq!(st.len(), 3);
    let pts: f64 = st.iter().map(|s| s["points"].as_f64().unwrap()).sum();
    assert!((pts - 6.0).abs() < 1e-9);
    for s in st {
        assert_eq!(s["played"], 4);
        assert!(s["elo_ci"].as_f64().unwrap() > 0.0);
    }
    let (_, tl) = srv.get("/arena/tournaments").await;
    assert!(tl[0].get("crosstable").is_none());
    assert_eq!(tl[0]["id"], tid.as_str());
    let (_, arena_games) = srv.get("/games?mode=ai_vs_ai&limit=100").await;
    assert_eq!(arena_games["total"], 7); // 6 tournament games + 1 standalone
    let (s, e) = srv.post_empty(&format!("/arena/tournaments/{tid}/cancel")).await;
    assert_eq!((s, e["error"]["code"].as_str()), (409, Some("conflict")));
    let (s, e) = srv.post("/arena/tournaments", json!({"participants": [{"label": "x", "profile_id": "casual"}]})).await;
    assert_eq!((s, e["error"]["code"].as_str()), (400, Some("bad_request")));

    // ---------------------------------------------------------------- training proxy
    let (s, cfg) = srv.get("/training/config/default").await;
    assert_eq!(s, 200);
    assert_eq!(cfg["population_size"], 8);
    assert_eq!(cfg["fitness_weights"]["benchmark_score"], 2.0);
    assert_eq!(cfg["seed_model_id"], "");
    assert_eq!(cfg["enable_crossover"], false);
    let (s, run) = srv
        .post("/training/runs", json!({"run_name": "exp", "population_size": 4, "fitness_weights": {"win_rate": 3.0}}))
        .await;
    assert_eq!(s, 201, "{run}");
    assert_eq!(run["state"], "running");
    assert_eq!(run["config"]["population_size"], 4);
    assert_eq!(run["config"]["generations"], 30, "missing fields take defaults");
    assert_eq!(run["config"]["fitness_weights"]["win_rate"], 3.0);
    assert_eq!(run["config"]["fitness_weights"]["benchmark_score"], 2.0);
    let (_, runs) = srv.get("/training/runs").await;
    assert_eq!(runs["runs"][0]["run_id"], "run-1");
    let (s, detail) = srv.get("/training/runs/run-1").await;
    assert_eq!(s, 200);
    assert_eq!(detail["members"][0]["hyperparams"]["learning_rate"], 0.001);
    assert_eq!(detail["hardware"], Value::Null);
    let (s, _) = srv.get("/training/runs/unknown").await;
    assert_eq!(s, 404);
    for (action, state) in [("pause", "paused"), ("resume", "running"), ("stop", "stopping"), ("save", "running")] {
        let (s, r) = srv.post_empty(&format!("/training/runs/run-1/{action}")).await;
        assert_eq!(s, 200);
        assert_eq!(r["state"], state);
    }
    let (s, hw) = srv.get("/training/hardware").await;
    assert_eq!((s, hw["cpu_count"].as_u64()), (200, Some(12)));
    let (s, job) = srv.post("/training/human-jobs", json!({"architecture": "resnet", "epochs": 1})).await;
    assert_eq!(s, 201);
    assert_eq!(job["job_id"], "job-1");
    let (_, jobs) = srv.get("/training/jobs").await;
    assert_eq!(jobs["jobs"], json!([]));
    let (_, j) = srv.get("/training/jobs/job-1").await;
    assert_eq!(j["metrics"]["loss"], 1.5);
    assert_eq!(j["history"], json!([]));

    let mut tw = ws_connect(&format!("{}/training/run-1", srv.ws)).await;
    let snap = ws_next(&mut tw, Duration::from_secs(5)).await.unwrap();
    assert_eq!(snap["type"], "run_event");
    assert_eq!(snap["event"]["kind"], "status");
    assert_eq!(snap["event"]["status"]["run_id"], "run-1");
    let gen_ev = ws_until(&mut tw, Duration::from_secs(10), |v| v["event"]["kind"] == "generation_complete").await;
    assert!(gen_ev.is_some(), "forwarded stream events");
    // upstream stream ends after 3 events; the server reconnects and forwards them again
    let again = ws_until(&mut tw, Duration::from_secs(10), |v| v["event"]["message"] == "event 0").await;
    assert!(again.is_some(), "upstream reconnect");

    // ---------------------------------------------------------------- analysis (real Stockfish)
    let (s, pa) = srv
        .post("/analysis/position", json!({"fen": start, "depth": 8, "multipv": 3, "elo": 1500}))
        .await;
    assert_eq!(s, 200, "{pa}");
    assert_eq!(pa["neural"]["model_id"], "mock-model");

    // move suggestion for two-player games: the tier's move selector, legal in the position
    let (s, sg) = srv
        .post("/analysis/suggest", json!({"fen": start, "profile_id": "advanced", "personality": "tactical_specialist"}))
        .await;
    assert_eq!(s, 200, "{sg}");
    assert_eq!(sg["profile_id"], "advanced");
    assert_eq!(sg["insight"]["model_id"], "mock-model");
    let suggested = sg["uci"].as_str().unwrap();
    assert!(["e2e4", "d2d4", "g1f3", "c2c4", "b1c3", "a2a3", "a2a4", "b2b3", "b2b4", "c2c3", "d2d3", "e2e3", "f2f3",
             "f2f4", "g2g3", "g2g4", "h2h3", "h2h4", "b1a3", "g1h3"].contains(&suggested), "{suggested}");
    let (s, bad) = srv.post("/analysis/suggest", json!({"fen": "not a fen"})).await;
    assert_eq!(s, 400, "{bad}");
    if sf_available {
        assert_eq!(pa["stockfish"]["lines"].as_array().unwrap().len(), 3);
        assert!(!pa["stockfish"]["best_move"].as_str().unwrap().is_empty());
        let (s, an) = srv.post(&format!("/games/{gid}/analysis"), json!({"depth": 8})).await;
        assert_eq!(s, 200, "{an}");
        assert_eq!(an["moves"].as_array().unwrap().len(), played.len());
        assert_eq!(an["moves"][0]["human_probability"], 0.25);
        assert_eq!(an["moves"][0]["human_rank"], 2);
        let acc = an["summary"]["white"]["accuracy"].as_f64().unwrap();
        assert!((0.0..=100.0).contains(&acc));
        assert_eq!(an["summary"]["white"]["human_likeness"], 0.25);
        let (s, got) = srv.get(&format!("/games/{gid}/analysis")).await;
        assert_eq!(s, 200);
        assert_eq!(got["game_id"], gid.as_str());
        let (_, g) = srv.get(&format!("/games/{gid}")).await;
        assert_eq!(g["has_analysis"], true);
        let (_, stats) = srv.get(&format!("/players/{pid}/stats")).await;
        assert!(stats["avg_acpl"].is_number(), "{stats}");
        assert!(stats["accuracy"].is_number());
        // hotseat mate: analysis handles a checkmate final position
        let (s, an2) = srv.post_empty(&format!("/games/{hhid}/analysis")).await;
        assert_eq!(s, 200, "{an2}");
        assert_eq!(an2["moves"][3]["cp_after"], -10000);
        let class = an2["moves"][3]["classification"].as_str().unwrap();
        assert!(class == "best" || class == "book", "{class}");
    } else {
        eprintln!("stockfish not found: skipping game analysis assertions");
        assert!(pa["stockfish"].is_null());
    }
    let (s, _) = srv.get(&format!("/games/{aaid}/analysis")).await;
    assert_eq!(s, 404);

    // unknown API path -> JSON 404
    let (s, e) = srv.get("/does/not/exist").await;
    assert_eq!((s, e["error"]["code"].as_str()), (404, Some("not_found")));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn clock_flag_and_restart_recovery() {
    let ml_url = start_mock_ml(MockInference::default()).await;
    let srv = start_server(&ml_url).await;
    let (_, p) = srv.post("/players", json!({"name": "Bob"})).await;
    let pid = p["id"].as_str().unwrap();
    let (s, g) = srv
        .post("/games", json!({"mode": "human_vs_ai", "player_id": pid, "human_color": "black",
            "ai": {"profile_id": "casual"}, "time_control": {"base_ms": 1500, "increment_ms": 0}}))
        .await;
    assert_eq!(s, 201);
    let gid = g["id"].as_str().unwrap().to_string();
    // AI (white) moves first
    assert!(
        wait_for(Duration::from_secs(10), || async {
            let (_, st) = srv.get(&format!("/games/{gid}")).await;
            st["turn"] == "black"
        })
        .await
    );
    let (_, st) = srv.get(&format!("/games/{gid}")).await;
    let mv = st["legal_moves"][0].as_str().unwrap().to_string();
    let (s, _) = srv.post(&format!("/games/{gid}/moves"), json!({"uci": mv})).await;
    assert_eq!(s, 200);
    // now the clock runs; AI replies quickly (low clock shortens the delay), then black flags
    assert!(
        wait_for(Duration::from_secs(10), || async {
            let (_, st) = srv.get(&format!("/games/{gid}")).await;
            st["status"] == "finished"
        })
        .await,
        "flag did not fall"
    );
    let (_, st) = srv.get(&format!("/games/{gid}")).await;
    assert_eq!(st["termination"], "timeout");
    assert!(st["result"] == "1-0" || st["result"] == "0-1");
    let (_, p) = srv.get(&format!("/players/{pid}")).await;
    assert_eq!(p["games_played"], 1);

    // restart recovery: an active hotseat game survives a rebuild of the app on the same DB
    let (_, hh) = srv.post("/games", json!({"mode": "human_vs_human"})).await;
    let hid = hh["id"].as_str().unwrap().to_string();
    srv.post(&format!("/games/{hid}/moves"), json!({"uci": "d2d4"})).await;
    let config = srv.app.config.clone();
    let app2 = api_server::App::build(config).await.unwrap();
    let st = app2.game_state(&hid).await.unwrap();
    assert_eq!(st.status, api_server::models::GameStatus::Active);
    assert_eq!(st.moves.len(), 1);
    assert!(app2.games.contains_key(&hid));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ml_service_down_degrades_gracefully() {
    // nothing listens on this port
    let free = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = free.local_addr().unwrap().port();
    drop(free);
    let srv = start_server(&format!("http://127.0.0.1:{port}")).await;

    let (s, h) = srv.get("/health").await;
    assert_eq!(s, 200);
    assert_eq!(h["status"], "degraded");
    assert_eq!(h["ml_service"]["status"], "down");
    assert!(h["ml_service"]["error"].is_string());

    for path in ["/opponents", "/models", "/training/runs", "/training/config/default", "/training/hardware"] {
        let (s, e) = srv.get(path).await;
        assert_eq!((s, e["error"]["code"].as_str()), (502, Some("ml_unavailable")), "{path}: {e}");
    }
    let (_, p) = srv.post("/players", json!({"name": "Carol"})).await;
    let pid = p["id"].as_str().unwrap();
    let (s, e) = srv
        .post("/games", json!({"mode": "human_vs_ai", "player_id": pid, "ai": {"profile_id": "casual"}}))
        .await;
    assert_eq!((s, e["error"]["code"].as_str()), (502, Some("ml_unavailable")));
    let (s, e) = srv
        .post("/arena/tournaments", json!({"participants": [{"label": "a", "profile_id": "casual"}, {"label": "b", "profile_id": "master"}]}))
        .await;
    assert_eq!((s, e["error"]["code"].as_str()), (502, Some("ml_unavailable")));

    // the rest of the app keeps working
    let (s, hh) = srv.post("/games", json!({"mode": "human_vs_human", "player_id": pid})).await;
    assert_eq!(s, 201);
    let hid = hh["id"].as_str().unwrap();
    let (s, _) = srv.post(&format!("/games/{hid}/moves"), json!({"uci": "e2e4"})).await;
    assert_eq!(s, 200);
    let (s, _) = srv.get(&format!("/puzzles/next?player_id={pid}")).await;
    assert_eq!(s, 200);
    let (s, pa) = srv
        .post("/analysis/position", json!({"fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "depth": 6}))
        .await;
    assert_eq!(s, 200);
    assert!(pa["neural"].is_null());
    let (s, e) = srv
        .post("/analysis/suggest", json!({"fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"}))
        .await;
    assert_eq!((s, e["error"]["code"].as_str()), (502, Some("ml_unavailable")));

    let mut tw = ws_connect(&format!("{}/training/run-1", srv.ws)).await;
    let first = ws_next(&mut tw, Duration::from_secs(10)).await.unwrap();
    assert_eq!(first["type"], "error");
}


#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn public_mode_blocks_admin_endpoints_but_not_play() {
    // ML is down on purpose: the guard must answer before any handler runs.
    let free = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = free.local_addr().unwrap().port();
    drop(free);
    let srv = start_server_with(&format!("http://127.0.0.1:{port}"), true, Some("owner-secret")).await;
    // what Cloudflare Tunnel adds to every visitor request
    let via_tunnel = |b: reqwest::RequestBuilder| b.header("cf-connecting-ip", "203.0.113.7");

    let h: Value = via_tunnel(srv.client.get(format!("{}/health", srv.base))).send().await.unwrap().json().await.unwrap();
    assert_eq!(h["public_mode"], true);
    // the owner on this machine (loopback, no proxy headers) keeps the full app
    let (s, h) = srv.get("/health").await;
    assert_eq!(s, 200);
    assert_eq!(h["public_mode"], false);

    let blocked = [
        ("/models/default", json!({"model_id": "x"})),
        ("/training/runs", json!({})),
        ("/training/runs/run-1/pause", json!({})),
        ("/training/runs/run-1/stop", json!({})),
        ("/training/human-jobs", json!({})),
        ("/arena/tournaments", json!({"participants": []})),
        ("/arena/tournaments/t1/cancel", json!({})),
    ];
    for (path, body) in blocked.iter() {
        let r = via_tunnel(srv.client.post(format!("{}{}", srv.base, path)).json(body)).send().await.unwrap();
        let s = r.status().as_u16();
        let e: Value = r.json().await.unwrap();
        assert_eq!((s, e["error"]["code"].as_str()), (403, Some("public_mode")), "{path}: {e}");
        // local requests reach the handler (which then reports the ML service down, etc.)
        let (s, e) = srv.post(path, body.clone()).await;
        assert_ne!((s, e["error"]["code"].as_str()), (403, Some("public_mode")), "local {path}: {e}");
    }

    // a visitor with the owner's token reaches the handler; a wrong token does not
    let r = via_tunnel(srv.client.post(format!("{}/training/runs", srv.base)))
        .header("x-admin-token", "owner-secret")
        .json(&json!({}))
        .send()
        .await
        .unwrap();
    assert_ne!(r.status().as_u16(), 403);
    let r = via_tunnel(srv.client.post(format!("{}/training/runs", srv.base)))
        .header("x-admin-token", "wrong")
        .json(&json!({}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 403);

    // reads and play stay open for visitors
    let r = via_tunnel(srv.client.get(format!("{}/arena/tournaments", srv.base))).send().await.unwrap();
    assert_eq!(r.status().as_u16(), 200);
    let p: Value = via_tunnel(srv.client.post(format!("{}/players", srv.base)).json(&json!({"name": "Dana"})))
        .send().await.unwrap().json().await.unwrap();
    let pid = p["id"].as_str().unwrap().to_string();
    let r = via_tunnel(srv.client.post(format!("{}/games", srv.base))
        .json(&json!({"mode": "human_vs_human", "player_id": pid})))
        .send().await.unwrap();
    assert_eq!(r.status().as_u16(), 201);
    let g: Value = r.json().await.unwrap();
    let gid = g["id"].as_str().unwrap().to_string();
    let r = via_tunnel(srv.client.post(format!("{}/games/{gid}/moves", srv.base)).json(&json!({"uci": "e2e4"})))
        .send().await.unwrap();
    assert_eq!(r.status().as_u16(), 200);
}
