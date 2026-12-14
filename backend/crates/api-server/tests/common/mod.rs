//! Test harness: in-process mock ML gRPC server + chess-server on random ports.

#![allow(dead_code)]

use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use api_server::{App, AppState, Config};
use chess_core::Game;
use futures_util::Stream;
use ml_client::inference_service_server::{InferenceService, InferenceServiceServer};
use ml_client::training_service_server::{TrainingService, TrainingServiceServer};
use ml_client::*;
use rand::RngExt;
use serde_json::Value;
use tonic::{Request, Response, Status};

pub fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .canonicalize()
        .unwrap()
}

// ------------------------------------------------------------------ mock inference

#[derive(Default, Clone)]
pub struct MockInference {
    pub reports: Arc<AtomicUsize>,
    pub select_calls: Arc<AtomicUsize>,
}

fn wdl() -> WdlEval {
    WdlEval { win: 0.4, draw: 0.2, loss: 0.4, expected_score: 0.5 }
}

fn legal(fen: &str) -> Result<(Game, Vec<String>), Status> {
    let g = Game::from_fen(fen).map_err(|e| Status::invalid_argument(e.to_string()))?;
    let moves = g.legal_moves_uci();
    if moves.is_empty() {
        return Err(Status::invalid_argument("no legal moves"));
    }
    Ok((g, moves))
}

fn san_of(g: &Game, uci: &str) -> String {
    let mut c = g.clone();
    c.play_uci(uci).map(|m| m.san).unwrap_or_default()
}

fn tier(id: &str, label: &str, elo: i32) -> SkillTier {
    SkillTier {
        id: id.into(),
        label: label.into(),
        elo_min: elo - 200,
        elo_max: elo + 200,
        default_elo: elo,
        calibrated_elo: 0.0,
        calibrated_elo_ci: 0.0,
        calibration_games: 0,
        search_simulations: 0,
        temperature: 1.0,
        conditioning_elo: elo,
    }
}

fn evaluate_one(req: &EvaluateRequest) -> Result<EvaluateResponse, Status> {
    let (g, moves) = legal(&req.fen)?;
    let k = if req.top_k == 0 { 5 } else { req.top_k as usize };
    let p = 1.0 / moves.len() as f32;
    Ok(EvaluateResponse {
        top_moves: moves
            .iter()
            .take(k)
            .map(|m| MoveCandidate {
                uci: m.clone(),
                san: san_of(&g, m),
                probability: p,
                prior: p,
                q_value: 0.0,
                visits: 0,
            })
            .collect(),
        eval: Some(wdl()),
        scored_moves: req
            .score_moves
            .iter()
            .map(|m| ScoredMove {
                uci: m.clone(),
                san: san_of(&g, m),
                probability: 0.25,
                rank: 2,
            })
            .collect(),
        predicted_elo: 1500.0,
        model_id: "mock-model".into(),
        inference_ms: 1.0,
    })
}

#[tonic::async_trait]
impl InferenceService for MockInference {
    async fn select_move(&self, r: Request<SelectMoveRequest>) -> Result<Response<SelectMoveResponse>, Status> {
        self.select_calls.fetch_add(1, Ordering::SeqCst);
        let req = r.into_inner();
        let (g, moves) = legal(&req.fen)?;
        let uci = moves[rand::rng().random_range(0..moves.len())].clone();
        let san = san_of(&g, &uci);
        Ok(Response::new(SelectMoveResponse {
            candidates: vec![MoveCandidate {
                uci: uci.clone(),
                san: san.clone(),
                probability: 0.6,
                prior: 0.5,
                q_value: 0.0,
                visits: 0,
            }],
            uci,
            san,
            eval: Some(wdl()),
            think_time_ms: 100,
            model_id: "mock-model".into(),
            decision_source: "policy".into(),
            inference_ms: 2.5,
        }))
    }

    async fn evaluate(&self, r: Request<EvaluateRequest>) -> Result<Response<EvaluateResponse>, Status> {
        Ok(Response::new(evaluate_one(&r.into_inner())?))
    }

    async fn evaluate_batch(
        &self,
        r: Request<EvaluateBatchRequest>,
    ) -> Result<Response<EvaluateBatchResponse>, Status> {
        let responses = r
            .into_inner()
            .requests
            .iter()
            .map(evaluate_one)
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Response::new(EvaluateBatchResponse { responses }))
    }

    async fn list_models(&self, _r: Request<Empty>) -> Result<Response<ListModelsResponse>, Status> {
        Ok(Response::new(models()))
    }

    async fn set_default_model(&self, r: Request<ModelRef>) -> Result<Response<ListModelsResponse>, Status> {
        let id = r.into_inner().model_id;
        if id != "mock-model" {
            return Err(Status::not_found(format!("model {id} not found")));
        }
        Ok(Response::new(models()))
    }

    async fn get_opponent_catalog(&self, _r: Request<Empty>) -> Result<Response<OpponentCatalog>, Status> {
        Ok(Response::new(OpponentCatalog {
            tiers: vec![
                tier("beginner", "Beginner", 600),
                tier("casual", "Casual", 1000),
                tier("intermediate", "Intermediate", 1400),
                tier("advanced", "Advanced", 1800),
                tier("expert", "Expert", 2100),
                tier("master", "Master", 2400),
            ],
            personalities: vec![
                Personality {
                    id: "balanced_tournament".into(),
                    label: "Balanced".into(),
                    description: "".into(),
                },
                Personality {
                    id: "aggressive_attacker".into(),
                    label: "Aggressive Attacker".into(),
                    description: "".into(),
                },
            ],
        }))
    }

    async fn report_game_result(&self, r: Request<GameResultReport>) -> Result<Response<SkillTier>, Status> {
        self.reports.fetch_add(1, Ordering::SeqCst);
        let rep = r.into_inner();
        Ok(Response::new(tier(&rep.profile_id, "Reported", 1000)))
    }

    async fn health(&self, _r: Request<Empty>) -> Result<Response<HealthResponse>, Status> {
        Ok(Response::new(HealthResponse {
            status: "ok".into(),
            device: "cpu".into(),
            default_model_id: "mock-model".into(),
            stockfish_available: false,
            version: "test".into(),
        }))
    }
}

fn models() -> ListModelsResponse {
    ListModelsResponse {
        models: vec![ModelInfo {
            model_id: "mock-model".into(),
            display_name: "Mock".into(),
            architecture: "resnet".into(),
            parameters: 650_000,
            source: "human_supervised".into(),
            is_default: true,
            ..Default::default()
        }],
        default_model_id: "mock-model".into(),
    }
}

// ------------------------------------------------------------------ mock training

#[derive(Default, Clone)]
pub struct MockTraining;

fn default_config() -> EvolutionConfig {
    EvolutionConfig {
        run_name: "default".into(),
        population_size: 8,
        generations: 30,
        tournament_games: 224,
        elite_count: 2,
        mutation_strength: 0.5,
        device: "auto".into(),
        fitness_weights: Some(FitnessWeights {
            tournament_elo: 1.0,
            benchmark_score: 2.0,
            win_rate: 0.5,
            ..Default::default()
        }),
        gating_games: 40,
        ..Default::default()
    }
}

fn status(run_id: &str, state: &str, cfg: Option<EvolutionConfig>) -> RunStatus {
    RunStatus {
        run_id: run_id.into(),
        name: "test run".into(),
        state: state.into(),
        current_generation: 1,
        total_generations: 30,
        phase: "selfplay".into(),
        phase_progress: 0.25,
        config: cfg.or_else(|| Some(default_config())),
        ..Default::default()
    }
}

type EventStream = Pin<Box<dyn Stream<Item = Result<RunEvent, Status>> + Send>>;

#[tonic::async_trait]
impl TrainingService for MockTraining {
    async fn get_default_evolution_config(&self, _r: Request<Empty>) -> Result<Response<EvolutionConfig>, Status> {
        Ok(Response::new(default_config()))
    }
    async fn start_evolution(&self, r: Request<EvolutionConfig>) -> Result<Response<RunStatus>, Status> {
        Ok(Response::new(status("run-1", "running", Some(r.into_inner()))))
    }
    async fn pause_run(&self, r: Request<RunRef>) -> Result<Response<RunStatus>, Status> {
        Ok(Response::new(status(&r.into_inner().run_id, "paused", None)))
    }
    async fn resume_run(&self, r: Request<RunRef>) -> Result<Response<RunStatus>, Status> {
        Ok(Response::new(status(&r.into_inner().run_id, "running", None)))
    }
    async fn stop_run(&self, r: Request<RunRef>) -> Result<Response<RunStatus>, Status> {
        Ok(Response::new(status(&r.into_inner().run_id, "stopping", None)))
    }
    async fn save_run(&self, r: Request<RunRef>) -> Result<Response<RunStatus>, Status> {
        Ok(Response::new(status(&r.into_inner().run_id, "running", None)))
    }
    async fn get_run_status(&self, r: Request<RunRef>) -> Result<Response<RunStatus>, Status> {
        let id = r.into_inner().run_id;
        if id != "run-1" {
            return Err(Status::not_found("unknown run"));
        }
        Ok(Response::new(status(&id, "running", None)))
    }
    async fn get_run_detail(&self, r: Request<RunRef>) -> Result<Response<RunDetail>, Status> {
        let id = r.into_inner().run_id;
        if id != "run-1" {
            return Err(Status::not_found("unknown run"));
        }
        Ok(Response::new(RunDetail {
            status: Some(status(&id, "running", None)),
            members: vec![MemberSummary {
                member_id: "m1".into(),
                origin: "seed".into(),
                alive: true,
                hyperparams: Some(Hyperparams { learning_rate: 1e-3, ..Default::default() }),
                ..Default::default()
            }],
            champion_history: vec!["m1".into()],
            ..Default::default()
        }))
    }
    async fn list_runs(&self, _r: Request<Empty>) -> Result<Response<ListRunsResponse>, Status> {
        Ok(Response::new(ListRunsResponse { runs: vec![status("run-1", "running", None)] }))
    }

    type StreamRunEventsStream = EventStream;

    async fn stream_run_events(&self, r: Request<RunRef>) -> Result<Response<Self::StreamRunEventsStream>, Status> {
        let id = r.into_inner().run_id;
        let events: Vec<Result<RunEvent, Status>> = (0..3)
            .map(|i| {
                Ok(RunEvent {
                    run_id: id.clone(),
                    kind: if i == 2 { "generation_complete".into() } else { "log".into() },
                    ts_ms: i,
                    message: format!("event {i}"),
                    generation: (i == 2).then(|| GenerationSummary { generation: 1, ..Default::default() }),
                    ..Default::default()
                })
            })
            .collect();
        let stream = futures_util::stream::iter(events);
        Ok(Response::new(Box::pin(stream)))
    }
    async fn get_hardware_stats(&self, _r: Request<Empty>) -> Result<Response<HardwareStats>, Status> {
        Ok(Response::new(HardwareStats { device: "cpu".into(), cpu_count: 12, ..Default::default() }))
    }
    async fn start_human_training(&self, r: Request<HumanTrainingConfig>) -> Result<Response<JobStatus>, Status> {
        let cfg = r.into_inner();
        Ok(Response::new(JobStatus {
            job_id: "job-1".into(),
            kind: "human_training".into(),
            state: "pending".into(),
            message: cfg.architecture,
            ..Default::default()
        }))
    }
    async fn get_job(&self, r: Request<JobRef>) -> Result<Response<JobStatus>, Status> {
        Ok(Response::new(JobStatus {
            job_id: r.into_inner().job_id,
            state: "running".into(),
            metrics: [("loss".to_string(), 1.5)].into_iter().collect(),
            ..Default::default()
        }))
    }
    async fn list_jobs(&self, _r: Request<Empty>) -> Result<Response<ListJobsResponse>, Status> {
        Ok(Response::new(ListJobsResponse { jobs: vec![] }))
    }
}

/// Starts the mock ML gRPC server; returns its URL.
pub async fn start_mock_ml(inference: MockInference) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let incoming = tokio_stream::wrappers::TcpListenerStream::new(listener);
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(InferenceServiceServer::new(inference))
            .add_service(TrainingServiceServer::new(MockTraining))
            .serve_with_incoming(incoming)
            .await
            .unwrap();
    });
    format!("http://{addr}")
}

// ------------------------------------------------------------------ chess-server

pub struct TestServer {
    pub base: String,
    pub ws: String,
    pub app: AppState,
    pub client: reqwest::Client,
    _tmp: tempfile::TempDir,
}

pub async fn start_server(ml_url: &str) -> TestServer {
    start_server_with(ml_url, false, None).await
}

pub async fn start_server_with(ml_url: &str, public_mode: bool, admin_token: Option<&str>) -> TestServer {
    api_server::init_tracing(false);
    let tmp = tempfile::tempdir().unwrap();
    let root = repo_root();
    let config = Config {
        bind_addr: "127.0.0.1:0".into(),
        database_url: api_server::config::sqlite_url(&tmp.path().join("test.db")),
        ml_grpc_url: ml_url.to_string(),
        stockfish_path: stockfish_uci::detect_path(Some(&root)),
        stockfish_pool_size: 2,
        web_dist_dir: tmp.path().join("dist"),
        data_dir: root.join("data"),
        repo_root: Some(root),
        json_logs: false,
        ai_delay_scale: 1.0,
        public_mode,
        admin_token: admin_token.map(str::to_string),
    };
    let app = App::build(config).await.unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let a = app.clone();
    tokio::spawn(async move {
        api_server::serve(a, listener, std::future::pending()).await.unwrap();
    });
    TestServer {
        base: format!("http://{addr}/api"),
        ws: format!("ws://{addr}/api/ws"),
        app,
        client: reqwest::Client::builder()
            .timeout(Duration::from_secs(120))
            .build()
            .unwrap(),
        _tmp: tmp,
    }
}

impl TestServer {
    pub async fn get(&self, path: &str) -> (u16, Value) {
        let r = self.client.get(format!("{}{}", self.base, path)).send().await.unwrap();
        let s = r.status().as_u16();
        let text = r.text().await.unwrap();
        (s, serde_json::from_str(&text).unwrap_or(Value::String(text)))
    }

    pub async fn post(&self, path: &str, body: Value) -> (u16, Value) {
        let r = self
            .client
            .post(format!("{}{}", self.base, path))
            .json(&body)
            .send()
            .await
            .unwrap();
        let s = r.status().as_u16();
        let text = r.text().await.unwrap();
        (s, serde_json::from_str(&text).unwrap_or(Value::String(text)))
    }

    pub async fn post_empty(&self, path: &str) -> (u16, Value) {
        let r = self.client.post(format!("{}{}", self.base, path)).send().await.unwrap();
        let s = r.status().as_u16();
        let text = r.text().await.unwrap();
        (s, serde_json::from_str(&text).unwrap_or(Value::String(text)))
    }
}
