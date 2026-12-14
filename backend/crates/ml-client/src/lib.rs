//! gRPC client for the Python ML service (`proto/chess/ml/v1/ml_service.proto`).
//!
//! All generated message types derive `serde::Serialize`/`Deserialize` with
//! `#[serde(default)]`, so they serialise to JSON verbatim (every scalar present, repeated
//! fields as arrays, maps as objects, unset message fields as `null`) and partial JSON bodies
//! deserialise with proto3 defaults.

use std::future::Future;
use std::time::Duration;

use thiserror::Error;
use tonic::transport::{Channel, Endpoint};

#[allow(clippy::all, clippy::pedantic)]
pub mod pb {
    tonic::include_proto!("chess.ml.v1");
}

pub use pb::*;
use pb::inference_service_client::InferenceServiceClient;
use pb::training_service_client::TrainingServiceClient;

/// Errors from the ML service.
#[derive(Debug, Clone, Error)]
pub enum MlError {
    /// Service unreachable, connection refused, or the call exceeded its deadline.
    #[error("ML service unavailable: {0}")]
    Unavailable(String),
    /// The service answered with a non-OK status.
    #[error("ML service error ({code:?}): {message}")]
    Status { code: tonic::Code, message: String },
}

impl MlError {
    pub fn is_unavailable(&self) -> bool {
        matches!(self, MlError::Unavailable(_))
    }

    pub fn code(&self) -> Option<tonic::Code> {
        match self {
            MlError::Status { code, .. } => Some(*code),
            MlError::Unavailable(_) => None,
        }
    }
}

impl From<tonic::Status> for MlError {
    fn from(s: tonic::Status) -> Self {
        match s.code() {
            tonic::Code::Unavailable | tonic::Code::DeadlineExceeded | tonic::Code::Cancelled => {
                MlError::Unavailable(s.message().to_string())
            }
            tonic::Code::Unknown if s.message().contains("transport") => {
                MlError::Unavailable(s.message().to_string())
            }
            code => MlError::Status {
                code,
                message: s.message().to_string(),
            },
        }
    }
}

/// Per-call deadlines.
#[derive(Debug, Clone, Copy)]
pub struct Timeouts {
    /// SelectMove / Evaluate (default 15 s).
    pub inference: Duration,
    /// EvaluateBatch (default 60 s, scales with batch size).
    pub batch: Duration,
    /// Training / registry calls (default 30 s).
    pub training: Duration,
    /// Health probe (default 2 s).
    pub health: Duration,
}

impl Default for Timeouts {
    fn default() -> Self {
        Timeouts {
            inference: Duration::from_secs(15),
            batch: Duration::from_secs(60),
            training: Duration::from_secs(30),
            health: Duration::from_secs(2),
        }
    }
}

/// Typed wrapper around the generated clients. Cheap to clone; connects lazily and
/// re-establishes the HTTP/2 connection automatically after failures.
#[derive(Clone)]
pub struct MlClient {
    url: String,
    inference: InferenceServiceClient<Channel>,
    training: TrainingServiceClient<Channel>,
    timeouts: Timeouts,
}

impl std::fmt::Debug for MlClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MlClient").field("url", &self.url).finish()
    }
}

const MAX_MESSAGE: usize = 64 * 1024 * 1024;

impl MlClient {
    /// Creates a lazily-connecting client for `url` (e.g. `http://127.0.0.1:50051`).
    pub fn new(url: &str) -> Result<MlClient, MlError> {
        MlClient::with_timeouts(url, Timeouts::default())
    }

    pub fn with_timeouts(url: &str, timeouts: Timeouts) -> Result<MlClient, MlError> {
        let endpoint = Endpoint::from_shared(url.to_string())
            .map_err(|e| MlError::Unavailable(format!("invalid ML_GRPC_URL '{url}': {e}")))?
            .connect_timeout(Duration::from_secs(2))
            .tcp_nodelay(true)
            .http2_keep_alive_interval(Duration::from_secs(30))
            .keep_alive_while_idle(true);
        let channel = endpoint.connect_lazy();
        Ok(MlClient {
            url: url.to_string(),
            inference: InferenceServiceClient::new(channel.clone())
                .max_decoding_message_size(MAX_MESSAGE)
                .max_encoding_message_size(MAX_MESSAGE),
            training: TrainingServiceClient::new(channel)
                .max_decoding_message_size(MAX_MESSAGE)
                .max_encoding_message_size(MAX_MESSAGE),
            timeouts,
        })
    }

    pub fn url(&self) -> &str {
        &self.url
    }

    pub fn timeouts(&self) -> Timeouts {
        self.timeouts
    }

    async fn call<T, F>(timeout: Duration, fut: F) -> Result<T, MlError>
    where
        F: Future<Output = Result<tonic::Response<T>, tonic::Status>>,
    {
        match tokio::time::timeout(timeout, fut).await {
            Ok(Ok(resp)) => Ok(resp.into_inner()),
            Ok(Err(status)) => Err(status.into()),
            Err(_) => Err(MlError::Unavailable(format!(
                "deadline of {} ms exceeded",
                timeout.as_millis()
            ))),
        }
    }

    fn req<T>(msg: T, timeout: Duration) -> tonic::Request<T> {
        let mut r = tonic::Request::new(msg);
        r.set_timeout(timeout);
        r
    }

    // ------------------------------------------------------------------ inference

    pub async fn select_move(&self, req: SelectMoveRequest) -> Result<SelectMoveResponse, MlError> {
        let t = self.timeouts.inference;
        let mut c = self.inference.clone();
        Self::call(t, c.select_move(Self::req(req, t))).await
    }

    pub async fn evaluate(&self, req: EvaluateRequest) -> Result<EvaluateResponse, MlError> {
        let t = self.timeouts.inference;
        let mut c = self.inference.clone();
        Self::call(t, c.evaluate(Self::req(req, t))).await
    }

    pub async fn evaluate_batch(
        &self,
        req: EvaluateBatchRequest,
    ) -> Result<EvaluateBatchResponse, MlError> {
        let t = self.timeouts.batch + Duration::from_millis(100 * req.requests.len() as u64);
        let mut c = self.inference.clone();
        Self::call(t, c.evaluate_batch(Self::req(req, t))).await
    }

    pub async fn list_models(&self) -> Result<ListModelsResponse, MlError> {
        let t = self.timeouts.training;
        let mut c = self.inference.clone();
        Self::call(t, c.list_models(Self::req(Empty {}, t))).await
    }

    pub async fn set_default_model(&self, model_id: &str) -> Result<ListModelsResponse, MlError> {
        let t = self.timeouts.training;
        let mut c = self.inference.clone();
        let msg = ModelRef {
            model_id: model_id.to_string(),
        };
        Self::call(t, c.set_default_model(Self::req(msg, t))).await
    }

    pub async fn opponent_catalog(&self) -> Result<OpponentCatalog, MlError> {
        let t = self.timeouts.training;
        let mut c = self.inference.clone();
        Self::call(t, c.get_opponent_catalog(Self::req(Empty {}, t))).await
    }

    pub async fn report_game_result(&self, report: GameResultReport) -> Result<SkillTier, MlError> {
        let t = self.timeouts.training;
        let mut c = self.inference.clone();
        Self::call(t, c.report_game_result(Self::req(report, t))).await
    }

    pub async fn health(&self) -> Result<HealthResponse, MlError> {
        let t = self.timeouts.health;
        let mut c = self.inference.clone();
        Self::call(t, c.health(Self::req(Empty {}, t))).await
    }

    // ------------------------------------------------------------------ training

    pub async fn default_evolution_config(&self) -> Result<EvolutionConfig, MlError> {
        let t = self.timeouts.training;
        let mut c = self.training.clone();
        Self::call(t, c.get_default_evolution_config(Self::req(Empty {}, t))).await
    }

    pub async fn start_evolution(&self, cfg: EvolutionConfig) -> Result<RunStatus, MlError> {
        let t = self.timeouts.training;
        let mut c = self.training.clone();
        Self::call(t, c.start_evolution(Self::req(cfg, t))).await
    }

    fn run_ref(run_id: &str) -> RunRef {
        RunRef {
            run_id: run_id.to_string(),
        }
    }

    pub async fn pause_run(&self, run_id: &str) -> Result<RunStatus, MlError> {
        let t = self.timeouts.training;
        let mut c = self.training.clone();
        Self::call(t, c.pause_run(Self::req(Self::run_ref(run_id), t))).await
    }

    pub async fn resume_run(&self, run_id: &str) -> Result<RunStatus, MlError> {
        let t = self.timeouts.training;
        let mut c = self.training.clone();
        Self::call(t, c.resume_run(Self::req(Self::run_ref(run_id), t))).await
    }

    pub async fn stop_run(&self, run_id: &str) -> Result<RunStatus, MlError> {
        let t = self.timeouts.training;
        let mut c = self.training.clone();
        Self::call(t, c.stop_run(Self::req(Self::run_ref(run_id), t))).await
    }

    pub async fn save_run(&self, run_id: &str) -> Result<RunStatus, MlError> {
        let t = self.timeouts.training;
        let mut c = self.training.clone();
        Self::call(t, c.save_run(Self::req(Self::run_ref(run_id), t))).await
    }

    pub async fn run_status(&self, run_id: &str) -> Result<RunStatus, MlError> {
        let t = self.timeouts.training;
        let mut c = self.training.clone();
        Self::call(t, c.get_run_status(Self::req(Self::run_ref(run_id), t))).await
    }

    pub async fn run_detail(&self, run_id: &str) -> Result<RunDetail, MlError> {
        let t = self.timeouts.training;
        let mut c = self.training.clone();
        Self::call(t, c.get_run_detail(Self::req(Self::run_ref(run_id), t))).await
    }

    pub async fn list_runs(&self) -> Result<ListRunsResponse, MlError> {
        let t = self.timeouts.training;
        let mut c = self.training.clone();
        Self::call(t, c.list_runs(Self::req(Empty {}, t))).await
    }

    pub async fn hardware_stats(&self) -> Result<HardwareStats, MlError> {
        let t = self.timeouts.training;
        let mut c = self.training.clone();
        Self::call(t, c.get_hardware_stats(Self::req(Empty {}, t))).await
    }

    pub async fn start_human_training(&self, cfg: HumanTrainingConfig) -> Result<JobStatus, MlError> {
        let t = self.timeouts.training;
        let mut c = self.training.clone();
        Self::call(t, c.start_human_training(Self::req(cfg, t))).await
    }

    pub async fn get_job(&self, job_id: &str) -> Result<JobStatus, MlError> {
        let t = self.timeouts.training;
        let mut c = self.training.clone();
        let msg = JobRef {
            job_id: job_id.to_string(),
        };
        Self::call(t, c.get_job(Self::req(msg, t))).await
    }

    pub async fn list_jobs(&self) -> Result<ListJobsResponse, MlError> {
        let t = self.timeouts.training;
        let mut c = self.training.clone();
        Self::call(t, c.list_jobs(Self::req(Empty {}, t))).await
    }

    /// Opens the server stream of run events. Only the stream *opening* has a deadline; the
    /// stream itself is long-lived. See [`RunEventStream`] for automatic reconnection.
    pub async fn stream_run_events(
        &self,
        run_id: &str,
    ) -> Result<tonic::Streaming<RunEvent>, MlError> {
        let t = self.timeouts.training;
        let mut c = self.training.clone();
        Self::call(t, c.stream_run_events(tonic::Request::new(Self::run_ref(run_id)))).await
    }

    /// A reconnecting run-event stream.
    pub fn run_event_stream(&self, run_id: &str) -> RunEventStream {
        RunEventStream {
            client: self.clone(),
            run_id: run_id.to_string(),
            inner: None,
            backoff: Duration::from_millis(500),
        }
    }
}

/// Streaming wrapper for `StreamRunEvents` that transparently re-opens the upstream stream
/// (with capped exponential backoff) when it fails or ends.
pub struct RunEventStream {
    client: MlClient,
    run_id: String,
    inner: Option<tonic::Streaming<RunEvent>>,
    backoff: Duration,
}

/// Item yielded by [`RunEventStream::next`].
#[derive(Debug)]
pub enum StreamItem {
    Event(Box<RunEvent>),
    /// Upstream was (re)connected; callers may want to resend a status snapshot.
    Connected,
    /// Upstream failed; the wrapper will retry after `retry_in`.
    Disconnected { error: MlError, retry_in: Duration },
}

impl RunEventStream {
    pub fn run_id(&self) -> &str {
        &self.run_id
    }

    /// Next item. Never returns `None`: the wrapper keeps reconnecting until dropped.
    pub async fn next(&mut self) -> StreamItem {
        const MAX_BACKOFF: Duration = Duration::from_secs(10);
        match self.inner.as_mut() {
            None => match self.client.stream_run_events(&self.run_id).await {
                Ok(s) => {
                    self.inner = Some(s);
                    self.backoff = Duration::from_millis(500);
                    StreamItem::Connected
                }
                Err(error) => {
                    let retry_in = self.backoff;
                    self.backoff = (self.backoff * 2).min(MAX_BACKOFF);
                    StreamItem::Disconnected { error, retry_in }
                }
            },
            Some(s) => match s.message().await {
                Ok(Some(ev)) => StreamItem::Event(Box::new(ev)),
                Ok(None) => {
                    self.inner = None;
                    let retry_in = self.backoff;
                    self.backoff = (self.backoff * 2).min(MAX_BACKOFF);
                    StreamItem::Disconnected {
                        error: MlError::Unavailable("upstream stream ended".into()),
                        retry_in,
                    }
                }
                Err(status) => {
                    self.inner = None;
                    let retry_in = self.backoff;
                    self.backoff = (self.backoff * 2).min(MAX_BACKOFF);
                    StreamItem::Disconnected {
                        error: status.into(),
                        retry_in,
                    }
                }
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proto_json_has_all_fields() {
        let s = RunStatus::default();
        let v = serde_json::to_value(&s).unwrap();
        assert_eq!(v["run_id"], "");
        assert_eq!(v["current_generation"], 0);
        assert!(v["config"].is_null());
        let job = JobStatus::default();
        let v = serde_json::to_value(&job).unwrap();
        assert!(v["metrics"].is_object());
        assert!(v["history"].is_array());
    }

    #[test]
    fn partial_json_deserialises() {
        let cfg: EvolutionConfig =
            serde_json::from_str(r#"{"run_name":"x","population_size":4,"fitness_weights":{"win_rate":1.0}}"#)
                .unwrap();
        assert_eq!(cfg.run_name, "x");
        assert_eq!(cfg.population_size, 4);
        assert_eq!(cfg.generations, 0);
        assert_eq!(cfg.fitness_weights.unwrap().win_rate, 1.0);
    }

    #[tokio::test]
    async fn unavailable_when_nothing_listens() {
        let c = MlClient::new("http://127.0.0.1:1").unwrap();
        let err = c.health().await.unwrap_err();
        assert!(err.is_unavailable(), "{err:?}");
    }
}
