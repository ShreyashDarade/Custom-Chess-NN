//! The single API error envelope: `{ "error": { "code", "message" } }`.

use axum::extract::rejection::{JsonRejection, QueryRejection};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use ml_client::MlError;
use serde_json::json;

#[derive(Debug, Clone)]
pub struct ApiError {
    pub status: StatusCode,
    pub code: &'static str,
    pub message: String,
}

pub type ApiResult<T> = Result<T, ApiError>;

impl ApiError {
    pub fn new(status: StatusCode, code: &'static str, message: impl Into<String>) -> ApiError {
        ApiError {
            status,
            code,
            message: message.into(),
        }
    }
    pub fn bad_request(m: impl Into<String>) -> ApiError {
        ApiError::new(StatusCode::BAD_REQUEST, "bad_request", m)
    }
    pub fn not_found(m: impl Into<String>) -> ApiError {
        ApiError::new(StatusCode::NOT_FOUND, "not_found", m)
    }
    pub fn illegal_move(m: impl Into<String>) -> ApiError {
        ApiError::new(StatusCode::UNPROCESSABLE_ENTITY, "illegal_move", m)
    }
    pub fn not_your_turn(m: impl Into<String>) -> ApiError {
        ApiError::new(StatusCode::CONFLICT, "not_your_turn", m)
    }
    pub fn game_over(m: impl Into<String>) -> ApiError {
        ApiError::new(StatusCode::CONFLICT, "game_over", m)
    }
    pub fn conflict(m: impl Into<String>) -> ApiError {
        ApiError::new(StatusCode::CONFLICT, "conflict", m)
    }
    pub fn ml_unavailable(m: impl Into<String>) -> ApiError {
        ApiError::new(StatusCode::BAD_GATEWAY, "ml_unavailable", m)
    }
    pub fn stockfish_unavailable(m: impl Into<String>) -> ApiError {
        ApiError::new(StatusCode::BAD_GATEWAY, "stockfish_unavailable", m)
    }
    pub fn internal(m: impl Into<String>) -> ApiError {
        ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "internal", m)
    }
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({}): {}", self.code, self.status, self.message)
    }
}

impl std::error::Error for ApiError {}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        if self.status.is_server_error() {
            tracing::warn!(code = self.code, message = %self.message, "request failed");
        }
        let body = json!({ "error": { "code": self.code, "message": self.message } });
        (self.status, axum::Json(body)).into_response()
    }
}

impl From<sqlx::Error> for ApiError {
    fn from(e: sqlx::Error) -> Self {
        tracing::error!(error = %e, "database error");
        ApiError::internal(format!("database error: {e}"))
    }
}

impl From<serde_json::Error> for ApiError {
    fn from(e: serde_json::Error) -> Self {
        ApiError::internal(format!("serialisation error: {e}"))
    }
}

impl From<MlError> for ApiError {
    fn from(e: MlError) -> Self {
        match &e {
            MlError::Unavailable(m) => ApiError::ml_unavailable(format!("ML service unavailable: {m}")),
            MlError::Status { code, message } => match code {
                tonic::Code::NotFound => ApiError::not_found(message.clone()),
                tonic::Code::InvalidArgument | tonic::Code::OutOfRange => {
                    ApiError::bad_request(message.clone())
                }
                tonic::Code::FailedPrecondition
                | tonic::Code::AlreadyExists
                | tonic::Code::Aborted => ApiError::conflict(message.clone()),
                tonic::Code::ResourceExhausted => ApiError::ml_unavailable(message.clone()),
                _ => ApiError::ml_unavailable(format!("ML service error: {message}")),
            },
        }
    }
}

impl From<JsonRejection> for ApiError {
    fn from(r: JsonRejection) -> Self {
        ApiError::bad_request(r.body_text())
    }
}

impl From<QueryRejection> for ApiError {
    fn from(r: QueryRejection) -> Self {
        ApiError::bad_request(r.body_text())
    }
}

impl From<chess_core::ChessError> for ApiError {
    fn from(e: chess_core::ChessError) -> Self {
        use chess_core::ChessError as E;
        match e {
            E::InvalidFen(m) => ApiError::bad_request(format!("invalid FEN: {m}")),
            E::InvalidMove(m) | E::IllegalMove(m) => {
                ApiError::illegal_move(format!("{m} is not legal in this position"))
            }
            E::GameOver => ApiError::game_over("the game is already over"),
            E::Pgn(m) => ApiError::bad_request(m),
        }
    }
}

/// JSON extractor whose rejections use the API error envelope.
#[derive(Debug, Clone, Copy, Default, axum::extract::FromRequest)]
#[from_request(via(axum::Json), rejection(ApiError))]
pub struct ApiJson<T>(pub T);

/// Query extractor whose rejections use the API error envelope.
#[derive(Debug, Clone, Copy, Default, axum::extract::FromRequestParts)]
#[from_request(via(axum::extract::Query), rejection(ApiError))]
pub struct ApiQuery<T>(pub T);

/// Parses an optional JSON body (empty body → `T::default()`).
pub fn optional_json<T: serde::de::DeserializeOwned + Default>(body: &[u8]) -> ApiResult<T> {
    if body.iter().all(|b| b.is_ascii_whitespace()) {
        return Ok(T::default());
    }
    serde_json::from_slice(body).map_err(|e| ApiError::bad_request(format!("invalid JSON body: {e}")))
}
