use axum::Json;
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::response::Response;
use serde::Serialize;
use std::fmt;

pub type AppResult<T> = Result<T, AppError>;

/// Why one attempt against an upstream endpoint failed. The leaf upstream
/// client and the stream wrappers around it assign the kind; the failover and
/// routing layers read it to decide whether another provider may be tried and
/// what to record against the provider that failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UpstreamFailure {
    /// The connection could not be established: refused, DNS failure, TLS
    /// failure, or connect timeout. Also carried by the error returned without
    /// dialing while an endpoint is marked unreachable.
    Unreachable,
    /// The connection was established but broke before response headers
    /// arrived.
    Transport,
    /// No response headers arrived within the request timeout.
    HeaderTimeout,
    /// The upstream answered with a non-2xx status.
    Status(StatusCode),
    /// A 2xx stream carried an error frame or a malformed chunk, exceeded the
    /// frame cap, or broke before completing.
    StreamError,
    /// A 2xx stream carried an error frame that rejects the request itself.
    StreamRequestRejected,
    /// A 2xx stream produced no chunk within the request timeout.
    StreamTimeout,
    /// A context-window overflow that persisted after the leaf's
    /// shrink-and-retry. Another provider would overflow the same way, so the
    /// error is surfaced without trying one.
    ContextOverflow,
}

impl UpstreamFailure {
    /// Short name of the failure kind, as the debug UI shows it.
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Unreachable => "unreachable",
            Self::Transport => "transport",
            Self::HeaderTimeout => "header_timeout",
            Self::Status(_) => "status",
            Self::StreamError => "stream_error",
            Self::StreamRequestRejected => "stream_request_rejected",
            Self::StreamTimeout => "stream_timeout",
            Self::ContextOverflow => "context_overflow",
        }
    }

    /// The upstream rejected the request itself. The provider is healthy and an
    /// identical request would be rejected again.
    pub(crate) fn is_request_shaped(self) -> bool {
        match self {
            Self::Status(status) => matches!(status.as_u16(), 400 | 413 | 415 | 422),
            Self::StreamRequestRejected => true,
            _ => false,
        }
    }

    /// Counts toward the consecutive-failure backoff of a fallback-chain or
    /// load-balance-group member.
    pub(crate) fn counts_against_member(self) -> bool {
        !self.is_request_shaped() && self != Self::ContextOverflow
    }

    /// A load-balance group may retry the request on another member when the
    /// reserved member fails this way before the first chunk.
    pub(crate) fn retries_group_sibling(self) -> bool {
        match self {
            Self::Unreachable | Self::Transport | Self::HeaderTimeout => true,
            Self::Status(status) => {
                status.is_server_error() || status == StatusCode::TOO_MANY_REQUESTS
            }
            _ => false,
        }
    }
}

#[derive(Debug)]
pub struct AppError {
    pub status: StatusCode,
    pub message: String,
    pub client_message: String,
    /// Optional structured error code carried on the canonical Responses
    /// `response.failed` event (its `error.code`). `None` renders as the
    /// `"gateway_error"` default; a constructor like
    /// [`AppError::unknown_tool_repair_exhausted`] sets a specific machine code
    /// (e.g. `"invalid_tool_call"`) so a terminal failure is a structured event,
    /// not a raw message. The Responses converter renders it as `error.code`, and
    /// the Chat converter renders it as the OpenAI error object's `code` field;
    /// the Anthropic error shape has no `code` slot (it carries an error `type`),
    /// so there the `client_message` stays informative on its own.
    pub code: Option<String>,
    /// How the upstream attempt that produced this error failed. `None` for
    /// errors that did not come from an upstream attempt.
    upstream_failure: Option<UpstreamFailure>,
}

impl AppError {
    pub fn bad_request(message: impl Into<String>) -> Self {
        let msg = message.into();
        Self {
            status: StatusCode::BAD_REQUEST,
            client_message: msg.clone(),
            message: msg,
            code: None,
            upstream_failure: None,
        }
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        let msg = message.into();
        Self {
            status: StatusCode::NOT_FOUND,
            client_message: msg.clone(),
            message: msg,
            code: None,
            upstream_failure: None,
        }
    }

    pub fn conflict(message: impl Into<String>) -> Self {
        let msg = message.into();
        Self {
            status: StatusCode::CONFLICT,
            client_message: msg.clone(),
            message: msg,
            code: None,
            upstream_failure: None,
        }
    }

    pub fn upstream(message: impl Into<String>) -> Self {
        let msg = message.into();
        Self {
            status: StatusCode::BAD_GATEWAY,
            client_message: msg.clone(),
            message: msg,
            code: None,
            upstream_failure: None,
        }
    }

    /// The upstream model returned a tool call whose name was not in the
    /// offered tool set and could not self-correct within the bounded in-gateway
    /// repair ceiling. Surfaces as a structured terminal `response.failed`
    /// (code `invalid_tool_call`) — not a raw mid-stream `?` abort — so all three
    /// inbound converters render a clean terminal frame. The client message is
    /// deliberately generic (it does not echo the hallucinated tool name; the
    /// operator gets that via the `tracing::warn!` + monitor phase).
    pub fn unknown_tool_repair_exhausted() -> Self {
        Self::upstream(
            "the model requested a tool that is not available and could not recover; \
             the request was ended without completing the tool call",
        )
        .with_code("invalid_tool_call")
    }

    /// Attach a structured [`code`](Self::code) for the canonical `response.failed`
    /// event. Builder form so a constructor can tag a specific machine code
    /// without widening every call site.
    pub fn with_code(mut self, code: impl Into<String>) -> Self {
        self.code = Some(code.into());
        self
    }

    /// Replace the text clients receive, keeping `message` for the server log.
    pub(crate) fn with_client_message(mut self, client_message: impl Into<String>) -> Self {
        self.client_message = client_message.into();
        self
    }

    /// A 502 for a failed upstream attempt, tagged with how the attempt failed.
    pub(crate) fn upstream_failure(message: impl Into<String>, failure: UpstreamFailure) -> Self {
        Self {
            upstream_failure: Some(failure),
            ..Self::upstream(message)
        }
    }

    pub fn internal(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: message.into(),
            client_message: "internal server error".to_string(),
            code: None,
            upstream_failure: None,
        }
    }

    pub fn cancelled() -> Self {
        Self {
            status: StatusCode::from_u16(499).expect("valid status code"),
            message: "client disconnected".to_string(),
            client_message: "client disconnected".to_string(),
            code: None,
            upstream_failure: None,
        }
    }

    pub fn status_code(&self) -> StatusCode {
        self.status
    }

    /// How the upstream attempt that produced this error failed, if it came from
    /// one.
    pub(crate) fn upstream_failure_kind(&self) -> Option<UpstreamFailure> {
        self.upstream_failure
    }
}

impl fmt::Display for AppError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for AppError {}

#[derive(Debug, Serialize)]
struct ErrorBody<'a> {
    error: ErrorPayload<'a>,
}

#[derive(Debug, Serialize)]
struct ErrorPayload<'a> {
    message: &'a str,
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        tracing::error!(status = %self.status, detail = %self.message, "request error");
        let status = self.status_code();
        let body = ErrorBody {
            error: ErrorPayload {
                message: &self.client_message,
            },
        };
        (status, Json(body)).into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use http_body_util::BodyExt;

    async fn response_body_string(error: AppError) -> String {
        let response = error.into_response();
        let body = response.into_body();
        let bytes = body.collect().await.unwrap().to_bytes();
        String::from_utf8(bytes.to_vec()).unwrap()
    }

    #[tokio::test]
    async fn test_internal_error_hides_detail() {
        let body = response_body_string(AppError::internal("secret detail")).await;
        assert!(body.contains("internal server error"));
        assert!(!body.contains("secret detail"));
    }

    #[tokio::test]
    async fn test_bad_request_shows_detail() {
        let body = response_body_string(AppError::bad_request("invalid field X")).await;
        assert!(body.contains("invalid field X"));
    }

    #[tokio::test]
    async fn test_upstream_error_shows_detail() {
        let body = response_body_string(AppError::upstream("provider returned 500: oops")).await;
        assert!(body.contains("provider returned 500: oops"));
    }

    #[tokio::test]
    async fn with_client_message_keeps_the_log_detail_out_of_the_response() {
        let error = AppError::upstream("request to http://10.0.0.5:8000/v1 failed")
            .with_client_message("upstream \"primary\" failed");
        assert_eq!(
            error.to_string(),
            "request to http://10.0.0.5:8000/v1 failed"
        );
        let body = response_body_string(error).await;
        assert!(body.contains("upstream \\\"primary\\\" failed"), "{body}");
        assert!(!body.contains("10.0.0.5"), "{body}");
    }

    #[test]
    fn generic_constructors_carry_no_upstream_failure() {
        let cases = [
            AppError::bad_request("x"),
            AppError::conflict("x"),
            AppError::upstream("x"),
            AppError::internal("x"),
            AppError::cancelled(),
        ];
        for error in cases {
            assert_eq!(
                error.upstream_failure_kind(),
                None,
                "status {}",
                error.status
            );
        }
    }

    #[test]
    fn unknown_tool_repair_exhausted_carries_structured_code() {
        // The bounded-repair terminal is a 502 upstream error tagged with a
        // structured `invalid_tool_call` code (rendered on the canonical
        // `response.failed`). It does not come from an upstream attempt, so it
        // carries no failure kind.
        let error = AppError::unknown_tool_repair_exhausted();
        assert_eq!(error.status, StatusCode::BAD_GATEWAY);
        assert_eq!(error.code.as_deref(), Some("invalid_tool_call"));
        assert_eq!(error.upstream_failure_kind(), None);
        assert!(!error.client_message.is_empty());
    }

    #[test]
    fn with_code_sets_structured_code_and_generic_constructors_have_none() {
        assert_eq!(AppError::upstream("x").code, None);
        assert_eq!(
            AppError::upstream("x").with_code("my_code").code.as_deref(),
            Some("my_code")
        );
    }

    #[test]
    fn upstream_failure_keeps_the_kind_and_the_502_status() {
        let error = AppError::upstream_failure("overflow", UpstreamFailure::ContextOverflow);
        assert_eq!(
            error.upstream_failure_kind(),
            Some(UpstreamFailure::ContextOverflow)
        );
        assert_eq!(error.status, StatusCode::BAD_GATEWAY);
        assert_eq!(error.client_message, "overflow");
    }

    #[test]
    fn only_400_413_415_422_and_stream_rejections_are_request_shaped() {
        for code in 100u16..600 {
            let Ok(status) = StatusCode::from_u16(code) else {
                continue;
            };
            assert_eq!(
                UpstreamFailure::Status(status).is_request_shaped(),
                matches!(code, 400 | 413 | 415 | 422),
                "status {code}"
            );
        }
        assert!(UpstreamFailure::StreamRequestRejected.is_request_shaped());
        for failure in [
            UpstreamFailure::Unreachable,
            UpstreamFailure::Transport,
            UpstreamFailure::HeaderTimeout,
            UpstreamFailure::StreamError,
            UpstreamFailure::StreamTimeout,
            UpstreamFailure::ContextOverflow,
        ] {
            assert!(!failure.is_request_shaped(), "{failure:?}");
        }
    }

    #[test]
    fn member_counting_excludes_request_shaped_and_context_overflow() {
        for failure in [
            UpstreamFailure::Unreachable,
            UpstreamFailure::Transport,
            UpstreamFailure::HeaderTimeout,
            UpstreamFailure::Status(StatusCode::INTERNAL_SERVER_ERROR),
            UpstreamFailure::Status(StatusCode::TOO_MANY_REQUESTS),
            UpstreamFailure::Status(StatusCode::UNAUTHORIZED),
            UpstreamFailure::StreamError,
            UpstreamFailure::StreamTimeout,
        ] {
            assert!(failure.counts_against_member(), "{failure:?}");
        }
        for failure in [
            UpstreamFailure::Status(StatusCode::BAD_REQUEST),
            UpstreamFailure::Status(StatusCode::UNPROCESSABLE_ENTITY),
            UpstreamFailure::StreamRequestRejected,
            UpstreamFailure::ContextOverflow,
        ] {
            assert!(!failure.counts_against_member(), "{failure:?}");
        }
    }

    #[test]
    fn sibling_retry_covers_dial_header_timeout_5xx_and_429_only() {
        for failure in [
            UpstreamFailure::Unreachable,
            UpstreamFailure::Transport,
            UpstreamFailure::HeaderTimeout,
            UpstreamFailure::Status(StatusCode::SERVICE_UNAVAILABLE),
            UpstreamFailure::Status(StatusCode::TOO_MANY_REQUESTS),
        ] {
            assert!(failure.retries_group_sibling(), "{failure:?}");
        }
        for failure in [
            UpstreamFailure::Status(StatusCode::BAD_REQUEST),
            UpstreamFailure::Status(StatusCode::UNAUTHORIZED),
            UpstreamFailure::Status(StatusCode::NOT_FOUND),
            UpstreamFailure::StreamError,
            UpstreamFailure::StreamRequestRejected,
            UpstreamFailure::StreamTimeout,
            UpstreamFailure::ContextOverflow,
        ] {
            assert!(!failure.retries_group_sibling(), "{failure:?}");
        }
    }
}
