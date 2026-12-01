//! SSE transport keep-alive on the three streaming routes.
//!
//! Every streaming response (`/v1/messages`, `/v1/chat/completions`,
//! `/v1/responses`) is built with axum's `KeepAlive::new()`, which emits a
//! `:` comment frame after each idle interval (15 seconds by default), and
//! carries `Connection: keep-alive` and `X-Accel-Buffering: no`.
//!
//! The ping test serves each route from an upstream that never yields a chunk,
//! advances the paused clock past the interval and reads the response body
//! until the comment frame appears. Assertions are on the frame sequence, not
//! on wall-clock time.

mod common;

use common::MockSearch;
use common::MockUpstream;
use common::PendingChunkUpstream;
use common::base_request;
use common::gateway;
use common::test_gateway;
use common::text_response;
use common::user_message;
use llmconduit::models::responses::ResponsesRequest;
use pretty_assertions::assert_eq;

use axum::body::Body;
use axum::http::Request;
use futures::StreamExt;
use llmconduit::engine::Gateway;
use llmconduit::monitor::MonitorHub;
use llmconduit::upstream::UpstreamClient;
use serde_json::json;
use std::sync::Arc;
use std::time::Duration;
use tower::ServiceExt;

/// A gateway over any upstream client, with the debug hub disabled.
fn gateway_with_upstream<U: UpstreamClient + 'static>(upstream: U) -> Arc<Gateway> {
    gateway()
        .monitor(MonitorHub::disabled())
        .build_with_client(Arc::new(upstream))
}

/// A streaming route. Each one is built with
/// `.keep_alive(axum::response::sse::KeepAlive::new())` in its own `http.rs`
/// function: `stream_anthropic_response`, `stream_chat_completions_response`
/// or `stream_responses_response`.
struct IngressRoute {
    /// The name used in assertion messages.
    name: &'static str,
    /// The route's path.
    uri: &'static str,
    /// The `http.rs` function that builds this route's streaming response.
    builder: &'static str,
}

fn streaming_routes() -> [IngressRoute; 3] {
    [
        IngressRoute {
            name: "anthropic /v1/messages",
            uri: "/v1/messages",
            builder: "http.rs::stream_anthropic_response",
        },
        IngressRoute {
            name: "chat /v1/chat/completions",
            uri: "/v1/chat/completions",
            builder: "http.rs::stream_chat_completions_response",
        },
        IngressRoute {
            name: "responses /v1/responses",
            uri: "/v1/responses",
            builder: "http.rs::stream_responses_response",
        },
    ]
}

/// A minimal streaming request body for the route at `uri`. Each one reaches
/// the engine and stalls on the pending upstream, so the response goes idle.
fn streaming_body(uri: &str) -> serde_json::Value {
    match uri {
        "/v1/messages" => json!({
            "model": "glm-5.1",
            "max_tokens": 1024,
            "stream": true,
            "messages": [{ "role": "user", "content": "hi" }]
        }),
        "/v1/chat/completions" => json!({
            "model": "glm-5.1",
            "stream": true,
            "messages": [{ "role": "user", "content": "hi" }]
        }),
        "/v1/responses" => json!({
            "model": "glm-5.1",
            "stream": true,
            "input": "hi"
        }),
        other => panic!("no streaming body defined for {other}"),
    }
}

/// Serve one route from an upstream that never yields a chunk and assert that
/// axum's keep-alive timer emits a `:` comment frame once the idle interval
/// has elapsed. The clock is paused, so the test takes no wall-clock time.
///
/// The clock is advanced past the 15-second interval before any frame is
/// read, so the timer has already expired. Frames are then read until the
/// comment appears: first the events the engine sends before the upstream
/// answers, then the ping.
///
/// Each read is bounded by a timeout on the paused clock. Without
/// `.keep_alive(...)` the body stays pending on the upstream, the timeout
/// fires, and the test fails naming the route instead of hanging. The frame
/// budget bounds a stream that keeps emitting frames other than the ping.
async fn assert_idle_stream_emits_keepalive_ping(route: &IngressRoute) {
    let app =
        llmconduit::build_app_from_gateway(gateway_with_upstream(PendingChunkUpstream::new()));

    let body = streaming_body(route.uri);
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(route.uri)
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_string(&body).expect("serialize")))
                .expect("request"),
        )
        .await
        .expect("response");
    assert_eq!(
        response.status().as_u16(),
        200,
        "{} streaming request must start a 200 SSE response",
        route.name
    );

    let mut body = response.into_body().into_data_stream();

    // Expire the keep-alive interval before reading. `KeepAlive::new()` started
    // its timer when the response was built, so the ping is due as soon as the
    // inner stream is idle.
    tokio::time::advance(Duration::from_secs(16)).await;

    // Each read is bounded by a timeout on the paused clock, which elapses only
    // when no frame is forthcoming.
    const READ_TIMEOUT: Duration = Duration::from_secs(60);
    // The engine sends a handful of frames before the upstream answers, so the
    // ping arrives well within this budget.
    const KEEPALIVE_FRAME_BUDGET: usize = 64;
    let mut saw_keepalive = false;
    for _ in 0..KEEPALIVE_FRAME_BUDGET {
        let read = tokio::time::timeout(READ_TIMEOUT, body.next()).await;
        let frame = read.unwrap_or_else(|_| {
            panic!(
                "{}: idle SSE body produced NO keep-alive ping before the read timed out — \
                 `.keep_alive(...)` appears removed from {} (deterministic timeout, not a hang)",
                route.name, route.builder
            )
        });
        match frame {
            Some(Ok(bytes)) => {
                if bytes.starts_with(b":") {
                    saw_keepalive = true;
                    break;
                }
                // A frame the engine sent before the upstream answered. Keep reading.
            }
            Some(Err(err)) => panic!("{}: stream error draining frames: {err}", route.name),
            None => panic!(
                "{}: idle SSE stream ended without a keep-alive ping ({} appears to have dropped \
                 `.keep_alive(...)`)",
                route.name, route.builder
            ),
        }
    }

    assert!(
        saw_keepalive,
        "{}: an idle SSE response produced NO `:` keep-alive comment within {} frames after the \
         interval elapsed — `.keep_alive(...)` appears removed from {} (deterministic failure, \
         not a hang)",
        route.name, KEEPALIVE_FRAME_BUDGET, route.builder
    );
}

/// Each of the three streaming routes emits axum's `:` keep-alive comment on
/// an idle stream once the interval has elapsed.
#[tokio::test(start_paused = true)]
async fn idle_streams_emit_keepalive_ping_across_all_routes() {
    for route in streaming_routes() {
        assert_idle_stream_emits_keepalive_ping(&route).await;
    }
}

/// Every streaming route sends the keep-alive transport headers
/// `Connection: keep-alive` and `X-Accel-Buffering: no`, which are set in the
/// same `http.rs` functions as `.keep_alive(...)`.
#[tokio::test]
async fn streams_advertise_keep_alive_headers_across_all_routes() {
    for route in streaming_routes() {
        let app =
            llmconduit::build_app_from_gateway(gateway_with_upstream(PendingChunkUpstream::new()));
        let body = streaming_body(route.uri);
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(route.uri)
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_string(&body).expect("serialize")))
                    .expect("request"),
            )
            .await
            .expect("response");

        assert_eq!(response.status().as_u16(), 200, "{}", route.name);
        let headers = response.headers();
        assert_eq!(
            headers.get("connection").and_then(|v| v.to_str().ok()),
            Some("keep-alive"),
            "{}: streaming response must advertise Connection: keep-alive",
            route.name
        );
        assert_eq!(
            headers
                .get("x-accel-buffering")
                .and_then(|v| v.to_str().ok()),
            Some("no"),
            "{}: streaming response must disable proxy buffering",
            route.name
        );
    }
}

#[tokio::test]
async fn sse_responses_include_connection_keep_alive() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(text_response("chat-1", "hello"))
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());

    let request = ResponsesRequest {
        reasoning: None,
        ..base_request(vec![user_message("hi")])
    };

    let app = llmconduit::build_app_from_gateway(gateway);
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(&request).expect("serialize")))
                .expect("request"),
        )
        .await
        .expect("response");

    assert_eq!(response.status().as_u16(), 200);
    let connection = response
        .headers()
        .get("connection")
        .and_then(|v| v.to_str().ok());
    assert_eq!(connection, Some("keep-alive"));
}
