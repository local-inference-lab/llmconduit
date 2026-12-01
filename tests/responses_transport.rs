//! Transports of `/v1/responses`: the WebSocket upgrade and compressed
//! request bodies.

mod common;

use axum::body::Body;
use axum::http::Request;
use common::MockSearch;
use common::MockUpstream;
use common::base_request;
use common::test_config;
use common::test_gateway;
use common::text_response;
use common::user_message;
use common::ws_connect;
use common::ws_try_read_frame;
use common::ws_write_text_frame;
use pretty_assertions::assert_eq;
use tower::ServiceExt;

/// The `/v1/responses` WebSocket beta path upgrades (101), accepts a single
/// JSON request frame, and streams the SAME `response.*` events the HTTP SSE
/// path emits — terminating on `response.completed` and closing the socket.
/// This proves the upgrade + frame loop end-to-end against the real engine +
/// `axum::serve` (the protocol-REVERSE-ENGINEERED frame shape — one JSON request
/// frame in, `response.*` text frames out — is what codex-tui 0.145+ speaks).
#[tokio::test]
async fn responses_ws_upgrades_and_streams_response_events() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(text_response("chat-1", "Hello"))
        .await;
    let gateway = test_gateway(upstream, MockSearch::default());
    let app = llmconduit::build_app_from_gateway(gateway);

    let (mut stream, server) = ws_connect(app, "/v1/responses").await;

    // Send the request as one masked text frame — a streaming `ResponsesRequest`
    // identical to what `post_responses` accepts, so the WS path exercises the
    // SAME engine entry point (`stream_responses`).
    let request = base_request(vec![user_message("hello")]);
    let request_json = serde_json::to_string(&request).expect("serialize request");
    ws_write_text_frame(&mut stream, &request_json).await;

    // Collect server text frames until Close/EOF. Expect at least
    // `response.created` and a terminal `response.completed`.
    let mut types = Vec::new();
    for _ in 0..64 {
        match ws_try_read_frame(&mut stream).await {
            Some((0x1, payload)) => {
                let value: serde_json::Value =
                    serde_json::from_slice(&payload).expect("event frame is JSON");
                let ty = value["type"].as_str().unwrap_or("").to_string();
                types.push(ty);
            }
            Some((0x8, _)) => break, // Close — the handler closes after the terminal event.
            Some((_op, _)) => {}     // ignore pong/other control frames.
            None => break,
        }
    }
    drop(stream);
    server.abort();

    assert!(
        types.iter().any(|t| t == "response.created"),
        "expected a response.created event, got: {types:?}"
    );
    assert!(
        types.iter().any(|t| t == "response.completed"),
        "expected a terminal response.completed event, got: {types:?}"
    );
}

/// A plain GET `/v1/responses` (no `Upgrade: websocket` header) returns 426
/// Upgrade Required (codex's WS attempt always sends the upgrade header, so it
/// takes the 101 branch; this guards the fallback the `Result<WebSocketUpgrade,
/// _>` extractor rejection maps to).
#[tokio::test]
async fn responses_ws_plain_get_returns_upgrade_required() {
    let app = llmconduit::build_app(test_config()).await;
    let response = app
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/v1/responses")
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("response");
    assert_eq!(response.status().as_u16(), 426);
}

/// The core codex-tui fix: a POST `/v1/responses` with `Content-Encoding: zstd`
/// (codex-tui 0.145+ with `enable_request_compression`) is decompressed by the
/// inbound middleware BEFORE the `Json` extractor runs, so the turn executes
/// instead of 400-ing on zstd magic bytes. Before the decode layer this returned
/// 400 "expected value at line 1 column 1".
#[tokio::test]
async fn responses_post_decodes_zstd_content_encoding() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(text_response("chat-1", "Hello"))
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());
    let app = llmconduit::build_app_from_gateway(gateway);

    let request = base_request(vec![user_message("hello")]);
    let json = serde_json::to_string(&request).expect("serialize request");
    let zstd_body = zstd::encode_all(json.as_bytes(), 3).expect("zstd encode");

    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header("content-type", "application/json")
                .header("content-encoding", "zstd")
                .body(Body::from(zstd_body))
                .expect("request"),
        )
        .await
        .expect("response");

    assert_eq!(
        response.status().as_u16(),
        200,
        "zstd body must decode and run"
    );
    let _ = axum::body::to_bytes(response.into_body(), 1024 * 1024).await;
    // The turn reached the upstream — proving the decoded body parsed + lowered.
    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1);
    assert!(
        requests[0]
            .messages
            .iter()
            .any(|m| m.content.as_ref().and_then(|v| v.as_str()) == Some("hello")),
        "the decoded user message reached the upstream"
    );
}

/// An unsupported `Content-Encoding` surfaces 415 (not a misleading 400 JSON
/// parse error), so a client sending an encoding the gateway can't decode gets a
/// precise, actionable status.
#[tokio::test]
async fn responses_post_unknown_content_encoding_returns_415() {
    let gateway = test_gateway(MockUpstream::default(), MockSearch::default());
    let app = llmconduit::build_app_from_gateway(gateway);
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header("content-type", "application/json")
                .header("content-encoding", "snappy")
                .body(Body::from(b"\x0aHello".to_vec()))
                .expect("request"),
        )
        .await
        .expect("response");
    assert_eq!(response.status().as_u16(), 415);
}
