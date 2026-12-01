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

/// A WebSocket upgrade of `/v1/responses` is accepted with 101. The connection
/// takes one JSON request frame and sends the `response.*` events of the HTTP
/// SSE path as text frames, closing after `response.completed`. This is the
/// frame shape codex-tui 0.145 and later speak.
#[tokio::test]
async fn responses_ws_upgrades_and_streams_response_events() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(text_response("chat-1", "Hello"))
        .await;
    let gateway = test_gateway(upstream, MockSearch::default());
    let app = llmconduit::build_app_from_gateway(gateway);

    let (mut stream, server) = ws_connect(app, "/v1/responses").await;

    // The request is one masked text frame: a streaming `ResponsesRequest` as
    // `post_responses` accepts it, so the WebSocket path also enters the engine
    // through `stream_responses`.
    let request = base_request(vec![user_message("hello")]);
    let request_json = serde_json::to_string(&request).expect("serialize request");
    ws_write_text_frame(&mut stream, &request_json).await;

    // Server text frames are collected until a close frame or end of stream.
    // They include `response.created` and a terminal `response.completed`.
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

/// A GET `/v1/responses` without `Upgrade: websocket` is answered with 426
/// Upgrade Required.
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

/// A POST `/v1/responses` with `Content-Encoding: zstd`, which codex-tui 0.145
/// and later send with `enable_request_compression`, is decompressed before
/// the `Json` extractor runs, and the turn executes.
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
    // The turn reached the upstream, so the decoded body was parsed and lowered.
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

/// An unsupported `Content-Encoding` is answered with 415, not with a 400
/// from parsing the undecoded body as JSON.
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
