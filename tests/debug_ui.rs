//! `/debug`: the page and its assets, the WebSocket snapshot, images
//! extracted from request payloads and served by `GET /debug/images/{hash}`,
//! and the usage the debug hub records for a turn.

mod common;

use common::MockResponse;
use common::MockSearch;
use common::MockUpstream;
use common::base_request;
use common::collect_stream;
use common::debug_usage;
use common::test_config;
use common::test_gateway;
use common::text_response;
use common::user_message;
use common::ws_connect;
use common::ws_read_frame;

use axum::Router;
use axum::body::Body;
use axum::http::Request;
use axum::http::header;
use llmconduit::AppOptions;
use llmconduit::monitor::DebugTimelineEvent;
use llmconduit::monitor::DebugWsMessage;
use llmconduit::monitor::IMAGE_REFERENCE_PREFIX;
use pretty_assertions::assert_eq;
use serde_json::json;
use tower::ServiceExt;

/// A 1x1 PNG, its base64 form, and the hex SHA-256 of its bytes.
const PNG_BYTES: [u8; 70] = [
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00, 0x00, 0x1f, 0x15, 0xc4,
    0x89, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0x63, 0x64, 0x60, 0xf8, 0x5f,
    0x0f, 0x00, 0x02, 0x87, 0x01, 0x80, 0xeb, 0x47, 0xba, 0x92, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45,
    0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
];
const PNG_BASE64: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";
const PNG_SHA256: &str = "497790947d4666760ce38f3c00e852c71fdb66cae849bae8e9ede352719e1581";

async fn get(app: &Router, uri: &str) -> axum::response::Response {
    app.clone()
        .oneshot(
            Request::builder()
                .uri(uri)
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("response")
}

#[tokio::test]
async fn a_base64_image_in_a_request_is_referenced_by_hash_and_served() {
    let upstream = MockUpstream::default();
    upstream.set_supported_models(["test-model"]).await;
    upstream
        .push_response(
            MockResponse::new("chat-1")
                .text("A single pixel.")
                .finish_reason("stop"),
        )
        .await;
    let gateway = test_gateway(upstream, MockSearch::default());
    let app = llmconduit::build_app_from_gateway_with_options(
        gateway.clone(),
        AppOptions {
            with_debug_ui: true,
        },
    );

    let body = json!({
        "model": "test-model",
        "max_tokens": 64,
        "messages": [{
            "role": "user",
            "content": [
                { "type": "text", "text": "what is this?" },
                {
                    "type": "image",
                    "source": { "type": "base64", "media_type": "image/png", "data": PNG_BASE64 }
                }
            ]
        }]
    });
    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .expect("request"),
        )
        .await
        .expect("response");
    assert_eq!(response.status().as_u16(), 200);
    axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .expect("response body");

    // The request's payload event refers to the image by hash, in its text
    // and in its image list, and carries no image data.
    let payload_event: DebugTimelineEvent = gateway
        .debug_snapshot()
        .messages
        .into_iter()
        .find_map(|message| match message {
            DebugWsMessage::EventAppend { event, .. } if event.kind == "request_payload" => {
                Some(event)
            }
            _ => None,
        })
        .expect("the request payload was reported");
    let preview = payload_event.payload_preview.expect("payload body");
    assert!(
        preview.contains(&format!("{IMAGE_REFERENCE_PREFIX}{PNG_SHA256}")),
        "{preview}"
    );
    assert!(!preview.contains(PNG_BASE64), "{preview}");
    assert!(preview.contains("what is this?"), "{preview}");
    assert_eq!(payload_event.images.len(), 1);
    let image = &payload_event.images[0];
    assert_eq!(image.hash, PNG_SHA256);
    assert_eq!(image.mime_type, "image/png");
    assert_eq!(image.size_bytes, PNG_BYTES.len());

    let response = get(&app, &format!("/debug/images/{PNG_SHA256}")).await;
    assert_eq!(response.status().as_u16(), 200);
    let headers = response.headers();
    assert_eq!(
        headers
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        Some("image/png")
    );
    assert_eq!(
        headers
            .get(header::X_CONTENT_TYPE_OPTIONS)
            .and_then(|v| v.to_str().ok()),
        Some("nosniff")
    );
    assert_eq!(
        headers
            .get(header::CACHE_CONTROL)
            .and_then(|v| v.to_str().ok()),
        Some("no-store")
    );
    assert!(headers.contains_key(header::CONTENT_SECURITY_POLICY));
    let served = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .expect("image body");
    assert_eq!(&served[..], &PNG_BYTES[..]);

    // A hash the hub does not hold, and a path that is not a hash, are 404.
    for uri in [
        format!("/debug/images/{}", "0".repeat(64)),
        "/debug/images/not-a-hash".to_string(),
    ] {
        let response = get(&app, &uri).await;
        assert_eq!(response.status().as_u16(), 404, "{uri}");
        assert!(
            response
                .headers()
                .contains_key(header::CONTENT_SECURITY_POLICY)
        );
    }
}

#[tokio::test]
async fn images_are_not_served_without_the_debug_ui() {
    let gateway = test_gateway(MockUpstream::default(), MockSearch::default());
    let app = llmconduit::build_app_from_gateway(gateway);
    let response = get(&app, &format!("/debug/images/{PNG_SHA256}")).await;
    assert_eq!(response.status().as_u16(), 404);
}

#[tokio::test]
async fn debug_ui_is_disabled_by_default() {
    let app = llmconduit::build_app(test_config()).await;
    let response = app
        .oneshot(
            Request::builder()
                .uri("/debug")
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("response");

    assert_eq!(response.status().as_u16(), 404);
}

#[tokio::test]
async fn serves_embedded_debug_web_ui_when_enabled() {
    // `/debug` serves without credentials. The client logic lives in
    // `/debug/app.js` so `/debug` can ship a strict `script-src 'self'` CSP.
    let app = llmconduit::build_app_with_options(
        test_config(),
        llmconduit::AppOptions {
            with_debug_ui: true,
        },
    )
    .await;
    let response = app
        .oneshot(
            Request::builder()
                .uri("/debug")
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("response");

    assert_eq!(response.status().as_u16(), 200);
    let csp = response
        .headers()
        .get(axum::http::header::CONTENT_SECURITY_POLICY)
        .and_then(|v| v.to_str().ok())
        .expect("/debug carries a CSP")
        .to_string();
    // The inline module script was externalized → the CSP needs NO
    // 'unsafe-inline' in script-src.
    assert!(csp.contains("script-src 'self'"), "csp: {csp}");
    assert!(
        !csp.contains("script-src 'self' 'unsafe-inline'"),
        "/debug script-src must not allow unsafe-inline: {csp}"
    );
    assert!(csp.contains("frame-ancestors 'none'"), "csp: {csp}");
    assert_security_headers(response.headers());

    let body_bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .expect("read body");
    let body = String::from_utf8(body_bytes.to_vec()).expect("utf8 body");
    assert!(body.contains("llmconduit debug"));
    // The script is now an external reference, not an inline module.
    assert!(
        body.contains("src=\"/debug/app.js\""),
        "expected external script tag"
    );
    assert!(
        !body.contains("new WebSocket"),
        "client logic must live in /debug/app.js, not inline"
    );
}

#[tokio::test]
async fn debug_app_js_is_served_with_strict_csp() {
    let app = llmconduit::build_app_with_options(
        test_config(),
        llmconduit::AppOptions {
            with_debug_ui: true,
        },
    )
    .await;
    let response = app
        .oneshot(
            Request::builder()
                .uri("/debug/app.js")
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("response");

    assert_eq!(response.status().as_u16(), 200);
    assert_eq!(
        response
            .headers()
            .get(axum::http::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        Some("text/javascript; charset=utf-8")
    );
    let body_bytes = axum::body::to_bytes(response.into_body(), 4 * 1024 * 1024)
        .await
        .expect("read body");
    let body = String::from_utf8(body_bytes.to_vec()).expect("utf8 body");
    // The page's client logic, including the WebSocket connection, is in this
    // script.
    assert!(body.contains("/debug/ws"));
    assert!(body.contains("new WebSocket"));
}

fn assert_security_headers(headers: &axum::http::HeaderMap) {
    assert_eq!(
        headers
            .get(axum::http::header::X_FRAME_OPTIONS)
            .and_then(|v| v.to_str().ok()),
        Some("DENY")
    );
    assert_eq!(
        headers
            .get(axum::http::header::X_CONTENT_TYPE_OPTIONS)
            .and_then(|v| v.to_str().ok()),
        Some("nosniff")
    );
    assert_eq!(
        headers
            .get(axum::http::header::REFERRER_POLICY)
            .and_then(|v| v.to_str().ok()),
        Some("no-referrer")
    );
    assert_eq!(
        headers
            .get(axum::http::header::CACHE_CONTROL)
            .and_then(|v| v.to_str().ok()),
        Some("no-store")
    );
}

#[tokio::test]
async fn debug_ws_upgrades_without_credentials_and_sends_snapshot() {
    let app = llmconduit::build_app_from_gateway_with_options(
        test_gateway(MockUpstream::default(), MockSearch::default()),
        llmconduit::AppOptions {
            with_debug_ui: true,
        },
    );
    let (mut stream, server) = ws_connect(app, "/debug/ws").await;

    // The socket streams bare `DebugWsMessage` frames: the snapshot opens with
    // `hello` and, with no retained requests, ends with `snapshot_done`.
    let mut types = Vec::new();
    for _ in 0..2 {
        let (opcode, payload) = ws_read_frame(&mut stream).await;
        assert_eq!(opcode, 0x1, "debug frames are text messages");
        let value: serde_json::Value = serde_json::from_slice(&payload).expect("frame is JSON");
        types.push(value["type"].as_str().unwrap_or("").to_string());
    }
    assert_eq!(types, ["hello", "snapshot_done"]);

    drop(stream);
    server.abort();
}

#[tokio::test]
async fn debug_usage_reports_chunk_totals() {
    // A clean stream with a single cumulative usage chunk: the usage reported to
    // the debug hub equals the chunk total.
    let upstream = MockUpstream::default();
    upstream
        .push_response(
            MockResponse::new("chat-1")
                .text("Hello")
                .usage_with_details(100, 40, 140, Some(10), Some(7)),
        )
        .await;
    let gateway = test_gateway(upstream, MockSearch::default());

    let request = base_request(vec![user_message("hi")]);
    let stream = gateway
        .clone()
        .stream_responses(request)
        .await
        .expect("stream");
    let _events = collect_stream(stream).await; // drain to completion

    assert_eq!(debug_usage(&gateway), Some((100, 40, 140, 10, 7)));
}

#[tokio::test]
async fn debug_usage_does_not_double_count_cumulative_chunks() {
    // A single turn emits several cumulative usage chunks. The usage reported to
    // the debug hub equals the last chunk's total, not the sum of the totals.
    let upstream = MockUpstream::default();
    upstream
        .push_response(
            MockResponse::new("chat-1")
                .text("Hel")
                // cumulative usage grows across chunks within the SAME turn:
                .usage(100, 10, 110)
                .text("lo")
                .usage(100, 25, 125)
                .usage(100, 40, 140),
        )
        .await;
    let gateway = test_gateway(upstream, MockSearch::default());

    let request = base_request(vec![user_message("hi")]);
    let stream = gateway
        .clone()
        .stream_responses(request)
        .await
        .expect("stream");
    let _events = collect_stream(stream).await;

    assert_eq!(
        debug_usage(&gateway),
        Some((100, 40, 140, 0, 0)),
        "the hub holds the LAST cumulative total (140), not the sum 110+125+140"
    );
}

#[tokio::test]
async fn debug_usage_absent_without_a_usage_chunk() {
    // A turn with no usage chunk reports no usage to the debug hub.
    let upstream = MockUpstream::default();
    upstream
        .push_response(text_response("chat-1", "Hello"))
        .await;
    let gateway = test_gateway(upstream, MockSearch::default());

    let request = base_request(vec![user_message("hi")]);
    let stream = gateway
        .clone()
        .stream_responses(request)
        .await
        .expect("stream");
    let _events = collect_stream(stream).await;

    assert_eq!(debug_usage(&gateway), None, "no usage chunk → no usage");
}
