//! How a failed request is reported on each surface: upstream rejections,
//! internal errors, and requests rejected before the stream starts.

mod common;

use async_trait::async_trait;
use axum::body::Body;
use axum::http::Request;
use common::MockResponse;
use common::MockSearch;
use common::MockUpstream;
use common::base_request;
use common::body_text;
use common::chat_text_sse_body;
use common::collect_stream;
use common::event_names;
use common::gateway;
use common::parse_anthropic_sse_events;
use common::post_json;
use common::post_json_text;
use common::test_config;
use common::test_gateway;
use common::user_message;
use common::v1_url;
use common::ws_connect;
use common::ws_try_read_frame;
use common::ws_write_text_frame;
use llmconduit::upstream::UpstreamClient;
use llmconduit::upstream::UpstreamStream;
use pretty_assertions::assert_eq;
use serde_json::json;
use std::sync::Arc;
use tower::ServiceExt;
use wiremock::Mock;
use wiremock::MockServer;
use wiremock::ResponseTemplate;
use wiremock::matchers::method;
use wiremock::matchers::path;

/// An upstream whose every call fails with an internal error.
struct InternalErrorUpstream;

const INTERNAL_ERROR_DETAIL: &str = "secret-internal-detail";

#[async_trait]
impl UpstreamClient for InternalErrorUpstream {
    async fn stream_chat_completion(
        &self,
        _backend: &llmconduit::upstream::BackendChatRequest,
    ) -> Result<UpstreamStream, llmconduit::error::AppError> {
        Err(llmconduit::error::AppError::internal(INTERNAL_ERROR_DETAIL))
    }

    async fn list_models(&self) -> Result<reqwest::Response, llmconduit::error::AppError> {
        Err(llmconduit::error::AppError::internal(INTERNAL_ERROR_DETAIL))
    }

    async fn count_tokens(
        &self,
        _backend: &llmconduit::upstream::BackendChatRequest,
    ) -> Result<Option<u64>, llmconduit::error::AppError> {
        Err(llmconduit::error::AppError::internal(INTERNAL_ERROR_DETAIL))
    }
}

/// The detail of an internal error stays in the server log. Every surface
/// answers with the generic client message, whether the error arises before
/// the turn starts (strict routing fails on the model catalog) or inside it
/// (the catalog failure is tolerated and the upstream call fails).
#[tokio::test]
async fn internal_error_detail_never_reaches_a_client_body() {
    for strict_routing in [true, false] {
        let mut config = test_config();
        config.strict_routing = strict_routing;
        let gateway = gateway()
            .config(config)
            .build_with_client(Arc::new(InternalErrorUpstream));
        let app = llmconduit::build_app_from_gateway(gateway);
        let messages = json!({
            "model": "glm-5.1",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "Hello"}]
        });
        let mut streamed_messages = messages.clone();
        streamed_messages["stream"] = json!(true);
        let chat = json!({
            "model": "glm-5.1",
            "messages": [{"role": "user", "content": "Hello"}]
        });
        let responses = json!({"model": "glm-5.1", "input": "Hello"});

        for (uri, body) in [
            ("/v1/messages", messages.clone()),
            ("/v1/messages", streamed_messages),
            ("/v1/messages/count_tokens", messages),
            ("/v1/chat/completions", chat),
            ("/v1/responses", responses.clone()),
        ] {
            let (status, text) = post_json_text(&app, uri, body).await;
            assert!(
                !text.contains(INTERNAL_ERROR_DETAIL),
                "strict_routing={strict_routing} {uri}: {status} {text}"
            );
            assert!(
                text.contains("internal server error"),
                "strict_routing={strict_routing} {uri}: {status} {text}"
            );
        }

        let (mut stream, server) = ws_connect(app, "/v1/responses").await;
        ws_write_text_frame(&mut stream, &responses.to_string()).await;
        let mut frames = Vec::new();
        while let Some((opcode, payload)) = ws_try_read_frame(&mut stream).await {
            match opcode {
                0x1 => frames.push(String::from_utf8(payload).expect("utf8 frame")),
                0x8 => break,
                _ => {}
            }
        }
        server.abort();
        let failed: serde_json::Value =
            serde_json::from_str(frames.last().expect("a terminal frame")).expect("frame JSON");
        assert_eq!(failed["type"], "response.failed", "{frames:?}");
        assert_eq!(
            failed["response"]["error"]["message"], "internal server error",
            "strict_routing={strict_routing}: {frames:?}"
        );
        assert!(
            frames
                .iter()
                .all(|frame| !frame.contains(INTERNAL_ERROR_DETAIL)),
            "strict_routing={strict_routing}: {frames:?}"
        );
    }
}

/// E2a AC-1 + AC-3 (Anthropic surface), full HTTP fidelity: an image reaching a
/// text-only vLLM backend is rejected with a 400 "not a multimodal model". The
/// rejection surfaces as a structured Anthropic error event and leaves no state
/// on the upstream, so the next, unrelated request is served. This drives the
/// REAL leaf (`ReqwestUpstreamClient`) over wiremock via
/// `build_app_with_gateway_and_options`, so it exercises the leaf's own status
/// classification in `dispatch_chat_stream`, not a hand-built `AppError`.
#[tokio::test]
async fn request_intrinsic_400_leaves_no_state_structured_anthropic_error() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"id": "glm-5.1"}]
        })))
        .mount(&server)
        .await;
    // First call: the field incident's exact upstream body.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(400).set_body_string(
            "{\"error\":{\"message\":\"DeepSeek-V4-Flash-DSpark is not a multimodal \
             model\",\"type\":\"BadRequestError\",\"code\":400}}",
        ))
        .up_to_n_times(1)
        .mount(&server)
        .await;
    // Every later call (the "second, unrelated request" below): a normal success.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(chat_text_sse_body("chat-1", "hello again")),
        )
        .mount(&server)
        .await;

    let mut config = test_config();
    config.upstream_base_url = v1_url(&server.uri());
    let (app, _gateway) = llmconduit::build_app_with_gateway_and_options(
        config,
        None,
        llmconduit::AppOptions::default(),
    )
    .await;

    let first_body = json!({
        "model": "claude-3-5-sonnet-20241022",
        "max_tokens": 1024,
        "stream": true,
        "messages": [{ "role": "user", "content": "describe this image" }]
    });
    let first = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::to_string(&first_body).expect("serialize"),
                ))
                .expect("request"),
        )
        .await
        .expect("response");
    assert_eq!(
        first.status().as_u16(),
        200,
        "a streaming response is 200 even when the turn fails — the error is an SSE frame"
    );
    let bytes = axum::body::to_bytes(first.into_body(), 1024 * 1024)
        .await
        .expect("body");
    let text = String::from_utf8(bytes.to_vec()).expect("utf8");
    assert!(
        text.contains("event: error"),
        "a request-intrinsic 4xx must surface as a structured Anthropic error event, \
         never a raw abort: {text}"
    );
    assert!(
        !text.contains("502") && !text.contains("Bad Gateway"),
        "the client-visible error must not leak the internal 502 upstream-error status: {text}"
    );
    use llmconduit::adapters::responses_to_anthropic::conformance::Surface;
    use llmconduit::adapters::responses_to_anthropic::conformance::assert_sse_conformant;
    let anthropic_events = parse_anthropic_sse_events(&text);
    assert_sse_conformant(&anthropic_events, Surface::Error);

    // AC-1 capstone: a SECOND, unrelated request must be served normally — the
    // 400 was the request's fault and must leave the upstream in service.
    let second_body = json!({
        "model": "claude-3-5-sonnet-20241022",
        "max_tokens": 1024,
        "stream": true,
        "messages": [{ "role": "user", "content": "unrelated text-only question" }]
    });
    let second = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::to_string(&second_body).expect("serialize"),
                ))
                .expect("request"),
        )
        .await
        .expect("response");
    assert_eq!(
        second.status().as_u16(),
        200,
        "the second, unrelated request must be served, not refused because of the earlier 400"
    );
    let bytes2 = axum::body::to_bytes(second.into_body(), 1024 * 1024)
        .await
        .expect("body");
    let text2 = String::from_utf8(bytes2.to_vec()).expect("utf8");
    assert!(
        text2.contains("hello again"),
        "the second request must actually reach the upstream and stream real content: {text2}"
    );
    assert!(
        !text2.contains("event: error"),
        "the second request must NOT fail: {text2}"
    );
}

/// E2a AC-3 (Chat inbound format, streaming): a request-intrinsic 4xx must render as a
/// structured SSE `error` data frame, never a raw abort or a masked 502 status on the
/// overall (already-200) streaming response. The canonical `response.failed` -> Chat
/// SSE `error` rendering (`adapters/chat_completions.rs`) never reads the error's
/// upstream-failure kind (only `upstream.rs` does), so a plain
/// `AppError::upstream(...)` shaped exactly like the real leaf's message reproduces
/// the SAME rendering path a real request-intrinsic 4xx flows through — the
/// wiremock-backed Anthropic test above covers the real leaf end-to-end; this covers
/// the Chat egress converter.
#[tokio::test]
async fn request_intrinsic_4xx_structured_terminal_chat_stream() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(
            MockResponse::new("chat-1").error(llmconduit::error::AppError::upstream(
                "upstream chat failed with 400: {\"error\":{\"message\":\"model is not \
             multimodal\"}}",
            )),
        )
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());
    let app = llmconduit::build_app_from_gateway(gateway);

    let body = json!({
        "model": "glm-5.1",
        "stream": true,
        "messages": [{ "role": "user", "content": "go" }]
    });
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_string(&body).expect("serialize")))
                .expect("request"),
        )
        .await
        .expect("response");
    assert_eq!(response.status().as_u16(), 200);
    let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .expect("body");
    let text = String::from_utf8(bytes.to_vec()).expect("utf8");
    let error_frame = text
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|payload| *payload != "[DONE]")
        .filter_map(|payload| serde_json::from_str::<serde_json::Value>(payload).ok())
        .find(|value| value.get("error").is_some())
        .expect("a request-intrinsic 4xx must emit a structured chat SSE error frame");
    assert!(
        error_frame["error"]["message"]
            .as_str()
            .expect("error message")
            .contains("400"),
        "chat error frame should surface the upstream status in the message: {text}"
    );
    assert!(
        text.contains("[DONE]"),
        "chat error frame must still close the stream: {text}"
    );
}

/// E2a AC-3 (Responses inbound format, streaming): canonical Responses IS the wire
/// format here — a request-intrinsic 4xx must surface as `response.failed`, never a
/// raw stream abort. Same kind-agnostic rendering argument as the Chat test above
/// (canonical `response.failed` construction, `engine::failure_event`, never reads
/// the error's upstream-failure kind either).
#[tokio::test]
async fn request_intrinsic_4xx_structured_terminal_responses_stream() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(
            MockResponse::new("chat-1").error(llmconduit::error::AppError::upstream(
                "upstream chat failed with 400: {\"error\":{\"message\":\"model is not \
             multimodal\"}}",
            )),
        )
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());

    let events = collect_stream(
        gateway
            .stream_responses(base_request(vec![user_message("describe this image")]))
            .await
            .expect("stream"),
    )
    .await;
    let names = event_names(&events);
    assert!(
        names.contains(&"response.failed"),
        "a request-intrinsic 4xx must emit a structured response.failed event: {names:?}"
    );
    let failed = events
        .iter()
        .find(|event| event["_event"] == "response.failed")
        .expect("response.failed event");
    let message = failed["response"]["error"]["message"]
        .as_str()
        .expect("error message");
    assert!(
        message.contains("400"),
        "response.failed should surface the upstream status: {message}"
    );
    assert!(
        !names.iter().any(|name| name.contains("output_text")),
        "no content should have streamed before the terminal failure: {names:?}"
    );
}

#[tokio::test]
async fn too_many_stop_sequences_are_rejected_before_the_stream_starts() {
    let upstream = MockUpstream::default();
    let gateway = test_gateway(upstream.clone(), MockSearch::default());
    let stops: Vec<String> = ["a", "b", "c", "d", "e"].map(str::to_string).to_vec();

    let mut responses_request = base_request(vec![user_message("hi")]);
    responses_request.stop = Some(stops.clone());
    let responses_body = serde_json::to_value(&responses_request).expect("serialize");
    let chat_body = json!({
        "model": "glm-5.1",
        "stream": true,
        "messages": [{ "role": "user", "content": "hi" }],
        "stop": stops,
    });

    for (uri, body) in [
        ("/v1/responses", &responses_body),
        ("/v1/chat/completions", &chat_body),
    ] {
        let response = post_json(&gateway, uri, body).await;
        assert_eq!(response.status().as_u16(), 400, "{uri}");
        let text = body_text(response).await;
        assert!(text.contains("stop supports at most 4 sequences"), "{text}");
        assert!(!text.contains("response.created"), "{uri}: {text}");
    }
    assert!(
        gateway.stream_responses(responses_request).await.is_err(),
        "the engine must refuse the request without starting a stream"
    );
    assert!(upstream.requests().await.is_empty());
}
