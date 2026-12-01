//! Image handling: images in a request are forwarded to the upstream as sent,
//! image data is redacted from the upstream request log and from upstream
//! error text, and a tool named `analyzeImage` is an ordinary client tool.

mod common;

use common::MockSearch;
use common::MockUpstream;
use common::TEST_IMAGE_DATA_URL;
use common::base_request;
use common::chat_completion_sse_body;
use common::collect_stream;
use common::content_chunk;
use common::test_config;
use common::test_gateway;
use common::tool_call_chunk;
use common::user_message_with_image;

use axum::body::Body;
use axum::http::Request;
use pretty_assertions::assert_eq;
use serde_json::json;
use tower::ServiceExt;
use wiremock::Mock;
use wiremock::MockServer;
use wiremock::ResponseTemplate;
use wiremock::matchers::method;
use wiremock::matchers::path;

#[tokio::test]
async fn anthropic_images_reach_the_upstream() {
    let upstream = MockUpstream::default();
    upstream.set_supported_models(["DeepSeek-V4.1-Flash"]).await;
    upstream
        .push_response(vec![Ok(content_chunk("chat-1", "I see the image."))])
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());
    let app = llmconduit::build_app_from_gateway(gateway);

    let body = json!({
        "model": "DeepSeek-V4.1-Flash",
        "max_tokens": 1024,
        "stream": true,
        "messages": [{
            "role": "user",
            "content": [
                { "type": "text", "text": "what is this?" },
                { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAAAAAA=" } }
            ]
        }]
    });
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_string(&body).expect("serialize")))
                .expect("request"),
        )
        .await
        .expect("response");
    assert_eq!(response.status().as_u16(), 200);
    let _ = axum::body::to_bytes(response.into_body(), 4 * 1024 * 1024)
        .await
        .expect("body");

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1);
    let serialized = serde_json::to_string(&requests[0]).expect("serialize");
    assert!(
        serialized.contains("iVBORw0KGgo"),
        "the upstream must receive the Anthropic image"
    );
}

#[tokio::test]
async fn responses_images_reach_the_upstream_for_a_model_without_a_profile() {
    // Model ids carry no implicit capability semantics: the raw image is
    // forwarded for a model the config says nothing about.
    let upstream = MockUpstream::default();
    upstream.set_supported_models(["opaque-model-id"]).await;
    upstream
        .push_response(vec![Ok(content_chunk("chat-1", "I see a square."))])
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());
    let mut request = base_request(vec![user_message_with_image("look", TEST_IMAGE_DATA_URL)]);
    request.model = "opaque-model-id".to_string();
    let _ = collect_stream(gateway.stream_responses(request).await.expect("stream")).await;
    let requests = upstream.requests().await;
    let serialized = serde_json::to_string(&requests[0]).expect("serialize");
    assert!(
        serialized.contains("iVBORw0KGgo"),
        "an unconfigured model must receive the raw image"
    );
}

#[tokio::test]
async fn upstream_request_log_redacts_image_data() {
    // The raw image flows to the upstream, but the on-disk JSONL request log
    // must NOT contain the raw data: bytes.
    use std::io::Read;
    let log_dir = std::env::temp_dir().join(format!(
        "llmconduit-img-log-{}",
        uuid::Uuid::new_v4().simple()
    ));
    std::fs::create_dir_all(&log_dir).expect("mkdir");
    let log_path = log_dir.join("upstream.jsonl");

    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "object": "list",
            "data": [{ "id": "text-model", "object": "model" }]
        })))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(chat_completion_sse_body(&[json!({
                    "id": "chat-1",
                    "choices": [{ "index": 0, "delta": { "content": "ok" }, "finish_reason": "stop" }]
                })])),
        )
        .mount(&server)
        .await;

    let mut config = test_config();
    config.brave_api_key = None;
    config.upstream_base_url = format!("{}/v1", server.uri()).parse().expect("url");
    config.upstream_request_log_path = Some(log_path.clone());
    let app = llmconduit::build_app(config).await;

    let body = json!({
        "model": "text-model",
        "stream": true,
        "input": [{
            "type": "message",
            "role": "user",
            "content": [
                { "type": "input_text", "text": "what is this?" },
                { "type": "input_image", "image_url": TEST_IMAGE_DATA_URL }
            ]
        }]
    });
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_string(&body).expect("serialize")))
                .expect("request"),
        )
        .await
        .expect("response");
    assert_eq!(response.status().as_u16(), 200);
    let _ = axum::body::to_bytes(response.into_body(), 4 * 1024 * 1024)
        .await
        .expect("body");
    // Await the spawn_blocking JSONL writer flushing via a bounded poll, so a
    // real regression fails fast instead of relying on elapsed real time.
    let contents = tokio::time::timeout(std::time::Duration::from_secs(1), async {
        loop {
            let mut contents = String::new();
            if std::fs::File::open(&log_path)
                .and_then(|mut f| f.read_to_string(&mut contents))
                .is_ok()
                && !contents.is_empty()
            {
                break contents;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("upstream JSONL log should become non-empty");
    let _ = std::fs::remove_dir_all(&log_dir);
    assert!(!contents.is_empty(), "log should have an entry");
    assert!(
        !contents.contains("iVBORw0KGgo"),
        "upstream JSONL log must not contain raw image base64"
    );
    assert!(
        contents.contains("<redacted uri>"),
        "image uri redacted in log"
    );
}

#[tokio::test]
async fn client_tool_named_analyze_image_flows_through_chat() {
    // A CLIENT tool literally named `analyzeImage` must surface to the Chat
    // client like any other client tool.
    let upstream = MockUpstream::default();
    upstream
        .push_response(vec![Ok(tool_call_chunk(
            "chat-1",
            "call_user_1",
            "analyzeImage",
            "{\"q\":\"client-owned\"}",
        ))])
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());
    let app = llmconduit::build_app_from_gateway(gateway);

    let body = json!({
        "model": "glm-5.1",
        "stream": true,
        "messages": [{ "role": "user", "content": "use my tool" }],
        "tools": [{
            "type": "function",
            "function": {
                "name": "analyzeImage",
                "description": "client's own tool",
                "parameters": { "type": "object", "properties": { "q": { "type": "string" } } }
            }
        }]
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
    let bytes = axum::body::to_bytes(response.into_body(), 4 * 1024 * 1024)
        .await
        .expect("body");
    let text = String::from_utf8(bytes.to_vec()).expect("utf8");
    assert!(
        text.contains("analyzeImage"),
        "a client tool named analyzeImage must reach the Chat client"
    );
    assert!(
        text.contains("client-owned"),
        "client tool arguments must surface"
    );
}

#[tokio::test]
async fn client_tool_named_analyze_image_flows_through_anthropic() {
    // Through the Anthropic egress, a client tool named `analyzeImage` must
    // become a tool_use block.
    let upstream = MockUpstream::default();
    upstream
        .push_response(vec![Ok(tool_call_chunk(
            "chat-1",
            "call_user_1",
            "analyzeImage",
            "{\"q\":\"client-owned\"}",
        ))])
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());
    let app = llmconduit::build_app_from_gateway(gateway);

    let body = json!({
        "model": "glm-5.1",
        "max_tokens": 1024,
        "stream": true,
        "messages": [{ "role": "user", "content": "use my tool" }],
        "tools": [{
            "name": "analyzeImage",
            "description": "client's own tool",
            "input_schema": { "type": "object", "properties": { "q": { "type": "string" } } }
        }]
    });
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_string(&body).expect("serialize")))
                .expect("request"),
        )
        .await
        .expect("response");
    assert_eq!(response.status().as_u16(), 200);
    let bytes = axum::body::to_bytes(response.into_body(), 4 * 1024 * 1024)
        .await
        .expect("body");
    let text = String::from_utf8(bytes.to_vec()).expect("utf8");
    assert!(
        text.contains("analyzeImage"),
        "a client tool named analyzeImage must reach the Anthropic client"
    );
    assert!(
        text.contains("tool_use"),
        "client tool must become a tool_use block"
    );
}

#[tokio::test]
async fn upstream_error_body_with_image_url_is_redacted_in_response_failed() {
    // An upstream 4xx whose error body echoes a data:/signed image URL must
    // surface a REDACTED response.failed message — the raw image bytes / signed
    // URL must not leak through the error path.
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "object": "list",
            "data": [{ "id": "text-model", "object": "model" }]
        })))
        .mount(&server)
        .await;
    // The provider echoes the submitted image back in its 400 body.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(400).set_body_string(
            "invalid request near data:image/png;base64,ERRBODYLEAK and https://signed.x/i?sig=ERRSIGLEAK",
        ))
        .mount(&server)
        .await;

    let mut config = test_config();
    config.brave_api_key = None;
    config.upstream_base_url = format!("{}/v1", server.uri()).parse().expect("url");
    let (_app, gateway) = llmconduit::build_app_with_gateway(config).await;

    let mut request = base_request(vec![user_message_with_image("look", TEST_IMAGE_DATA_URL)]);
    request.model = "text-model".to_string();
    let events = collect_stream(gateway.stream_responses(request).await.expect("stream")).await;

    let failed = events
        .iter()
        .find(|e| e["_event"] == "response.failed")
        .expect("expected a response.failed event");
    let message = failed["response"]["error"]["message"]
        .as_str()
        .unwrap_or_default();
    assert!(
        message.contains("upstream chat failed with 400"),
        "surfaces the upstream error"
    );
    assert!(
        !message.contains("ERRBODYLEAK"),
        "data: payload redacted from response.failed"
    );
    assert!(
        !message.contains("ERRSIGLEAK"),
        "signed-url token redacted from response.failed"
    );
    assert!(
        message.contains("<redacted uri>"),
        "image uris redacted in error body"
    );
}
