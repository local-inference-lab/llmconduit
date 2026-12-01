//! Context budgeting before a request is sent upstream.
//!
//! When the upstream reports a context length for the resolved model,
//! `Gateway::stream_responses` caps an explicit `max_output_tokens` to
//! `context_limit - estimated_input_tokens - 128`. The cap only lowers a
//! requested value: it never raises one and never adds one to a request that
//! has none. A request whose estimated input alone exceeds the window is still
//! sent, because the estimate is approximate.
//!
//! The input estimate is computed over the lowered upstream payload, not over
//! the Responses request, so fields that lowering drops cost nothing. The
//! tests compute the expected budget from the `ChatCompletionRequest` the mock
//! upstream received: `available = context - ceil(bytes(messages + tools +
//! response_format) / 4) - 128`.
//!
//! The first tests drive the in-process gateway with `MockUpstream` and inspect
//! the recorded request. The last three go through the HTTP layer with a
//! wiremock upstream. Shrinking a budget after an upstream overflow error is
//! covered in `context_overflow_retry.rs`.

mod common;

use common::MockResponse;
use common::MockSearch;
use common::MockUpstream;
use common::base_request;
use common::collect_stream;
use common::fallback_upstream_config;
use common::test_config;
use common::test_gateway_with_config;
use common::upstream_config;
use common::user_message;
use common::v1_url;
use llmconduit::config::FallbackUpstreamConfig;

use serde_json::json;
use tower::ServiceExt;
use wiremock::matchers::method;
use wiremock::matchers::path;
use wiremock::{Mock, MockServer, ResponseTemplate};

use axum::body::Body;
use axum::http::Request;
use llmconduit::config::Config;
use llmconduit::models::chat::ChatCompletionRequest;
use llmconduit::models::responses::ContentItem;
use llmconduit::models::responses::ReasoningRequest;
use llmconduit::models::responses::ResponseItem;
use llmconduit::models::responses::ResponsesRequest;
use llmconduit::models::responses::ToolSpec;

const MARGIN: i64 = 128;

/// An estimate of the input tokens of `recorded` that does not call
/// `engine::estimate_input_tokens`. It builds the request the estimator counts:
/// the recorded `messages`, `tools` and `response_format`, `tool_choice:
/// "auto"`, and nothing else besides the model. It passes that through
/// `sanitize_chat_request`, the last transform before a request is sent, and
/// counts `ceil(bytes / 4)`. Because the request is constructed here, a change
/// in what the estimator counts makes the expected budget differ and the tests
/// fail.
fn estimate_from_recorded(recorded: &ChatCompletionRequest, flatten_content: bool) -> i64 {
    let request = ChatCompletionRequest {
        // Only the model is carried over. The estimator omits every other scalar,
        // which can only make its estimate smaller.
        model: recorded.model.clone(),
        reasoning_effort: None,
        max_output_tokens: None,
        temperature: None,
        top_p: None,
        frequency_penalty: None,
        presence_penalty: None,
        stop: None,
        extra_body: std::collections::BTreeMap::new(),
        // The parts of the recorded request that the estimator counts.
        messages: recorded.messages.clone(),
        tools: recorded.tools.clone(),
        response_format: recorded.response_format.clone(),
        // The engine's default. `sanitize_chat_request` clears it when there are no
        // tools.
        tool_choice: Some(json!("auto")),
        stream: true,
        // The estimator omits this field, which depends on the request and the
        // configuration.
        parallel_tool_calls: None,
        stream_options: Some(llmconduit::models::chat::StreamOptions {
            include_usage: true,
        }),
    };
    let sanitized = llmconduit::upstream::sanitize_chat_request(request, flatten_content);
    let bytes = serde_json::to_vec(&sanitized)
        .expect("serialize estimate request")
        .len();
    bytes.div_ceil(4) as i64
}

/// A chat-completion SSE body for a wiremock upstream: one content chunk that
/// carries the finish reason and usage, then `[DONE]`.
fn minimal_chat_sse_body() -> String {
    let chunk = json!({
        "id": "chat-1",
        "choices": [{
            "index": 0,
            "delta": {"content": "ok"},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    });
    format!("data: {chunk}\n\ndata: [DONE]\n\n")
}

/// Run a single turn without tools through the gateway with a known context
/// limit for the model, and return the `ChatCompletionRequest` the upstream
/// received.
async fn recorded_upstream_request(
    request: ResponsesRequest,
    context_limit: i64,
) -> ChatCompletionRequest {
    let upstream = MockUpstream::default();
    // The model is listed in the catalog so that it resolves to itself and
    // carries the context limit.
    upstream.set_supported_models([request.model.clone()]).await;
    upstream
        .set_context_limits([(request.model.clone(), context_limit)])
        .await;
    upstream
        .push_response(MockResponse::new("chat-1").text("hi").usage(5, 1, 6))
        .await;
    let gateway = test_gateway_with_config(
        upstream.clone(),
        MockSearch::default(),
        common::test_config(),
    );
    let _ = collect_stream(
        gateway
            .stream_responses(request)
            .await
            .expect("stream should start"),
    )
    .await;
    let mut requests = upstream.requests().await;
    assert_eq!(requests.len(), 1, "expected exactly one upstream chat POST");
    requests.remove(0)
}

/// The `max_output_tokens` the upstream received for `request`.
async fn recorded_max_output_tokens(request: ResponsesRequest, context_limit: i64) -> Option<i64> {
    recorded_upstream_request(request, context_limit)
        .await
        .max_output_tokens
}

#[tokio::test]
async fn preflight_margin_is_fixed_128() {
    // With a known context and a requested budget far above what fits, the sent
    // budget equals context - estimated input - 128.
    let mut request = base_request(vec![user_message("hello world")]);
    request.max_output_tokens = Some(1_000_000);
    let context_limit = 65_536;

    let recorded = recorded_upstream_request(request, context_limit).await;
    // `test_config` has `flatten_content` set.
    let expected = context_limit - estimate_from_recorded(&recorded, true) - MARGIN;
    assert_eq!(recorded.max_output_tokens, Some(expected));
}

#[tokio::test]
async fn preflight_keeps_lower_explicit_max_tokens() {
    // A requested budget below the available budget is left unchanged.
    let mut request = base_request(vec![user_message("hello world")]);
    request.max_output_tokens = Some(256);
    let context_limit = 65_536;

    let recorded = recorded_upstream_request(request, context_limit).await;
    let available = context_limit - estimate_from_recorded(&recorded, true) - MARGIN;
    assert!(
        available > 256,
        "test precondition: available must exceed request"
    );
    assert_eq!(recorded.max_output_tokens, Some(256));
}

#[tokio::test]
async fn preflight_caps_explicit_max_tokens_to_available() {
    // A requested budget above the available budget is reduced to exactly the
    // available budget. The expected value is derived from the recorded payload;
    // the request's own `max_output_tokens` is not part of the estimate.
    let mut request = base_request(vec![user_message("hello world")]);
    request.max_output_tokens = Some(1_000_000);
    let context_limit = 2_048;

    let recorded = recorded_upstream_request(request, context_limit).await;
    let available = context_limit - estimate_from_recorded(&recorded, true) - MARGIN;
    assert!(available > 0, "test precondition: some budget remains");
    // 1_000_000 is far above `available`, so the cap reduces it to `available`.
    assert_eq!(recorded.max_output_tokens, Some(available));
}

#[tokio::test]
async fn preflight_image_generation_tool_does_not_change_budget() {
    // The estimator counts the lowered tool set, and lowering drops an
    // `image_generation` tool. The tool therefore costs nothing: the cap is the
    // same with and without it, and it never causes a rejection.
    let context_limit = 4_096;

    let without_tool = {
        let mut request = base_request(vec![user_message("draw a cat")]);
        request.max_output_tokens = Some(1_000_000);
        recorded_max_output_tokens(request, context_limit).await
    };

    let with_image_tool = {
        let mut request = base_request(vec![user_message("draw a cat")]);
        request.max_output_tokens = Some(1_000_000);
        request.tools = vec![ToolSpec::ImageGeneration {
            output_format: Some("png".to_string()),
        }];
        recorded_max_output_tokens(request, context_limit).await
    };

    assert_eq!(
        with_image_tool, without_tool,
        "a stripped image_generation tool must not change the budget"
    );
}

#[tokio::test]
async fn preflight_image_generation_call_in_input_does_not_change_budget() {
    // Lowering drops `ResponseItem::ImageGenerationCall`, so an image-generation
    // call in the input costs nothing: the cap is the same with and without it,
    // and it never causes a rejection.
    let context_limit = 4_096;
    let big_result = "x".repeat(50_000); // large field that, if counted, would shrink the cap

    let without_call = {
        let mut request = base_request(vec![user_message("hello")]);
        request.max_output_tokens = Some(1_000_000);
        recorded_max_output_tokens(request, context_limit).await
    };

    let with_call = {
        let mut request = base_request(vec![
            user_message("hello"),
            ResponseItem::ImageGenerationCall {
                id: "ig_1".to_string(),
                status: "completed".to_string(),
                revised_prompt: Some("a very detailed revised prompt".to_string()),
                result: big_result,
            },
        ]);
        request.max_output_tokens = Some(1_000_000);
        recorded_max_output_tokens(request, context_limit).await
    };

    assert_eq!(
        with_call, without_call,
        "a dropped image_generation_call input item must not change the budget"
    );
}

#[tokio::test]
async fn preflight_reasoning_summary_does_not_change_budget() {
    // Lowering keeps `reasoning.effort` and drops `reasoning.summary`, so a large
    // summary costs nothing: the cap is the same with and without it, and it
    // never causes a rejection.
    let context_limit = 4_096;

    let without_summary = {
        let mut request = base_request(vec![user_message("hello")]);
        request.max_output_tokens = Some(1_000_000);
        recorded_max_output_tokens(request, context_limit).await
    };

    let with_big_summary = {
        let mut request = base_request(vec![user_message("hello")]);
        request.max_output_tokens = Some(1_000_000);
        request.reasoning = Some(ReasoningRequest {
            effort: Some("medium".to_string()),
            summary: Some("s".repeat(50_000)),
        });
        recorded_max_output_tokens(request, context_limit).await
    };

    assert_eq!(
        with_big_summary, without_summary,
        "a dropped reasoning.summary must not change the budget"
    );
}

#[tokio::test]
async fn preflight_multipart_text_budgets_like_flattened_string() {
    // `sanitize_chat_request` flattens a content array of text parts to a single
    // "a\nb" string before the request is sent. The estimate counts the flattened
    // body, so a message of several text parts gets the same budget as the
    // equivalent single string.
    let context_limit = 8_192;
    let part_a = "A".repeat(2_000);
    let part_b = "B".repeat(2_000);

    // Two `InputText` parts, lowered to a content array and then flattened.
    let multipart_budget = {
        let mut request = base_request(vec![ResponseItem::Message {
            id: None,
            role: "user".to_string(),
            content: vec![
                ContentItem::InputText {
                    text: part_a.clone(),
                },
                ContentItem::InputText {
                    text: part_b.clone(),
                },
            ],
            phase: None,
        }]);
        request.max_output_tokens = Some(1_000_000);
        recorded_max_output_tokens(request, context_limit).await
    };

    // One `InputText` whose text is the two parts joined.
    let flattened_budget = {
        let mut request = base_request(vec![user_message(&format!("{part_a}\n{part_b}"))]);
        request.max_output_tokens = Some(1_000_000);
        recorded_max_output_tokens(request, context_limit).await
    };

    assert!(
        multipart_budget.is_some(),
        "multi-part text must not cause a false 400"
    );
    assert_eq!(
        multipart_budget, flattened_budget,
        "multi-part text must budget identically to its flattened-string form"
    );
}

/// A configuration whose upstream is the wiremock server at `server_uri`.
fn config_for(server_uri: &str) -> Config {
    Config {
        upstream_base_url: v1_url(server_uri),
        brave_api_key: None,
        ..test_config()
    }
}

#[tokio::test]
async fn preflight_defers_estimated_context_exhaustion_to_upstream() {
    // The model reports a context window of 256 tokens, and the estimated input
    // plus the 128-token margin exceeds it. The estimate is approximate, so the
    // request is still sent and the upstream decides whether the prompt fits.
    let server = MockServer::start().await;

    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"id": "tiny-ctx", "max_model_len": 256}]
        })))
        .mount(&server)
        .await;

    // The upstream accepts the request.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string("data: [DONE]\n\n"),
        )
        .mount(&server)
        .await;

    // An input of about 900 characters lowers to a user message of at least 225
    // estimated tokens, which with the 128-token margin exceeds the window.
    let big_input = "overflow ".repeat(100);
    let app = llmconduit::build_app(config_for(&server.uri())).await;
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "tiny-ctx",
                        "stream": false,
                        "input": big_input,
                    })
                    .to_string(),
                ))
                .expect("request"),
        )
        .await
        .expect("response");

    assert_eq!(response.status().as_u16(), 200);

    let chat_posts = server
        .received_requests()
        .await
        .expect("requests")
        .into_iter()
        .filter(|request| {
            request.method.as_str() == "POST" && request.url.path() == "/v1/chat/completions"
        })
        .count();
    assert_eq!(
        chat_posts, 1,
        "the provider tokenizer/reactive retry path must decide actual overflow"
    );
}

/// With `upstreams` configured, budgeting reads the context limit of the
/// selected provider from the routing layer's `BackendCandidatePlan`, which is
/// built from that provider's `/v1/models`. An explicit `max_output_tokens` is
/// capped to the provider's window minus the estimated input and the margin.
#[tokio::test]
async fn preflight_routing_caps_against_provider_context_window() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"id": "routed-model", "max_model_len": 4_096}]
        })))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(minimal_chat_sse_body()),
        )
        .mount(&server)
        .await;

    let mut config = config_for(&server.uri());
    config.upstreams = vec![upstream_config("routed", v1_url(&server.uri()))];

    let app = llmconduit::build_app(config).await;
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "routed-model",
                        "stream": false,
                        "input": "hello",
                        "max_output_tokens": 1_000_000,
                    })
                    .to_string(),
                ))
                .expect("request"),
        )
        .await
        .expect("response");
    assert_eq!(
        response.status().as_u16(),
        200,
        "request within the routed window must succeed"
    );
    // The request the wiremock upstream received carries the capped budget. No
    // recorded `ChatCompletionRequest` is available here to compute the exact
    // value from, so the cap is checked to lie between zero and the provider's
    // window of 4_096.
    let chat_posts: Vec<_> = server
        .received_requests()
        .await
        .expect("requests")
        .into_iter()
        .filter(|request| {
            request.method.as_str() == "POST" && request.url.path() == "/v1/chat/completions"
        })
        .collect();
    assert_eq!(chat_posts.len(), 1, "exactly one upstream chat POST");
    let posted: serde_json::Value =
        serde_json::from_slice(&chat_posts[0].body).expect("posted json");
    // `max_output_tokens` serializes as `max_tokens` on the chat wire.
    let capped = posted["max_tokens"].as_i64().expect("cap present");
    assert!(
        capped > 0 && capped < 4_096,
        "budget capped against the routing provider's 4_096 window: got {capped}"
    );
}

/// With top-level `fallback_upstreams` and no `upstreams` or `model_routes`,
/// `is_plain_single_provider()` is false and the candidate plan of
/// `FailoverUpstreamClient` carries no context limits. Budgeting then does
/// nothing, even though the primary's `/v1/models` reports a window, and an
/// upstream overflow error is left to the shrink-and-retry path.
#[tokio::test]
async fn preflight_top_level_failover_no_ops_without_candidate_limit() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"id": "primary-model", "max_model_len": 4_096}]
        })))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(minimal_chat_sse_body()),
        )
        .mount(&server)
        .await;

    let mut config = config_for(&server.uri());
    config.fallback_upstreams = vec![FallbackUpstreamConfig {
        upstream_model: Some("fallback-model".to_string()),
        ..fallback_upstream_config("fallback", v1_url(&server.uri()))
    }];
    // Top-level `fallback_upstreams` make the primary the first provider of a
    // `FailoverUpstreamClient` and the fallback the second.
    assert!(!config.is_plain_single_provider());

    let app = llmconduit::build_app(config).await;
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "primary-model",
                        "stream": false,
                        "input": "hello",
                        "max_output_tokens": 1_000_000,
                    })
                    .to_string(),
                ))
                .expect("request"),
        )
        .await
        .expect("response");
    assert_eq!(
        response.status().as_u16(),
        200,
        "no false 400 in top-level-failover mode without a candidate limit"
    );
    let chat_posts: Vec<_> = server
        .received_requests()
        .await
        .expect("requests")
        .into_iter()
        .filter(|request| {
            request.method.as_str() == "POST" && request.url.path() == "/v1/chat/completions"
        })
        .collect();
    assert_eq!(chat_posts.len(), 1, "exactly one upstream chat POST");
    let posted: serde_json::Value =
        serde_json::from_slice(&chat_posts[0].body).expect("posted json");
    // Budgeting did nothing: the requested value is sent uncapped.
    assert_eq!(
        posted["max_tokens"].as_i64(),
        Some(1_000_000),
        "top-level-failover with no candidate limit ⇒ budgeting no-op (uncapped)"
    );
}
