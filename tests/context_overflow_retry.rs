//! The retry after an upstream rejects a request for exceeding the context
//! window.
//!
//! The first tests call [`llmconduit::upstream::classify_context_overflow`]
//! directly. Each known overflow message yields the recomputed
//! `max_completion_tokens`, clamped to the configured floor, and any other
//! text yields `None`, so no retry happens.
//!
//! The remaining tests run the gateway against a wiremock upstream: an
//! overflow response leads to exactly one retry with the reduced budget, a
//! second overflow is a terminal error that does not fail over, and both
//! requests are written to the request log.

mod common;

use axum::body::Body;
use axum::http::Request;
use common::chat_text_sse_body;
use common::fallback_upstream_config;
use common::test_config;
use common::v1_url;
use llmconduit::config::Config;
use llmconduit::config::FallbackUpstreamConfig;
use llmconduit::upstream::classify_context_overflow;
use serde_json::Value;
use serde_json::json;
use tower::ServiceExt;
use uuid::Uuid;
use wiremock::matchers::method;
use wiremock::matchers::path;
use wiremock::{Mock, MockServer, ResponseTemplate};

const MIN_FLOOR: i64 = 4096;

#[test]
fn detects_completion_token_limit() {
    let error_body = "max_completion_tokens=250000 cannot be greater than max_model_len=202,752";

    let retry = classify_context_overflow(error_body, MIN_FLOOR, None).expect("retry decision");

    assert_eq!(retry.reason, "completion_limit");
    assert_eq!(retry.ctx_limit, 202752);
    assert_eq!(retry.input_tokens, None);
    // ctx_limit - CONTEXT_RETRY_MARGIN(100), no input estimate available.
    assert_eq!(retry.max_completion_tokens, 202652);
}

#[test]
fn uses_available_context_for_completion_token_limit() {
    let error_body = "max_completion_tokens=250000 cannot be greater than max_model_len=202,752";

    let retry =
        classify_context_overflow(error_body, MIN_FLOOR, Some(139000)).expect("retry decision");

    assert_eq!(retry.reason, "completion_limit");
    assert_eq!(retry.ctx_limit, 202752);
    assert_eq!(retry.input_tokens, Some(139000));
    // 202752 - 100 - 139000.
    assert_eq!(retry.max_completion_tokens, 63652);
}

#[test]
fn detects_vllm_context_limit() {
    let error_body = "This model's maximum context length is 202752 tokens. \
        However, you requested 64000 output tokens and your prompt contains 139000 input tokens.";

    let retry = classify_context_overflow(error_body, MIN_FLOOR, None).expect("retry decision");

    assert_eq!(retry.reason, "context_limit");
    assert_eq!(retry.ctx_limit, 202752);
    assert_eq!(retry.input_tokens, Some(139000));
    assert!(!retry.input_tokens_is_lower_bound);
    // 202752 - 100 - 139000.
    assert_eq!(retry.max_completion_tokens, 63652);
}

#[test]
fn detects_vllm_at_least_context_limit() {
    let error_body = "This model's maximum context length is 65536 tokens. \
        However, you requested 64000 output tokens and your prompt contains at least 1537 input tokens, \
        for a total of at least 65537 tokens. Please reduce the length of the input prompt or the number \
        of requested output tokens. (parameter=input_tokens, value=1537)";

    let retry = classify_context_overflow(error_body, MIN_FLOOR, None).expect("retry decision");

    assert_eq!(retry.reason, "context_limit");
    assert_eq!(retry.ctx_limit, 65536);
    assert_eq!(retry.input_tokens, Some(1537));
    assert!(retry.input_tokens_is_lower_bound);
    // Lower-bound margin (1024): 65536 - 1024 - 1537.
    assert_eq!(retry.max_completion_tokens, 62975);
}

#[test]
fn uses_larger_margin_for_vllm_at_least_boundary_error() {
    let error_body = "This model's maximum context length is 262144 tokens. \
        However, you requested 63798 output tokens and your prompt contains at least 198347 input tokens, \
        for a total of at least 262145 tokens. Please reduce the length of the input prompt or the number \
        of requested output tokens. (parameter=input_tokens, value=198347)";

    let retry = classify_context_overflow(error_body, MIN_FLOOR, None).expect("retry decision");

    assert_eq!(retry.reason, "context_limit");
    assert_eq!(retry.ctx_limit, 262144);
    assert_eq!(retry.input_tokens, Some(198347));
    assert!(retry.input_tokens_is_lower_bound);
    // Lower-bound margin (1024): 262144 - 1024 - 198347.
    assert_eq!(retry.max_completion_tokens, 62773);
}

#[test]
fn detects_openai_compatible_context_limit() {
    let error_body = "This model's maximum context length is 202752 tokens. \
        However, you requested 203000 tokens (139000 in the messages, 64000 in the completion).";

    let retry = classify_context_overflow(error_body, MIN_FLOOR, None).expect("retry decision");

    assert_eq!(retry.reason, "context_limit");
    assert_eq!(retry.ctx_limit, 202752);
    assert_eq!(retry.input_tokens, Some(139000));
    // 202752 - 100 - 139000.
    assert_eq!(retry.max_completion_tokens, 63652);
}

#[test]
fn detects_openai_compatible_context_limit_in_the_prompt_variant() {
    // OpenAI words the overflow with "in the prompt" where other servers say "in
    // the messages". Both forms yield the same input (139000) and output (64000)
    // split.
    let error_body = "This model's maximum context length is 202752 tokens. \
        However, you requested 203000 tokens (139000 in the prompt, 64000 in the completion).";

    let retry = classify_context_overflow(error_body, MIN_FLOOR, None).expect("retry decision");

    assert_eq!(retry.reason, "context_limit");
    assert_eq!(retry.ctx_limit, 202752);
    assert_eq!(retry.input_tokens, Some(139000));
    // 202752 - 100 - 139000.
    assert_eq!(retry.max_completion_tokens, 63652);
}

#[test]
fn detects_requested_token_count_context_limit() {
    let error_body = "Requested token count exceeds the model's maximum context length of 202752 tokens. \
        You requested a total of 206272 tokens: 142272 tokens from the input messages \
        and 64000 tokens for the completion. Please reduce the number of tokens in the \
        input messages or the completion to fit within the limit.";

    let retry = classify_context_overflow(error_body, MIN_FLOOR, None).expect("retry decision");

    assert_eq!(retry.reason, "context_limit");
    assert_eq!(retry.ctx_limit, 202752);
    assert_eq!(retry.input_tokens, Some(142272));
    // 202752 - 100 - 142272.
    assert_eq!(retry.max_completion_tokens, 60380);
}

#[test]
fn respects_min_completion_token_floor() {
    let error_body = "This model's maximum context length is 202752 tokens. \
        However, you requested 64000 output tokens and your prompt contains 202000 input tokens.";

    let retry = classify_context_overflow(error_body, MIN_FLOOR, None).expect("retry decision");

    // 202752 - 100 - 202000 = 652, clamped up to the configured floor.
    assert_eq!(retry.max_completion_tokens, MIN_FLOOR);
}

#[test]
fn ignores_unrelated_errors() {
    assert_eq!(
        classify_context_overflow("backend is unavailable", MIN_FLOOR, None),
        None
    );
}

#[test]
fn ignores_unrelated_body_that_merely_mentions_token_keywords() {
    // A validation error that names the max-token parameters, with numbers next
    // to them, but is not a context-window overflow. The classifier requires the
    // overflow wording, so the result is `None`.
    let error_body = "Invalid request: parameter max_completion_tokens=64000 is not allowed \
        together with max_model_len=202752 for this deployment; remove one of them.";

    assert_eq!(
        classify_context_overflow(error_body, MIN_FLOOR, None),
        None,
        "an unrelated error mentioning max_completion_tokens/max_model_len must not trigger a retry"
    );
}

#[test]
fn ignores_body_with_overflow_anchors_but_no_requested_token_count_exceeds() {
    // The "Requested token count exceeds" form requires that literal phrase. A
    // body that only carries "maximum context length of ..." and "tokens from
    // input messages" is not an overflow.
    let error_body = "Configuration error: the maximum context length of 202752 tokens \
        was computed from 142272 tokens from input messages and the reserved completion \
        budget; adjust your deployment, this is not a per-request limit.";

    assert_eq!(
        classify_context_overflow(error_body, MIN_FLOOR, None),
        None,
        "anchors without the literal 'requested token count exceeds' must not trigger a retry"
    );
}

#[test]
fn ignores_requested_total_anchors_without_requested_token_count_exceeds_literal() {
    // The "requested a total of" form requires the leading literal `Requested
    // token count exceeds`. This body carries every other phrase of the form:
    // "maximum context length of N tokens", "requested a total of N tokens", "N
    // tokens from input messages" and "N tokens for the completion". It is a
    // validation error about a different field ("temperature") and lacks the
    // leading literal, so the result is `None`.
    let error_body = "Diagnostics: maximum context length of 202752 tokens. You requested \
        a total of 206272 tokens: 142272 tokens from input messages and 64000 tokens for \
        the completion, but the rejected field was temperature.";

    assert_eq!(
        classify_context_overflow(error_body, MIN_FLOOR, None),
        None,
        "all 'requested a total of' anchors present but the leading 'requested token count \
         exceeds' literal absent must not trigger a retry"
    );
}

#[test]
fn ignores_vllm_combined_anchors_without_requested_output_tokens_literal() {
    // The vLLM form with input and output counts requires the request-side
    // literal `requested N output tokens`. This body says "we reserved N output
    // tokens" and otherwise carries "maximum context length is ...", "output
    // tokens" and "prompt contains ... input tokens", so the result is `None`.
    let error_body = "Capacity note: this model's maximum context length is 202752 tokens. \
        We reserved 64000 output tokens for streaming; the cached prompt contains \
        139000 input tokens from a prior turn. This is informational, not a limit.";

    assert_eq!(
        classify_context_overflow(error_body, MIN_FLOOR, None),
        None,
        "generic combined anchors without the 'requested N output tokens' literal must not retry"
    );
}

#[test]
fn ignores_vllm_combined_when_request_side_follows_context_side() {
    // The vLLM form requires the request-side clause before the context-side
    // clause. Here `requested N output tokens` follows `prompt contains N input
    // tokens`, so the result is `None`.
    let error_body = "This model's maximum context length is 202752 tokens. The prompt contains \
        139000 input tokens, which is fine; separately you requested 64000 output tokens earlier.";

    assert_eq!(
        classify_context_overflow(error_body, MIN_FLOOR, None),
        None,
        "out-of-order combined clauses (context side before request side) must not retry"
    );
}

#[test]
fn ignores_openai_compatible_anchors_without_completion_clause() {
    // The OpenAI-compatible form requires `requested N tokens` and the `in the
    // completion` half of the parenthetical. A body with only "maximum context
    // length is ..." and "in the messages" is not an overflow.
    let error_body = "Diagnostics: this model's maximum context length is 202752 tokens. \
        We counted 139000 tokens in the messages cache for telemetry purposes. No request was rejected.";

    assert_eq!(
        classify_context_overflow(error_body, MIN_FLOOR, None),
        None,
        "OpenAI-compatible anchors without the 'requested N tokens' + 'in the completion' literals must not retry"
    );
}

#[test]
fn ignores_openai_compatible_when_clauses_out_of_order() {
    // The OpenAI-compatible form requires the order requested, messages,
    // completion. Here the completion clause precedes the messages clause, so the
    // result is `None`.
    let error_body = "This model's maximum context length is 202752 tokens. However, you requested \
        203000 tokens; 64000 in the completion budget were set before 139000 in the messages were tallied.";

    assert_eq!(
        classify_context_overflow(error_body, MIN_FLOOR, None),
        None,
        "out-of-order OpenAI-compatible clauses (completion before messages) must not retry"
    );
}

#[test]
fn ignores_requested_without_adjacent_token_count() {
    // The OpenAI-compatible form requires a number directly after "requested".
    // This body carries "maximum context length is N tokens", the word
    // "requested" and a parenthetical with "in the prompt" and "in the
    // completion", but reads "requested operation", so the result is `None`.
    let error_body = "Invalid requested operation. This model's maximum context length is 202752 \
        tokens. Diagnostics: 139000 in the prompt, 64000 in the completion.";

    assert_eq!(
        classify_context_overflow(error_body, MIN_FLOOR, None),
        None,
        "a body whose 'requested' is not adjacent to 'N tokens' must not trigger a retry"
    );
}

#[test]
fn custom_floor_clamps_reduced_budget() {
    // A floor above the available budget wins.
    let error_body = "This model's maximum context length is 202752 tokens. \
        However, you requested 64000 output tokens and your prompt contains 200000 input tokens.";

    let retry = classify_context_overflow(error_body, 8192, None).expect("retry decision");

    // 202752 - 100 - 200000 = 2652, clamped up to 8192.
    assert_eq!(retry.max_completion_tokens, 8192);
}

fn config_for(server_uri: &str) -> Config {
    Config {
        upstream_base_url: v1_url(server_uri),
        brave_api_key: None,
        ..test_config()
    }
}

/// The upstream answers the first chat POST with a context-limit 400 and the
/// retry with 200. The client shrinks `max_completion_tokens` and retries
/// exactly once, so there are two POSTs, and the turn succeeds. The reduced
/// budget is checked on the body of the second request.
#[tokio::test]
async fn upstream_context_limit_400_then_200_retries_once_with_reduced_budget() {
    let server = MockServer::start().await;

    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"id": "test-model"}]
        })))
        .mount(&server)
        .await;

    // First chat POST -> context-limit 400. ctx=65536, input=1000,
    // margin=100 => reduced budget = 65536 - 100 - 1000 = 64436.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(400).set_body_string(
            "This model's maximum context length is 65536 tokens. However, you requested \
             250000 output tokens and your prompt contains 1000 input tokens.",
        ))
        .up_to_n_times(1)
        .with_priority(1)
        .mount(&server)
        .await;

    // Retry -> 200 with a normal SSE body.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(chat_text_sse_body("chat-retry", "hello after retry")),
        )
        .with_priority(2)
        .mount(&server)
        .await;

    let app = llmconduit::build_app(config_for(&server.uri())).await;
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "test-model",
                        "stream": false,
                        "max_tokens": 250000,
                        "messages": [{"role": "user", "content": "hi"}]
                    })
                    .to_string(),
                ))
                .expect("request"),
        )
        .await
        .expect("response");

    assert_eq!(response.status().as_u16(), 200, "turn should succeed");
    let body_bytes = axum::body::to_bytes(response.into_body(), 64 * 1024)
        .await
        .expect("read body");
    let body: Value = serde_json::from_slice(&body_bytes).expect("json body");
    assert_eq!(
        body["choices"][0]["message"]["content"].as_str(),
        Some("hello after retry")
    );

    let chat_requests: Vec<_> = server
        .received_requests()
        .await
        .expect("requests")
        .into_iter()
        .filter(|request| {
            request.method.as_str() == "POST" && request.url.path() == "/v1/chat/completions"
        })
        .collect();

    // One retry: the original POST and a single repeat.
    assert_eq!(
        chat_requests.len(),
        2,
        "expected exactly one shrink-and-retry"
    );

    let first: Value = serde_json::from_slice(&chat_requests[0].body).expect("first body json");
    assert_eq!(
        first["max_tokens"].as_i64(),
        Some(250000),
        "first attempt keeps the caller's requested budget"
    );

    let retried: Value = serde_json::from_slice(&chat_requests[1].body).expect("retry body json");
    assert_eq!(
        retried["max_tokens"].as_i64(),
        Some(64436),
        "retry carries the reduced completion budget"
    );
}

/// A max-token alias configured in `upstream_chat_kwargs`
/// (`max_completion_tokens`) is sent in the request's `extra_body` when the
/// caller sets no max-token field. The retry after an overflow sets the
/// reduced `max_output_tokens`, serialized as `max_tokens`, and removes the
/// alias, so the retried body carries the reduced `max_tokens` and no alias.
#[tokio::test]
async fn retry_strips_max_token_aliases_from_extra_body() {
    let server = MockServer::start().await;

    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"id": "test-model"}]
        })))
        .mount(&server)
        .await;

    // First chat POST -> context-limit 400. ctx=65536, input=1000,
    // margin=100 => reduced budget = 65536 - 100 - 1000 = 64436.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(400).set_body_string(
            "This model's maximum context length is 65536 tokens. However, you requested \
             250000 output tokens and your prompt contains 1000 input tokens.",
        ))
        .up_to_n_times(1)
        .with_priority(1)
        .mount(&server)
        .await;

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(chat_text_sse_body("chat-retry", "hello after retry")),
        )
        .with_priority(2)
        .mount(&server)
        .await;

    let mut config = config_for(&server.uri());
    // A max-token alias as a configured default. The caller sends no max-token
    // field, so the alias is in the first request's `extra_body`.
    config.upstream_chat_kwargs =
        serde_json::Map::from_iter([("max_completion_tokens".to_string(), json!(250000))]);

    let app = llmconduit::build_app(config).await;
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "test-model",
                        "stream": false,
                        "messages": [{"role": "user", "content": "hi"}]
                    })
                    .to_string(),
                ))
                .expect("request"),
        )
        .await
        .expect("response");

    assert_eq!(response.status().as_u16(), 200, "turn should succeed");

    let chat_requests: Vec<_> = server
        .received_requests()
        .await
        .expect("requests")
        .into_iter()
        .filter(|request| {
            request.method.as_str() == "POST" && request.url.path() == "/v1/chat/completions"
        })
        .collect();
    assert_eq!(
        chat_requests.len(),
        2,
        "expected exactly one shrink-and-retry"
    );

    // First attempt: the configured alias is present and no typed field is set.
    let first: Value = serde_json::from_slice(&chat_requests[0].body).expect("first body json");
    assert_eq!(
        first["max_completion_tokens"].as_i64(),
        Some(250000),
        "first attempt carries the configured alias default"
    );

    // Retry: only the reduced `max_tokens` is present, and no alias.
    let retried: Value = serde_json::from_slice(&chat_requests[1].body).expect("retry body json");
    assert_eq!(
        retried["max_tokens"].as_i64(),
        Some(64436),
        "retry carries the reduced completion budget on the typed field"
    );
    assert!(
        retried.get("max_completion_tokens").is_none(),
        "retry must strip the stale max_completion_tokens alias"
    );
    assert!(
        retried.get("max_output_tokens").is_none(),
        "retry must not leak a max_output_tokens alias"
    );
}

/// An overflow that persists after the single retry is a property of the
/// request, not a provider failure. With a fallback upstream configured the
/// turn fails with a terminal error: the same oversized prompt is not sent to
/// the fallback.
#[tokio::test]
async fn persistent_overflow_after_retry_does_not_fail_over_to_next_provider() {
    let primary = MockServer::start().await;
    let fallback = MockServer::start().await;

    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"id": "primary-model"}]
        })))
        .mount(&primary)
        .await;

    // The primary answers both the first POST and the retry with an overflow.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(400).set_body_string(
            "This model's maximum context length is 65536 tokens. However, you requested \
             250000 output tokens and your prompt contains 1000 input tokens.",
        ))
        .mount(&primary)
        .await;

    // The fallback would succeed. It is never reached.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(chat_text_sse_body("chat-retry", "hello after retry")),
        )
        .mount(&fallback)
        .await;

    let mut config = config_for(&primary.uri());
    config.upstream_model = Some("primary-model".to_string());
    config.fallback_upstreams = vec![FallbackUpstreamConfig {
        upstream_model: Some("fallback-model".to_string()),
        ..fallback_upstream_config("fallback", v1_url(&fallback.uri()))
    }];

    let app = llmconduit::build_app(config).await;
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "primary-model",
                        "stream": false,
                        "max_tokens": 250000,
                        "messages": [{"role": "user", "content": "hi"}]
                    })
                    .to_string(),
                ))
                .expect("request"),
        )
        .await
        .expect("response");

    // A terminal upstream error (502), not a 200 served by the fallback.
    assert_eq!(
        response.status().as_u16(),
        502,
        "a persistent overflow must surface terminally, not succeed via failover"
    );
    let body_bytes = axum::body::to_bytes(response.into_body(), 64 * 1024)
        .await
        .expect("read body");
    let body: Value = serde_json::from_slice(&body_bytes).expect("json body");
    assert!(
        body["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("persisted after shrink-and-retry")),
        "error should describe the persistent overflow, got: {body}"
    );

    // The primary received the original POST and one retry.
    let primary_posts = primary
        .received_requests()
        .await
        .expect("primary requests")
        .into_iter()
        .filter(|request| {
            request.method.as_str() == "POST" && request.url.path() == "/v1/chat/completions"
        })
        .count();
    assert_eq!(
        primary_posts, 2,
        "primary should get exactly one shrink-and-retry (2 POSTs)"
    );

    // The fallback received no request.
    let fallback_posts = fallback
        .received_requests()
        .await
        .expect("fallback requests")
        .into_iter()
        .filter(|request| {
            request.method.as_str() == "POST" && request.url.path() == "/v1/chat/completions"
        })
        .count();
    assert_eq!(
        fallback_posts, 0,
        "a same-provider context overflow must NOT fail over to the next provider"
    );
}

/// Both the original POST and the retry with the reduced budget are written to
/// the JSONL request log. The file holds two lines, the original budget and
/// then the reduced one, and `analyze-log` reports the `max_tokens` change
/// between them.
#[tokio::test]
async fn shrink_and_retry_post_is_logged() {
    let server = MockServer::start().await;

    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"id": "test-model"}]
        })))
        .mount(&server)
        .await;

    // First chat POST -> context-limit 400. ctx=65536, input=1000,
    // margin=100 => reduced budget = 65536 - 100 - 1000 = 64436.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(400).set_body_string(
            "This model's maximum context length is 65536 tokens. However, you requested \
             250000 output tokens and your prompt contains 1000 input tokens.",
        ))
        .up_to_n_times(1)
        .with_priority(1)
        .mount(&server)
        .await;

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(chat_text_sse_body("chat-retry", "hello after retry")),
        )
        .with_priority(2)
        .mount(&server)
        .await;

    let log_path = std::env::temp_dir().join(format!(
        "llmconduit-retry-log-{}.jsonl",
        Uuid::new_v4().simple()
    ));
    let mut config = config_for(&server.uri());
    config.upstream_request_log_path = Some(log_path.clone());

    let app = llmconduit::build_app(config).await;
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "test-model",
                        "stream": false,
                        "max_tokens": 250000,
                        "messages": [{"role": "user", "content": "hi"}]
                    })
                    .to_string(),
                ))
                .expect("request"),
        )
        .await
        .expect("response");

    assert_eq!(response.status().as_u16(), 200, "turn should succeed");
    let _ = axum::body::to_bytes(response.into_body(), 64 * 1024)
        .await
        .expect("read body");

    let logged = std::fs::read_to_string(&log_path).expect("read request log");
    let lines: Vec<&str> = logged.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(
        lines.len(),
        2,
        "both the original and the retry POST must be logged, got: {logged}"
    );

    let first: Value = serde_json::from_str(lines[0]).expect("first logged request");
    assert_eq!(
        first["max_tokens"].as_i64(),
        Some(250000),
        "first logged request keeps the caller's budget"
    );
    let retried: Value = serde_json::from_str(lines[1]).expect("retried logged request");
    assert_eq!(
        retried["max_tokens"].as_i64(),
        Some(64436),
        "second logged request carries the reduced retry budget"
    );

    // `analyze-log` compares consecutive request lines, so the reduced budget
    // appears as a changed `max_tokens` path.
    let report = llmconduit::request_log::analyze_request_log(&log_path, 10).expect("analyze log");
    assert!(
        report.contains("$.max_tokens"),
        "analyze-log should report the reduced-budget retry diff, got: {report}"
    );

    let _ = std::fs::remove_file(&log_path);
}
