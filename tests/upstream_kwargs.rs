//! Kwargs on the request sent upstream: configured defaults against explicit
//! request values, and the `chat_template_kwargs` of a template family.
//!
//! An explicit request field wins over a configured `upstream_chat_kwargs`
//! default, and the default's key is removed instead of being sent twice.
//!
//! The template family is detected from the model the upstream receives, by a
//! case-insensitive match on the model id or from a `template_family`
//! setting. A Kimi model gets `thinking` and `preserve_thinking`, a DeepSeek
//! model gets `enable_thinking`. These merge with configured kwargs, and a
//! request's own `extra_body.chat_template_kwargs` wins over both.
//!
//! Reasoning an upstream emits reaches a Chat Completions client as
//! `reasoning_content` whether or not the request asked for reasoning.
//!
//! The tests drive the gateway with `MockUpstream` and inspect the serialized
//! upstream request, so a value is found whether it is a typed field or part
//! of the flattened `extra_body`.

mod common;

use common::MockResponse;
use common::MockSearch;
use common::MockUpstream;
use common::base_request;
use common::collect_stream;
use common::done_items;
use common::test_config;
use common::test_gateway_with_config;
use common::user_message;
use futures::StreamExt;
use llmconduit::adapters::chat_completions;
use llmconduit::adapters::chat_completions::ChatCompletionStreamConverter;
use llmconduit::adapters::chat_completions::ChatSseEvent;
use llmconduit::models::chat::ChatCompletionRequest;
use llmconduit::models::responses::ResponseItem;
use serde_json::json;

/// A configuration whose `upstream_chat_kwargs` set `temperature` to 0.1.
fn config_with_default_temperature() -> llmconduit::config::Config {
    let mut config = test_config();
    let mut kwargs = serde_json::Map::new();
    kwargs.insert("temperature".to_string(), json!(0.1));
    config.upstream_chat_kwargs = kwargs;
    config
}

/// A request for `model` without `reasoning`. `test_config` has no
/// `upstream_model` and the mock catalog is empty, so the upstream receives
/// `model` unchanged.
fn inactive_request_for_model(model: &str) -> llmconduit::models::responses::ResponsesRequest {
    let mut request = base_request(vec![user_message("hello")]);
    request.model = model.to_string();
    request.reasoning = None;
    request
}

async fn run_and_capture_upstream_body(
    config: llmconduit::config::Config,
    request: llmconduit::models::responses::ResponsesRequest,
) -> serde_json::Value {
    let upstream = MockUpstream::default();
    upstream
        .push_response(MockResponse::new("chat-1").text("hi").usage(5, 1, 6))
        .await;
    let gateway = test_gateway_with_config(upstream.clone(), MockSearch::default(), config);
    let _ = collect_stream(gateway.stream_responses(request).await.expect("stream")).await;
    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1, "exactly one upstream request");
    serde_json::to_value(&requests[0]).expect("serialize upstream request")
}

/// An explicit request temperature overrides the configured default.
#[tokio::test]
async fn explicit_request_temperature_beats_configured_default() {
    let mut request = base_request(vec![user_message("hello")]);
    request.temperature = Some(0.9);

    let body = run_and_capture_upstream_body(config_with_default_temperature(), request).await;

    assert_eq!(
        body["temperature"],
        json!(0.9),
        "explicit request temperature must win over the configured 0.1 default"
    );
}

/// When the request omits temperature, the configured default is applied.
#[tokio::test]
async fn configured_default_temperature_applies_when_request_omits_it() {
    let mut request = base_request(vec![user_message("hello")]);
    request.temperature = None;

    let body = run_and_capture_upstream_body(config_with_default_temperature(), request).await;

    assert_eq!(
        body["temperature"],
        json!(0.1),
        "configured default temperature should flow upstream when request omits it"
    );
}

/// A Kimi-family backend is always sent `thinking: true`, also when the
/// request has no `reasoning`, so that its reasoning stays out of the text.
#[tokio::test]
async fn kimi_backend_forces_thinking_kwargs() {
    let request = inactive_request_for_model("kimi-k2-instruct");
    let body = run_and_capture_upstream_body(test_config(), request).await;
    assert_eq!(body["chat_template_kwargs"]["thinking"], json!(true));
    assert_eq!(
        body["chat_template_kwargs"]["preserve_thinking"],
        json!(true)
    );
}

/// A DeepSeek-family backend is sent `enable_thinking` and `reasoning_effort`.
#[tokio::test]
async fn deepseek_backend_injects_enable_thinking() {
    let mut request = base_request(vec![user_message("hello")]);
    request.model = "deepseek-v3".to_string();
    let body = run_and_capture_upstream_body(test_config(), request).await;
    assert_eq!(body["chat_template_kwargs"]["enable_thinking"], json!(true));
    // `base_request` asks for `medium` effort, which is sent upstream as `high`
    // and repeated in the DeepSeek `chat_template_kwargs`.
    assert_eq!(
        body["chat_template_kwargs"]["reasoning_effort"],
        json!("high")
    );
}

/// The family is detected from the resolved model id case-insensitively: an
/// upper-case or mixed-case `Kimi` id gets the Kimi kwargs.
#[tokio::test]
async fn family_detection_is_case_insensitive_on_resolved_model() {
    let request = inactive_request_for_model("Moonshot-KIMI-K2");
    let body = run_and_capture_upstream_body(test_config(), request).await;
    assert_eq!(body["chat_template_kwargs"]["thinking"], json!(true));
}

/// A model of no known family, such as glm, gets no family kwargs.
#[tokio::test]
async fn unrecognized_family_injects_no_chat_template_kwargs() {
    let request = inactive_request_for_model("glm-5.1");
    let body = run_and_capture_upstream_body(test_config(), request).await;
    assert!(
        body.get("chat_template_kwargs").is_none()
            || body["chat_template_kwargs"].as_object().unwrap().is_empty(),
        "no family kwargs for an unrecognized model, got {:?}",
        body.get("chat_template_kwargs")
    );
}

/// A `template_family` override forces the family regardless of model name:
/// a glm-named model configured as `kimi` gets Kimi kwargs.
#[tokio::test]
async fn template_family_override_forces_family_regardless_of_name() {
    let mut config = test_config();
    config.template_family = Some("kimi".to_string());
    let request = inactive_request_for_model("glm-5.1");
    let body = run_and_capture_upstream_body(config, request).await;
    assert_eq!(body["chat_template_kwargs"]["thinking"], json!(true));
    assert_eq!(
        body["chat_template_kwargs"]["preserve_thinking"],
        json!(true)
    );
}

/// The resolved model decides the family, not the configured `upstream_model`.
/// A `kimi` `upstream_model` that the backend does not serve resolves to the
/// served DeepSeek model, and the DeepSeek kwargs are injected.
#[tokio::test]
async fn resolved_model_wins_over_stale_configured_upstream_model() {
    let upstream = MockUpstream::default();
    // The backend serves only `deepseek-v3`. The configured `kimi-k2` matches
    // nothing, so resolution falls back to the served model.
    upstream.set_supported_models(["deepseek-v3"]).await;
    upstream
        .push_response(MockResponse::new("chat-1").text("hi").usage(5, 1, 6))
        .await;
    let mut config = test_config();
    config.upstream_model = Some("kimi-k2".to_string());
    let gateway = test_gateway_with_config(upstream.clone(), MockSearch::default(), config);
    let request = base_request(vec![user_message("hello")]);
    let _ = collect_stream(gateway.stream_responses(request).await.expect("stream")).await;

    let body = serde_json::to_value(&upstream.requests().await[0]).expect("serialize");
    assert_eq!(
        body["model"],
        json!("deepseek-v3"),
        "resolved to served model"
    );
    assert_eq!(body["chat_template_kwargs"]["enable_thinking"], json!(true));
    assert!(
        body["chat_template_kwargs"].get("thinking").is_none(),
        "DeepSeek contract must not carry the Kimi `thinking` key"
    );
}

/// A request's `extra_body.chat_template_kwargs` are merged over the family
/// defaults, and the request's value wins where both set a key.
#[tokio::test]
async fn request_chat_template_kwargs_override_family_default() {
    let mut request = inactive_request_for_model("kimi-k2");
    request.extra_body.insert(
        "chat_template_kwargs".to_string(),
        json!({ "thinking": false, "custom_flag": 1 }),
    );
    let body = run_and_capture_upstream_body(test_config(), request).await;
    // Request value wins on the conflicting key...
    assert_eq!(body["chat_template_kwargs"]["thinking"], json!(false));
    // ...the request-only key survives...
    assert_eq!(body["chat_template_kwargs"]["custom_flag"], json!(1));
    // ...and the non-conflicting injected family key is still present.
    assert_eq!(
        body["chat_template_kwargs"]["preserve_thinking"],
        json!(true)
    );
}

/// Family kwargs are merged into the configured `upstream_chat_kwargs`: a
/// configured key the family does not set is kept beside the Kimi keys.
#[tokio::test]
async fn family_kwargs_deep_merge_with_configured_upstream_kwargs() {
    let mut config = test_config();
    config.upstream_chat_kwargs.insert(
        "chat_template_kwargs".to_string(),
        json!({ "preserve_thinking": false, "configured_only": true }),
    );
    let request = inactive_request_for_model("kimi-k2");
    let body = run_and_capture_upstream_body(config, request).await;
    // Kimi forces `thinking: true` and overrides the configured
    // `preserve_thinking`.
    assert_eq!(body["chat_template_kwargs"]["thinking"], json!(true));
    assert_eq!(
        body["chat_template_kwargs"]["preserve_thinking"],
        json!(true)
    );
    // The configured key that the family does not set is kept.
    assert_eq!(body["chat_template_kwargs"]["configured_only"], json!(true));
}

/// A Kimi backend that emits reasoning as a nested `thinking` object gets the
/// Kimi kwargs on its request, and the nested object is converted to a
/// reasoning item with its text and signature.
#[tokio::test]
async fn kimi_nested_thinking_chunk_reshaped_to_flat_reasoning() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(
            MockResponse::new("chat-1")
                .thinking("hidden chain", "sig_xyz")
                .text("final answer")
                .usage(5, 2, 7),
        )
        .await;
    let gateway = test_gateway_with_config(upstream.clone(), MockSearch::default(), test_config());
    let request = inactive_request_for_model("kimi-k2");
    let events = collect_stream(gateway.stream_responses(request).await.expect("stream")).await;

    // The upstream request carried the Kimi kwargs.
    let sent = serde_json::to_value(&upstream.requests().await[0]).expect("serialize");
    assert_eq!(sent["chat_template_kwargs"]["thinking"], json!(true));

    // The nested `thinking` object became a reasoning item with its content and
    // signature.
    let items = done_items(&events);
    let reasoning = items
        .iter()
        .find_map(|item| match item {
            ResponseItem::Reasoning {
                content,
                encrypted_content,
                ..
            } => Some((content.clone(), encrypted_content.clone())),
            _ => None,
        })
        .expect("a reasoning item in the output");
    let (content, signature) = reasoning;
    let flat_text = content
        .and_then(|items| items.into_iter().next())
        .map(|item| match item {
            llmconduit::models::responses::ReasoningContentItem::ReasoningText { text }
            | llmconduit::models::responses::ReasoningContentItem::Text { text } => text,
        })
        .unwrap_or_default();
    assert_eq!(flat_text, "hidden chain");
    assert_eq!(signature.as_deref(), Some("sig_xyz"));
}

/// A Chat Completions request for `model`. Without `reasoning_effort` the
/// client does not ask for reasoning.
fn chat_request(model: &str, reasoning_effort: Option<&str>) -> ChatCompletionRequest {
    ChatCompletionRequest {
        model: model.to_string(),
        messages: vec![llmconduit::models::chat::ChatMessage {
            role: "user".to_string(),
            content: Some(json!("hello")),
            tool_call_id: None,
            name: None,
            reasoning_content: None,
            thinking: None,
            tool_calls: None,
        }],
        stream: true,
        tools: None,
        tool_choice: None,
        parallel_tool_calls: Some(false),
        reasoning_effort: reasoning_effort.map(ToString::to_string),
        response_format: None,
        stream_options: None,
        temperature: None,
        top_p: None,
        max_output_tokens: None,
        frequency_penalty: None,
        presence_penalty: None,
        stop: None,
        extra_body: std::collections::BTreeMap::new(),
    }
}

/// Run a Chat Completions request the way `post_chat_completions` does:
/// convert it to a Responses request, stream it through the gateway, and
/// encode the events with the Chat stream converter. Returns the upstream
/// request body and the `reasoning_content` strings of the Chat stream.
async fn run_chat_path(request: ChatCompletionRequest) -> (serde_json::Value, Vec<String>) {
    let upstream = MockUpstream::default();
    upstream
        .push_response(
            MockResponse::new("chat-1")
                .reasoning("secret thinking")
                .text("visible answer")
                .usage(5, 2, 7),
        )
        .await;
    let gateway = test_gateway_with_config(upstream.clone(), MockSearch::default(), test_config());

    let model = request.model.clone();
    let responses_request = chat_completions::convert_request(request).expect("convert");
    let stream = gateway
        .stream_responses(responses_request)
        .await
        .expect("stream");

    let mut converter = ChatCompletionStreamConverter::new(model, false);
    let mut reasoning = Vec::new();
    let mut stream = std::pin::pin!(stream);
    while let Some(event) = stream.next().await {
        for chat_event in converter.convert(&event) {
            if let ChatSseEvent::Data(value) = chat_event
                && let Some(text) = value["choices"][0]["delta"]["reasoning_content"].as_str()
            {
                reasoning.push(text.to_string());
            }
        }
    }

    let body = serde_json::to_value(&upstream.requests().await[0]).expect("serialize");
    (body, reasoning)
}

/// A Chat request without `reasoning_effort` to a Kimi backend, whose family
/// default turns thinking on, receives the reasoning as `reasoning_content`.
#[tokio::test]
async fn chat_kimi_reasoning_surfaces_without_client_reasoning_flag() {
    let (body, reasoning) = run_chat_path(chat_request("kimi-k2-instruct", None)).await;
    assert_eq!(body["chat_template_kwargs"]["thinking"], json!(true));
    assert_eq!(
        reasoning,
        vec!["secret thinking"],
        "upstream reasoning must pass through without an extra client flag"
    );
}

/// A Chat request with `reasoning_effort` to the same Kimi backend receives
/// the reasoning as `reasoning_content`.
#[tokio::test]
async fn chat_kimi_reasoning_surfaces_when_client_requested() {
    let (body, reasoning) = run_chat_path(chat_request("kimi-k2-instruct", Some("high"))).await;
    assert_eq!(body["chat_template_kwargs"]["thinking"], json!(true));
    assert_eq!(
        reasoning,
        vec!["secret thinking"],
        "client-requested reasoning must still surface unchanged"
    );
}

/// A Chat request without `reasoning_effort` to a backend of no known family
/// receives the reasoning the backend emits as `reasoning_content`.
#[tokio::test]
async fn chat_non_family_reasoning_surfaces_without_client_reasoning_flag() {
    let (_body, reasoning) = run_chat_path(chat_request("glm-5.1", None)).await;
    assert_eq!(
        reasoning,
        vec!["secret thinking"],
        "all upstream reasoning must pass through"
    );
}

/// A Chat request with `reasoning_effort` to a backend of no known family
/// receives the reasoning as `reasoning_content`.
#[tokio::test]
async fn chat_non_family_reasoning_surfaces_when_client_requested() {
    let (_body, reasoning) = run_chat_path(chat_request("glm-5.1", Some("high"))).await;
    assert_eq!(
        reasoning,
        vec!["secret thinking"],
        "client-requested reasoning must surface from a non-family backend"
    );
}
