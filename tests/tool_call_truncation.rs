//! Tool calls whose arguments are incomplete when the upstream round ends.

mod common;

use common::MockResponse;
use common::MockSearch;
use common::MockUpstream;
use common::base_request;
use common::body_text;
use common::collect_stream;
use common::done_items;
use common::event_names;
use common::hosted_web_search_tool;
use common::parse_anthropic_sse_events;
use common::parse_chat_sse_events;
use common::post_json;
use common::test_gateway;
use common::tool_call_delta_chunk;
use common::user_message;
use llmconduit::models::responses::ResponseItem;
use llmconduit::models::responses::ToolSpec;
use pretty_assertions::assert_eq;
use serde_json::json;

/// One upstream round: some text, then a call to `tool` whose arguments stop in
/// the middle of the JSON, ended by `finish_reason`.
fn cut_off_tool_call_round(tool: &str, finish_reason: &str) -> MockResponse {
    MockResponse::new("chat-1")
        .text("Working on it.")
        .chunk(tool_call_delta_chunk(
            "chat-1",
            0,
            Some("call_cut"),
            Some(tool),
            Some(r#"{"value":"CUT_OFF_ARGUMENT"#),
        ))
        .finish_reason(finish_reason)
}

fn echo_tool() -> ToolSpec {
    ToolSpec::Function {
        name: "echo".to_string(),
        description: "Echo a value".to_string(),
        strict: false,
        parameters: json!({
            "type": "object",
            "properties": { "value": { "type": "string" } }
        }),
    }
}

fn anthropic_echo_request(stream: bool) -> serde_json::Value {
    json!({
        "model": "claude-3-5-sonnet-20241022",
        "max_tokens": 1024,
        "stream": stream,
        "messages": [{ "role": "user", "content": "go" }],
        "tools": [{
            "name": "echo",
            "description": "Echo a value",
            "input_schema": {
                "type": "object",
                "properties": { "value": { "type": "string" } }
            }
        }]
    })
}

fn chat_echo_request(stream: bool) -> serde_json::Value {
    json!({
        "model": "glm-5.1",
        "stream": stream,
        "messages": [{ "role": "user", "content": "go" }],
        "tools": [{
            "type": "function",
            "function": {
                "name": "echo",
                "description": "Echo a value",
                "parameters": {
                    "type": "object",
                    "properties": { "value": { "type": "string" } }
                }
            }
        }]
    })
}

#[tokio::test]
async fn tool_call_cut_off_by_the_token_limit_ends_the_responses_turn_incomplete() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(cut_off_tool_call_round("echo", "length"))
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());
    let mut request = base_request(vec![user_message("go")]);
    request.tools = vec![echo_tool()];

    let events = collect_stream(gateway.stream_responses(request).await.expect("stream")).await;
    let names = event_names(&events);
    assert!(!names.contains(&"response.failed"), "{names:?}");
    let terminal = events.last().expect("terminal event");
    assert_eq!(terminal["_event"], "response.incomplete");
    assert_eq!(
        terminal["response"]["incomplete_details"]["reason"],
        "max_output_tokens"
    );
    // The text before the call is completed; the cut-off call is not.
    let done = done_items(&events);
    assert!(
        done.iter()
            .any(|item| matches!(item, ResponseItem::Message { .. }))
    );
    assert!(
        !done
            .iter()
            .any(|item| matches!(item, ResponseItem::FunctionCall { .. })),
        "a cut-off call must not be handed off as a completed tool call"
    );
    assert!(!names.contains(&"response.function_call_arguments.done"));
    assert_eq!(upstream.requests().await.len(), 1);
}

#[tokio::test]
async fn tool_call_cut_off_by_the_token_limit_reports_max_tokens_to_anthropic_clients() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(cut_off_tool_call_round("echo", "length"))
        .await;
    upstream
        .push_response(cut_off_tool_call_round("echo", "length"))
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());

    let response = post_json(&gateway, "/v1/messages", &anthropic_echo_request(false)).await;
    assert_eq!(response.status().as_u16(), 200);
    let message: serde_json::Value =
        serde_json::from_str(&body_text(response).await).expect("json");
    assert_eq!(message["stop_reason"], "max_tokens", "{message}");
    let blocks = message["content"].as_array().expect("content blocks");
    assert!(
        blocks.iter().any(|block| block["text"] == "Working on it."),
        "{message}"
    );

    let response = post_json(&gateway, "/v1/messages", &anthropic_echo_request(true)).await;
    assert_eq!(response.status().as_u16(), 200);
    let text = body_text(response).await;
    let events = parse_anthropic_sse_events(&text);
    let stop_reasons: Vec<&serde_json::Value> = events
        .iter()
        .filter(|event| event["type"] == "message_delta")
        .map(|event| &event["delta"]["stop_reason"])
        .collect();
    assert_eq!(stop_reasons, [&json!("max_tokens")], "{text}");
    assert!(text.contains("event: message_stop"), "{text}");
    assert!(!text.contains("event: error"), "{text}");
}

#[tokio::test]
async fn tool_call_cut_off_by_the_token_limit_reports_length_to_chat_clients() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(cut_off_tool_call_round("echo", "length"))
        .await;
    upstream
        .push_response(cut_off_tool_call_round("echo", "length"))
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());

    let response = post_json(&gateway, "/v1/chat/completions", &chat_echo_request(false)).await;
    assert_eq!(response.status().as_u16(), 200);
    let completion: serde_json::Value =
        serde_json::from_str(&body_text(response).await).expect("json");
    let choice = &completion["choices"][0];
    assert_eq!(choice["finish_reason"], "length", "{completion}");
    assert_eq!(choice["message"]["content"], "Working on it.");
    assert!(
        choice["message"]["tool_calls"]
            .as_array()
            .is_none_or(Vec::is_empty),
        "{completion}"
    );

    let response = post_json(&gateway, "/v1/chat/completions", &chat_echo_request(true)).await;
    assert_eq!(response.status().as_u16(), 200);
    let text = body_text(response).await;
    let finish_reasons: Vec<serde_json::Value> = parse_chat_sse_events(&text)
        .iter()
        .filter_map(|chunk| chunk["choices"][0].get("finish_reason").cloned())
        .filter(|reason| !reason.is_null())
        .collect();
    assert_eq!(finish_reasons, [json!("length")], "{text}");
}

#[tokio::test]
async fn web_search_call_cut_off_by_the_token_limit_runs_no_search() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(cut_off_tool_call_round("web_search", "length"))
        .await;
    let search = MockSearch::default();
    let gateway = test_gateway(upstream.clone(), search.clone());
    let mut request = base_request(vec![user_message("weather?")]);
    request.tools = vec![hosted_web_search_tool()];

    let events = collect_stream(gateway.stream_responses(request).await.expect("stream")).await;
    assert_eq!(
        events.last().expect("terminal event")["_event"],
        "response.incomplete"
    );
    assert!(search.queries().await.is_empty());
    assert!(
        !done_items(&events)
            .iter()
            .any(|item| matches!(item, ResponseItem::WebSearchCall { .. }))
    );
    assert_eq!(upstream.requests().await.len(), 1);
}

#[tokio::test]
async fn invalid_tool_arguments_without_the_token_limit_fail_the_turn() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(cut_off_tool_call_round("echo", "tool_calls"))
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());
    let mut request = base_request(vec![user_message("go")]);
    request.tools = vec![echo_tool()];

    let events = collect_stream(gateway.stream_responses(request).await.expect("stream")).await;
    let terminal = events.last().expect("terminal event");
    assert_eq!(terminal["_event"], "response.failed");
    assert!(
        terminal
            .to_string()
            .contains("failed to parse upstream tool arguments"),
        "{terminal}"
    );
}
