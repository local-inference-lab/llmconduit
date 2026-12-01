//! The event stream of a Responses turn: item, delta and terminal events,
//! usage on the terminal event, raw-output mirroring, and the non-streaming
//! response built from the same stream.

mod common;

use axum::body::Body;
use axum::http::Request;
use common::MockResponse;
use common::MockSearch;
use common::MockUpstream;
use common::SharedBuffer;
use common::base_request;
use common::collect_stream;
use common::event_names;
use common::gateway;
use common::parse_responses_sse_events;
use common::post_json_text;
use common::test_gateway;
use common::text_response;
use common::tool_call_delta_chunk;
use common::tool_call_response;
use common::user_message;
use llmconduit::models::responses::ResponseItem;
use llmconduit::models::responses::ResponsesRequest;
use llmconduit::models::responses::ToolSpec;
use llmconduit::raw::RawOutput;
use pretty_assertions::assert_eq;
use serde_json::json;
use std::sync::Arc;
use std::sync::Mutex as StdMutex;
use tower::ServiceExt;

#[tokio::test]
async fn streams_function_call_turn() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(tool_call_response(
            "chat-1",
            "call_fn_1",
            "echo",
            "{\"value\":\"hi\"}",
        ))
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());

    let request = ResponsesRequest {
        tools: vec![ToolSpec::Function {
            name: "echo".to_string(),
            description: "Echo back a value".to_string(),
            strict: false,
            parameters: json!({
                "type": "object",
                "properties": { "value": { "type": "string" } },
                "required": ["value"]
            }),
        }],
        reasoning: None,
        ..base_request(vec![user_message("hello")])
    };

    let events = collect_stream(gateway.stream_responses(request).await.expect("stream"));
    let events = events.await;

    assert_eq!(
        event_names(&events),
        vec![
            "response.created",
            "response.in_progress",
            "response.function_call_arguments.delta",
            "response.function_call_arguments.done",
            "response.output_item.done",
            "response.completed",
        ]
    );
    let done_event = events
        .iter()
        .find(|e| e["_event"] == "response.output_item.done")
        .unwrap();
    assert_eq!(done_event["item"]["type"].as_str(), Some("function_call"));
    assert_eq!(done_event["item"]["name"].as_str(), Some("echo"));

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].parallel_tool_calls, Some(true));
    assert_eq!(requests[0].tools.as_ref().map(Vec::len), Some(1));
}

#[tokio::test]
async fn raw_output_observes_gateway_sse_deltas() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(
            MockResponse::new("chat-1")
                .reasoning("thinking")
                .text("answer"),
        )
        .await;
    let buffer = Arc::new(StdMutex::new(Vec::new()));
    let gateway = gateway()
        .raw_output(RawOutput::new(SharedBuffer(Arc::clone(&buffer))))
        .build(upstream);

    let request = base_request(vec![user_message("hello")]);
    let _events = collect_stream(gateway.stream_responses(request).await.expect("stream")).await;

    let output = buffer.lock().expect("buffer lock").clone();
    assert_eq!(String::from_utf8(output).expect("utf8"), "thinkinganswer");
}

#[tokio::test]
async fn streams_legacy_function_call_turn() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(
            MockResponse::new("chat-1").legacy_function_call("echo", "{\"value\":\"hi\"}"),
        )
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());

    let mut request = base_request(vec![user_message("hello")]);
    request.tools = vec![ToolSpec::Function {
        name: "echo".to_string(),
        description: "Echo back a value".to_string(),
        strict: false,
        parameters: json!({
            "type": "object",
            "properties": { "value": { "type": "string" } },
            "required": ["value"]
        }),
    }];

    let events = collect_stream(gateway.stream_responses(request).await.expect("stream")).await;

    assert_eq!(
        event_names(&events),
        vec![
            "response.created",
            "response.in_progress",
            "response.function_call_arguments.delta",
            "response.function_call_arguments.done",
            "response.output_item.done",
            "response.completed",
        ]
    );
    let delta_event = events
        .iter()
        .find(|e| e["_event"] == "response.function_call_arguments.delta")
        .unwrap();
    let call_id = delta_event["call_id"].as_str().unwrap();
    assert!(call_id.starts_with("call_"));
    assert_eq!(delta_event["delta"].as_str(), Some("{\"value\":\"hi\"}"));

    let done_event = events
        .iter()
        .find(|e| e["_event"] == "response.output_item.done")
        .unwrap();
    assert_eq!(done_event["item"]["type"].as_str(), Some("function_call"));
    assert_eq!(done_event["item"]["name"].as_str(), Some("echo"));
    assert_eq!(done_event["item"]["call_id"].as_str(), Some(call_id));
}

#[tokio::test]
async fn returns_final_usage_on_response_completed() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(
            MockResponse::new("chat-1")
                .text("hello")
                .usage_with_details(12, 5, 17, Some(3), Some(2)),
        )
        .await;
    let gateway = test_gateway(upstream, MockSearch::default());

    let events = collect_stream(
        gateway
            .stream_responses(base_request(vec![user_message("hello")]))
            .await
            .expect("stream"),
    )
    .await;

    assert_eq!(
        events.last().and_then(|event| event["_event"].as_str()),
        Some("response.completed")
    );
    assert_eq!(
        events
            .last()
            .and_then(|event| event["response"]["usage"]["input_tokens"].as_u64()),
        Some(12)
    );
    assert_eq!(
        events.last().and_then(|event| {
            event["response"]["usage"]["input_tokens_details"]["cached_tokens"].as_u64()
        }),
        Some(3)
    );
    assert_eq!(
        events
            .last()
            .and_then(|event| event["response"]["usage"]["output_tokens"].as_u64()),
        Some(5)
    );
    assert_eq!(
        events.last().and_then(|event| {
            event["response"]["usage"]["output_tokens_details"]["reasoning_tokens"].as_u64()
        }),
        Some(2)
    );
    assert_eq!(
        events
            .last()
            .and_then(|event| event["response"]["usage"]["total_tokens"].as_u64()),
        Some(17)
    );
}

/// An upstream stream that closes after its last delta, without a finish
/// reason, completes the turn on every surface.
#[tokio::test]
async fn a_stream_without_a_finish_reason_completes_the_turn() {
    let upstream = MockUpstream::default();
    for _ in 0..3 {
        upstream
            .push_response(text_response("chat-1", "hello").without_finish_reason())
            .await;
    }
    let gateway = test_gateway(upstream, MockSearch::default());

    let events = collect_stream(
        gateway
            .clone()
            .stream_responses(base_request(vec![user_message("hi")]))
            .await
            .expect("stream"),
    )
    .await;
    let terminal = events.last().expect("terminal event");
    assert_eq!(terminal["_event"], "response.completed");
    assert_eq!(terminal["response"]["status"], "completed");

    let app = llmconduit::build_app_from_gateway(gateway);
    let (status, body) = post_json_text(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "glm-5.1",
            "messages": [{ "role": "user", "content": "hi" }]
        }),
    )
    .await;
    assert_eq!(status, 200, "{body}");
    let completion: serde_json::Value = serde_json::from_str(&body).expect("chat json");
    assert_eq!(completion["choices"][0]["message"]["content"], "hello");
    assert_eq!(completion["choices"][0]["finish_reason"], "stop");

    let (status, body) = post_json_text(
        &app,
        "/v1/messages",
        json!({
            "model": "claude-3-5-sonnet-20241022",
            "max_tokens": 64,
            "messages": [{ "role": "user", "content": "hi" }]
        }),
    )
    .await;
    assert_eq!(status, 200, "{body}");
    let message: serde_json::Value = serde_json::from_str(&body).expect("message json");
    assert_eq!(message["content"][0]["text"], "hello");
    assert_eq!(message["stop_reason"], "end_turn");
}

#[tokio::test]
async fn responses_stream_events_include_item_identity_and_generated_output_only() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(MockResponse::new("chat-1").reasoning("think").text("hello"))
        .await;
    let gateway = test_gateway(upstream, MockSearch::default());

    let events = collect_stream(
        gateway
            .stream_responses(base_request(vec![user_message("hello")]))
            .await
            .expect("stream"),
    )
    .await;

    let reasoning_added = events
        .iter()
        .find(|event| {
            event["_event"] == "response.output_item.added"
                && event["item"]["type"].as_str() == Some("reasoning")
        })
        .expect("reasoning item added");
    let reasoning_id = reasoning_added["item"]["id"]
        .as_str()
        .expect("reasoning item id");
    assert_eq!(reasoning_added["output_index"], 0);

    let reasoning_delta = events
        .iter()
        .find(|event| event["_event"] == "response.reasoning_summary_text.delta")
        .expect("reasoning delta");
    assert_eq!(reasoning_delta["item_id"], reasoning_id);
    assert_eq!(reasoning_delta["output_index"], 0);
    assert_eq!(reasoning_delta["summary_index"], 0);

    let message_added = events
        .iter()
        .find(|event| {
            event["_event"] == "response.output_item.added"
                && event["item"]["type"].as_str() == Some("message")
        })
        .expect("message item added");
    let message_id = message_added["item"]["id"]
        .as_str()
        .expect("message item id");
    assert_eq!(message_added["output_index"], 1);

    let text_delta = events
        .iter()
        .find(|event| event["_event"] == "response.output_text.delta")
        .expect("text delta");
    assert_eq!(text_delta["item_id"], message_id);
    assert_eq!(text_delta["output_index"], 1);
    assert_eq!(text_delta["content_index"], 0);

    let content_added = events
        .iter()
        .find(|event| event["_event"] == "response.content_part.added")
        .expect("content part added");
    assert_eq!(content_added["item_id"], message_id);
    assert_eq!(content_added["output_index"], 1);
    assert_eq!(content_added["content_index"], 0);

    let completed = events
        .iter()
        .find(|event| event["_event"] == "response.completed")
        .expect("response.completed");
    let output = completed["response"]["output"]
        .as_array()
        .expect("response output");
    assert_eq!(output.len(), 2);
    assert_eq!(output[0]["type"].as_str(), Some("reasoning"));
    assert_eq!(output[1]["type"].as_str(), Some("message"));
    assert_eq!(output[1]["role"].as_str(), Some("assistant"));
}

#[tokio::test]
async fn tool_call_triggers_new_function_call_response_item() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(tool_call_response(
            "chat-1",
            "call_calc_1",
            "calculator",
            "{\"expression\":\"45+555\"}",
        ))
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());

    let mut request = base_request(vec![
        user_message("what is 15*37?"),
        ResponseItem::FunctionCall {
            id: None,
            name: "calculator".to_string(),
            namespace: None,
            arguments: r#"{"expression":"15*37"}"#.to_string(),
            call_id: "call_001".to_string(),
        },
        ResponseItem::FunctionCallOutput {
            call_id: "call_001".to_string(),
            output: serde_json::Value::String("555".to_string()),
        },
        ResponseItem::message_text("assistant", "555"),
        user_message("add 45"),
    ]);
    request.tools = vec![ToolSpec::Function {
        name: "calculator".to_string(),
        description: "Evaluate math".to_string(),
        strict: false,
        parameters: json!({
            "type": "object",
            "properties": { "expression": { "type": "string" } },
            "required": ["expression"]
        }),
    }];

    let events = collect_stream(gateway.stream_responses(request).await.expect("stream")).await;

    let done_events: Vec<_> = events
        .iter()
        .filter(|e| e["_event"] == "response.output_item.done")
        .collect();
    assert!(
        done_events
            .iter()
            .any(|e| e["item"]["type"].as_str() == Some("function_call")),
        "should emit a function_call output item"
    );
    let fc = done_events
        .iter()
        .find(|e| e["item"]["type"].as_str() == Some("function_call"))
        .unwrap();
    assert_eq!(fc["item"]["name"].as_str(), Some("calculator"));
    assert_eq!(fc["item"]["call_id"].as_str(), Some("call_calc_1"));
}

#[tokio::test]
async fn response_completed_includes_usage_from_upstream() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(
            MockResponse::new("chat-1")
                .text("hello")
                .usage(100, 25, 125),
        )
        .await;
    let gateway = test_gateway(upstream, MockSearch::default());
    let request = base_request(vec![user_message("hi")]);
    let events = collect_stream(gateway.stream_responses(request).await.expect("stream")).await;

    let completed = events
        .iter()
        .find(|e| e["type"].as_str() == Some("response.completed"))
        .expect("response.completed event");
    let usage = &completed["response"]["usage"];
    assert_eq!(usage["input_tokens"], 100);
    assert_eq!(usage["output_tokens"], 25);
    assert_eq!(usage["total_tokens"], 125);
}

#[tokio::test]
async fn responses_returns_non_streaming_json_while_streaming_upstream() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(text_response("chat-1", "Hello"))
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());
    let app = llmconduit::build_app_from_gateway(gateway);

    let body = serde_json::json!({
        "model": "glm-5.1",
        "stream": false,
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [
                    { "type": "input_text", "text": "Hi" }
                ]
            }
        ]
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

    assert_eq!(response.status(), 200);
    let body_bytes = axum::body::to_bytes(response.into_body(), 4096)
        .await
        .expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&body_bytes).expect("valid json");
    assert_eq!(json["object"], "response");
    assert_eq!(json["status"], "completed");
    assert!(
        json["output"]
            .as_array()
            .expect("output array")
            .iter()
            .any(|item| {
                item["type"] == "message"
                    && item["role"] == "assistant"
                    && item["content"]
                        .as_array()
                        .is_some_and(|content| content.iter().any(|part| part["text"] == "Hello"))
            }),
        "expected buffered assistant output text in final response: {json}"
    );

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].stream, true);
}

/// CR1.1 (code review, Round 1): `engine.rs::created_event` stamps
/// `estimated_input_tokens` onto the CANONICAL `response.created` event as an
/// internal transport hint solely for the Anthropic streaming egress
/// (`AnthropicStreamConverter::handle_created` seeds `message_start` from
/// it). `http.rs::stream_responses_response` is a RAW byte-forward of
/// `event.data` for `/v1/responses` streaming clients, so without stripping
/// the hint at that boundary it would leak a non-standard field onto the
/// OpenAI-compatible wire, breaking the "Responses wire shape unchanged"
/// contract (a `deny_unknown_fields` consumer or exact-bytes snapshot would
/// fail). Drives a REAL streaming `/v1/responses` turn through the actual
/// HTTP router (not a hand-built `SseEvent`) and asserts the wire-level
/// `response.created` frame carries no `estimated_input_tokens` key at all —
/// proving `responses_wire_event_data`'s strip is actually wired into the
/// egress, not just unit-tested in isolation.
#[tokio::test]
async fn responses_streaming_response_created_omits_internal_estimate_hint() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(text_response("chat-1", "Hello"))
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());
    let app = llmconduit::build_app_from_gateway(gateway);

    let body = serde_json::json!({
        "model": "glm-5.1",
        "stream": true,
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [
                    { "type": "input_text", "text": "Hi" }
                ]
            }
        ]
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
    assert_eq!(response.status(), 200);

    let body_bytes = axum::body::to_bytes(response.into_body(), 64 * 1024)
        .await
        .expect("read body");
    let body_text = String::from_utf8(body_bytes.to_vec()).expect("utf8");
    let events = parse_responses_sse_events(&body_text);

    let created = events
        .iter()
        .find(|event| event["type"] == "response.created")
        .expect("response.created frame present on the wire");
    // The rest of the stub must still be intact -- this proves the strip
    // removed exactly one key, not the whole `response` object.
    assert!(
        created["response"]["id"].as_str().is_some(),
        "response.created must still carry its id after the strip: {created}"
    );
    assert!(
        created["response"].get("estimated_input_tokens").is_none(),
        "internal estimate hint leaked onto the /v1/responses wire: {created}"
    );

    // Sweep every frame, not just `response.created`: the hint must never
    // appear anywhere on this raw-forwarding egress.
    for event in &events {
        assert!(
            event
                .get("response")
                .is_none_or(|response| response.get("estimated_input_tokens").is_none()),
            "internal estimate hint leaked on a /v1/responses frame: {event}"
        );
    }
}

#[tokio::test]
async fn oversized_nameless_tool_call_arguments_fail_the_turn() {
    // The upstream streams a huge tool-call argument run WITHOUT ever sending
    // the tool name. The pending buffer is capped, so the turn fails cleanly
    // (response.failed) instead of growing memory.
    let upstream = MockUpstream::default();
    // ~1.5 MiB of args across many nameless chunks for one tool-call index.
    let mut response = MockResponse::new("chat-1");
    let fragment = "x".repeat(8 * 1024);
    for _ in 0..192 {
        // The name never arrives.
        response = response.chunk(tool_call_delta_chunk(
            "chat-1",
            0,
            None,
            None,
            Some(&fragment),
        ));
    }
    upstream.push_response(response).await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());
    let request = base_request(vec![user_message("look")]);
    let events = collect_stream(gateway.stream_responses(request).await.expect("stream")).await;
    assert!(
        event_names(&events).contains(&"response.failed"),
        "oversized unresolved tool buffer must fail the turn cleanly"
    );
}

#[tokio::test]
async fn client_tool_arguments_streamed_before_name_are_all_emitted() {
    // A CLIENT tool whose arguments stream before its name (name arrives
    // name-only, no further arg delta) must still have all its buffered deltas
    // flushed.
    let upstream = MockUpstream::default();
    upstream
        .push_response(
            MockResponse::new("chat-1")
                // Chunk 1: client tool args only, no name, no id.
                .chunk(tool_call_delta_chunk(
                    "chat-1",
                    0,
                    None,
                    None,
                    Some("{\"location\":"),
                ))
                // Chunk 2: NAME-ONLY (+ id) — no arguments, so no delta is produced
                // by the resolution path; the post-stream flush must emit chunk 1.
                .chunk(tool_call_delta_chunk(
                    "chat-1",
                    0,
                    Some("call_fn_1"),
                    Some("get_weather"),
                    None,
                ))
                // Chunk 3: remaining client args (resolved → emitted live).
                .chunk(tool_call_delta_chunk(
                    "chat-1",
                    0,
                    Some("call_fn_1"),
                    Some("get_weather"),
                    Some("\"Seattle\"}"),
                )),
        )
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());
    let mut request = base_request(vec![user_message("weather?")]);
    request.tools = vec![ToolSpec::Function {
        name: "get_weather".to_string(),
        description: "d".to_string(),
        strict: false,
        parameters: json!({"type": "object", "properties": {"location": {"type": "string"}}}),
    }];
    let events = collect_stream(gateway.stream_responses(request).await.expect("stream")).await;
    // The full client-tool arguments must be reconstructible from the deltas:
    // chunk1 `{"location":` (buffered, flushed) + chunk3 `"Seattle"}` (live).
    let streamed: String = events
        .iter()
        .filter(|e| e["_event"] == "response.function_call_arguments.delta")
        .filter_map(|e| e["delta"].as_str())
        .collect();
    assert_eq!(
        streamed, "{\"location\":\"Seattle\"}",
        "all client-tool arg deltas must be emitted, including the pre-name buffer"
    );
}
