//! `POST /v1/messages` and `/v1/messages/count_tokens` through the engine:
//! the Anthropic event stream, tool use, server-side web search, and the
//! request sent upstream.

mod common;

use axum::body::Body;
use axum::http::Request;
use common::MockResponse;
use common::MockSearch;
use common::MockUpstream;
use common::parse_anthropic_sse_events;
use common::post_json_text;
use common::test_config;
use common::test_gateway;
use common::test_gateway_with_config;
use common::text_response;
use common::tool_call_delta_chunk;
use common::tool_call_response;
use pretty_assertions::assert_eq;
use serde_json::Map as JsonMap;
use serde_json::json;
use tower::ServiceExt;

/// Task 0B1: prove the conformance harness is reachable from THIS integration
/// crate at the public path `llmconduit::adapters::responses_to_anthropic::
/// conformance` -- the same path later phases (C1-T5) will use together with
/// `parse_anthropic_sse_events` to assert real `/v1/messages` SSE output.
/// Hand-built JSON, NOT real converter output (the converter is not wired to
/// the harness yet).
#[test]
fn conformance_harness_accepts_hand_built_sse_events() {
    use llmconduit::adapters::responses_to_anthropic::conformance::Surface;
    use llmconduit::adapters::responses_to_anthropic::conformance::assert_sse_conformant;

    let events: Vec<serde_json::Value> = vec![
        json!({
            "type": "message_start",
            "message": {
                "id": "msg_1", "type": "message", "role": "assistant", "content": [],
                "model": "m", "stop_reason": null, "stop_sequence": null,
                "usage": {"input_tokens": 1, "output_tokens": 0}
            }
        }),
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hi"}}),
        json!({"type": "content_block_stop", "index": 0}),
        json!({
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": null},
            "usage": {"output_tokens": 1}
        }),
        json!({"type": "message_stop"}),
    ];
    assert_sse_conformant(&events, Surface::TextOnly);
}

#[tokio::test]
async fn anthropic_messages_streams_text_response() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(
            MockResponse::new("chat-1")
                .text("Hello")
                .text(" there")
                .usage_with_details(12, 5, 17, Some(3), None),
        )
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());
    let app = llmconduit::build_app_from_gateway(gateway);

    let body = serde_json::json!({
        "model": "claude-3-5-sonnet-20241022",
        "max_tokens": 1024,
        "stream": true,
        "messages": [
            { "role": "user", "content": "Hi" }
        ]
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

    let body_bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .expect("read body");
    let body_text = String::from_utf8(body_bytes.to_vec()).expect("utf8");

    // Verify key Anthropic SSE events are present
    assert!(
        body_text.contains("event: message_start"),
        "missing message_start"
    );
    assert!(
        body_text.contains("event: content_block_start"),
        "missing content_block_start"
    );
    assert!(
        body_text.contains("event: content_block_delta"),
        "missing content_block_delta"
    );
    assert!(
        body_text.contains("event: content_block_stop"),
        "missing content_block_stop"
    );
    assert!(
        body_text.contains("event: message_delta"),
        "missing message_delta"
    );
    assert!(
        body_text.contains("event: message_stop"),
        "missing message_stop"
    );

    // Verify the text content was streamed
    assert!(body_text.contains("Hello"), "missing text content");
    assert!(body_text.contains(" there"), "missing second text delta");
    let anthropic_events = parse_anthropic_sse_events(&body_text);
    // C1: exactly ONE terminal message_delta, never a progressive one.
    let message_deltas: Vec<&serde_json::Value> = anthropic_events
        .iter()
        .filter(|event| event["type"] == "message_delta")
        .collect();
    assert_eq!(
        message_deltas.len(),
        1,
        "expected exactly one terminal message_delta, no progressive deltas: {message_deltas:?}"
    );
    let message_delta = message_deltas[0];
    assert_eq!(message_delta["delta"]["stop_reason"], "end_turn");
    assert_eq!(message_delta["usage"]["input_tokens"], 12);
    assert_eq!(message_delta["usage"]["output_tokens"], 5);

    // T5: full harness proof, real gateway/HTTP output, TextOnly surface.
    use llmconduit::adapters::responses_to_anthropic::conformance::Surface;
    use llmconduit::adapters::responses_to_anthropic::conformance::assert_sse_conformant;
    assert_sse_conformant(&anthropic_events, Surface::TextOnly);

    // Verify the upstream received a chat completions request
    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].stream, true);
}

#[tokio::test]
async fn anthropic_messages_streams_nested_thinking_response() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(
            MockResponse::new("chat-1")
                .thinking("Hidden step", "sig_123")
                .text("Answer"),
        )
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());
    let app = llmconduit::build_app_from_gateway(gateway);

    let body = serde_json::json!({
        "model": "claude-3-7-sonnet-20250219",
        "max_tokens": 1024,
        "stream": true,
        "thinking": {
            "type": "enabled",
            "budget_tokens": 1024
        },
        "messages": [
            { "role": "user", "content": "Think then answer." }
        ]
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
    let body_bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .expect("read body");
    let body_text = String::from_utf8(body_bytes.to_vec()).expect("utf8");
    let anthropic_events = parse_anthropic_sse_events(&body_text);

    assert!(anthropic_events.iter().any(|event| {
        event["type"] == "content_block_delta"
            && event["delta"]["type"] == "thinking_delta"
            && event["delta"]["thinking"] == "Hidden step"
    }));
    assert!(anthropic_events.iter().any(|event| {
        event["type"] == "content_block_delta"
            && event["delta"]["type"] == "signature_delta"
            && event["delta"]["signature"] == "sig_123"
    }));
    assert!(anthropic_events.iter().any(|event| {
        event["type"] == "content_block_delta"
            && event["delta"]["type"] == "text_delta"
            && event["delta"]["text"] == "Answer"
    }));
    // C1: exactly ONE terminal message_delta, never a progressive one --
    // including while thinking deltas were streaming.
    let message_deltas: Vec<&serde_json::Value> = anthropic_events
        .iter()
        .filter(|event| event["type"] == "message_delta")
        .collect();
    assert_eq!(
        message_deltas.len(),
        1,
        "expected exactly one terminal message_delta, no progressive deltas: {message_deltas:?}"
    );
    assert!(
        message_deltas[0]["delta"]["stop_reason"].is_string(),
        "the sole message_delta must carry a stop_reason: {:?}",
        message_deltas[0]
    );
    assert!(
        message_deltas[0]["usage"]["output_tokens"]
            .as_u64()
            .is_some(),
        "terminal message_delta must carry output_tokens: {:?}",
        message_deltas[0]
    );

    // T5: full harness proof, real gateway/HTTP output, ReasoningText surface.
    use llmconduit::adapters::responses_to_anthropic::conformance::Surface;
    use llmconduit::adapters::responses_to_anthropic::conformance::assert_sse_conformant;
    assert_sse_conformant(&anthropic_events, Surface::ReasoningText);

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].stream, true);
    assert_eq!(requests[0].reasoning_effort.as_deref(), Some("low"));
    assert_eq!(
        requests[0].extra_body["chat_template_kwargs"]["enable_thinking"],
        json!(true),
        "Anthropic thinking intent is stated explicitly to the backend"
    );
}

#[tokio::test]
async fn anthropic_messages_preserves_image_content_parts() {
    let upstream = MockUpstream::default();
    upstream.push_response(text_response("chat-1", "ok")).await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());
    let app = llmconduit::build_app_from_gateway(gateway);

    let body = serde_json::json!({
        "model": "claude-3-5-sonnet-20241022",
        "max_tokens": 1024,
        "stream": false,
        "messages": [
            {
                "role": "user",
                "content": [
                    { "type": "text", "text": "Inspect these" },
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": "abc"
                        }
                    },
                    {
                        "type": "image",
                        "source": {
                            "type": "url",
                            "url": "https://example.com/img.png"
                        }
                    },
                    {
                        "type": "image",
                        "source": {
                            "type": "file",
                            "file_id": "file_img"
                        }
                    }
                ]
            }
        ]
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
    let _ = axum::body::to_bytes(response.into_body(), 4096)
        .await
        .expect("read body");

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1);
    assert_eq!(
        requests[0].messages[0].content.as_ref(),
        Some(&json!([
            { "type": "text", "text": "Inspect these" },
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/png;base64,abc"
                }
            },
            {
                "type": "image_url",
                "image_url": {
                    "url": "https://example.com/img.png"
                }
            },
            {
                "type": "input_image",
                "file_id": "file_img"
            }
        ]))
    );
}

#[tokio::test]
async fn anthropic_messages_forwards_output_config_as_response_format() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(text_response("chat-1", "{\"title\":\"Build SMB levels\"}"))
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());
    let app = llmconduit::build_app_from_gateway(gateway);
    let schema = json!({
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "title": { "type": "string" }
        },
        "required": ["title"]
    });

    let body = serde_json::json!({
        "model": "claude-haiku-4-5-20251001",
        "max_tokens": 32000,
        "stream": true,
        "temperature": 1,
        "system": [
            { "type": "text", "text": "You are Claude Code, Anthropic's official CLI for Claude." },
            { "type": "text", "text": "Return JSON with a single \"title\" field." }
        ],
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Build me an incredible web app."
                    }
                ]
            }
        ],
        "tools": [],
        "output_config": {
            "format": {
                "type": "json_schema",
                "schema": schema.clone()
            }
        }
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
    let _ = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .expect("read body");

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1);
    assert_eq!(
        requests[0].response_format,
        Some(json!({
            "type": "json_schema",
            "json_schema": {
                "name": "response",
                "schema": schema,
                "strict": true
            }
        }))
    );
    assert_eq!(requests[0].reasoning_effort, None);
    assert_eq!(requests[0].tools, None);
}

#[tokio::test]
async fn anthropic_messages_streams_tool_use_response() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(
            MockResponse::new("chat-1")
                .tool_call("call_weather", "get_weather", r#"{"loc"#)
                .more_arguments(r#"ation":"Seattle"}"#),
        )
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());
    let app = llmconduit::build_app_from_gateway(gateway);

    let body = serde_json::json!({
        "model": "claude-3-5-sonnet-20241022",
        "max_tokens": 1024,
        "stream": true,
        "messages": [
            { "role": "user", "content": "What's the weather?" }
        ],
        "tools": [
            {
                "name": "get_weather",
                "description": "Get the weather",
                "input_schema": {
                    "type": "object",
                    "properties": { "location": { "type": "string" } },
                    "required": ["location"]
                }
            }
        ]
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

    let body_bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .expect("read body");
    let body_text = String::from_utf8(body_bytes.to_vec()).expect("utf8");

    assert!(
        body_text.contains("event: message_start"),
        "missing message_start"
    );
    assert!(
        body_text.contains("event: content_block_start"),
        "missing content_block_start"
    );
    assert!(
        body_text.contains("event: content_block_stop"),
        "missing content_block_stop"
    );
    assert!(
        body_text.contains("event: message_stop"),
        "missing message_stop"
    );

    // Should have tool_use stop reason
    assert!(
        body_text.contains("tool_use"),
        "missing tool_use stop reason"
    );

    // Should contain the tool call info
    assert!(body_text.contains("get_weather"), "missing tool name");
    assert!(body_text.contains("call_weather"), "missing call id");
    let anthropic_events = parse_anthropic_sse_events(&body_text);
    let tool_starts: Vec<_> = anthropic_events
        .iter()
        .filter(|event| {
            event["type"] == "content_block_start"
                && event["content_block"]["type"] == "tool_use"
                && event["content_block"]["id"] == "call_weather"
                && event["content_block"]["name"] == "get_weather"
        })
        .collect();
    assert_eq!(tool_starts.len(), 1);
    let json_deltas: Vec<_> = anthropic_events
        .iter()
        .filter(|&event| {
            event["type"] == "content_block_delta" && event["delta"]["type"] == "input_json_delta"
        })
        .map(|event| event["delta"]["partial_json"].as_str().unwrap())
        .collect();
    assert_eq!(json_deltas, vec![r#"{"loc"#, r#"ation":"Seattle"}"#]);

    // T5: full harness proof, real gateway/HTTP output, ClientToolUse surface
    // (deliberately not web_search -- see `conformance::Surface::ClientToolUse`).
    use llmconduit::adapters::responses_to_anthropic::conformance::Surface;
    use llmconduit::adapters::responses_to_anthropic::conformance::assert_sse_conformant;
    assert_sse_conformant(&anthropic_events, Surface::ClientToolUse);
}

#[tokio::test]
async fn anthropic_messages_streams_web_search_response() {
    // T5: WebSearch surface, full gateway/HTTP path -- a real server-side
    // web-search round-trip (round 1: model calls `web_search`; the gateway
    // executes it via `MockSearch` and re-invokes upstream; round 2: the text
    // answer) through the actual `/v1/messages` streaming endpoint. Proves the
    // Anthropic converter's `server_tool_use` + `web_search_tool_result` blocks
    // are wire-conformant end to end, not just at the unit level (mirrors the
    // engine-level `web_search_emits_structured_results_event_for_anthropic_clients`
    // above, but through the HTTP/Anthropic-egress layer).
    let upstream = MockUpstream::default();
    upstream
        .push_response(tool_call_response(
            "chat-1",
            "call_ws_1",
            "web_search",
            "{\"query\":\"weather seattle\"}",
        ))
        .await;
    upstream
        .push_response(text_response("chat-2", "It is rainy."))
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());
    let app = llmconduit::build_app_from_gateway(gateway);

    let body = serde_json::json!({
        "model": "claude-3-5-sonnet-20241022",
        "max_tokens": 1024,
        "stream": true,
        "messages": [
            { "role": "user", "content": "What's the weather in Seattle?" }
        ],
        "tools": [
            { "type": "web_search_20250305", "name": "web_search" }
        ]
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
    let body_bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .expect("read body");
    let body_text = String::from_utf8(body_bytes.to_vec()).expect("utf8");
    let anthropic_events = parse_anthropic_sse_events(&body_text);

    assert!(
        anthropic_events.iter().any(|event| {
            event["type"] == "content_block_start"
                && event["content_block"]["type"] == "server_tool_use"
                && event["content_block"]["name"] == "web_search"
        }),
        "missing server_tool_use block: {anthropic_events:?}"
    );
    assert!(
        anthropic_events.iter().any(|event| {
            event["type"] == "content_block_start"
                && event["content_block"]["type"] == "web_search_tool_result"
        }),
        "missing web_search_tool_result block: {anthropic_events:?}"
    );
    assert!(
        anthropic_events.iter().any(|event| {
            event["type"] == "content_block_delta"
                && event["delta"]["type"] == "text_delta"
                && event["delta"]["text"] == "It is rainy."
        }),
        "missing the post-search text answer: {anthropic_events:?}"
    );

    // T5: full harness proof, real gateway/HTTP output, WebSearch surface.
    use llmconduit::adapters::responses_to_anthropic::conformance::Surface;
    use llmconduit::adapters::responses_to_anthropic::conformance::assert_sse_conformant;
    assert_sse_conformant(&anthropic_events, Surface::WebSearch);

    let requests = upstream.requests().await;
    assert_eq!(
        requests.len(),
        2,
        "expected one search round + one answer round"
    );
}

#[tokio::test]
async fn anthropic_messages_converts_system_prompt() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(text_response("chat-1", "done"))
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());
    let app = llmconduit::build_app_from_gateway(gateway);

    let body = serde_json::json!({
        "model": "claude-3-5-sonnet-20241022",
        "max_tokens": 1024,
        "stream": true,
        "system": "You are a helpful assistant.",
        "messages": [
            { "role": "user", "content": "Hi" }
        ]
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

    // Must consume the body to drive the SSE stream and spawn the upstream request
    let _ = axum::body::to_bytes(response.into_body(), 1024 * 1024).await;

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1);
    // The system prompt should have been converted to a system message
    assert_eq!(requests[0].messages[0].role, "system");
    assert_eq!(
        requests[0].messages[0]
            .content
            .as_ref()
            .and_then(|v| v.as_str()),
        Some("You are a helpful assistant.")
    );
}

#[tokio::test]
async fn anthropic_messages_prepends_profile_system_prompt_prefix() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(text_response("chat-1", "done"))
        .await;
    let mut config = test_config();
    config.model_profiles = std::collections::BTreeMap::from([(
        "claude-3-5-sonnet-20241022".to_string(),
        llmconduit::config::ModelProfile {
            upstream_model: None,
            system_prompt_prefix: Some("Profile prefix.".to_string()),
            upstream_chat_kwargs: JsonMap::new(),
            ..Default::default()
        },
    )]);
    let gateway = test_gateway_with_config(upstream.clone(), MockSearch::default(), config);
    let app = llmconduit::build_app_from_gateway(gateway);

    let body = serde_json::json!({
        "model": "claude-3-5-sonnet-20241022",
        "max_tokens": 1024,
        "stream": true,
        "system": "You are a helpful assistant.",
        "messages": [
            { "role": "user", "content": "Hi" }
        ]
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
    let _ = axum::body::to_bytes(response.into_body(), 1024 * 1024).await;

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1);
    assert_eq!(
        requests[0].messages[0]
            .content
            .as_ref()
            .and_then(|value| value.as_str()),
        Some("Profile prefix.\n\nYou are a helpful assistant.")
    );
}

#[tokio::test]
async fn anthropic_count_tokens_lowers_and_returns_anthropic_shape() {
    let upstream = MockUpstream::default();
    upstream.set_token_count(Some(321)).await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());
    let app = llmconduit::build_app_from_gateway(gateway);
    let body = json!({
        "model": "test-model",
        "max_tokens": 128,
        "system": "Be concise.",
        "messages": [{"role": "user", "content": "Hello"}]
    });

    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages/count_tokens")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .expect("request"),
        )
        .await
        .expect("response");

    assert_eq!(response.status(), axum::http::StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), 1024)
        .await
        .expect("body");
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&bytes).unwrap(),
        json!({
            "input_tokens": 321
        })
    );
    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].model, "test-model");
    assert_eq!(
        requests[0]
            .messages
            .iter()
            .map(|message| message.role.as_str())
            .collect::<Vec<_>>(),
        vec!["system", "user"]
    );
}

#[tokio::test]
async fn anthropic_count_tokens_caches_unsupported_as_not_found() {
    let upstream = MockUpstream::default();
    let gateway = test_gateway(upstream, MockSearch::default());
    let app = llmconduit::build_app_from_gateway(gateway);
    let body = json!({
        "model": "test-model",
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "Hello"}]
    });
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages/count_tokens")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .expect("request"),
        )
        .await
        .expect("response");
    assert_eq!(response.status(), axum::http::StatusCode::NOT_FOUND);
    let bytes = axum::body::to_bytes(response.into_body(), 1024)
        .await
        .expect("body");
    let error: serde_json::Value = serde_json::from_slice(&bytes).expect("json");
    assert_eq!(error["error"]["type"], "not_found_error");
}

/// A client tool that is only named `web_search` is not the hosted search
/// tool: it is offered upstream with its schema, the search backend is not
/// called, and the model's call is handed to the client as a `tool_use` block
/// on both the streamed and the collected response.
#[tokio::test]
async fn anthropic_client_tool_named_web_search_is_handed_to_the_client() {
    use llmconduit::adapters::responses_to_anthropic::conformance::Surface;
    use llmconduit::adapters::responses_to_anthropic::conformance::assert_sse_conformant;

    let schema = json!({
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"]
    });
    for stream in [true, false] {
        let upstream = MockUpstream::default();
        // The name arrives first and the arguments follow in pieces.
        upstream
            .push_response(
                MockResponse::new("chat-1")
                    .chunk(tool_call_delta_chunk(
                        "chat-1",
                        0,
                        Some("call_client_search"),
                        Some("web_search"),
                        None,
                    ))
                    .chunk(tool_call_delta_chunk(
                        "chat-1",
                        0,
                        None,
                        None,
                        Some("{\"query\":"),
                    ))
                    .chunk(tool_call_delta_chunk(
                        "chat-1",
                        0,
                        None,
                        None,
                        Some("\"rust\"}"),
                    )),
            )
            .await;
        let search = MockSearch::default();
        let gateway = test_gateway(upstream.clone(), search.clone());
        let app = llmconduit::build_app_from_gateway(gateway);

        let (status, text) = post_json_text(
            &app,
            "/v1/messages",
            json!({
                "model": "glm-5.1",
                "max_tokens": 1024,
                "stream": stream,
                "messages": [{"role": "user", "content": "search with my tool"}],
                "tools": [{
                    "name": "web_search",
                    "description": "The client's own search",
                    "input_schema": schema
                }]
            }),
        )
        .await;
        assert_eq!(status, 200, "stream={stream}: {text}");

        let requests = upstream.requests().await;
        assert_eq!(requests.len(), 1, "stream={stream}");
        let tools = requests[0].tools.as_ref().expect("tools");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].function.name, "web_search");
        assert_eq!(tools[0].function.parameters, Some(schema.clone()));
        assert!(
            search.queries().await.is_empty(),
            "stream={stream}: the search backend must not run a client tool"
        );
        assert!(!text.contains("server_tool_use"), "stream={stream}: {text}");

        if stream {
            let events = parse_anthropic_sse_events(&text);
            assert_sse_conformant(&events, Surface::ClientToolUse);
            let block = events
                .iter()
                .find(|event| event["type"] == "content_block_start")
                .expect("a content block");
            assert_eq!(block["content_block"]["type"], "tool_use");
            assert_eq!(block["content_block"]["name"], "web_search");
            assert_eq!(block["content_block"]["id"], "call_client_search");
            let input: String = events
                .iter()
                .filter(|event| event["delta"]["type"] == "input_json_delta")
                .map(|event| event["delta"]["partial_json"].as_str().unwrap_or_default())
                .collect();
            assert_eq!(input, "{\"query\":\"rust\"}");
            let terminal = events
                .iter()
                .find(|event| event["type"] == "message_delta")
                .expect("message_delta");
            assert_eq!(terminal["delta"]["stop_reason"], "tool_use");
        } else {
            let message: serde_json::Value = serde_json::from_str(&text).expect("message JSON");
            assert_eq!(message["stop_reason"], "tool_use", "{message}");
            assert_eq!(
                message["content"],
                json!([{
                    "type": "tool_use",
                    "id": "call_client_search",
                    "name": "web_search",
                    "input": {"query": "rust"}
                }])
            );
        }
    }
}

#[tokio::test]
async fn anthropic_messages_returns_non_streaming_json() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(text_response("chat-1", "Hello"))
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());
    let app = llmconduit::build_app_from_gateway(gateway);

    let body = serde_json::json!({
        "model": "claude-3-5-sonnet-20241022",
        "max_tokens": 1024,
        "stream": false,
        "messages": [
            { "role": "user", "content": "Hi" }
        ]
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

    // Should return 200 with JSON body (non-streaming)
    assert_eq!(response.status(), 200);
    let body_bytes = axum::body::to_bytes(response.into_body(), 4096)
        .await
        .expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&body_bytes).expect("valid json");
    assert_eq!(json["type"], "message");
    assert_eq!(json["role"], "assistant");
}

#[tokio::test]
async fn anthropic_messages_converts_tool_result_history() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(text_response("chat-2", "It's 72°F in Seattle."))
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());
    let app = llmconduit::build_app_from_gateway(gateway);

    let body = serde_json::json!({
        "model": "claude-3-5-sonnet-20241022",
        "max_tokens": 1024,
        "stream": true,
        "messages": [
            { "role": "user", "content": "What's the weather in Seattle?" },
            { "role": "assistant", "content": [
                { "type": "thinking", "thinking": "Need live weather.", "signature": "sig_history" },
                { "type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": { "location": "Seattle" } }
            ]},
            { "role": "user", "content": [
                { "type": "tool_result", "tool_use_id": "toolu_1", "content": [
                    { "type": "text", "text": "72F sunny" },
                    {
                        "type": "image",
                        "source": {
                            "type": "url",
                            "url": "https://example.com/radar.png"
                        }
                    }
                ]}
            ]}
        ],
        "tools": [
            {
                "name": "get_weather",
                "description": "Get the weather",
                "input_schema": {
                    "type": "object",
                    "properties": { "location": { "type": "string" } },
                    "required": ["location"]
                }
            }
        ]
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

    // Must consume the body to drive the SSE stream and spawn the upstream request
    let _ = axum::body::to_bytes(response.into_body(), 1024 * 1024).await;

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1);
    let assistant_tool_msgs: Vec<_> = requests[0]
        .messages
        .iter()
        .filter(|m| m.role == "assistant" && m.tool_calls.is_some())
        .collect();
    assert_eq!(assistant_tool_msgs.len(), 1);
    assert_eq!(
        assistant_tool_msgs[0].reasoning_content.as_deref(),
        Some("Need live weather.")
    );
    let thinking = assistant_tool_msgs[0]
        .thinking
        .as_ref()
        .expect("signed thinking");
    assert_eq!(thinking.content, "Need live weather.");
    assert_eq!(thinking.signature.as_deref(), Some("sig_history"));

    // Verify tool_result text was converted to a tool message.
    let tool_msgs: Vec<_> = requests[0]
        .messages
        .iter()
        .filter(|m| m.role == "tool")
        .collect();
    assert_eq!(tool_msgs.len(), 1);
    assert_eq!(tool_msgs[0].tool_call_id.as_deref(), Some("toolu_1"));
    assert_eq!(
        tool_msgs[0].content.as_ref().and_then(|v| v.as_str()),
        Some("72F sunny")
    );
    let image_msgs: Vec<_> = requests[0]
        .messages
        .iter()
        .filter(|m| {
            m.role == "user"
                && m.content
                    .as_ref()
                    .is_some_and(|content| content.to_string().contains("radar.png"))
        })
        .collect();
    assert_eq!(image_msgs.len(), 1);
    assert_eq!(
        image_msgs[0].content.as_ref(),
        Some(&json!([
            {
                "type": "image_url",
                "image_url": {
                    "url": "https://example.com/radar.png"
                }
            }
        ]))
    );
}

#[tokio::test]
async fn anthropic_messages_replays_server_tool_history_blocks() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(text_response("chat-2", "Because a front moved in."))
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());
    let app = llmconduit::build_app_from_gateway(gateway);

    let body = serde_json::json!({
        "model": "claude-3-5-sonnet-20241022",
        "max_tokens": 1024,
        "stream": false,
        "messages": [
            { "role": "user", "content": "What's the weather in Seattle?" },
            { "role": "assistant", "content": [
                {
                    "type": "server_tool_use",
                    "id": "srvtoolu_1",
                    "name": "web_search",
                    "input": { "query": "weather seattle" }
                },
                {
                    "type": "web_search_tool_result",
                    "tool_use_id": "srvtoolu_1",
                    "content": [
                        {
                            "type": "web_search_result",
                            "url": "https://example.com/weather",
                            "title": "Weather"
                        }
                    ]
                },
                { "type": "text", "text": "It is raining." }
            ]},
            { "role": "user", "content": "Why?" }
        ],
        "tools": [
            { "type": "web_search_20250305", "name": "web_search" }
        ]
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
    let _ = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .expect("read body");

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1);
    let messages = &requests[0].messages;
    let roles: Vec<&str> = messages
        .iter()
        .map(|message| message.role.as_str())
        .collect();
    assert_eq!(
        roles,
        vec!["user", "assistant", "tool", "assistant", "user"]
    );
    let tool_call = &messages[1].tool_calls.as_ref().expect("tool call")[0];
    assert_eq!(tool_call.id.as_deref(), Some("srvtoolu_1"));
    assert_eq!(tool_call.function.name.as_deref(), Some("web_search"));
    assert_eq!(
        tool_call.function.arguments.as_ref(),
        Some(&json!({ "query": "weather seattle" }))
    );
    assert_eq!(messages[2].tool_call_id.as_deref(), Some("srvtoolu_1"));
    assert!(
        messages[2]
            .content
            .as_ref()
            .and_then(|value| value.as_str())
            .is_some_and(|content| content.contains("https://example.com/weather"))
    );
    assert_eq!(
        messages[3]
            .content
            .as_ref()
            .and_then(|value| value.as_str()),
        Some("It is raining.")
    );
}

#[tokio::test]
async fn anthropic_messages_relaxes_forced_web_search_when_brave_is_disabled() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(text_response("chat-1", "No search available."))
        .await;
    let mut config = test_config();
    config.brave_api_key = None;
    let gateway = test_gateway_with_config(upstream.clone(), MockSearch::default(), config);
    let app = llmconduit::build_app_from_gateway(gateway);

    let body = serde_json::json!({
        "model": "claude-3-5-sonnet-20241022",
        "max_tokens": 1024,
        "stream": false,
        "messages": [
            { "role": "user", "content": "Search for the weather." }
        ],
        "tools": [
            { "type": "web_search_20250305", "name": "web_search" }
        ],
        "tool_choice": { "type": "tool", "name": "web_search" }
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
    let _ = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .expect("read body");

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].tools, None);
    assert_eq!(requests[0].tool_choice, Some(json!("auto")));
}

#[tokio::test]
async fn anthropic_messages_preserves_claude_code_skill_listing_as_user_input() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(text_response("chat-1", "Hello."))
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());
    let app = llmconduit::build_app_from_gateway(gateway);
    let skill_listing = concat!(
        "- deep-research: Deep research harness. Use when the user wants research.\n",
        "- update-config: Configure settings. Use when the user asks to update config.\n",
        "- security-review: Complete a security review. Invoke with the request."
    );

    let body = serde_json::json!({
        "model": "claude-3-5-sonnet-20241022",
        "max_tokens": 1024,
        "stream": false,
        "messages": [
            { "role": "user", "content": "hello" },
            { "role": "user", "content": skill_listing }
        ]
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
    let _ = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .expect("read body");

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1);
    let messages = &requests[0].messages;
    let roles: Vec<&str> = messages
        .iter()
        .map(|message| message.role.as_str())
        .collect();
    assert_eq!(roles, vec!["user", "user"]);
    assert_eq!(
        messages[0]
            .content
            .as_ref()
            .and_then(|value| value.as_str()),
        Some("hello")
    );
    let listing = messages[1]
        .content
        .as_ref()
        .and_then(|value| value.as_str())
        .expect("skill listing content");
    assert!(listing.contains("security-review"));
}

#[tokio::test]
async fn anthropic_messages_preserves_late_system_skill_listing_position() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(text_response("chat-1", "Hello."))
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());
    let app = llmconduit::build_app_from_gateway(gateway);
    let skill_listing = concat!(
        "The following skills are available for use with the Skill tool:\n\n",
        "- deep-research: Deep research harness. Use when the user wants research.\n",
        "- update-config: Configure settings. Use when the user asks to update config.\n",
        "- security-review: Complete a security review. Invoke with the request."
    );

    let body = serde_json::json!({
        "model": "claude-3-5-sonnet-20241022",
        "max_tokens": 1024,
        "system": "You are Claude Code.",
        "stream": false,
        "messages": [
            { "role": "user", "content": "hello" },
            { "role": "system", "content": skill_listing }
        ]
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
    let _ = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .expect("read body");

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1);
    let messages = &requests[0].messages;
    let roles: Vec<&str> = messages
        .iter()
        .map(|message| message.role.as_str())
        .collect();
    assert_eq!(roles, vec!["system", "user", "system"]);
    let system = messages[0]
        .content
        .as_ref()
        .and_then(|value| value.as_str())
        .expect("system content");
    assert!(system.contains("You are Claude Code."));
    assert_eq!(
        messages[1]
            .content
            .as_ref()
            .and_then(|value| value.as_str()),
        Some("hello")
    );
    assert!(
        messages[2]
            .content
            .as_ref()
            .and_then(|value| value.as_str())
            .is_some_and(|text| text.contains("security-review"))
    );
}
