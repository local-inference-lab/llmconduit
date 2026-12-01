//! `POST /v1/chat/completions` through the engine: streaming and
//! non-streaming responses, tool calls, and the request sent upstream.

mod common;

use axum::body::Body;
use axum::http::Request;
use common::MockResponse;
use common::MockSearch;
use common::MockUpstream;
use common::parse_chat_sse_events;
use common::post_json_text;
use common::test_config;
use common::test_gateway;
use common::test_gateway_with_config;
use common::text_response;
use common::tool_call_response;
use llmconduit::models::chat::ChatCompletionRequest;
use pretty_assertions::assert_eq;
use serde_json::Map as JsonMap;
use serde_json::json;
use tower::ServiceExt;

#[tokio::test]
async fn chat_completions_returns_non_streaming_json() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(
            MockResponse::new("chat-1")
                .text("Hello")
                .usage_with_details(12, 5, 17, Some(3), Some(2)),
        )
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());
    let app = llmconduit::build_app_from_gateway(gateway);

    let body = json!({
        "model": "glm-5.1",
        "stream": false,
        "messages": [
            { "role": "user", "content": "Hi" }
        ]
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
    let body_bytes = axum::body::to_bytes(response.into_body(), 4096)
        .await
        .expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&body_bytes).expect("valid json");
    assert_eq!(json["object"], "chat.completion");
    assert_eq!(json["model"], "glm-5.1");
    assert_eq!(json["choices"][0]["message"]["role"], "assistant");
    assert_eq!(json["choices"][0]["message"]["content"], "Hello");
    assert_eq!(json["choices"][0]["finish_reason"], "stop");
    assert_eq!(json["usage"]["prompt_tokens"], 12);
    assert_eq!(json["usage"]["completion_tokens"], 5);
    assert_eq!(json["usage"]["prompt_tokens_details"]["cached_tokens"], 3);
    assert_eq!(
        json["usage"]["completion_tokens_details"]["reasoning_tokens"],
        2
    );

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].stream, true);
    assert_eq!(requests[0].messages[0].role, "user");
    assert_eq!(
        requests[0].messages[0]
            .content
            .as_ref()
            .and_then(|value| value.as_str()),
        Some("Hi")
    );
}

#[tokio::test]
async fn chat_completions_preserves_reasoning_history_across_continuations_and_repairs() {
    for stream in [false, true] {
        let upstream = MockUpstream::default();
        upstream
            .push_response(text_response("chat-history", "answer"))
            .await;
        let gateway = test_gateway(upstream.clone(), MockSearch::default());
        let app = llmconduit::build_app_from_gateway(gateway);
        let body = json!({
            "model": "test",
            "stream": stream,
            "messages": [
                {"role": "system", "content": "Return one action."},
                {"role": "user", "content": "Board, legal actions, and history."},
                {"role": "assistant", "content": null, "reasoning_content": "First analysis"},
                {"role": "user", "content": "Continue your existing turn."},
                {"role": "user", "content": "Remaining token budget: 10000"},
                {"role": "assistant", "content": null, "reasoning_content": "Second analysis"},
                {"role": "user", "content": "No final action content. Return JSON."},
                {"role": "user", "content": "Remaining token budget: 9000"},
                {"role": "assistant", "content": "done", "reasoning_content": "Third analysis"},
                {"role": "user", "content": "Invalid JSON. Return a corrected action."}
            ]
        });
        let expected: ChatCompletionRequest = serde_json::from_value(body.clone()).unwrap();
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status().as_u16(), 200);
        let output = axum::body::to_bytes(response.into_body(), 65536)
            .await
            .unwrap();
        assert!(!output.is_empty());
        let requests = upstream.requests().await;
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].messages, expected.messages, "stream={stream}");
    }
}

#[tokio::test]
async fn chat_completions_preserves_multimodal_content_parts() {
    let upstream = MockUpstream::default();
    upstream.push_response(text_response("chat-1", "ok")).await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());
    let app = llmconduit::build_app_from_gateway(gateway);

    let body = json!({
        "model": "glm-5.1",
        "stream": false,
        "messages": [
            {
                "role": "user",
                "content": [
                    { "type": "text", "text": "Describe these inputs" },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,abc",
                            "detail": "high"
                        }
                    },
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": "UklGRg==",
                            "format": "wav"
                        }
                    },
                    {
                        "type": "file",
                        "file": {
                            "file_id": "file_doc"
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
                .uri("/v1/chat/completions")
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
            { "type": "text", "text": "Describe these inputs" },
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/png;base64,abc",
                    "detail": "high"
                }
            },
            {
                "type": "input_audio",
                "input_audio": {
                    "data": "UklGRg==",
                    "format": "wav"
                }
            },
            {
                "type": "file",
                "file": {
                    "file_id": "file_doc"
                }
            }
        ]))
    );
}

#[tokio::test]
async fn chat_completions_streams_openai_sse() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(
            MockResponse::new("chat-1")
                .text("Hello")
                .text(" there")
                .usage(12, 5, 17),
        )
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());
    let app = llmconduit::build_app_from_gateway(gateway);

    let body = json!({
        "model": "glm-5.1",
        "stream": true,
        "stream_options": { "include_usage": true },
        "messages": [
            { "role": "user", "content": "Hi" }
        ]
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
    let body_bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .expect("read body");
    let body_text = String::from_utf8(body_bytes.to_vec()).expect("utf8");
    assert!(body_text.contains("data: [DONE]"), "missing [DONE]");
    let events = parse_chat_sse_events(&body_text);

    assert_eq!(events[0]["object"], "chat.completion.chunk");
    assert_eq!(events[0]["choices"][0]["delta"]["role"], "assistant");
    assert_eq!(events[1]["choices"][0]["delta"]["content"], "Hello");
    assert_eq!(events[2]["choices"][0]["delta"]["content"], " there");
    assert_eq!(
        events
            .iter()
            .find_map(|event| event["usage"]["prompt_tokens"].as_u64()),
        Some(12)
    );
    assert!(events.iter().any(|event| {
        event["choices"].as_array().is_some_and(|choices| {
            choices
                .iter()
                .any(|choice| choice["finish_reason"] == "stop")
        })
    }));

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].stream, true);
}

#[tokio::test]
async fn chat_completions_web_search_remains_a_client_function() {
    for brave_enabled in [false, true] {
        for streaming in [false, true] {
            let upstream = MockUpstream::default();
            let arguments = r#"{"query":"weather seattle","max_results":3}"#;
            upstream
                .push_response(tool_call_response(
                    "chat-1",
                    "call_ws_1",
                    "web_search",
                    arguments,
                ))
                .await;
            let search = MockSearch::default();
            let mut config = test_config();
            if !brave_enabled {
                config.brave_api_key = None;
            }
            let gateway = test_gateway_with_config(upstream.clone(), search.clone(), config);
            let app = llmconduit::build_app_from_gateway(gateway);
            let function = json!({
                "name": "web_search",
                "description": "Search the client's index.",
                "strict": true,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string" },
                        "max_results": { "type": "integer" }
                    },
                    "required": ["query", "max_results"],
                    "additionalProperties": false
                }
            });
            let body = json!({
                "model": "glm-5.1",
                "stream": streaming,
                "messages": [{ "role": "user", "content": "Weather in Seattle?" }],
                "tools": [{ "type": "function", "function": function }],
                "tool_choice": "required",
                "parallel_tool_calls": false
            });
            let response = app
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header("content-type", "application/json")
                        .body(Body::from(serde_json::to_vec(&body).unwrap()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), 200);
            let bytes = axum::body::to_bytes(response.into_body(), 64 * 1024)
                .await
                .unwrap();
            if streaming {
                let text = String::from_utf8(bytes.to_vec()).unwrap();
                let events = parse_chat_sse_events(&text);
                let calls: Vec<_> = events
                    .iter()
                    .filter_map(|event| event["choices"][0]["delta"]["tool_calls"].as_array())
                    .flatten()
                    .collect();
                assert!(calls.iter().any(|call| call["id"] == "call_ws_1"));
                assert!(
                    calls
                        .iter()
                        .any(|call| call["function"]["name"] == "web_search")
                );
                let emitted_arguments: String = calls
                    .iter()
                    .filter_map(|call| call["function"]["arguments"].as_str())
                    .collect();
                assert_eq!(
                    serde_json::from_str::<serde_json::Value>(&emitted_arguments).unwrap(),
                    serde_json::from_str::<serde_json::Value>(arguments).unwrap()
                );
                assert!(
                    events
                        .iter()
                        .any(|event| { event["choices"][0]["finish_reason"] == "tool_calls" })
                );
            } else {
                let response: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(response["choices"][0]["finish_reason"], "tool_calls");
                let call = &response["choices"][0]["message"]["tool_calls"][0];
                assert_eq!(call["id"], "call_ws_1");
                assert_eq!(call["function"]["name"], "web_search");
                assert_eq!(
                    serde_json::from_str::<serde_json::Value>(
                        call["function"]["arguments"].as_str().unwrap()
                    )
                    .unwrap(),
                    serde_json::from_str::<serde_json::Value>(arguments).unwrap()
                );
            }
            assert!(search.queries().await.is_empty());
            let requests = upstream.requests().await;
            assert_eq!(requests.len(), 1);
            let tools = requests[0].tools.as_ref().unwrap();
            assert_eq!(tools.len(), 1);
            assert_eq!(serde_json::to_value(&tools[0].function).unwrap(), function);
            assert_eq!(requests[0].tool_choice, Some(json!("required")));
            assert_eq!(requests[0].parallel_tool_calls, Some(false));
        }
    }
}

#[tokio::test]
async fn chat_completions_client_tool_call_surfaces_tool_calls() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(tool_call_response(
            "chat-1",
            "call_echo",
            "echo",
            "{\"value\":\"hi\"}",
        ))
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());
    let app = llmconduit::build_app_from_gateway(gateway);

    let body = json!({
        "model": "glm-5.1",
        "stream": false,
        "messages": [
            { "role": "user", "content": "Echo hi" }
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "echo",
                    "description": "Echo a value.",
                    "parameters": {
                        "type": "object",
                        "properties": { "value": { "type": "string" } },
                        "required": ["value"]
                    }
                }
            }
        ]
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
    let body_bytes = axum::body::to_bytes(response.into_body(), 4096)
        .await
        .expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&body_bytes).expect("valid json");
    assert_eq!(json["choices"][0]["finish_reason"], "tool_calls");
    assert!(json["choices"][0]["message"]["content"].is_null());
    assert_eq!(
        json["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "echo"
    );
    assert_eq!(
        json["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
        "{\"value\":\"hi\"}"
    );
}

#[tokio::test]
async fn chat_completions_developer_messages_become_system_messages() {
    let upstream = MockUpstream::default();
    upstream.push_response(text_response("chat-1", "ok")).await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());
    let app = llmconduit::build_app_from_gateway(gateway);

    let body = json!({
        "model": "glm-5.1",
        "stream": false,
        "messages": [
            { "role": "developer", "content": "Be terse." },
            { "role": "user", "content": "Hi" },
            { "role": "assistant", "content": "Hello" },
            { "role": "developer", "content": "Use metric units." },
            { "role": "user", "content": "Weather?" }
        ]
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
    let _ = axum::body::to_bytes(response.into_body(), 4096)
        .await
        .expect("read body");

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1);
    let roles: Vec<&str> = requests[0]
        .messages
        .iter()
        .map(|message| message.role.as_str())
        .collect();
    assert_eq!(roles, vec!["system", "user", "assistant", "system", "user"]);
    assert_eq!(
        requests[0].messages[0]
            .content
            .as_ref()
            .and_then(|value| value.as_str()),
        Some("Be terse.")
    );
    assert_eq!(
        requests[0].messages[3]
            .content
            .as_ref()
            .and_then(|value| value.as_str()),
        Some("Use metric units.")
    );
}

#[tokio::test]
async fn chat_completions_prepends_profile_system_prompt_prefix() {
    let upstream = MockUpstream::default();
    upstream.push_response(text_response("chat-1", "ok")).await;
    let mut config = test_config();
    config.model_profiles = std::collections::BTreeMap::from([(
        "glm-5.1".to_string(),
        llmconduit::config::ModelProfile {
            upstream_model: None,
            system_prompt_prefix: Some("Profile prefix.".to_string()),
            upstream_chat_kwargs: JsonMap::new(),
            ..Default::default()
        },
    )]);
    let gateway = test_gateway_with_config(upstream.clone(), MockSearch::default(), config);
    let app = llmconduit::build_app_from_gateway(gateway);

    let body = json!({
        "model": "glm-5.1",
        "stream": false,
        "messages": [
            { "role": "system", "content": "Client system." },
            { "role": "user", "content": "Hi" }
        ]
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
    let _ = axum::body::to_bytes(response.into_body(), 4096)
        .await
        .expect("read body");

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1);
    assert_eq!(
        requests[0].messages[0]
            .content
            .as_ref()
            .and_then(|value| value.as_str()),
        Some("Profile prefix.\n\nClient system.")
    );
    assert_eq!(requests[0].messages[1].role, "user");
}

/// A Chat `response_format` of `json_object` is sent to the upstream.
#[tokio::test]
async fn chat_json_object_response_format_reaches_the_upstream() {
    let upstream = MockUpstream::default();
    upstream.push_response(text_response("chat-1", "{}")).await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());
    let app = llmconduit::build_app_from_gateway(gateway);

    let (status, text) = post_json_text(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "glm-5.1",
            "messages": [{"role": "user", "content": "Reply in JSON"}],
            "response_format": {"type": "json_object"}
        }),
    )
    .await;
    assert_eq!(status, 200, "{text}");

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1);
    assert_eq!(
        requests[0].response_format,
        Some(json!({"type": "json_object"}))
    );
}
