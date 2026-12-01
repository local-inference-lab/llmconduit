//! The Chat Completions request the gateway sends upstream for a Responses
//! request: system-message merging, replay of history items, namespaced tools,
//! configured kwargs and request values that override them.

mod common;

use axum::body::Body;
use axum::http::Request;
use common::MockResponse;
use common::MockSearch;
use common::MockUpstream;
use common::base_request;
use common::collect_stream;
use common::done_items;
use common::event_names;
use common::post_json_text;
use common::test_config;
use common::test_gateway;
use common::test_gateway_with_config;
use common::text_response;
use common::tool_call_response;
use common::user_message;
use llmconduit::config::Config;
use llmconduit::models::responses::ContentItem;
use llmconduit::models::responses::NamespaceToolSpec;
use llmconduit::models::responses::ReasoningSummaryItem;
use llmconduit::models::responses::ResponseItem;
use llmconduit::models::responses::ResponsesRequest;
use llmconduit::models::responses::ToolSpec;
use pretty_assertions::assert_eq;
use serde_json::Map as JsonMap;
use serde_json::json;
use tower::ServiceExt;

fn create_file_namespace(namespace: &str) -> ToolSpec {
    ToolSpec::Namespace {
        name: namespace.to_string(),
        description: format!("{namespace} tools"),
        tools: vec![NamespaceToolSpec::Function {
            name: "_create_file".to_string(),
            description: "Create a file".to_string(),
            strict: false,
            parameters: json!({
                "type": "object",
                "properties": { "path": { "type": "string" } },
                "required": ["path"]
            }),
        }],
    }
}

#[tokio::test]
async fn qualifies_namespace_tools_for_upstream_and_preserves_namespace_in_output() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(tool_call_response(
            "chat-1",
            "call_fn_1",
            "mcp__github___create_file",
            "{\"path\":\"a.txt\"}",
        ))
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());

    // Two namespaces declare the same child name, as two MCP connectors do.
    let mut request = base_request(vec![user_message("create a.txt in the repo")]);
    request.tools = vec![
        create_file_namespace("mcp__github"),
        create_file_namespace("mcp__google_drive"),
    ];

    let events = collect_stream(gateway.stream_responses(request).await.expect("stream")).await;

    let delta_event = events
        .iter()
        .find(|e| e["_event"] == "response.function_call_arguments.delta")
        .unwrap();
    assert_eq!(delta_event["name"].as_str(), Some("_create_file"));

    let done_event = events
        .iter()
        .find(|e| e["_event"] == "response.output_item.done")
        .unwrap();
    assert_eq!(done_event["item"]["type"].as_str(), Some("function_call"));
    assert_eq!(done_event["item"]["name"].as_str(), Some("_create_file"));
    assert_eq!(
        done_event["item"]["namespace"].as_str(),
        Some("mcp__github")
    );

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1);
    let upstream_tool_names: Vec<&str> = requests[0]
        .tools
        .iter()
        .flatten()
        .map(|tool| tool.function.name.as_str())
        .collect();
    assert_eq!(
        upstream_tool_names,
        vec![
            "mcp__github___create_file",
            "mcp__google_drive___create_file"
        ]
    );
}

#[tokio::test]
async fn replays_namespaced_function_call_history_under_qualified_name() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(text_response("chat-1", "done"))
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());

    let mut request = base_request(vec![
        user_message("create a.txt in the repo"),
        ResponseItem::FunctionCall {
            id: None,
            name: "_create_file".to_string(),
            namespace: Some("mcp__github".to_string()),
            arguments: "{\"path\":\"a.txt\"}".to_string(),
            call_id: "call_fn_1".to_string(),
        },
        ResponseItem::FunctionCallOutput {
            call_id: "call_fn_1".to_string(),
            output: json!("created"),
        },
    ]);
    request.tools = vec![
        create_file_namespace("mcp__github"),
        create_file_namespace("mcp__google_drive"),
    ];

    collect_stream(gateway.stream_responses(request).await.expect("stream")).await;

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1);
    let replayed_call_names: Vec<&str> = requests[0]
        .messages
        .iter()
        .flat_map(|message| message.tool_calls.iter().flatten())
        .filter_map(|call| call.function.name.as_deref())
        .collect();
    assert_eq!(replayed_call_names, vec!["mcp__github___create_file"]);
}

#[tokio::test]
async fn normalizes_developer_messages_to_system_for_upstream() {
    let upstream = MockUpstream::default();
    upstream.push_response(text_response("chat-1", "ok")).await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());

    let request = base_request(vec![
        ResponseItem::Message {
            id: None,
            role: "developer".to_string(),
            content: vec![ContentItem::InputText {
                text: "developer instruction".to_string(),
            }],
            phase: None,
        },
        user_message("hello"),
    ]);

    let _ = collect_stream(gateway.stream_responses(request).await.expect("stream")).await;

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].messages.len(), 2);
    assert_eq!(requests[0].messages[0].role, "system");
    assert_eq!(
        requests[0].messages[0]
            .content
            .as_ref()
            .and_then(|value| value.as_str()),
        Some("developer instruction")
    );
    assert_eq!(requests[0].messages[1].role, "user");
}

#[tokio::test]
async fn replays_reasoning_into_follow_up_request() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(
            MockResponse::new("chat-1")
                .reasoning("think step")
                .text("hello"),
        )
        .await;
    upstream
        .push_response(text_response("chat-2", "follow up done"))
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());

    let first_request = base_request(vec![user_message("hello")]);
    let first_events = collect_stream(
        gateway
            .clone()
            .stream_responses(first_request.clone())
            .await
            .expect("first stream"),
    )
    .await;
    let public_items = done_items(&first_events);

    let mut second_input = first_request.input;
    second_input.extend(public_items);
    second_input.push(user_message("again"));
    let second_request = base_request(second_input);

    let _ = collect_stream(
        gateway
            .stream_responses(second_request)
            .await
            .expect("second stream"),
    )
    .await;

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 2);
    let second_messages = &requests[1].messages;
    assert_eq!(second_messages.len(), 3);
    assert_eq!(second_messages[1].role, "assistant");
    assert_eq!(
        second_messages[1].reasoning_content.as_deref(),
        Some("think step")
    );
    assert_eq!(
        second_messages[1]
            .content
            .as_ref()
            .and_then(|value| value.as_str()),
        Some("hello")
    );
}

#[tokio::test]
async fn forwards_configured_upstream_chat_kwargs() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(text_response("chat-1", "hello"))
        .await;
    let gateway = test_gateway_with_config(
        upstream.clone(),
        MockSearch::default(),
        Config {
            upstream_model: Some("GLM-5.1".to_string()),
            upstream_chat_kwargs: JsonMap::from_iter([(
                "clear_thinking".to_string(),
                json!(false),
            )]),
            brave_api_key: None,
            ..test_config()
        },
    );

    let _ = collect_stream(
        gateway
            .stream_responses(base_request(vec![user_message("hello")]))
            .await
            .expect("stream"),
    )
    .await;

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1);
    assert_eq!(
        requests[0].extra_body.get("clear_thinking"),
        Some(&json!(false))
    );
}

#[tokio::test]
async fn forwards_profile_specific_upstream_chat_kwargs_for_backend_model() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(text_response("chat-1", "hello"))
        .await;
    let gateway = test_gateway_with_config(
        upstream.clone(),
        MockSearch::default(),
        Config {
            model_profiles: std::collections::BTreeMap::from([(
                "Kimi-K2.6".to_string(),
                llmconduit::config::ModelProfile {
                    upstream_model: None,
                    system_prompt_prefix: None,
                    upstream_chat_kwargs: JsonMap::from_iter([(
                        "chat_template_kwargs".to_string(),
                        json!({
                            "thinking": true,
                            "preserve_thinking": true
                        }),
                    )]),
                    ..Default::default()
                },
            )]),
            brave_api_key: None,
            ..test_config()
        },
    );

    let mut request = base_request(vec![user_message("hello")]);
    request.model = "Kimi-K2.6".to_string();

    let _ = collect_stream(gateway.stream_responses(request).await.expect("stream")).await;

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].model, "Kimi-K2.6");
    assert_eq!(
        requests[0].extra_body.get("chat_template_kwargs"),
        Some(&json!({
            "thinking": true,
            "preserve_thinking": true
        }))
    );
}

#[tokio::test]
async fn prepends_profile_system_prompt_prefix_for_responses_requests() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(text_response("chat-1", "hello"))
        .await;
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

    let _ = collect_stream(
        gateway
            .stream_responses(base_request(vec![user_message("hello")]))
            .await
            .expect("stream"),
    )
    .await;

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].messages[0].role, "system");
    assert_eq!(
        requests[0].messages[0]
            .content
            .as_ref()
            .and_then(|value| value.as_str()),
        Some("Profile prefix.")
    );
    assert_eq!(requests[0].messages[1].role, "user");
}

#[tokio::test]
async fn request_values_override_configured_upstream_defaults_and_merge_chat_template_kwargs() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(text_response("chat-1", "hello"))
        .await;
    let mut config = test_config();
    config.upstream_chat_kwargs = JsonMap::from_iter([
        ("temperature".to_string(), json!(0.2)),
        ("max_tokens".to_string(), json!(1024)),
        ("top_k".to_string(), json!(20)),
        (
            "chat_template_kwargs".to_string(),
            json!({
                "enable_thinking": true,
                "preserve_thinking": true,
                "nested": {
                    "from_default": true,
                    "shared": "default"
                }
            }),
        ),
    ]);
    let gateway = test_gateway_with_config(upstream.clone(), MockSearch::default(), config);

    let mut request = base_request(vec![user_message("hello")]);
    request.temperature = Some(0.7);
    request.max_output_tokens = Some(256);
    request.extra_body = std::collections::BTreeMap::from([
        ("top_k".to_string(), json!(5)),
        (
            "chat_template_kwargs".to_string(),
            json!({
                "preserve_thinking": false,
                "thinking": true,
                "nested": {
                    "shared": "request"
                }
            }),
        ),
    ]);

    let _ = collect_stream(gateway.stream_responses(request).await.expect("stream")).await;

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].temperature, Some(0.7));
    assert_eq!(requests[0].max_output_tokens, Some(256));
    assert_eq!(requests[0].extra_body.get("temperature"), None);
    assert_eq!(requests[0].extra_body.get("max_tokens"), None);
    assert_eq!(requests[0].extra_body.get("top_k"), Some(&json!(5)));
    assert_eq!(
        requests[0].extra_body.get("chat_template_kwargs"),
        Some(&json!({
            "enable_thinking": true,
            "preserve_thinking": false,
            "thinking": true,
            "nested": {
                "from_default": true,
                "shared": "request"
            }
        }))
    );
}

#[tokio::test]
async fn merges_instructions_and_developer_into_single_system_message() {
    let upstream = MockUpstream::default();
    upstream.push_response(text_response("chat-1", "ok")).await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());

    let mut request = base_request(vec![
        user_message("hello"),
        ResponseItem::message_text("assistant", "hi"),
        ResponseItem::Message {
            id: None,
            role: "developer".to_string(),
            content: vec![ContentItem::InputText {
                text: "be concise".to_string(),
            }],
            phase: None,
        },
        user_message("how are you?"),
    ]);
    request.instructions = "You are a helpful assistant.".to_string();

    let _ = collect_stream(gateway.stream_responses(request).await.expect("stream")).await;

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].messages[0].role, "system");
    assert_eq!(
        requests[0].messages[0]
            .content
            .as_ref()
            .and_then(|v| v.as_str()),
        Some("You are a helpful assistant.")
    );
    // Mid-conversation developer message stays in place (not hoisted)
    assert_eq!(requests[0].messages[3].role, "system");
    assert_eq!(
        requests[0].messages[3]
            .content
            .as_ref()
            .and_then(|v| v.as_str()),
        Some("be concise")
    );
}

#[tokio::test]
async fn merges_multiple_developer_messages_scattered_in_history() {
    let upstream = MockUpstream::default();
    upstream.push_response(text_response("chat-1", "ok")).await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());

    let mut request = base_request(vec![
        ResponseItem::Message {
            id: None,
            role: "developer".to_string(),
            content: vec![ContentItem::InputText {
                text: "first instruction".to_string(),
            }],
            phase: None,
        },
        user_message("hello"),
        ResponseItem::message_text("assistant", "hi"),
        ResponseItem::Message {
            id: None,
            role: "developer".to_string(),
            content: vec![ContentItem::InputText {
                text: "second instruction".to_string(),
            }],
            phase: None,
        },
        user_message("how are you?"),
        ResponseItem::message_text("assistant", "fine"),
        ResponseItem::Message {
            id: None,
            role: "developer".to_string(),
            content: vec![ContentItem::InputText {
                text: "third instruction".to_string(),
            }],
            phase: None,
        },
        user_message("bye"),
    ]);
    request.instructions = "base".to_string();

    let _ = collect_stream(gateway.stream_responses(request).await.expect("stream")).await;

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1);
    let messages = &requests[0].messages;
    assert_eq!(messages[0].role, "system");
    assert_eq!(
        messages[0].content.as_ref().and_then(|v| v.as_str()),
        Some("base\n\nfirst instruction")
    );
    let system_count = messages.iter().filter(|m| m.role == "system").count();
    assert_eq!(
        system_count, 3,
        "initial block coalesced, mid-conversation stay in place"
    );
}

#[tokio::test]
async fn no_system_message_when_no_instructions_and_no_developer() {
    let upstream = MockUpstream::default();
    upstream.push_response(text_response("chat-1", "ok")).await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());

    let request = base_request(vec![
        user_message("hello"),
        ResponseItem::message_text("assistant", "hi"),
        user_message("bye"),
    ]);

    let _ = collect_stream(gateway.stream_responses(request).await.expect("stream")).await;

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1);
    let system_count = requests[0]
        .messages
        .iter()
        .filter(|m| m.role == "system")
        .count();
    assert_eq!(system_count, 0, "no system message when nothing to merge");
    assert_eq!(requests[0].messages[0].role, "user");
}

#[tokio::test]
async fn developer_only_no_instructions_produces_single_system_message() {
    let upstream = MockUpstream::default();
    upstream.push_response(text_response("chat-1", "ok")).await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());

    let request = base_request(vec![
        ResponseItem::Message {
            id: None,
            role: "developer".to_string(),
            content: vec![ContentItem::InputText {
                text: "instruction A".to_string(),
            }],
            phase: None,
        },
        ResponseItem::Message {
            id: None,
            role: "developer".to_string(),
            content: vec![ContentItem::InputText {
                text: "instruction B".to_string(),
            }],
            phase: None,
        },
        user_message("hello"),
    ]);

    let _ = collect_stream(gateway.stream_responses(request).await.expect("stream")).await;

    let requests = upstream.requests().await;
    let messages = &requests[0].messages;
    assert_eq!(messages[0].role, "system");
    assert_eq!(
        messages[0].content.as_ref().and_then(|v| v.as_str()),
        Some("instruction A\n\ninstruction B")
    );
    assert_eq!(messages[1].role, "user");
    let system_count = messages.iter().filter(|m| m.role == "system").count();
    assert_eq!(system_count, 1);
}

#[tokio::test]
async fn function_call_history_with_developer_message_produces_correct_ordering() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(text_response("chat-1", "result is 555"))
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());

    let mut request = base_request(vec![
        user_message("what is 15 * 37?"),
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
        ResponseItem::message_text("assistant", "15 * 37 = 555"),
        ResponseItem::Message {
            id: None,
            role: "developer".to_string(),
            content: vec![ContentItem::InputText {
                text: "show work step by step".to_string(),
            }],
            phase: None,
        },
        user_message("now add 45"),
    ]);
    request.instructions = "You are a calculator.".to_string();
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
    assert!(
        event_names(&events).contains(&"response.completed"),
        "stream should complete successfully"
    );

    let requests = upstream.requests().await;
    let messages = &requests[0].messages;
    assert_eq!(messages[0].role, "system");
    assert_eq!(
        messages[0].content.as_ref().and_then(|v| v.as_str()),
        Some("You are a calculator.")
    );
    assert_eq!(messages[1].role, "user");
    assert_eq!(messages[2].role, "assistant");
    assert!(
        messages[2].tool_calls.is_some(),
        "assistant message should have tool_calls"
    );
    assert_eq!(messages[3].role, "tool");
    assert_eq!(messages[3].tool_call_id.as_deref(), Some("call_001"));
    assert_eq!(messages[4].role, "assistant");
    assert_eq!(messages[5].role, "system");
    assert_eq!(
        messages[5].content.as_ref().and_then(|v| v.as_str()),
        Some("show work step by step")
    );
    assert_eq!(messages[6].role, "user");
    let system_count = messages.iter().filter(|m| m.role == "system").count();
    assert_eq!(system_count, 2);
}

#[tokio::test]
async fn multiple_function_calls_interleaved_with_developer_messages() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(text_response("chat-1", "done"))
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());

    let mut request = base_request(vec![
        user_message("weather and time"),
        ResponseItem::FunctionCall {
            id: None,
            name: "get_weather".to_string(),
            namespace: None,
            arguments: r#"{"city":"NYC"}"#.to_string(),
            call_id: "call_w1".to_string(),
        },
        ResponseItem::FunctionCallOutput {
            call_id: "call_w1".to_string(),
            output: serde_json::Value::String("72F".to_string()),
        },
        ResponseItem::FunctionCall {
            id: None,
            name: "get_time".to_string(),
            namespace: None,
            arguments: r#"{"tz":"EST"}"#.to_string(),
            call_id: "call_t1".to_string(),
        },
        ResponseItem::FunctionCallOutput {
            call_id: "call_t1".to_string(),
            output: serde_json::Value::String("2:30 PM".to_string()),
        },
        ResponseItem::message_text("assistant", "NYC: 72F, 2:30 PM"),
        ResponseItem::Message {
            id: None,
            role: "developer".to_string(),
            content: vec![ContentItem::InputText {
                text: "include celsius".to_string(),
            }],
            phase: None,
        },
        user_message("what about London?"),
    ]);
    request.instructions = "You have weather and time tools.".to_string();
    request.tools = vec![
        ToolSpec::Function {
            name: "get_weather".to_string(),
            description: "Get weather".to_string(),
            strict: false,
            parameters: json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}),
        },
        ToolSpec::Function {
            name: "get_time".to_string(),
            description: "Get time".to_string(),
            strict: false,
            parameters: json!({"type": "object", "properties": {"tz": {"type": "string"}}, "required": ["tz"]}),
        },
    ];

    let events = collect_stream(gateway.stream_responses(request).await.expect("stream")).await;
    assert!(event_names(&events).contains(&"response.completed"));

    let requests = upstream.requests().await;
    let messages = &requests[0].messages;
    assert_eq!(messages[0].role, "system");
    assert_eq!(
        messages[0].content.as_ref().and_then(|v| v.as_str()),
        Some("You have weather and time tools.")
    );
    let roles: Vec<&str> = messages.iter().map(|m| m.role.as_str()).collect();
    assert_eq!(
        roles,
        vec![
            "system",
            "user",
            "assistant",
            "tool",
            "assistant",
            "tool",
            "assistant",
            "system",
            "user"
        ]
    );
}

#[tokio::test]
async fn reasoning_with_developer_message_preserves_reasoning_content() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(text_response("chat-1", "5x^4"))
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());

    let mut request = base_request(vec![
        user_message("derivative of x^3?"),
        ResponseItem::Reasoning {
            id: "rsn_1".to_string(),
            summary: vec![ReasoningSummaryItem::SummaryText {
                text: "power rule".to_string(),
            }],
            content: None,
            encrypted_content: None,
        },
        ResponseItem::message_text("assistant", "3x^2"),
        ResponseItem::Message {
            id: None,
            role: "developer".to_string(),
            content: vec![ContentItem::InputText {
                text: "show derivation steps".to_string(),
            }],
            phase: None,
        },
        user_message("what about x^5?"),
    ]);
    request.instructions = "You are a math tutor.".to_string();

    let events = collect_stream(gateway.stream_responses(request).await.expect("stream")).await;
    assert!(event_names(&events).contains(&"response.completed"));

    let requests = upstream.requests().await;
    let messages = &requests[0].messages;
    assert_eq!(messages[0].role, "system");
    assert_eq!(
        messages[0].content.as_ref().and_then(|v| v.as_str()),
        Some("You are a math tutor.")
    );
    assert_eq!(messages[1].role, "user");
    assert_eq!(messages[2].role, "assistant");
    assert_eq!(
        messages[2].reasoning_content.as_deref(),
        Some("power rule"),
        "reasoning should be attached to the following assistant message"
    );
    assert_eq!(messages[3].role, "system");
    assert_eq!(
        messages[3].content.as_ref().and_then(|v| v.as_str()),
        Some("show derivation steps")
    );
    assert_eq!(messages[4].role, "user");
}

#[tokio::test]
async fn custom_tool_call_with_developer_message() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(text_response("chat-1", "result"))
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());

    let mut request = base_request(vec![
        user_message("run my script"),
        ResponseItem::CustomToolCall {
            status: Some("completed".to_string()),
            call_id: "call_ct1".to_string(),
            name: "run_script".to_string(),
            input: r#"print('hello')"#.to_string(),
        },
        ResponseItem::CustomToolCallOutput {
            call_id: "call_ct1".to_string(),
            name: Some("run_script".to_string()),
            output: serde_json::Value::String("hello".to_string()),
        },
        ResponseItem::message_text("assistant", "script printed hello"),
        ResponseItem::Message {
            id: None,
            role: "developer".to_string(),
            content: vec![ContentItem::InputText {
                text: "always explain what the script does".to_string(),
            }],
            phase: None,
        },
        user_message("run it again with different input"),
    ]);
    request.instructions = "You can run scripts.".to_string();
    request.tools = vec![ToolSpec::Custom {
        name: "run_script".to_string(),
        description: "Run a Python script".to_string(),
        format: llmconduit::models::responses::CustomToolFormat {
            kind: "text".to_string(),
            syntax: "python".to_string(),
            definition: "Python code to execute".to_string(),
        },
    }];

    let events = collect_stream(gateway.stream_responses(request).await.expect("stream")).await;
    assert!(event_names(&events).contains(&"response.completed"));

    let requests = upstream.requests().await;
    let messages = &requests[0].messages;
    assert_eq!(messages[0].role, "system");
    assert_eq!(
        messages[0].content.as_ref().and_then(|v| v.as_str()),
        Some("You can run scripts.")
    );
    let system_count = messages.iter().filter(|m| m.role == "system").count();
    assert_eq!(system_count, 2);
    assert_eq!(messages[1].role, "user");
    assert_eq!(messages[2].role, "assistant");
    assert!(messages[2].tool_calls.is_some());
    assert_eq!(messages[3].role, "tool");
    assert_eq!(messages[4].role, "assistant");
    assert_eq!(messages[5].role, "system");
    assert_eq!(
        messages[5].content.as_ref().and_then(|v| v.as_str()),
        Some("always explain what the script does")
    );
    assert_eq!(messages[6].role, "user");
}

#[tokio::test]
async fn local_shell_call_in_history_with_developer_message() {
    let upstream = MockUpstream::default();
    upstream.push_response(text_response("chat-1", "ok")).await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());

    let mut request = base_request(vec![
        user_message("list files"),
        ResponseItem::LocalShellCall {
            id: Some("ls_1".to_string()),
            call_id: Some("call_ls1".to_string()),
            status: "completed".to_string(),
            action: llmconduit::models::responses::LocalShellAction::Exec(
                llmconduit::models::responses::LocalShellExecAction {
                    command: vec!["ls".to_string(), "-la".to_string()],
                    timeout_ms: None,
                    working_directory: None,
                    env: None,
                    user: None,
                },
            ),
        },
        ResponseItem::FunctionCallOutput {
            call_id: "call_ls1".to_string(),
            output: serde_json::Value::String("file1.txt\nfile2.txt".to_string()),
        },
        ResponseItem::message_text("assistant", "found 2 files"),
        ResponseItem::Message {
            id: None,
            role: "developer".to_string(),
            content: vec![ContentItem::InputText {
                text: "include file sizes".to_string(),
            }],
            phase: None,
        },
        user_message("show details"),
    ]);
    request.instructions = "You can run shell commands.".to_string();
    request.tools = vec![ToolSpec::LocalShell {}];

    let events = collect_stream(gateway.stream_responses(request).await.expect("stream")).await;
    assert!(event_names(&events).contains(&"response.completed"));

    let requests = upstream.requests().await;
    let messages = &requests[0].messages;
    assert_eq!(messages[0].role, "system");
    let system_count = messages.iter().filter(|m| m.role == "system").count();
    assert_eq!(system_count, 2);
    let roles: Vec<&str> = messages.iter().map(|m| m.role.as_str()).collect();
    assert_eq!(
        roles,
        vec![
            "system",
            "user",
            "assistant",
            "tool",
            "assistant",
            "system",
            "user"
        ]
    );
}

#[tokio::test]
async fn long_multi_turn_conversation_no_system_drift() {
    let upstream = MockUpstream::default();
    upstream.push_response(text_response("chat-1", "5")).await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());

    let mut request = base_request(vec![
        user_message("count from 1"),
        ResponseItem::message_text("assistant", "1"),
        user_message("next"),
        ResponseItem::message_text("assistant", "2"),
        user_message("next"),
        ResponseItem::message_text("assistant", "3"),
        user_message("next"),
        ResponseItem::message_text("assistant", "4"),
        user_message("next"),
    ]);
    request.instructions = "You count numbers.".to_string();

    let events = collect_stream(gateway.stream_responses(request).await.expect("stream")).await;
    assert!(event_names(&events).contains(&"response.completed"));

    let requests = upstream.requests().await;
    let messages = &requests[0].messages;
    assert_eq!(messages[0].role, "system");
    assert_eq!(messages.len(), 10); // system + 5 user + 4 assistant
    let system_count = messages.iter().filter(|m| m.role == "system").count();
    assert_eq!(system_count, 1);
}

#[tokio::test]
async fn system_role_in_input_merged_with_instructions() {
    let upstream = MockUpstream::default();
    upstream.push_response(text_response("chat-1", "ok")).await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());

    let mut request = base_request(vec![
        ResponseItem::Message {
            id: None,
            role: "system".to_string(),
            content: vec![ContentItem::InputText {
                text: "extra system context".to_string(),
            }],
            phase: None,
        },
        user_message("hello"),
    ]);
    request.instructions = "base instructions".to_string();

    let _ = collect_stream(gateway.stream_responses(request).await.expect("stream")).await;

    let requests = upstream.requests().await;
    let messages = &requests[0].messages;
    assert_eq!(messages[0].role, "system");
    assert_eq!(
        messages[0].content.as_ref().and_then(|v| v.as_str()),
        Some("base instructions\n\nextra system context")
    );
    let system_count = messages.iter().filter(|m| m.role == "system").count();
    assert_eq!(system_count, 1);
}

#[tokio::test]
async fn merges_assistant_message_and_tool_call_into_single_upstream_message() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(text_response("chat-2", "done"))
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());

    let request = ResponsesRequest {
        instructions: "You are helpful.".to_string(),
        tools: vec![ToolSpec::Function {
            name: "exec_command".to_string(),
            description: "Run a command".to_string(),
            strict: false,
            parameters: json!({
                "type": "object",
                "properties": { "cmd": { "type": "string" } },
                "required": ["cmd"]
            }),
        }],
        reasoning: None,
        ..base_request(vec![
            user_message("explore the codebase"),
            // Assistant reasoning (from a previous turn)
            ResponseItem::Reasoning {
                id: "reasoning_1".to_string(),
                summary: vec![],
                content: Some(vec![
                    llmconduit::models::responses::ReasoningContentItem::ReasoningText {
                        text: "Let me look at the files.".to_string(),
                    },
                ]),
                encrypted_content: None,
            },
            // Assistant text message (from same turn)
            ResponseItem::Message {
                id: None,
                role: "assistant".to_string(),
                content: vec![ContentItem::OutputText {
                    text: "I'll search the codebase.".to_string(),
                }],
                phase: None,
            },
            // Tool call (from same turn — should merge with the assistant message above)
            ResponseItem::FunctionCall {
                id: None,
                call_id: "call_abc".to_string(),
                name: "exec_command".to_string(),
                arguments: r#"{"cmd":"ls"}"#.to_string(),
                namespace: None,
            },
            // Tool result
            ResponseItem::FunctionCallOutput {
                call_id: "call_abc".to_string(),
                output: json!("file1.rs\nfile2.rs"),
            },
        ])
    };

    let _ = collect_stream(gateway.stream_responses(request).await.expect("stream")).await;

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1);
    let messages = &requests[0].messages;

    assert_eq!(messages.iter().filter(|m| m.role == "assistant").count(), 1);
    let content_msg = messages
        .iter()
        .find(|m| m.role == "assistant" && m.content.is_some())
        .expect("assistant message with content");
    assert_eq!(
        content_msg.content,
        Some(serde_json::Value::String(
            "I'll search the codebase.".to_string()
        ))
    );
    assert_eq!(
        content_msg.reasoning_content.as_deref(),
        Some("Let me look at the files.")
    );
    assert_eq!(content_msg.tool_calls.as_ref().unwrap().len(), 1);
}

#[tokio::test]
async fn merges_multiple_tool_calls_into_single_upstream_assistant_message() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(text_response("chat-2", "done"))
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());

    let request = ResponsesRequest {
        instructions: "You are helpful.".to_string(),
        tools: vec![
            ToolSpec::Function {
                name: "read_file".to_string(),
                description: "Read a file".to_string(),
                strict: false,
                parameters: json!({"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}),
            },
            ToolSpec::Function {
                name: "grep".to_string(),
                description: "Search".to_string(),
                strict: false,
                parameters: json!({"type":"object","properties":{"pattern":{"type":"string"}},"required":["pattern"]}),
            },
        ],
        reasoning: None,
        ..base_request(vec![
            user_message("read two files"),
            // Three tool calls from the same assistant turn
            ResponseItem::FunctionCall {
                id: None,
                call_id: "call_1".to_string(),
                name: "read_file".to_string(),
                arguments: r#"{"path":"a.rs"}"#.to_string(),
                namespace: None,
            },
            ResponseItem::FunctionCall {
                id: None,
                call_id: "call_2".to_string(),
                name: "read_file".to_string(),
                arguments: r#"{"path":"b.rs"}"#.to_string(),
                namespace: None,
            },
            ResponseItem::FunctionCall {
                id: None,
                call_id: "call_3".to_string(),
                name: "grep".to_string(),
                arguments: r#"{"pattern":"TODO"}"#.to_string(),
                namespace: None,
            },
            ResponseItem::FunctionCallOutput {
                call_id: "call_1".to_string(),
                output: json!("contents of a.rs"),
            },
            ResponseItem::FunctionCallOutput {
                call_id: "call_2".to_string(),
                output: json!("contents of b.rs"),
            },
            ResponseItem::FunctionCallOutput {
                call_id: "call_3".to_string(),
                output: json!("no matches"),
            },
        ])
    };

    let _ = collect_stream(gateway.stream_responses(request).await.expect("stream")).await;

    let requests = upstream.requests().await;
    let messages = &requests[0].messages;

    // All three tool calls should be in a single assistant message
    let assistant_msgs: Vec<_> = messages.iter().filter(|m| m.role == "assistant").collect();
    assert_eq!(
        assistant_msgs.len(),
        1,
        "expected exactly one assistant message"
    );
    assert_eq!(
        assistant_msgs[0].tool_calls.as_ref().unwrap().len(),
        3,
        "expected 3 tool calls in the single assistant message"
    );

    // Three tool results should follow
    let tool_msgs: Vec<_> = messages.iter().filter(|m| m.role == "tool").collect();
    assert_eq!(tool_msgs.len(), 3);
}

/// `/v1/responses` accepts a message whose `content` is a plain string, a
/// function `tool_choice` in the Responses shape, and the `text.format` kinds
/// that carry no schema.
#[tokio::test]
async fn responses_ingress_accepts_string_content_flat_tool_choice_and_schemaless_formats() {
    let upstream = MockUpstream::default();
    for _ in 0..2 {
        upstream.push_response(text_response("chat-1", "{}")).await;
    }
    let gateway = test_gateway(upstream.clone(), MockSearch::default());
    let app = llmconduit::build_app_from_gateway(gateway);
    let body = |format: &str| {
        json!({
            "model": "glm-5.1",
            "input": [
                {"type": "message", "role": "user", "content": "first question"},
                {"type": "message", "role": "assistant", "content": "first answer"},
                {"type": "message", "role": "user", "content": "second question"}
            ],
            "tools": [{
                "type": "function",
                "name": "lookup",
                "description": "Look something up",
                "parameters": {"type": "object"}
            }],
            "tool_choice": {"type": "function", "name": "lookup"},
            "text": {"format": {"type": format}}
        })
    };

    let (status, text) = post_json_text(&app, "/v1/responses", body("json_object")).await;
    assert_eq!(status, 200, "{text}");
    let (status, text) = post_json_text(&app, "/v1/responses", body("text")).await;
    assert_eq!(status, 200, "{text}");

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 2);
    assert_eq!(
        requests[0]
            .messages
            .iter()
            .map(|message| (message.role.as_str(), message.content.clone()))
            .collect::<Vec<_>>(),
        vec![
            ("user", Some(json!("first question"))),
            ("assistant", Some(json!("first answer"))),
            ("user", Some(json!("second question"))),
        ]
    );
    assert_eq!(
        requests[0].tool_choice,
        Some(json!({"type": "function", "function": {"name": "lookup"}}))
    );
    assert_eq!(
        requests[0].response_format,
        Some(json!({"type": "json_object"}))
    );
    assert_eq!(requests[1].response_format, None);
}

#[tokio::test]
async fn responses_preserves_multimodal_input_parts() {
    let upstream = MockUpstream::default();
    upstream.push_response(text_response("chat-1", "ok")).await;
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
                    { "type": "input_text", "text": "Inspect these" },
                    {
                        "type": "input_image",
                        "image_url": "data:image/png;base64,abc",
                        "detail": "high"
                    },
                    {
                        "type": "input_file",
                        "file_id": "file_doc",
                        "filename": "brief.pdf"
                    },
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": "UklGRg==",
                            "format": "wav"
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
                .uri("/v1/responses")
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
                    "url": "data:image/png;base64,abc",
                    "detail": "high"
                }
            },
            {
                "type": "input_file",
                "file_id": "file_doc",
                "filename": "brief.pdf"
            },
            {
                "type": "input_audio",
                "input_audio": {
                    "data": "UklGRg==",
                    "format": "wav"
                }
            }
        ]))
    );
}
