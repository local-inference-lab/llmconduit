//! Server-side web search on the Responses surface: the search loop, its
//! round limit, usage across rounds, and search calls in the input history.

mod common;

use common::MockResponse;
use common::MockSearch;
use common::MockUpstream;
use common::base_request;
use common::collect_stream;
use common::done_items;
use common::event_names;
use common::events_blob;
use common::hosted_web_search_tool;
use common::test_config;
use common::test_gateway;
use common::test_gateway_with_config;
use common::text_response;
use common::tool_call_response;
use common::user_message;
use llmconduit::models::chat::ChatCompletionRequest;
use llmconduit::models::responses::ResponseItem;
use llmconduit::models::responses::ToolSpec;
use pretty_assertions::assert_eq;
use serde_json::json;

#[tokio::test]
async fn web_search_preserves_parallel_tool_calls_across_rounds() {
    for parallel_tool_calls in [None, Some(true), Some(false)] {
        let upstream = MockUpstream::default();
        upstream
            .push_response(tool_call_response(
                "chat-1",
                "call_search",
                "web_search",
                "{\"query\":\"weather seattle\"}",
            ))
            .await;
        upstream
            .push_response(text_response("chat-2", "It is rainy."))
            .await;
        let search = MockSearch::default();
        let gateway = test_gateway(upstream.clone(), search.clone());
        let mut request = base_request(vec![user_message("weather?")]);
        request.parallel_tool_calls = parallel_tool_calls;
        request.tools = vec![ToolSpec::WebSearch {
            external_web_access: Some(true),
            filters: None,
            user_location: None,
            search_context_size: None,
            search_content_types: None,
        }];
        let events = collect_stream(gateway.stream_responses(request).await.expect("stream")).await;
        assert!(event_names(&events).contains(&"response.completed"));
        assert_eq!(search.queries().await.as_slice(), &["weather seattle"]);
        let requests = upstream.requests().await;
        assert_eq!(requests.len(), 2);
        assert!(
            requests
                .iter()
                .all(|request| request.parallel_tool_calls == parallel_tool_calls)
        );
        assert_eq!(requests[1].messages.last().unwrap().role, "tool");
    }
}

#[tokio::test]
async fn hides_web_search_loop_and_sends_tool_result_to_next_round() {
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
    upstream
        .push_response(text_response("chat-3", "Follow up done."))
        .await;
    let search = MockSearch::default();
    let gateway = test_gateway(upstream.clone(), search.clone());

    let mut first_request = base_request(vec![user_message("weather?")]);
    first_request.tools = vec![ToolSpec::WebSearch {
        external_web_access: Some(true),
        filters: None,
        user_location: None,
        search_context_size: None,
        search_content_types: None,
    }];
    let first_events = collect_stream(
        gateway
            .clone()
            .stream_responses(first_request.clone())
            .await
            .expect("first stream"),
    )
    .await;

    assert_eq!(
        event_names(&first_events),
        vec![
            "response.created",
            "response.in_progress",
            "response.function_call_arguments.delta",
            "response.output_item.added",
            "response.output_item.done",
            "response.web_search_results",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.completed",
        ]
    );
    let ws_done = first_events.iter().find(|e| {
        e["_event"] == "response.output_item.done"
            && e["item"]["type"].as_str() == Some("web_search_call")
    });
    assert!(ws_done.is_some(), "expected a web_search_call done event");
    assert_eq!(
        search.queries().await.as_slice(),
        &["weather seattle".to_string()]
    );

    let mut second_input = first_request.input;
    second_input.extend(done_items(&first_events));
    second_input.push(user_message("why?"));
    let second_request = base_request(second_input);
    let _ = collect_stream(
        gateway
            .stream_responses(second_request)
            .await
            .expect("second stream"),
    )
    .await;

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 3);
    assert_eq!(requests[1].messages.len(), 3);
    assert_eq!(requests[1].messages[2].role, "tool");
    assert_eq!(
        requests[1].messages[2]
            .content
            .as_ref()
            .and_then(|value| value.as_str()),
        Some("Search result for weather seattle")
    );
    assert_eq!(requests[2].messages.len(), 5);
    assert_eq!(requests[2].messages[2].role, "tool");
    assert_eq!(requests[2].messages[3].role, "assistant");
}

#[tokio::test]
async fn web_search_emits_structured_results_event_for_anthropic_clients() {
    // Regression: resp2chat ran Brave server-side but never told the client a
    // search happened, so Claude Code reported "Did 0 searches" with no source
    // chips. The engine must emit a `response.web_search_results` event the
    // Anthropic converter turns into server_tool_use + web_search_tool_result.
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
    let search = MockSearch::default();
    let gateway = test_gateway(upstream.clone(), search.clone());

    let mut request = base_request(vec![user_message("weather?")]);
    request.tools = vec![ToolSpec::WebSearch {
        external_web_access: Some(true),
        filters: None,
        user_location: None,
        search_context_size: None,
        search_content_types: None,
    }];
    let events = collect_stream(gateway.stream_responses(request).await.expect("stream")).await;

    let ws = events
        .iter()
        .find(|e| e["_event"] == "response.web_search_results")
        .expect("expected a response.web_search_results event");
    assert_eq!(ws["query"], "weather seattle");
    assert!(
        ws["tool_use_id"].as_str().is_some_and(|s| !s.is_empty()),
        "web_search_results must carry a non-empty tool_use_id"
    );
    assert_eq!(
        ws["results"],
        serde_json::json!([
            {
                "type": "web_search_result",
                "url": "https://example.com/result",
                "title": "Result for weather seattle"
            }
        ])
    );
}

#[tokio::test]
async fn web_search_continuation_round_relaxes_forced_tool_choice() {
    // Regression: Claude Code forces `tool_choice` to the web_search server
    // tool. The first upstream round must keep that forced choice, but the
    // continuation round (after Brave results are injected) must relax to
    // `auto` — otherwise vLLM/Kimi emits the final answer text into
    // `function.arguments` and the turn fails with a JSON parse error.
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
        .push_response(text_response("chat-2", "It is sunny."))
        .await;
    let search = MockSearch::default();
    let gateway = test_gateway(upstream.clone(), search.clone());

    let mut request = base_request(vec![user_message("weather?")]);
    request.tools = vec![ToolSpec::WebSearch {
        external_web_access: Some(true),
        filters: None,
        user_location: None,
        search_context_size: None,
        search_content_types: None,
    }];
    let forced = json!({"type": "function", "function": {"name": "web_search"}});
    request.tool_choice = forced.clone();

    let _ = collect_stream(gateway.stream_responses(request).await.expect("stream")).await;

    let requests = upstream.requests().await;
    assert_eq!(
        requests.len(),
        2,
        "expected one search round + one answer round"
    );
    assert_eq!(
        requests[0].tool_choice,
        Some(forced),
        "round 1 must keep the forced tool_choice"
    );
    assert_eq!(
        requests[1].tool_choice,
        Some(json!("auto")),
        "web-search continuation round must relax tool_choice to auto"
    );
}

/// Queue `rounds` upstream responses that each call `web_search` once.
async fn push_web_search_rounds(upstream: &MockUpstream, rounds: usize) {
    for n in 0..rounds {
        upstream
            .push_response(tool_call_response(
                &format!("chat-{n}"),
                &format!("call_ws_{n}"),
                "web_search",
                "{\"query\":\"weather seattle\"}",
            ))
            .await;
    }
}

fn offered_tool_names(request: &ChatCompletionRequest) -> Vec<&str> {
    request
        .tools
        .iter()
        .flatten()
        .map(|tool| tool.function.name.as_str())
        .collect()
}

#[tokio::test]
async fn web_search_round_limit_withdraws_search_and_lets_the_model_answer() {
    // The model calls `web_search` in every round up to the configured limit
    // (`max_web_search_rounds: 5`). The request after the limit offers no
    // search tool and no forced tool choice, and the model answers in prose.
    let upstream = MockUpstream::default();
    push_web_search_rounds(&upstream, 5).await;
    upstream
        .push_response(text_response("chat-final", "It is sunny."))
        .await;
    let search = MockSearch::default();
    let gateway = test_gateway(upstream.clone(), search.clone());

    let mut request = base_request(vec![user_message("weather?")]);
    request.tools = vec![
        hosted_web_search_tool(),
        ToolSpec::Function {
            name: "echo".to_string(),
            description: "Echo a value".to_string(),
            strict: false,
            parameters: json!({"type": "object", "properties": {}}),
        },
    ];
    request.tool_choice = json!({"type": "function", "function": {"name": "web_search"}});

    let events = collect_stream(gateway.stream_responses(request).await.expect("stream")).await;
    let names = event_names(&events);
    assert!(names.contains(&"response.completed"), "{names:?}");
    assert!(!names.contains(&"response.failed"), "{names:?}");
    assert!(
        events_blob(&events).contains("It is sunny."),
        "the answer after the limit must reach the client"
    );

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 6, "five search rounds and one answer round");
    assert_eq!(search.queries().await.len(), 5);
    for request in &requests[..5] {
        assert_eq!(offered_tool_names(request), ["echo", "web_search"]);
    }
    assert_eq!(
        offered_tool_names(&requests[5]),
        ["echo"],
        "the request after the limit must not offer the search tool"
    );
    assert_eq!(requests[5].tool_choice, Some(json!("auto")));
    // The answer round still carries every search result.
    assert_eq!(
        requests[5]
            .messages
            .iter()
            .filter(|message| message.role == "tool")
            .count(),
        5
    );
}

#[tokio::test]
async fn web_search_round_limit_is_capped_at_the_hard_ceiling() {
    // A configured limit above 25 is capped at 25 search rounds; the 26th
    // request offers no tools at all and the model answers.
    let upstream = MockUpstream::default();
    push_web_search_rounds(&upstream, 25).await;
    upstream
        .push_response(text_response("chat-final", "It is sunny."))
        .await;
    let search = MockSearch::default();
    let mut config = test_config();
    config.max_web_search_rounds = 100;
    let gateway = test_gateway_with_config(upstream.clone(), search.clone(), config);

    let mut request = base_request(vec![user_message("weather?")]);
    request.tools = vec![hosted_web_search_tool()];
    request.tool_choice = json!({"type": "function", "function": {"name": "web_search"}});

    let events = collect_stream(gateway.stream_responses(request).await.expect("stream")).await;
    let names = event_names(&events);
    assert!(names.contains(&"response.completed"), "{names:?}");
    assert!(!names.contains(&"response.failed"), "{names:?}");

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 26, "25 search rounds and one answer round");
    assert_eq!(search.queries().await.len(), 25);
    assert!(requests[24].tools.is_some());
    assert_eq!(requests[25].tools, None);
}

#[tokio::test]
async fn web_search_call_after_the_round_limit_runs_no_search() {
    // A model that still calls `web_search` after the tool was withdrawn is
    // calling a tool that is not offered: no search runs, and the bounded
    // repair path ends the turn.
    let upstream = MockUpstream::default();
    push_web_search_rounds(&upstream, 12).await;
    let search = MockSearch::default();
    let gateway = test_gateway(upstream.clone(), search.clone());

    let mut request = base_request(vec![user_message("weather?")]);
    request.tools = vec![hosted_web_search_tool()];

    let events = collect_stream(gateway.stream_responses(request).await.expect("stream")).await;
    assert!(event_names(&events).contains(&"response.failed"));
    assert_eq!(
        search.queries().await.len(),
        5,
        "no search may run after the round limit"
    );
    // Five search rounds, the request without the search tool, and one repair
    // round.
    assert_eq!(upstream.requests().await.len(), 7);
}

#[tokio::test]
async fn web_search_call_in_history_lowers_to_placeholder_tool_result() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(text_response("chat-1", "Recovered follow up."))
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());

    let request = base_request(vec![
        user_message("weather?"),
        ResponseItem::WebSearchCall {
            id: Some("ws_old_1".to_string()),
            status: Some("completed".to_string()),
            action: Some(llmconduit::models::responses::WebSearchAction::Search {
                query: Some("weather seattle".to_string()),
                queries: None,
            }),
        },
        ResponseItem::message_text("assistant", "It is rainy."),
        user_message("why?"),
    ]);

    let events = collect_stream(
        gateway
            .stream_responses(request)
            .await
            .expect("stream should not fail"),
    )
    .await;

    assert_eq!(
        event_names(&events),
        vec![
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.completed",
        ]
    );

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].messages.len(), 5);
    assert_eq!(requests[0].messages[1].role, "assistant");
    assert_eq!(requests[0].messages[2].role, "tool");
    assert_eq!(
        requests[0].messages[2].tool_call_id.as_deref(),
        Some("ws_old_1")
    );
    assert_eq!(
        requests[0].messages[2]
            .content
            .as_ref()
            .and_then(|value| value.as_str()),
        Some(
            "Previous web_search completed in an earlier turn, but the original tool result is unavailable. Query: weather seattle"
        )
    );
}

#[tokio::test]
async fn response_completed_accumulates_usage_across_web_search_rounds() {
    let upstream = MockUpstream::default();
    // Round 1: model calls web_search
    upstream
        .push_response(
            MockResponse::new("chat-1")
                .tool_call("call_ws_1", "web_search", r#"{"query":"rust async"}"#)
                .usage(200, 30, 230),
        )
        .await;
    // Round 2: model produces final text after search
    upstream
        .push_response(
            MockResponse::new("chat-2")
                .text("found it")
                .usage(350, 20, 370),
        )
        .await;

    let gateway = test_gateway(upstream, MockSearch::default());
    let mut request = base_request(vec![user_message("search for rust async")]);
    request.tools = vec![ToolSpec::WebSearch {
        external_web_access: Some(true),
        filters: None,
        user_location: None,
        search_context_size: None,
        search_content_types: None,
    }];

    let events = collect_stream(gateway.stream_responses(request).await.expect("stream")).await;

    let completed = events
        .iter()
        .find(|e| e["type"].as_str() == Some("response.completed"))
        .expect("response.completed event");
    let usage = &completed["response"]["usage"];
    assert_eq!(usage["input_tokens"], 200 + 350);
    assert_eq!(usage["output_tokens"], 30 + 20);
    assert_eq!(usage["total_tokens"], 230 + 370);
}
