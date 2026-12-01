//! How upstream reasoning is rendered on the Anthropic Messages stream.
//!
//! The Responses-to-Anthropic converter (`responses_to_anthropic.rs`) decides
//! the shape of reasoning once the shape of the turn is known:
//!   - reasoning that is the only output of a turn ending with `stop` becomes
//!     a `text` block, because the backend put its answer in the reasoning
//!     channel;
//!   - reasoning that is the only output of a turn ending with any other
//!     finish reason stays a `thinking` block;
//!   - reasoning that carries a signature stays a `thinking` block, also at
//!     `stop`;
//!   - reasoning that arrives after text has started is dropped;
//!   - reasoning followed by text is emitted as a `thinking` block before the
//!     `text` block.
//!
//! Most tests drive `/v1/messages` through the full gateway and assert on the
//! sequence of Anthropic content blocks. The last two feed events directly to
//! `AnthropicStreamConverter` and to the conformance harness.

mod common;

use axum::body::Body;
use axum::http::Request;
use common::MockResponse;
use common::MockSearch;
use common::MockUpstream;
use common::parse_anthropic_sse_events;
use common::test_gateway;
use llmconduit::adapters::responses_to_anthropic::AnthropicStreamConverter;
use llmconduit::engine::SseEvent;
use llmconduit::models::anthropic::AnthropicContentBlockStart;
use llmconduit::models::anthropic::AnthropicDelta;
use llmconduit::models::anthropic::AnthropicStreamEvent;
use serde_json::Value;
use serde_json::json;
use tower::ServiceExt;

/// Run an Anthropic streaming `/v1/messages` turn with `thinking` enabled over a
/// single canned upstream turn, returning the parsed Anthropic SSE events.
async fn run_anthropic_stream(response: MockResponse) -> Vec<Value> {
    let upstream = MockUpstream::default();
    upstream.push_response(response).await;
    let gateway = test_gateway(upstream, MockSearch::default());
    let app = llmconduit::build_app_from_gateway(gateway);

    let body = json!({
        "model": "claude-3-7-sonnet-20250219",
        "max_tokens": 1024,
        "stream": true,
        // Thinking is enabled so that the request asks the backend for reasoning.
        // The converter still decides per turn how the reasoning is rendered.
        "thinking": { "type": "enabled", "budget_tokens": 1024 },
        "messages": [{ "role": "user", "content": "Think then answer." }]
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
    parse_anthropic_sse_events(&body_text)
}

/// The ordered `type` of every `content_block_start` in the stream.
fn block_kinds(events: &[Value]) -> Vec<String> {
    events
        .iter()
        .filter(|event| event["type"] == "content_block_start")
        .map(|event| {
            event["content_block"]["type"]
                .as_str()
                .expect("content_block type")
                .to_string()
        })
        .collect()
}

/// Concatenated text from every `text_delta`.
fn text_payload(events: &[Value]) -> String {
    events
        .iter()
        .filter(|event| {
            event["type"] == "content_block_delta" && event["delta"]["type"] == "text_delta"
        })
        .filter_map(|event| event["delta"]["text"].as_str())
        .collect()
}

/// Concatenated text from every `thinking_delta`.
fn thinking_payload(events: &[Value]) -> String {
    events
        .iter()
        .filter(|event| {
            event["type"] == "content_block_delta" && event["delta"]["type"] == "thinking_delta"
        })
        .filter_map(|event| event["delta"]["thinking"].as_str())
        .collect()
}

fn terminal_stop_reason(events: &[Value]) -> String {
    events
        .iter()
        .find(|event| event["type"] == "message_delta" && event["delta"]["stop_reason"].is_string())
        .and_then(|event| event["delta"]["stop_reason"].as_str())
        .expect("terminal stop_reason")
        .to_string()
}

/// Every `content_block_start` has a matching `content_block_stop`, and the
/// stream ends with `message_stop`.
fn assert_well_formed(events: &[Value]) {
    let starts = events
        .iter()
        .filter(|event| event["type"] == "content_block_start")
        .count();
    let stops = events
        .iter()
        .filter(|event| event["type"] == "content_block_stop")
        .count();
    assert_eq!(starts, stops, "content blocks must be balanced: {events:?}");
    assert_eq!(
        events.last().map(|event| event["type"].as_str()),
        Some(Some("message_stop")),
        "stream must end with message_stop: {events:?}"
    );
}

/// Reasoning that is the only output of a turn ending with `stop` is emitted
/// as a single `text` block and no `thinking` block.
#[tokio::test]
async fn reasoning_only_at_stop_is_promoted_to_text() {
    let events = run_anthropic_stream(
        MockResponse::new("chat-1")
            .reasoning("The answer is 42")
            .finish_reason("stop"),
    )
    .await;

    assert_eq!(
        block_kinds(&events),
        vec!["text"],
        "reasoning-only@stop must be a single promoted text block"
    );
    assert_eq!(text_payload(&events), "The answer is 42");
    assert!(
        thinking_payload(&events).is_empty(),
        "promoted reasoning must not also emit a thinking block"
    );
    assert_eq!(terminal_stop_reason(&events), "end_turn");
    assert_well_formed(&events);
}

/// Reasoning that is the only output of a turn ending with `length` stays a
/// `thinking` block, and the turn ends with `max_tokens`.
#[tokio::test]
async fn reasoning_only_at_length_stays_thinking() {
    let events = run_anthropic_stream(
        MockResponse::new("chat-1")
            .reasoning("partial think")
            .finish_reason("length"),
    )
    .await;

    assert_eq!(
        block_kinds(&events),
        vec!["thinking"],
        "truncated reasoning must stay a thinking block, not promote"
    );
    assert_eq!(thinking_payload(&events), "partial think");
    assert!(
        text_payload(&events).is_empty(),
        "length-truncated reasoning must not be promoted to text"
    );
    assert_eq!(terminal_stop_reason(&events), "max_tokens");
    assert_well_formed(&events);
}

/// A turn that ends with `content_filter` is reported as `response.completed`,
/// not `response.incomplete`. Reasoning that is its only output stays a
/// `thinking` block: promotion depends on the terminal reason being `stop`,
/// not on the event type.
#[tokio::test]
async fn reasoning_only_at_content_filter_stays_thinking() {
    let events = run_anthropic_stream(
        MockResponse::new("chat-1")
            .reasoning("filtered answer")
            .finish_reason("content_filter"),
    )
    .await;

    assert_eq!(
        block_kinds(&events),
        vec!["thinking"],
        "content_filter terminal must stay a thinking block, not promote"
    );
    assert_eq!(thinking_payload(&events), "filtered answer");
    assert!(
        text_payload(&events).is_empty(),
        "content_filter reasoning must not be promoted to text"
    );
    assert_well_formed(&events);
}

/// A turn that ends with `tool_calls` is reported as `response.completed` with
/// `terminal_reason: tool_calls`. Reasoning that is its only output stays a
/// `thinking` block.
#[tokio::test]
async fn reasoning_only_at_tool_calls_stays_thinking() {
    let events = run_anthropic_stream(
        MockResponse::new("chat-1")
            .reasoning("let me search")
            .finish_reason("tool_calls"),
    )
    .await;

    assert_eq!(
        block_kinds(&events),
        vec!["thinking"],
        "tool_calls terminal must stay a thinking block, not promote"
    );
    assert!(
        text_payload(&events).is_empty(),
        "tool_calls reasoning must not be promoted to text"
    );
    assert_well_formed(&events);
}

/// Reasoning that carries a signature stays a `thinking` block with its
/// `signature_delta`, also when the turn ends with `stop`.
#[tokio::test]
async fn signed_reasoning_only_stays_thinking_at_stop() {
    let events = run_anthropic_stream(
        MockResponse::new("chat-1")
            .thinking("Hidden chain", "sig_abc")
            .finish_reason("stop"),
    )
    .await;
    assert_eq!(
        block_kinds(&events),
        vec!["thinking"],
        "signed reasoning must stay thinking even at stop"
    );
    assert_eq!(thinking_payload(&events), "Hidden chain");
    assert!(
        text_payload(&events).is_empty(),
        "signed reasoning must never be promoted to text"
    );
    assert!(
        events.iter().any(|event| {
            event["type"] == "content_block_delta"
                && event["delta"]["type"] == "signature_delta"
                && event["delta"]["signature"] == "sig_abc"
        }),
        "the buffered signature must be surfaced: {events:?}"
    );
    assert_eq!(terminal_stop_reason(&events), "end_turn");
    assert_well_formed(&events);
}

/// Concatenated signature from every `signature_delta`.
fn signature_payload(events: &[Value]) -> String {
    events
        .iter()
        .filter(|event| {
            event["type"] == "content_block_delta" && event["delta"]["type"] == "signature_delta"
        })
        .filter_map(|event| event["delta"]["signature"].as_str())
        .collect()
}

/// A signature delivered across several upstream chunks produces several
/// `signature_delta` events whose concatenation, in order, is the full
/// signature.
#[tokio::test]
async fn multi_part_signature_is_accumulated() {
    let events = run_anthropic_stream(
        MockResponse::new("chat-1")
            .thinking("Hidden chain", "sig_")
            .thinking("", "part2_")
            .thinking("", "end")
            .finish_reason("stop"),
    )
    .await;

    assert_eq!(
        block_kinds(&events),
        vec!["thinking"],
        "signed reasoning must stay a single thinking block"
    );
    assert_eq!(
        signature_payload(&events),
        "sig_part2_end",
        "multi-part signature must be concatenated, not truncated to the last piece"
    );
    assert!(
        text_payload(&events).is_empty(),
        "signed reasoning must never be promoted to text"
    );
    assert_eq!(terminal_stop_reason(&events), "end_turn");
    assert_well_formed(&events);
}

/// Reasoning that arrives after text has started is dropped: only the text
/// block is emitted.
#[tokio::test]
async fn late_reasoning_after_text_is_dropped() {
    let events = run_anthropic_stream(
        MockResponse::new("chat-1")
            .text("Hey")
            .reasoning("should not appear")
            .finish_reason("stop"),
    )
    .await;

    assert_eq!(
        block_kinds(&events),
        vec!["text"],
        "late reasoning must be dropped, leaving only the text block"
    );
    assert_eq!(text_payload(&events), "Hey");
    assert!(
        thinking_payload(&events).is_empty(),
        "late reasoning must not be flushed as a thinking block"
    );
    assert!(
        !text_payload(&events).contains("should not appear"),
        "late reasoning text must not leak into the answer"
    );
    assert_eq!(terminal_stop_reason(&events), "end_turn");
    assert_well_formed(&events);
}

/// Reasoning followed by text is emitted as a `thinking` block before the
/// `text` block.
#[tokio::test]
async fn reasoning_then_text_flushes_thinking_before_text() {
    let events = run_anthropic_stream(
        MockResponse::new("chat-1")
            .reasoning("Let me think")
            .text("Answer")
            .finish_reason("stop"),
    )
    .await;

    assert_eq!(
        block_kinds(&events),
        vec!["thinking", "text"],
        "reasoning must flush as thinking before the text block"
    );
    assert_eq!(thinking_payload(&events), "Let me think");
    assert_eq!(text_payload(&events), "Answer");
    assert_eq!(terminal_stop_reason(&events), "end_turn");
    assert_well_formed(&events);
}

/// Run a streaming `/v1/messages` turn with the server-side `web_search` tool
/// over two upstream rounds, the search round and the round after the results,
/// and return the parsed Anthropic SSE events. The gateway runs the search
/// between the rounds and emits a `response.web_search_results` event.
async fn run_anthropic_web_search_stream(
    first_round: MockResponse,
    second_round: MockResponse,
) -> Vec<Value> {
    let upstream = MockUpstream::default();
    upstream.push_response(first_round).await;
    upstream.push_response(second_round).await;
    let gateway = test_gateway(upstream, MockSearch::default());
    let app = llmconduit::build_app_from_gateway(gateway);

    let body = json!({
        "model": "claude-3-7-sonnet-20250219",
        "max_tokens": 1024,
        "stream": true,
        "thinking": { "type": "enabled", "budget_tokens": 1024 },
        "tools": [{ "type": "web_search_20250305", "name": "web_search" }],
        "messages": [{ "role": "user", "content": "What's the weather?" }]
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
    parse_anthropic_sse_events(&body_text)
}

/// A web-search turn is reasoning, a search call, the search results, more
/// reasoning and then the text answer. The search results do not count as
/// started text, so the reasoning after them is kept as a `thinking` block and
/// the answer follows it.
#[tokio::test]
async fn post_web_search_reasoning_and_answer_are_preserved() {
    let events = run_anthropic_web_search_stream(
        // Round 1: reasoning, then the model calls web_search.
        MockResponse::new("chat-1")
            .reasoning("Pre-search thought.")
            .tool_call("call_ws_1", "web_search", "{\"query\":\"weather\"}"),
        // Round 2, after the search results are injected: more reasoning, then the
        // text answer.
        MockResponse::new("chat-2")
            .reasoning("Post-search thought.")
            .text("It is sunny.")
            .finish_reason("stop"),
    )
    .await;

    // The server-side web search is surfaced to the client.
    assert!(
        block_kinds(&events)
            .iter()
            .any(|kind| kind == "web_search_tool_result"),
        "web_search_tool_result block must be emitted: {:?}",
        block_kinds(&events)
    );

    // Both reasoning segments surface as thinking: the reasoning before the
    // search is flushed at the search boundary, and the reasoning after it when
    // the answer begins.
    let thinking = thinking_payload(&events);
    assert!(
        thinking.contains("Pre-search thought."),
        "pre-search reasoning must be preserved, got {thinking:?}"
    );
    assert!(
        thinking.contains("Post-search thought."),
        "post-search continuation reasoning must NOT be dropped, got {thinking:?}"
    );

    // The text answer is intact.
    assert_eq!(
        text_payload(&events),
        "It is sunny.",
        "the text answer must be preserved after a web search"
    );
    assert_eq!(terminal_stop_reason(&events), "end_turn");
    assert_well_formed(&events);
}

fn created_event() -> SseEvent {
    SseEvent {
        event: "response.created".to_string(),
        data: json!({ "type": "response.created", "response": { "id": "resp_g3" } }),
    }
}

fn reasoning_item_added_event() -> SseEvent {
    SseEvent {
        event: "response.output_item.added".to_string(),
        data: json!({
            "type": "response.output_item.added",
            "item": { "type": "reasoning", "role": "" }
        }),
    }
}

fn reasoning_delta_event(text: &str) -> SseEvent {
    SseEvent {
        event: "response.reasoning_text.delta".to_string(),
        data: json!({
            "type": "response.reasoning_text.delta",
            "delta": text,
            "content_index": 0
        }),
    }
}

fn reasoning_item_done_event() -> SseEvent {
    SseEvent {
        event: "response.output_item.done".to_string(),
        data: json!({
            "type": "response.output_item.done",
            "item": { "type": "reasoning" }
        }),
    }
}

fn completed_event() -> SseEvent {
    SseEvent {
        event: "response.completed".to_string(),
        data: json!({ "type": "response.completed", "response": { "id": "resp_g3" } }),
    }
}

/// Reasoning that is the only output of a turn ending with `stop` is buffered
/// and then emitted as text. Feeding the Responses events of such a turn to
/// `AnthropicStreamConverter` one at a time shows that:
///   - no `content_block_start` is emitted before the terminal event; and
///   - the terminal `response.completed` produces exactly one `text` block
///     holding the reasoning, and no `thinking` block.
#[test]
fn anthropic_reasoning_only_is_buffered_until_terminal_then_promoted_to_text() {
    let mut converter = AnthropicStreamConverter::new("claude-3-7-sonnet".to_string());

    // The emissions of each input are kept apart, because the order in which
    // they appear is what is asserted.
    let after_created = converter.convert(&created_event());
    let after_item_added = converter.convert(&reasoning_item_added_event());
    let after_reasoning_1 = converter.convert(&reasoning_delta_event("The answer "));
    let after_reasoning_2 = converter.convert(&reasoning_delta_event("is 42"));
    let after_item_done = converter.convert(&reasoning_item_done_event());
    let after_completed = converter.convert(&completed_event());

    // While only reasoning has arrived the converter opens no content block and
    // emits no `message_delta`. The only `message_delta` of the stream is the
    // terminal one.
    let pre_terminal = [
        ("created", &after_created),
        ("reasoning_item_added", &after_item_added),
        ("reasoning_delta_1", &after_reasoning_1),
        ("reasoning_delta_2", &after_reasoning_2),
        ("reasoning_item_done", &after_item_done),
    ];
    for (label, batch) in pre_terminal {
        assert!(
            !batch
                .iter()
                .any(|event| matches!(event, AnthropicStreamEvent::ContentBlockStart { .. })),
            "no content block may be opened before the terminal (deferral); \
             one was opened at step `{label}`: {batch:?}"
        );
        assert!(
            !batch
                .iter()
                .any(|event| matches!(event, AnthropicStreamEvent::ContentBlockDelta { .. })),
            "no content_block_delta may be emitted before the terminal; \
             one was emitted at step `{label}`: {batch:?}"
        );
        assert!(
            !batch
                .iter()
                .any(|event| matches!(event, AnthropicStreamEvent::MessageDelta { .. })),
            "no message_delta may appear before the terminal; one was emitted at \
             step `{label}`: {batch:?}"
        );
    }

    // The terminal event is where the buffered reasoning becomes a single `text`
    // block.
    let block_starts: Vec<&AnthropicContentBlockStart> = after_completed
        .iter()
        .filter_map(|event| match event {
            AnthropicStreamEvent::ContentBlockStart { content_block, .. } => Some(content_block),
            _ => None,
        })
        .collect();
    assert_eq!(
        block_starts.len(),
        1,
        "the terminal must open exactly one content block (the promoted text): {after_completed:?}"
    );
    assert!(
        matches!(block_starts[0], AnthropicContentBlockStart::Text { .. }),
        "reasoning-only@stop must promote to a TEXT block, not thinking/other: {after_completed:?}"
    );

    // The text block carries the buffered reasoning, and the stream contains no
    // thinking block and no thinking delta.
    let all: Vec<AnthropicStreamEvent> = [
        after_created,
        after_item_added,
        after_reasoning_1,
        after_reasoning_2,
        after_item_done,
        after_completed,
    ]
    .into_iter()
    .flatten()
    .collect();

    let promoted_text: String = all
        .iter()
        .filter_map(|event| match event {
            AnthropicStreamEvent::ContentBlockDelta {
                delta: AnthropicDelta::TextDelta { text },
                ..
            } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(promoted_text, "The answer is 42");

    assert!(
        !all.iter().any(|event| matches!(
            event,
            AnthropicStreamEvent::ContentBlockStart {
                content_block: AnthropicContentBlockStart::Thinking { .. },
                ..
            }
        )),
        "promoted reasoning must NOT also emit a thinking block: {all:?}"
    );
    assert!(
        !all.iter().any(|event| matches!(
            event,
            AnthropicStreamEvent::ContentBlockDelta {
                delta: AnthropicDelta::ThinkingDelta { .. },
                ..
            }
        )),
        "no thinking_delta may be emitted for a promoted reasoning-only turn: {all:?}"
    );

    // The stream ends with `message_stop`.
    assert!(
        all.iter()
            .any(|event| matches!(event, AnthropicStreamEvent::MessageStop)),
        "stream must end with message_stop: {all:?}"
    );

    // The whole stream satisfies the conformance invariants of a text-only
    // message.
    llmconduit::adapters::responses_to_anthropic::conformance::assert_stream_conformant(
        &all,
        llmconduit::adapters::responses_to_anthropic::conformance::Surface::TextOnly,
    );
}

/// The conformance harness at
/// `llmconduit::adapters::responses_to_anthropic::conformance` accepts a
/// hand-built stream of typed `AnthropicStreamEvent`s.
#[test]
fn conformance_harness_accepts_a_hand_built_typed_event_stream() {
    use llmconduit::adapters::responses_to_anthropic::conformance::Surface;
    use llmconduit::adapters::responses_to_anthropic::conformance::assert_stream_conformant;
    use llmconduit::models::anthropic::AnthropicMessageDeltaBody;
    use llmconduit::models::anthropic::AnthropicMessageStart;
    use llmconduit::models::anthropic::AnthropicUsage;

    let events = vec![
        AnthropicStreamEvent::MessageStart {
            message: AnthropicMessageStart {
                id: "msg_1".to_string(),
                kind: "message".to_string(),
                role: "assistant".to_string(),
                content: Vec::new(),
                model: "m".to_string(),
                stop_reason: None,
                stop_sequence: None,
                usage: AnthropicUsage {
                    input_tokens: Some(1),
                    output_tokens: Some(0),
                    output_tokens_details: None,
                    server_tool_use: None,
                },
            },
        },
        AnthropicStreamEvent::ContentBlockStart {
            index: 0,
            content_block: AnthropicContentBlockStart::Text {
                text: String::new(),
            },
        },
        AnthropicStreamEvent::ContentBlockDelta {
            index: 0,
            delta: AnthropicDelta::TextDelta {
                text: "hi".to_string(),
            },
        },
        AnthropicStreamEvent::ContentBlockStop { index: 0 },
        AnthropicStreamEvent::MessageDelta {
            delta: AnthropicMessageDeltaBody {
                stop_reason: Some("end_turn".to_string()),
                stop_sequence: None,
            },
            usage: AnthropicUsage {
                input_tokens: Some(1),
                output_tokens: Some(1),
                output_tokens_details: None,
                server_tool_use: None,
            },
        },
        AnthropicStreamEvent::MessageStop,
    ];
    assert_stream_conformant(&events, Surface::TextOnly);
}
