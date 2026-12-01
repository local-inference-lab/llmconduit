//! Ported surface: reasoning promotion / suppression (claude-relay
//! test_convert_stream.py::test_reasoning_* / ::test_*_promoted* /
//! ::test_signature_* / ::test_late_reasoning_*).
//!
//! claude-relay buffered upstream reasoning in its Chat->Anthropic converter and
//! decided its final shape only once the stream's shape was known. llmconduit's
//! egress converter (`responses_to_anthropic.rs`) carries the same heuristics on
//! the canonical-Responses -> Anthropic path:
//!   - reasoning-only ending cleanly (`finish_reason:stop`) is PROMOTED to a
//!     `text` block (the backend put its answer in the reasoning channel),
//!   - reasoning-only truncated (`finish_reason:length` -> `max_tokens`) stays a
//!     `thinking` block (genuine, truncated chain-of-thought),
//!   - reasoning carrying a signature stays a `thinking` block even at stop
//!     (never promoted),
//!   - reasoning arriving AFTER text has started is "late" and dropped,
//!   - normal reasoning-then-text flushes the reasoning as a `thinking` block
//!     before the text.
//!
//! These drive the full gateway through the Anthropic `/v1/messages` surface
//! (mirroring `gateway.rs`) so the heuristics are proven end-to-end across the
//! chat -> responses -> anthropic pipeline, then assert on the Anthropic block
//! sequence via the shared `parse_anthropic_sse_events` collector. Assertions
//! are on the event/block sequence, never on timing.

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
        // Enabled thinking so the request asks the backend for reasoning; the
        // egress converter still decides promotion vs. suppression per turn.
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

/// content_block_start/stop must be balanced and the stream must end with
/// `message_stop` (no client left hanging).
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

/// reasoning-only + `finish_reason:stop` => the backend put the answer in the
/// reasoning channel, so it is promoted to a single `text` block (no thinking).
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

/// reasoning-only + `finish_reason:length` => truncated genuine CoT. It is NOT
/// promoted; it stays a `thinking` block and the turn ends with `max_tokens`.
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

/// T7: a NON-STOP terminal reason (`content_filter`) arriving as
/// `response.completed` must NOT promote reasoning to text. Pre-T7 the converter
/// gated promotion on `event_type == "response.completed"` and would have wrongly
/// promoted; post-T7 it gates on the typed `terminal_reason` (`stop` only), so a
/// `content_filter` completion stays a `thinking` block. The engine emits
/// `response.completed` (not `incomplete`) for `content_filter`, so this proves
/// the gate uses the typed reason, not the event type.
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
        "content_filter terminal must stay a thinking block, not promote (T7)"
    );
    assert_eq!(thinking_payload(&events), "filtered answer");
    assert!(
        text_payload(&events).is_empty(),
        "content_filter reasoning must not be promoted to text"
    );
    assert_well_formed(&events);
}

/// T7 R1: a `tool_calls` finish reason emits `response.completed` (not
/// `incomplete`) with `terminal_reason: tool_calls`. The converter must parse
/// the `tool_calls` wire spelling (NOT `tool_call` — the serde rename) and gate
/// promotion on it: reasoning prefacing a tool-call batch stays a `thinking`
/// block, never promoted. Pre-T7 (and the R1 serde mismatch) would have
/// promoted via the `response.completed` event-type fallback.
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
        "tool_calls terminal must stay a thinking block, not promote (T7 R1)"
    );
    assert!(
        text_payload(&events).is_empty(),
        "tool_calls reasoning must not be promoted to text"
    );
    assert_well_formed(&events);
}

/// reasoning carrying a signature is genuine CoT: it stays a `thinking` block
/// (with its `signature_delta`) and is never promoted, even at `stop`.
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

/// A thinking signature delivered across MULTIPLE upstream chunks (and thus
/// multiple `signature_delta` events) must be accumulated in order: the emitted
/// thinking block's signature is the full concatenation, not just the last
/// fragment.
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

/// Reasoning arriving AFTER text has started is "late" / abnormal and dropped:
/// only the text block survives, with no thinking block and no promotion.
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

/// Normal reasoning-then-text: the reasoning is a genuine preface, flushed as a
/// `thinking` block (in order) before the `text` block. (Promotion only applies
/// when reasoning is the *only* output.)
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

/// Run an Anthropic streaming `/v1/messages` turn with the server-side
/// `web_search` tool enabled across TWO upstream rounds (the search round and
/// the post-results continuation round), returning the parsed Anthropic SSE
/// events. Brave runs server-side, so the gateway injects the results between
/// the two rounds and emits a `response.web_search_results` event.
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

/// A web-search turn is: reasoning -> web_search_call -> web_search_results ->
/// CONTINUATION reasoning -> text answer. The additive `web_search_results`
/// block must NOT trip the late-reasoning drop gate, so the post-search
/// continuation reasoning (a genuine thinking block) AND the text answer must
/// both survive -- nothing is dropped.
#[tokio::test]
async fn post_web_search_reasoning_and_answer_are_preserved() {
    let events = run_anthropic_web_search_stream(
        // Round 1: reasoning, then the model calls web_search.
        MockResponse::new("chat-1")
            .reasoning("Pre-search thought.")
            .tool_call("call_ws_1", "web_search", "{\"query\":\"weather\"}"),
        // Round 2 (after Brave results are injected): more reasoning, then the
        // text answer.
        MockResponse::new("chat-2")
            .reasoning("Post-search thought.")
            .text("It is sunny.")
            .finish_reason("stop"),
    )
    .await;

    // The server-side web search must be surfaced (proves we took the
    // web_search_results path that previously tripped the gate).
    assert!(
        block_kinds(&events)
            .iter()
            .any(|kind| kind == "web_search_tool_result"),
        "web_search_tool_result block must be emitted: {:?}",
        block_kinds(&events)
    );

    // Both reasoning segments must surface as thinking: the pre-search reasoning
    // flushed at the search boundary, the post-search continuation reasoning
    // flushed when the answer begins. Pre-fix, the post-search reasoning was
    // dropped because web_search_results set `content_started`.
    let thinking = thinking_payload(&events);
    assert!(
        thinking.contains("Pre-search thought."),
        "pre-search reasoning must be preserved, got {thinking:?}"
    );
    assert!(
        thinking.contains("Post-search thought."),
        "post-search continuation reasoning must NOT be dropped, got {thinking:?}"
    );

    // The text answer must survive intact.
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

/// G3 contract (Anthropic egress only) — reasoning-only@`stop` is DEFERRED then
/// PROMOTED. Feed the canonical Responses SSE for a reasoning-only turn ending
/// at a clean completion straight into `AnthropicStreamConverter` and assert,
/// event by event:
///   - NO `content_block_start` (text, thinking, or otherwise) is emitted while
///     only reasoning has arrived — i.e. before the terminal — proving the
///     reasoning is BUFFERED, not streamed; and
///   - the reasoning then appears as exactly one PROMOTED `text` block whose
///     `content_block_start` arrives at/after the terminal `response.completed`,
///     with NO `thinking` block.
///
/// FAILS IF the converter loses deferral: an impl that emitted reasoning as a
/// text/thinking block mid-stream would produce a `content_block_start` before
/// the completion event, tripping the "no content block before terminal" assert.
#[test]
fn anthropic_reasoning_only_is_buffered_until_terminal_then_promoted_to_text() {
    let mut converter = AnthropicStreamConverter::new("claude-3-7-sonnet".to_string());

    // Per-input emissions, kept separate so we can assert WHAT was emitted at
    // each step (the ordering is the contract, not just the final set).
    let after_created = converter.convert(&created_event());
    let after_item_added = converter.convert(&reasoning_item_added_event());
    let after_reasoning_1 = converter.convert(&reasoning_delta_event("The answer "));
    let after_reasoning_2 = converter.convert(&reasoning_delta_event("is 42"));
    let after_item_done = converter.convert(&reasoning_item_done_event());
    let after_completed = converter.convert(&completed_event());

    // While only reasoning has been seen, the converter must NOT open any content
    // block — the reasoning is buffered/deferred. (message_start/ping are
    // allowed; a `content_block_start` is NOT. Nor is a `message_delta`: C1
    // made `record_output_delta` bookkeeping-only, so the only `message_delta`
    // in the whole stream is the terminal one emitted at `response.completed`.)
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
            "no message_delta may appear before the terminal (C1: bookkeeping-only \
             progress, no wire event); one was emitted at step `{label}`: {batch:?}"
        );
    }

    // The promotion happens AT the terminal: the completed event is where the
    // buffer is resolved into a single `text` block.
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

    // The promoted text carries the buffered reasoning, and NO thinking block or
    // thinking delta is ever emitted across the whole stream.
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

    // The stream still terminates cleanly.
    assert!(
        all.iter()
            .any(|event| matches!(event, AnthropicStreamEvent::MessageStop)),
        "stream must end with message_stop: {all:?}"
    );

    // T5: full harness proof on this REAL converter run. `Surface::TextOnly`
    // fits -- the promoted block is `text`, never `thinking`, so invariant 4
    // (signature requirement) is irrelevant here.
    llmconduit::adapters::responses_to_anthropic::conformance::assert_stream_conformant(
        &all,
        llmconduit::adapters::responses_to_anthropic::conformance::Surface::TextOnly,
    );
}

/// Task 0B1: prove the conformance harness is reachable from THIS integration
/// crate at the public path `llmconduit::adapters::responses_to_anthropic::
/// conformance`, operating on real `AnthropicStreamEvent`s the way the other
/// tests in this file construct `AnthropicStreamConverter` output. Hand-built
/// events, NOT real converter output (the converter is not wired to the
/// harness yet).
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
