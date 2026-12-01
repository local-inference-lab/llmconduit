//! Collectors and parsers for the event streams the gateway emits, and the
//! inverse serializer for an upstream's chat stream.

use futures::StreamExt;
use llmconduit::engine::SseEvent;
use llmconduit::models::responses::ResponseItem;
use serde_json::Value;
use serde_json::json;
use tokio_stream::wrappers::ReceiverStream;

/// Drain an engine event stream into its payloads. Each payload gains an
/// `_event` key holding the event name.
pub async fn collect_stream(stream: ReceiverStream<SseEvent>) -> Vec<Value> {
    stream
        .map(|event| {
            let mut value = event.data;
            if let Value::Object(map) = &mut value {
                map.insert("_event".to_string(), Value::String(event.event));
            }
            value
        })
        .collect()
        .await
}

/// The event names of payloads collected by [`collect_stream`].
pub fn event_names(events: &[Value]) -> Vec<&str> {
    events
        .iter()
        .map(|event| event["_event"].as_str().expect("event name present"))
        .collect()
}

/// The items of every `response.output_item.done` event.
pub fn done_items(events: &[Value]) -> Vec<ResponseItem> {
    events
        .iter()
        .filter(|event| event["_event"] == "response.output_item.done")
        .map(|event| serde_json::from_value(event["item"].clone()).expect("response item"))
        .collect()
}

/// Every collected payload as one newline-separated string, for asserting
/// that some text appears nowhere in a stream.
pub fn events_blob(events: &[Value]) -> String {
    events
        .iter()
        .map(|event| event.to_string())
        .collect::<Vec<_>>()
        .join("\n")
}

fn sse_data_payloads(body: &str) -> impl Iterator<Item = &str> {
    body.split("\n\n")
        .filter_map(|block| block.lines().find_map(|line| line.strip_prefix("data: ")))
}

/// The `data:` payloads of an Anthropic Messages SSE body.
pub fn parse_anthropic_sse_events(body: &str) -> Vec<Value> {
    sse_data_payloads(body)
        .map(|data| serde_json::from_str(data).expect("valid Anthropic SSE JSON"))
        .collect()
}

/// The `data:` payloads of a Chat Completions SSE body, without the `[DONE]`
/// sentinel.
pub fn parse_chat_sse_events(body: &str) -> Vec<Value> {
    sse_data_payloads(body)
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str(data).expect("valid Chat SSE JSON"))
        .collect()
}

/// The `data:` payloads of a Responses SSE body. Each payload's `type` field
/// repeats the frame's `event:` line.
pub fn parse_responses_sse_events(body: &str) -> Vec<Value> {
    sse_data_payloads(body)
        .map(|data| serde_json::from_str(data).expect("valid Responses SSE JSON"))
        .collect()
}

/// Serialize chunk JSON values into a Chat Completions SSE body: one `data:`
/// frame per chunk, then `data: [DONE]`.
pub fn chat_completion_sse_body(chunks: &[Value]) -> String {
    let mut body = String::new();
    for chunk in chunks {
        body.push_str("data: ");
        body.push_str(&serde_json::to_string(chunk).expect("serialize chat chunk"));
        body.push_str("\n\n");
    }
    body.push_str("data: [DONE]\n\n");
    body
}

/// The Chat Completions SSE body of a text response: one content delta, a
/// chunk carrying `finish_reason: "stop"`, then `data: [DONE]`.
pub fn chat_text_sse_body(id: &str, text: &str) -> String {
    chat_completion_sse_body(&[
        json!({
            "id": id,
            "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": null}]
        }),
        json!({
            "id": id,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
        }),
    ])
}
