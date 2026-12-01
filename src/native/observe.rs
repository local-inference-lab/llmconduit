//! Debug-UI reporting for requests forwarded without conversion.
//!
//! The forwarded request and the relayed response produce the same monitor
//! event kinds as a request that runs through the engine, keyed by a generated
//! response id. The response side reads a copy of the bytes on their way to
//! the client: it never changes, withholds or fails the relay, and a payload it
//! cannot parse only ends the reporting of deltas.

use super::sse::SseEvent;
use super::sse::SseEventReader;
use crate::monitor::DebugOrigin;
use crate::monitor::MonitorEventKind;
use crate::monitor::MonitorHub;
use crate::monitor::PAYLOAD_PREVIEW_CHAR_LIMIT;
use crate::monitor::PayloadPreview;
use crate::upstream::ProxyBody;
use crate::upstream::ProxySurface;
use futures::StreamExt;
use http::StatusCode;
use serde_json::Map as JsonMap;
use serde_json::Value;
use std::collections::HashMap;

/// Largest non-streamed response body kept for the final-payload event.
const FINAL_PAYLOAD_BYTE_LIMIT: usize = PAYLOAD_PREVIEW_CHAR_LIMIT;

fn int(value: Option<&Value>) -> i64 {
    value.and_then(Value::as_i64).unwrap_or(0)
}

/// Report the client's request: where it came from, its shape and its
/// payload.
pub(crate) fn emit_request(
    monitor: &MonitorHub,
    response_id: &str,
    body: &JsonMap<String, Value>,
    origin: DebugOrigin,
) {
    monitor.emit_with(response_id, || {
        crate::monitor::body_started_event(body, origin)
    });
    monitor.emit_with(response_id, || crate::monitor::body_payload_event(body));
}

/// Report a relayed response to the debug UI while passing its body through.
/// Dropping the returned body before it ends reports a client disconnect.
pub(crate) fn observe_response(
    monitor: MonitorHub,
    response_id: String,
    surface: ProxySurface,
    status: StatusCode,
    is_event_stream: bool,
    mut body: ProxyBody,
) -> ProxyBody {
    let mut observer = ResponseObserver {
        monitor,
        response_id,
        surface,
        status,
        mode: if status.is_success() && is_event_stream {
            Mode::Stream(SseEventReader::default())
        } else {
            Mode::Buffer(Vec::new())
        },
        tool_calls: HashMap::new(),
        prompt_tokens: 0,
        cached_tokens: 0,
        finish_reason: None,
        error: None,
        terminal: false,
        finished: false,
    };
    Box::pin(async_stream::stream! {
        loop {
            match body.next().await {
                Some(Ok(chunk)) => {
                    observer.chunk(&chunk);
                    yield Ok(chunk);
                }
                Some(Err(err)) => {
                    observer.finish(Some(err.to_string()));
                    yield Err(err);
                    break;
                }
                None => {
                    observer.finish(None);
                    break;
                }
            }
        }
    })
}

enum Mode {
    /// An event stream: deltas and usage are reported as events arrive.
    Stream(SseEventReader),
    /// Any other response: the body is kept and reported once complete.
    Buffer(Vec<u8>),
    /// Nothing more is read from the body. The final status is still reported.
    Stopped,
}

struct ResponseObserver {
    monitor: MonitorHub,
    response_id: String,
    surface: ProxySurface,
    status: StatusCode,
    mode: Mode,
    /// Tool calls by the key the protocol addresses each with: the index of a
    /// chat tool call or Messages content block, or a Responses item id.
    tool_calls: HashMap<String, ToolCall>,
    /// Prompt and cached token counts from a Messages `message_start`, combined
    /// with the output count of the later `message_delta`.
    prompt_tokens: i64,
    cached_tokens: i64,
    /// The latest finish or stop reason the response reported.
    finish_reason: Option<String>,
    /// Message of an error event seen in the stream.
    error: Option<String>,
    /// The stream delivered its protocol's last event, so a reader that stops
    /// there has the whole response.
    terminal: bool,
    finished: bool,
}

/// Id and name of one tool call of the response.
#[derive(Default)]
struct ToolCall {
    id: Option<String>,
    name: Option<String>,
}

impl Drop for ResponseObserver {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        if self.terminal {
            // The reader stopped at the last event without draining the body,
            // as the Responses WebSocket relay does.
            self.finish(None);
        } else {
            self.emit(MonitorEventKind::Failed {
                message: "client disconnected".to_string(),
            });
        }
    }
}

impl ResponseObserver {
    fn emit(&self, kind: MonitorEventKind) {
        self.monitor.emit(self.response_id.as_str(), kind);
    }

    fn chunk(&mut self, chunk: &[u8]) {
        match &mut self.mode {
            Mode::Stream(reader) => {
                let mut events = Vec::new();
                reader.push(chunk, |event| events.push(event));
                for event in events {
                    if self.event(&event).is_none() {
                        self.mode = Mode::Stopped;
                        break;
                    }
                }
            }
            Mode::Buffer(buffer) => {
                if buffer.len() + chunk.len() > FINAL_PAYLOAD_BYTE_LIMIT {
                    self.mode = Mode::Stopped;
                } else {
                    buffer.extend_from_slice(chunk);
                }
            }
            Mode::Stopped => {}
        }
    }

    fn finish(&mut self, relay_error: Option<String>) {
        self.finished = true;
        if let Mode::Buffer(buffer) = std::mem::replace(&mut self.mode, Mode::Stopped) {
            self.final_payload(&buffer);
        }
        let finish_reason = self.finish_reason.take();
        self.emit(MonitorEventKind::ResponseMeta {
            http_status: Some(self.status.as_u16()),
            finish_reason,
        });
        match relay_error.or_else(|| self.error.take()) {
            Some(message) => self.emit(MonitorEventKind::Failed { message }),
            None if !self.status.is_success() => self.emit(MonitorEventKind::Failed {
                message: format!("upstream answered {}", self.status),
            }),
            None => self.emit(MonitorEventKind::Completed),
        }
    }

    /// Report a complete non-streamed body.
    fn final_payload(&mut self, body: &[u8]) {
        let Ok(payload) = serde_json::from_slice::<Value>(body) else {
            return;
        };
        if self.status.is_success() {
            let usage = payload.get("usage");
            match self.surface {
                ProxySurface::Messages => {
                    self.messages_usage(usage);
                    self.note_finish_reason(payload.get("stop_reason"));
                }
                ProxySurface::Responses => {
                    self.responses_usage(usage);
                    self.responses_finish_reason(&payload);
                }
                _ => {
                    self.chat_usage(usage);
                    self.note_finish_reason(
                        payload
                            .get("choices")
                            .and_then(|choices| choices.get(0))
                            .and_then(|choice| choice.get("finish_reason")),
                    );
                }
            }
        } else {
            self.error = error_message(&payload);
        }
        self.emit(MonitorEventKind::FinalResponse {
            status: payload
                .get("status")
                .and_then(Value::as_str)
                .map_or_else(|| self.status.as_u16().to_string(), str::to_string),
            entry_count: ["output", "choices", "content"]
                .iter()
                .find_map(|key| payload.get(*key).and_then(Value::as_array))
                .map_or(0, Vec::len),
            payload: PayloadPreview::of(&payload),
        });
    }

    /// Report one stream event. `None` when its data cannot be read, which
    /// ends the reporting of events.
    fn event(&mut self, event: &SseEvent) -> Option<()> {
        if event.data.trim() == "[DONE]" {
            self.terminal = true;
            return Some(());
        }
        let data: Value = serde_json::from_str(&event.data).ok()?;
        match self.surface {
            ProxySurface::Messages => self.messages_event(event, &data),
            ProxySurface::Responses => self.responses_event(event, &data),
            _ => self.chat_event(&data),
        }
        Some(())
    }

    fn chat_event(&mut self, data: &Value) {
        if let Some(message) = data
            .get("error")
            .filter(|error| !error.is_null())
            .and_then(|_| error_message(data))
        {
            self.error = Some(message);
        }
        for choice in data
            .get("choices")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            self.note_finish_reason(choice.get("finish_reason"));
            // Legacy completions carry text on the choice itself.
            if let Some(text) = choice.get("text").and_then(Value::as_str) {
                self.output(text);
            }
            let Some(delta) = choice.get("delta") else {
                continue;
            };
            if let Some(text) = delta.get("content").and_then(Value::as_str) {
                self.output(text);
            }
            if let Some(text) = delta
                .get("reasoning_content")
                .or_else(|| delta.get("reasoning"))
                .and_then(Value::as_str)
            {
                self.reasoning(text);
            }
            for call in delta
                .get("tool_calls")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                let key = call
                    .get("index")
                    .and_then(Value::as_u64)
                    .unwrap_or(0)
                    .to_string();
                let function = call.get("function");
                self.note_tool_call(
                    &key,
                    call.get("id"),
                    function.and_then(|function| function.get("name")),
                );
                if let Some(arguments) = function
                    .and_then(|function| function.get("arguments"))
                    .and_then(Value::as_str)
                {
                    self.tool_arguments(&key, arguments);
                }
            }
        }
        self.chat_usage(data.get("usage"));
    }

    fn chat_usage(&self, usage: Option<&Value>) {
        let Some(usage) = usage.filter(|usage| usage.is_object()) else {
            return;
        };
        self.emit(MonitorEventKind::Usage {
            prompt: int(usage.get("prompt_tokens")),
            completion: int(usage.get("completion_tokens")),
            total: int(usage.get("total_tokens")),
            cached: int(usage
                .get("prompt_tokens_details")
                .and_then(|details| details.get("cached_tokens"))),
            reasoning: int(usage
                .get("completion_tokens_details")
                .and_then(|details| details.get("reasoning_tokens"))),
        });
    }

    fn messages_event(&mut self, event: &SseEvent, data: &Value) {
        let kind = event
            .event
            .as_deref()
            .or_else(|| data.get("type").and_then(Value::as_str));
        let key = data
            .get("index")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            .to_string();
        match kind {
            Some("message_start") => {
                self.messages_usage(data.get("message").and_then(|message| message.get("usage")));
            }
            Some("message_stop") => self.terminal = true,
            Some("message_delta") => {
                self.messages_usage(data.get("usage"));
                self.note_finish_reason(
                    data.get("delta").and_then(|delta| delta.get("stop_reason")),
                );
            }
            Some("content_block_start") => {
                if let Some(block) = data
                    .get("content_block")
                    .filter(|block| block.get("type").and_then(Value::as_str) == Some("tool_use"))
                {
                    self.note_tool_call(&key, block.get("id"), block.get("name"));
                }
            }
            Some("content_block_delta") => {
                let delta = data.get("delta");
                let field = |key: &str| {
                    delta
                        .and_then(|delta| delta.get(key))
                        .and_then(Value::as_str)
                };
                if let Some(text) = field("text") {
                    self.output(text);
                }
                if let Some(text) = field("thinking") {
                    self.reasoning(text);
                }
                if let Some(arguments) = field("partial_json") {
                    self.tool_arguments(&key, arguments);
                }
            }
            Some("error") => self.error = error_message(data),
            _ => {}
        }
    }

    /// Messages reports prompt tokens at the start of a stream and output
    /// tokens at its end, and counts cache reads apart from `input_tokens`.
    fn messages_usage(&mut self, usage: Option<&Value>) {
        let Some(usage) = usage.filter(|usage| usage.is_object()) else {
            return;
        };
        if usage.get("input_tokens").is_some() {
            self.cached_tokens = int(usage.get("cache_read_input_tokens"));
            self.prompt_tokens = int(usage.get("input_tokens"))
                + self.cached_tokens
                + int(usage.get("cache_creation_input_tokens"));
        }
        let completion = int(usage.get("output_tokens"));
        self.emit(MonitorEventKind::Usage {
            prompt: self.prompt_tokens,
            completion,
            total: self.prompt_tokens + completion,
            cached: self.cached_tokens,
            reasoning: 0,
        });
    }

    fn responses_event(&mut self, event: &SseEvent, data: &Value) {
        let kind = event
            .event
            .as_deref()
            .or_else(|| data.get("type").and_then(Value::as_str));
        let delta = data.get("delta").and_then(Value::as_str);
        match (kind, delta) {
            (Some("response.output_text.delta"), Some(delta)) => self.output(delta),
            (
                Some("response.reasoning_text.delta" | "response.reasoning_summary_text.delta"),
                Some(delta),
            ) => self.reasoning(delta),
            (Some("response.output_item.added"), _) => {
                // A function-call item names its tool before its arguments
                // stream, and later events address it by item id.
                if let Some(item) = data.get("item").filter(|item| {
                    matches!(
                        item.get("type").and_then(Value::as_str),
                        Some("function_call" | "custom_tool_call")
                    )
                }) && let Some(item_id) = item.get("id").and_then(Value::as_str)
                {
                    self.note_tool_call(item_id, item.get("call_id"), item.get("name"));
                }
            }
            (
                Some(
                    "response.function_call_arguments.delta"
                    | "response.custom_tool_call_input.delta",
                ),
                Some(delta),
            ) => {
                let key = data
                    .get("item_id")
                    .or_else(|| data.get("call_id"))
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                if !self.tool_calls.contains_key(key) {
                    self.note_tool_call(key, data.get("call_id"), None);
                }
                self.tool_arguments(key, delta);
            }
            (Some("response.completed" | "response.incomplete"), _) => {
                self.terminal = true;
                let response = data.get("response");
                self.responses_usage(response.and_then(|response| response.get("usage")));
                if let Some(response) = response {
                    self.responses_finish_reason(response);
                }
            }
            (Some("response.failed" | "error"), _) => {
                self.terminal = true;
                self.error = error_message(data)
                    .or_else(|| Some("upstream reported a failed response".to_string()));
            }
            _ => {}
        }
    }

    fn responses_usage(&self, usage: Option<&Value>) {
        let Some(usage) = usage.filter(|usage| usage.is_object()) else {
            return;
        };
        self.emit(MonitorEventKind::Usage {
            prompt: int(usage.get("input_tokens")),
            completion: int(usage.get("output_tokens")),
            total: int(usage.get("total_tokens")),
            cached: int(usage
                .get("input_tokens_details")
                .and_then(|details| details.get("cached_tokens"))),
            reasoning: int(usage
                .get("output_tokens_details")
                .and_then(|details| details.get("reasoning_tokens"))),
        });
    }

    fn output(&self, delta: &str) {
        if !delta.is_empty() {
            self.emit(MonitorEventKind::OutputTextDelta {
                delta: delta.to_string(),
            });
        }
    }

    fn reasoning(&self, delta: &str) {
        if !delta.is_empty() {
            self.emit(MonitorEventKind::ReasoningTextDelta {
                delta: delta.to_string(),
            });
        }
    }

    /// Remember the id and name of the tool call addressed by `key`. A value
    /// that is absent or not a string leaves what is known in place.
    fn note_tool_call(&mut self, key: &str, id: Option<&Value>, name: Option<&Value>) {
        let text = |value: Option<&Value>| {
            value
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
                .map(str::to_string)
        };
        let call = self.tool_calls.entry(key.to_string()).or_default();
        if let Some(id) = text(id) {
            call.id = Some(id);
        }
        if let Some(name) = text(name) {
            call.name = Some(name);
        }
    }

    fn note_finish_reason(&mut self, reason: Option<&Value>) {
        if let Some(reason) = reason.and_then(Value::as_str) {
            self.finish_reason = Some(reason.to_string());
        }
    }

    /// The finish reason of a Responses resource: why it is incomplete, or
    /// its status.
    fn responses_finish_reason(&mut self, response: &Value) {
        let reason = response
            .get("incomplete_details")
            .and_then(|details| details.get("reason"))
            .filter(|reason| reason.is_string())
            .or_else(|| response.get("status"));
        self.note_finish_reason(reason);
    }

    fn tool_arguments(&self, key: &str, delta: &str) {
        if delta.is_empty() {
            return;
        }
        let call = self.tool_calls.get(key);
        self.emit(MonitorEventKind::FunctionCallArgumentsDelta {
            call_id: call
                .and_then(|call| call.id.clone())
                .unwrap_or_else(|| format!("call_{key}")),
            name: call.and_then(|call| call.name.clone()),
            delta: delta.to_string(),
        });
    }
}

/// The message of an error payload in any of the three protocols' shapes.
fn error_message(payload: &Value) -> Option<String> {
    let error = payload
        .get("error")
        .or_else(|| {
            payload
                .get("response")
                .and_then(|response| response.get("error"))
        })
        .filter(|error| !error.is_null())
        .unwrap_or(payload);
    match error {
        Value::String(message) => Some(message.clone()),
        other => other
            .get("message")
            .and_then(Value::as_str)
            .map(str::to_string),
    }
}

#[cfg(test)]
mod tests {
    use super::observe_response;
    use crate::monitor::DebugRequestStatus;
    use crate::monitor::DebugWsMessage;
    use crate::monitor::MonitorHub;
    use crate::upstream::ProxyBody;
    use crate::upstream::ProxySurface;
    use axum::body::Bytes;
    use futures::StreamExt;
    use http::StatusCode;

    /// The status and error the hub recorded for `resp_1`.
    fn terminal(hub: &MonitorHub) -> Option<(DebugRequestStatus, Option<String>)> {
        hub.snapshot()
            .messages
            .into_iter()
            .find_map(|message| match message {
                DebugWsMessage::RequestStatus { status, error, .. } => Some((status, error)),
                _ => None,
            })
    }

    /// A body that yields `events` and then never ends, read by a relay that
    /// takes `read` chunks and drops it.
    async fn relay_then_drop(
        surface: ProxySurface,
        events: &[&str],
        read: usize,
    ) -> Option<(DebugRequestStatus, Option<String>)> {
        let hub = MonitorHub::new(4);
        let chunks: Vec<_> = events
            .iter()
            .map(|event| Ok(Bytes::from(event.to_string())))
            .collect();
        let body: ProxyBody =
            Box::pin(futures::stream::iter(chunks).chain(futures::stream::pending()));
        let mut observed = observe_response(
            hub.clone(),
            "resp_1".to_string(),
            surface,
            StatusCode::OK,
            true,
            body,
        );
        for _ in 0..read {
            observed.next().await.expect("chunk").expect("no error");
        }
        drop(observed);
        terminal(&hub)
    }

    #[tokio::test]
    async fn a_relay_that_stops_at_the_last_event_reports_the_response_as_complete() {
        let completed = "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}\n\n";
        let delta = "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\n\n";
        assert_eq!(
            relay_then_drop(ProxySurface::Responses, &[delta, completed], 2).await,
            Some((DebugRequestStatus::Completed, None))
        );
        let failed = "data: {\"type\":\"response.failed\",\"response\":{\"error\":{\"message\":\"out of memory\"}}}\n\n";
        assert_eq!(
            relay_then_drop(ProxySurface::Responses, &[delta, failed], 2).await,
            Some((
                DebugRequestStatus::Failed,
                Some("out of memory".to_string())
            ))
        );
        assert_eq!(
            relay_then_drop(
                ProxySurface::Messages,
                &["event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"],
                1
            )
            .await,
            Some((DebugRequestStatus::Completed, None))
        );
        assert_eq!(
            relay_then_drop(ProxySurface::Chat, &["data: [DONE]\n\n"], 1).await,
            Some((DebugRequestStatus::Completed, None))
        );
    }

    #[tokio::test]
    async fn a_relay_dropped_before_the_last_event_reports_a_client_disconnect() {
        let delta = "data: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\n\n";
        assert_eq!(
            relay_then_drop(ProxySurface::Responses, &[delta], 1).await,
            Some((
                DebugRequestStatus::Failed,
                Some("client disconnected".to_string())
            ))
        );
    }
}
