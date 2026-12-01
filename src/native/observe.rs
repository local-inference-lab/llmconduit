//! Debug-UI reporting for requests forwarded without conversion.
//!
//! The forwarded request and the relayed response produce the same monitor
//! event kinds as a request that runs through the engine, keyed by a generated
//! response id. The response side reads a copy of the bytes on their way to
//! the client: it never changes, withholds or fails the relay, and a payload it
//! cannot parse only ends the reporting of deltas.

use super::sse::SseEvent;
use super::sse::SseEventReader;
use crate::monitor::MonitorEventKind;
use crate::monitor::MonitorHub;
use crate::monitor::PAYLOAD_PREVIEW_CHAR_LIMIT;
use crate::monitor::preview_json_limited_with_images;
use crate::upstream::ProxyBody;
use crate::upstream::ProxySurface;
use futures::StreamExt;
use http::StatusCode;
use serde_json::Map as JsonMap;
use serde_json::Value;
use std::collections::HashMap;

/// Largest non-streamed response body kept for the final-payload event.
const FINAL_PAYLOAD_BYTE_LIMIT: usize = PAYLOAD_PREVIEW_CHAR_LIMIT;

fn text_chars(value: &Value) -> usize {
    match value {
        Value::String(text) => text.chars().count(),
        Value::Null => 0,
        other => other.to_string().chars().count(),
    }
}

fn int(value: Option<&Value>) -> i64 {
    value.and_then(Value::as_i64).unwrap_or(0)
}

/// Report the client's request: its shape and its payload.
pub(crate) fn emit_request(monitor: &MonitorHub, response_id: &str, body: &JsonMap<String, Value>) {
    monitor.emit_with(response_id, || request_started(body));
    monitor.emit_with(response_id, || {
        let preview = preview_json_limited_with_images(body, PAYLOAD_PREVIEW_CHAR_LIMIT);
        MonitorEventKind::RequestPayload {
            payload_preview: preview.text,
            payload_truncated: preview.truncated,
            payload_original_chars: preview.original_chars,
            payload_entry_count: entries(body).len(),
            images: preview.images,
        }
    });
}

/// The conversation entries of a request body: chat or Messages `messages`,
/// or Responses `input` items.
fn entries(body: &JsonMap<String, Value>) -> &[Value] {
    body.get("messages")
        .or_else(|| body.get("input"))
        .and_then(Value::as_array)
        .map_or(&[], Vec::as_slice)
}

fn request_started(body: &JsonMap<String, Value>) -> MonitorEventKind {
    let entries = entries(body);
    let with_role = |role: &str| {
        entries
            .iter()
            .filter(|entry| entry.get("role").and_then(Value::as_str) == Some(role))
            .count()
    };
    let with_type = |kinds: &[&str]| {
        entries
            .iter()
            .filter(|entry| {
                entry
                    .get("type")
                    .and_then(Value::as_str)
                    .is_some_and(|kind| kinds.contains(&kind))
            })
            .count()
    };
    // Chat tool calls sit on assistant messages and Messages tool blocks sit
    // inside message content; Responses carries both as input items.
    let blocks_of_type = |kind: &str| {
        entries
            .iter()
            .filter_map(|entry| entry.get("content").and_then(Value::as_array))
            .flatten()
            .filter(|block| block.get("type").and_then(Value::as_str) == Some(kind))
            .count()
    };
    let chat_tool_calls: usize = entries
        .iter()
        .filter_map(|entry| entry.get("tool_calls").and_then(Value::as_array))
        .map(Vec::len)
        .sum();
    let function_calls =
        with_type(&["function_call"]) + chat_tool_calls + blocks_of_type("tool_use");
    let function_outputs =
        with_type(&["function_call_output"]) + with_role("tool") + blocks_of_type("tool_result");
    let user_messages = with_role("user");
    MonitorEventKind::RequestStarted {
        model: body
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
        input_items: entries.len(),
        tool_count: body
            .get("tools")
            .and_then(Value::as_array)
            .map_or(0, Vec::len),
        turn_count: user_messages,
        user_messages,
        assistant_messages: with_role("assistant"),
        system_messages: with_role("system"),
        developer_messages: with_role("developer"),
        reasoning_items: with_type(&["reasoning"]) + blocks_of_type("thinking"),
        function_calls,
        function_outputs,
        tool_items: function_calls
            + function_outputs
            + with_type(&["custom_tool_call", "custom_tool_call_output"]),
        input_chars: match body.get("input") {
            Some(Value::String(text)) => text.chars().count(),
            _ => entries
                .iter()
                .filter_map(|entry| entry.get("content").or_else(|| entry.get("output")))
                .map(text_chars)
                .sum(),
        },
        instructions_chars: body
            .get("instructions")
            .or_else(|| body.get("system"))
            .map_or(0, text_chars),
    }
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
        tool_call_ids: HashMap::new(),
        prompt_tokens: 0,
        cached_tokens: 0,
        error: None,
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
    /// Tool-call id by the index the protocol addresses the call with.
    tool_call_ids: HashMap<u64, String>,
    /// Prompt and cached token counts from a Messages `message_start`, combined
    /// with the output count of the later `message_delta`.
    prompt_tokens: i64,
    cached_tokens: i64,
    /// Message of an error event seen in the stream.
    error: Option<String>,
    finished: bool,
}

impl Drop for ResponseObserver {
    fn drop(&mut self) {
        if !self.finished {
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
                ProxySurface::Messages => self.messages_usage(usage),
                ProxySurface::Responses => self.responses_usage(usage),
                _ => self.chat_usage(usage),
            }
        } else {
            self.error = error_message(&payload);
        }
        let preview = preview_json_limited_with_images(&payload, PAYLOAD_PREVIEW_CHAR_LIMIT);
        self.emit(MonitorEventKind::FinalResponse {
            status: payload
                .get("status")
                .and_then(Value::as_str)
                .map_or_else(|| self.status.as_u16().to_string(), str::to_string),
            payload_preview: preview.text,
            payload_truncated: preview.truncated,
            payload_original_chars: preview.original_chars,
            payload_entry_count: ["output", "choices", "content"]
                .iter()
                .find_map(|key| payload.get(*key).and_then(Value::as_array))
                .map_or(0, Vec::len),
            images: preview.images,
        });
    }

    /// Report one stream event. `None` when its data cannot be read, which
    /// ends the reporting of events.
    fn event(&mut self, event: &SseEvent) -> Option<()> {
        if event.data.trim() == "[DONE]" {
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
                let index = call.get("index").and_then(Value::as_u64).unwrap_or(0);
                if let Some(id) = call.get("id").and_then(Value::as_str) {
                    self.tool_call_ids.insert(index, id.to_string());
                }
                if let Some(arguments) = call
                    .get("function")
                    .and_then(|function| function.get("arguments"))
                    .and_then(Value::as_str)
                {
                    self.tool_arguments(index, arguments);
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
        let index = data.get("index").and_then(Value::as_u64).unwrap_or(0);
        match kind {
            Some("message_start") => {
                self.messages_usage(data.get("message").and_then(|message| message.get("usage")));
            }
            Some("message_delta") => self.messages_usage(data.get("usage")),
            Some("content_block_start") => {
                if let Some(id) = data
                    .get("content_block")
                    .filter(|block| block.get("type").and_then(Value::as_str) == Some("tool_use"))
                    .and_then(|block| block.get("id"))
                    .and_then(Value::as_str)
                {
                    self.tool_call_ids.insert(index, id.to_string());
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
                    self.tool_arguments(index, arguments);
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
            (Some("response.function_call_arguments.delta"), Some(delta)) => {
                self.emit(MonitorEventKind::FunctionCallArgumentsDelta {
                    call_id: data
                        .get("call_id")
                        .or_else(|| data.get("item_id"))
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string(),
                    delta: delta.to_string(),
                });
            }
            (Some("response.completed" | "response.incomplete"), _) => {
                self.responses_usage(
                    data.get("response")
                        .and_then(|response| response.get("usage")),
                );
            }
            (Some("response.failed" | "error"), _) => {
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

    fn tool_arguments(&self, index: u64, delta: &str) {
        if !delta.is_empty() {
            self.emit(MonitorEventKind::FunctionCallArgumentsDelta {
                call_id: self
                    .tool_call_ids
                    .get(&index)
                    .cloned()
                    .unwrap_or_else(|| format!("call_{index}")),
                delta: delta.to_string(),
            });
        }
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
