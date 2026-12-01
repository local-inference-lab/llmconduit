//! Reading the events of a server-sent-event byte stream that is relayed
//! unchanged, and recognising a stream that opens with an error.

use crate::error::UpstreamFailure;
use crate::upstream::ProxySurface;
use http::HeaderMap;
use serde_json::Value;

/// Whether response `headers` announce an event stream whose bytes can be read
/// as events. A stream with a `Content-Encoding` is relayed without being
/// read.
pub(crate) fn is_plain_event_stream(headers: &HeaderMap) -> bool {
    let is_event_stream = headers
        .get(http::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| {
            value
                .trim_start()
                .to_ascii_lowercase()
                .starts_with("text/event-stream")
        });
    let is_encoded = headers
        .get(http::header::CONTENT_ENCODING)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| !value.trim().eq_ignore_ascii_case("identity"));
    is_event_stream && !is_encoded
}

/// One dispatched event: its `event` field, if any, and its `data` lines
/// joined by newlines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SseEvent {
    pub event: Option<String>,
    pub data: String,
}

/// Incremental reader of the events in an SSE byte stream. Bytes are pushed in
/// arrival order with any chunking; comment lines and blocks without an
/// `event` or `data` field produce no event. Lines end with LF, CR or CRLF.
#[derive(Debug, Default)]
pub(crate) struct SseEventReader {
    line: Vec<u8>,
    /// The previous byte was a CR, so a LF that follows belongs to the same
    /// line ending.
    after_cr: bool,
    event: Option<String>,
    data: Option<String>,
}

impl SseEventReader {
    /// Consume `bytes` and call `on_event` for each event they complete.
    pub(crate) fn push(&mut self, bytes: &[u8], mut on_event: impl FnMut(SseEvent)) {
        for &byte in bytes {
            let after_cr = std::mem::take(&mut self.after_cr);
            match byte {
                b'\n' if after_cr => {}
                b'\n' => self.end_line(&mut on_event),
                b'\r' => {
                    self.after_cr = true;
                    self.end_line(&mut on_event);
                }
                _ => self.line.push(byte),
            }
        }
    }

    fn end_line(&mut self, on_event: &mut impl FnMut(SseEvent)) {
        let line = std::mem::take(&mut self.line);
        if line.is_empty() {
            let event = self.event.take();
            let data = self.data.take();
            if event.is_some() || data.is_some() {
                on_event(SseEvent {
                    event,
                    data: data.unwrap_or_default(),
                });
            }
            return;
        }
        let line = String::from_utf8_lossy(&line);
        let (field, value) = match line.split_once(':') {
            Some((field, value)) => (field, value.strip_prefix(' ').unwrap_or(value)),
            None => (line.as_ref(), ""),
        };
        match field {
            "event" => self.event = Some(value.to_string()),
            "data" => match &mut self.data {
                Some(data) => {
                    data.push('\n');
                    data.push_str(value);
                }
                None => self.data = Some(value.to_string()),
            },
            _ => {}
        }
    }
}

/// How a stream failed when its first event reports an error instead of
/// output: a chat or completions `data` object with a top-level `error`, a
/// Messages `error` event, or a Responses `response.failed` or `error` event.
/// `None` when the event is ordinary output.
pub(crate) fn first_event_failure(
    surface: ProxySurface,
    event: &SseEvent,
) -> Option<UpstreamFailure> {
    let data: Value = serde_json::from_str(&event.data).ok()?;
    let kind = event
        .event
        .as_deref()
        .or_else(|| data.get("type").and_then(Value::as_str));
    let has_error_object = data.get("error").is_some_and(|error| !error.is_null());
    let is_error = match surface {
        ProxySurface::Chat | ProxySurface::Completions => has_error_object,
        ProxySurface::Messages => kind == Some("error"),
        ProxySurface::Responses => {
            matches!(kind, Some("response.failed" | "error")) || has_error_object
        }
        ProxySurface::MessagesCountTokens => false,
    };
    if !is_error {
        return None;
    }
    // An `invalid_request_error` rejects the request itself. Any other error
    // is a failure of the stream.
    let error = data.get("error").or_else(|| {
        data.get("response")
            .and_then(|response| response.get("error"))
    });
    let request_rejected = error.is_some_and(|error| {
        ["type", "code"]
            .iter()
            .any(|key| error.get(*key).and_then(Value::as_str) == Some("invalid_request_error"))
    });
    Some(if request_rejected {
        UpstreamFailure::StreamRequestRejected
    } else {
        UpstreamFailure::StreamError
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn events(chunks: &[&[u8]]) -> Vec<SseEvent> {
        let mut reader = SseEventReader::default();
        let mut events = Vec::new();
        for chunk in chunks {
            reader.push(chunk, |event| events.push(event));
        }
        events
    }

    fn event(event: Option<&str>, data: &str) -> SseEvent {
        SseEvent {
            event: event.map(str::to_string),
            data: data.to_string(),
        }
    }

    #[test]
    fn events_are_read_across_any_chunking_and_line_ending() {
        let stream = b": keep-alive\n\nevent: a\r\ndata: 1\r\ndata: 2\r\n\r\ndata:3\r\rid: x\n\n";
        let expected = vec![event(Some("a"), "1\n2"), event(None, "3")];
        assert_eq!(events(&[stream]), expected);
        for split in 1..stream.len() {
            let (head, tail) = stream.split_at(split);
            assert_eq!(events(&[head, tail]), expected, "split at {split}");
        }
        let bytes: Vec<&[u8]> = stream.chunks(1).collect();
        assert_eq!(events(&bytes), expected);
    }

    #[test]
    fn an_unterminated_event_is_not_dispatched() {
        assert_eq!(events(&[b"data: 1\n"]), Vec::new());
    }

    #[test]
    fn error_first_events_are_recognised_per_protocol() {
        let failure = |surface, name, data: &str| first_event_failure(surface, &event(name, data));
        let rejected = r#"{"error":{"type":"invalid_request_error","message":"too long"}}"#;
        let server = r#"{"error":{"type":"server_error","message":"boom"}}"#;
        let chunk = r#"{"choices":[{"delta":{"content":"hi"}}]}"#;
        assert_eq!(
            failure(ProxySurface::Chat, None, rejected),
            Some(UpstreamFailure::StreamRequestRejected)
        );
        assert_eq!(
            failure(ProxySurface::Completions, None, server),
            Some(UpstreamFailure::StreamError)
        );
        assert_eq!(failure(ProxySurface::Chat, None, chunk), None);
        assert_eq!(failure(ProxySurface::Chat, None, "[DONE]"), None);
        assert_eq!(failure(ProxySurface::Chat, None, r#"{"error":null}"#), None);

        let message_error = r#"{"type":"error","error":{"type":"overloaded_error","message":"x"}}"#;
        assert_eq!(
            failure(ProxySurface::Messages, Some("error"), message_error),
            Some(UpstreamFailure::StreamError)
        );
        assert_eq!(
            failure(ProxySurface::Messages, None, message_error),
            Some(UpstreamFailure::StreamError)
        );
        assert_eq!(
            failure(
                ProxySurface::Messages,
                Some("message_start"),
                r#"{"type":"message_start"}"#
            ),
            None
        );

        let failed =
            r#"{"type":"response.failed","response":{"error":{"code":"invalid_request_error"}}}"#;
        assert_eq!(
            failure(ProxySurface::Responses, Some("response.failed"), failed),
            Some(UpstreamFailure::StreamRequestRejected)
        );
        assert_eq!(
            failure(
                ProxySurface::Responses,
                Some("error"),
                r#"{"type":"error","message":"x"}"#
            ),
            Some(UpstreamFailure::StreamError)
        );
        assert_eq!(
            failure(
                ProxySurface::Responses,
                Some("response.created"),
                r#"{"type":"response.created"}"#
            ),
            None
        );
    }
}
