//! Event hub behind `/debug`.
//!
//! Request-path code reports [`MonitorEventKind`] events. The hub turns each
//! event into the JSON messages of `/debug/ws` ([`DebugWsMessage`]), serializes
//! every message once into a [`DebugFrame`], and both broadcasts that frame to
//! live subscribers and keeps it in the request's record. A snapshot replays
//! the retained frames of every request in arrival order, so a subscriber that
//! attaches late sees the text a live subscriber saw.
//!
//! Streamed text is the one thing stored in a different shape than it is
//! broadcast: each delta is broadcast as its own frame, while the record
//! appends it to an open tail that is sealed into one stored frame when it
//! reaches [`TEXT_CHUNK_BYTE_LIMIT`], changes kind, or is followed by an event.
//!
//! Base64 images found in payloads are stored once, keyed by SHA-256, and
//! served by `GET /debug/images/{hash}`; the payload text carries a reference.

mod payload;

pub use payload::IMAGE_REFERENCE_PREFIX;
pub(crate) use payload::PAYLOAD_PREVIEW_CHAR_LIMIT;
pub use payload::PayloadImage;
pub use payload::PayloadPreview;
pub(crate) use payload::final_response_event;
pub(crate) use payload::forwarded_request_event;
pub(crate) use payload::preview_json;
pub(crate) use payload::request_payload_event;
pub(crate) use payload::request_started_event;
pub(crate) use payload::upstream_request_event;

use axum::body::Bytes;
use axum::extract::ws::Utf8Bytes;
use payload::ImageHash;
use serde::Deserialize;
use serde::Serialize;
use std::collections::HashMap;
use std::collections::HashSet;
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::MutexGuard;
use std::time::SystemTime;
use std::time::UNIX_EPOCH;
use tokio::sync::broadcast;

const DEBUG_PROTOCOL_VERSION: u32 = 3;
/// Requests the hub of a running gateway retains.
pub const RETAINED_REQUEST_LIMIT: usize = 512;
/// A request whose latest event is older than this is removed.
const REQUEST_RETENTION_MS: u64 = 30 * 60 * 1000;
/// Frames the broadcast ring keeps for live subscribers. A subscriber that
/// falls further behind than this is resynchronized with a snapshot. The ring
/// shares its frames with the records, and holds a frame until newer ones
/// overwrite it even after the record dropped it.
pub(crate) const BROADCAST_FRAME_CAPACITY: usize = 2048;
/// Timeline events retained for one request.
const REQUEST_EVENT_LIMIT: usize = 512;
/// Bytes of stored text frames retained for one request.
const REQUEST_TEXT_BYTE_LIMIT: usize = 256 * 1024;
/// Text bytes at which the open tail of a request's streamed text is sealed
/// into a stored frame. A snapshot copies at most this much text per request.
const TEXT_CHUNK_BYTE_LIMIT: usize = 8 * 1024;
/// Bytes of payload-bearing event frames retained for one request. The newest
/// payload keeps its body even when it alone exceeds this.
const REQUEST_PAYLOAD_BYTE_LIMIT: usize = 24 * 1024 * 1024;
/// Bytes of payload-bearing event frames and image data retained across all
/// requests. The newest payload keeps its body even when it alone exceeds
/// this.
const HUB_PAYLOAD_BYTE_LIMIT: usize = 128 * 1024 * 1024;
/// Shortest time between two age-expiry scans triggered by emitted events.
const EXPIRY_SCAN_INTERVAL_MS: u64 = 1000;

/// The retention budgets of a hub.
#[derive(Debug, Clone, Copy)]
struct Limits {
    requests: usize,
    retention_ms: u64,
    request_events: usize,
    request_text_bytes: usize,
    text_chunk_bytes: usize,
    request_payload_bytes: usize,
    hub_payload_bytes: usize,
}

impl Limits {
    fn new(requests: usize) -> Self {
        Self {
            requests: requests.max(1),
            retention_ms: REQUEST_RETENTION_MS,
            request_events: REQUEST_EVENT_LIMIT,
            request_text_bytes: REQUEST_TEXT_BYTE_LIMIT,
            text_chunk_bytes: TEXT_CHUNK_BYTE_LIMIT,
            request_payload_bytes: REQUEST_PAYLOAD_BYTE_LIMIT,
            hub_payload_bytes: HUB_PAYLOAD_BYTE_LIMIT,
        }
    }
}

#[derive(Debug, Clone)]
pub enum MonitorEventKind {
    RequestStarted {
        model: String,
        stats: DebugRequestStats,
    },
    RequestPayload {
        payload: PayloadPreview,
        /// Conversation entries in the request: `messages` or `input` items.
        entry_count: usize,
    },
    /// One generation request sent upstream: a chat POST, or a request forwarded
    /// in the client's protocol. The hub numbers these per response, so the
    /// event itself carries no index.
    UpstreamRequest {
        message_count: usize,
        prompt_chars: usize,
        payload: PayloadPreview,
    },
    FinalResponse {
        status: String,
        payload: PayloadPreview,
        /// Output entries in the response.
        entry_count: usize,
    },
    ResponseItem {
        event: String,
        summary: String,
        payload_preview: String,
    },
    OutputTextDelta {
        delta: String,
    },
    ReasoningTextDelta {
        delta: String,
    },
    FunctionCallArgumentsDelta {
        call_id: String,
        delta: String,
    },
    RefusalDelta {
        delta: String,
    },
    ToolPhase {
        phase: String,
        detail: String,
    },
    /// Cumulative token usage of the response so far: a running total, not an
    /// increment.
    Usage {
        prompt: i64,
        completion: i64,
        total: i64,
        cached: i64,
        reasoning: i64,
    },
    Completed,
    Failed {
        message: String,
    },
}

/// One serialized `/debug/ws` message. Cloning shares the text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DebugFrame(Utf8Bytes);

impl DebugFrame {
    fn from_json<T>(message: &T) -> Self
    where
        T: Serialize,
    {
        Self(Utf8Bytes::from(
            serde_json::to_string(message).expect("debug messages serialize"),
        ))
    }

    fn encode(message: &DebugWsMessage) -> Self {
        Self::from_json(message)
    }

    pub fn as_str(&self) -> &str {
        self.0.as_str()
    }

    fn len(&self) -> usize {
        self.0.len()
    }

    /// The typed message this frame carries.
    pub fn decode(&self) -> DebugWsMessage {
        serde_json::from_str(self.as_str()).expect("debug frames decode")
    }

    /// The frame as WebSocket text, sharing the stored bytes.
    pub(crate) fn into_text(self) -> Utf8Bytes {
        self.0
    }
}

impl Serialize for DebugFrame {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_str(self.as_str())
    }
}

/// The retained history decoded into typed messages: `hello`, every retained
/// request, `snapshot_done`.
#[derive(Debug, Clone, Serialize)]
pub struct DebugSnapshot {
    pub messages: Vec<DebugWsMessage>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DebugWsMessage {
    /// Opens a snapshot. The receiver discards the requests it holds.
    Hello {
        protocol_version: u32,
        history_limit: usize,
        history_retention_ms: u64,
    },
    RequestUpsert {
        request: DebugRequest,
    },
    SegmentAppend {
        response_id: String,
        segment: DebugSegment,
    },
    EventAppend {
        response_id: String,
        event: DebugTimelineEvent,
    },
    RequestStatus {
        response_id: String,
        status: DebugRequestStatus,
        completed_at_ms: Option<u64>,
        error: Option<String>,
    },
    RequestRemove {
        response_id: String,
        reason: String,
    },
    /// Cumulative token usage of a request: a running total, not an increment.
    Usage {
        response_id: String,
        prompt: i64,
        completion: i64,
        total: i64,
        cached: i64,
        reasoning: i64,
    },
    SnapshotDone,
}

/// Latest cumulative token usage of a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DebugUsage {
    pub prompt: i64,
    pub completion: i64,
    pub total: i64,
    pub cached: i64,
    pub reasoning: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DebugRequest {
    pub response_id: String,
    pub model: String,
    pub started_at_ms: u64,
    pub updated_at_ms: u64,
    pub completed_at_ms: Option<u64>,
    pub status: DebugRequestStatus,
    pub stats: DebugRequestStats,
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<DebugUsage>,
    /// Characters of streamed text dropped from the retained history.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub segments_omitted_chars: usize,
    /// Timeline events dropped from the retained history.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub events_omitted: usize,
    /// Timeline events whose payload body was dropped from the retained history.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub payload_previews_omitted: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DebugRequestStatus {
    Running,
    Completed,
    Failed,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DebugRequestStats {
    pub input_items: usize,
    pub tool_count: usize,
    pub turn_count: usize,
    pub user_messages: usize,
    pub assistant_messages: usize,
    pub system_messages: usize,
    pub developer_messages: usize,
    pub reasoning_items: usize,
    pub function_calls: usize,
    pub function_outputs: usize,
    pub tool_items: usize,
    pub input_chars: usize,
    pub instructions_chars: usize,
}

/// A run of streamed text of one kind.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DebugSegment {
    /// Sequence of the event that started the run.
    pub sequence: u64,
    pub timestamp_ms: u64,
    /// Sequence of the request or upstream-request payload event this text
    /// follows; zero before the first one.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub payload_sequence: u64,
    pub kind: DebugSegmentKind,
    pub text: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DebugSegmentKind {
    Output,
    Reasoning,
    Tool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DebugTimelineEvent {
    pub sequence: u64,
    pub timestamp_ms: u64,
    pub kind: String,
    pub summary: String,
    pub payload_preview: Option<String>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub payload_truncated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub payload_original_chars: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub payload_entry_count: Option<usize>,
    /// The payload body was dropped from the retained history.
    #[serde(default, skip_serializing_if = "is_false")]
    pub payload_retention_omitted: bool,
    pub images: Vec<DebugEventImage>,
}

fn is_zero(value: &usize) -> bool {
    *value == 0
}

fn is_false(value: &bool) -> bool {
    !*value
}

fn is_zero_u64(value: &u64) -> bool {
    *value == 0
}

/// Descriptor of an image extracted from a payload. `hash` is the lowercase
/// hex SHA-256 of the image bytes: the payload text refers to the image as
/// [`IMAGE_REFERENCE_PREFIX`] followed by it, and `GET /debug/images/{hash}`
/// serves the bytes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DebugEventImage {
    pub id: String,
    pub label: String,
    /// JSON path of the image inside the payload.
    pub path: String,
    pub mime_type: String,
    pub size_bytes: usize,
    pub hash: String,
}

/// A stored image, as served by `GET /debug/images/{hash}`.
#[derive(Debug, Clone)]
pub struct DebugImage {
    pub mime_type: String,
    pub bytes: Bytes,
}

// The messages below serialize to the same JSON as the `DebugWsMessage`
// variant named by `kind`, from borrowed parts.

#[derive(Serialize)]
struct RequestUpsertRef<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    request: &'a DebugRequest,
}

#[derive(Serialize)]
struct SegmentAppendRef<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    response_id: &'a str,
    segment: &'a DebugSegment,
}

#[derive(Serialize)]
struct EventAppendRef<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    response_id: &'a str,
    event: &'a DebugTimelineEvent,
}

fn request_upsert_frame(request: &DebugRequest) -> DebugFrame {
    DebugFrame::from_json(&RequestUpsertRef {
        kind: "request_upsert",
        request,
    })
}

fn segment_append_frame(response_id: &str, segment: &DebugSegment) -> DebugFrame {
    DebugFrame::from_json(&SegmentAppendRef {
        kind: "segment_append",
        response_id,
        segment,
    })
}

fn event_append_frame(response_id: &str, event: &DebugTimelineEvent) -> DebugFrame {
    let message = EventAppendRef {
        kind: "event_append",
        response_id,
        event,
    };
    // Size the buffer for the payload up front so a multi-megabyte body is not
    // copied by repeated growth.
    let preview_len = event.payload_preview.as_ref().map_or(0, String::len);
    let mut buffer = Vec::with_capacity(preview_len + preview_len / 8 + 512);
    serde_json::to_writer(&mut buffer, &message).expect("debug messages serialize");
    DebugFrame(Utf8Bytes::from(
        String::from_utf8(buffer).expect("serde_json writes UTF-8"),
    ))
}

fn request_remove_frame(response_id: &str, reason: &str) -> DebugFrame {
    DebugFrame::encode(&DebugWsMessage::RequestRemove {
        response_id: response_id.to_string(),
        reason: reason.to_string(),
    })
}

/// Sequence and time of one event.
#[derive(Debug, Clone, Copy)]
struct Stamp {
    sequence: u64,
    timestamp_ms: u64,
}

#[derive(Clone)]
pub struct MonitorHub {
    /// `None` for the disabled hub, which does nothing.
    shared: Option<Arc<Shared>>,
}

impl std::fmt::Debug for MonitorHub {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MonitorHub")
            .field("enabled", &self.is_enabled())
            .finish_non_exhaustive()
    }
}

struct Shared {
    tx: broadcast::Sender<DebugFrame>,
    hello: DebugFrame,
    snapshot_done: DebugFrame,
    state: Mutex<MonitorState>,
}

impl MonitorHub {
    /// A hub that retains up to `request_limit` requests.
    pub fn new(request_limit: usize) -> Self {
        Self::with_limits(Limits::new(request_limit))
    }

    fn with_limits(limits: Limits) -> Self {
        let (tx, _) = broadcast::channel(BROADCAST_FRAME_CAPACITY);
        Self {
            shared: Some(Arc::new(Shared {
                tx,
                hello: DebugFrame::encode(&DebugWsMessage::Hello {
                    protocol_version: DEBUG_PROTOCOL_VERSION,
                    history_limit: limits.requests,
                    history_retention_ms: limits.retention_ms,
                }),
                snapshot_done: DebugFrame::encode(&DebugWsMessage::SnapshotDone),
                state: Mutex::new(MonitorState::new(limits)),
            })),
        }
    }

    /// A hub that records and broadcasts nothing.
    pub fn disabled() -> Self {
        Self { shared: None }
    }

    pub fn is_enabled(&self) -> bool {
        self.shared.is_some()
    }

    pub fn emit(&self, response_id: impl AsRef<str>, kind: MonitorEventKind) {
        self.emit_with(response_id, || kind);
    }

    /// Like [`emit`](Self::emit), but builds the event only when the hub is
    /// enabled, so a disabled hub costs the request path one branch.
    pub fn emit_with(
        &self,
        response_id: impl AsRef<str>,
        build: impl FnOnce() -> MonitorEventKind,
    ) {
        let Some(shared) = &self.shared else {
            return;
        };
        shared.emit(response_id.as_ref(), now_ms(), build());
    }

    /// Receive every frame broadcast from now on. The receiver of a disabled
    /// hub is closed.
    pub fn subscribe(&self) -> broadcast::Receiver<DebugFrame> {
        match &self.shared {
            Some(shared) => shared.tx.subscribe(),
            None => broadcast::channel(1).1,
        }
    }

    /// The retained history as typed messages. Empty for a disabled hub.
    pub fn snapshot(&self) -> DebugSnapshot {
        let frames = self.attach().map(|(frames, _)| frames).unwrap_or_default();
        DebugSnapshot {
            messages: frames.iter().map(DebugFrame::decode).collect(),
        }
    }

    /// The frames of a snapshot (`hello`, every retained request,
    /// `snapshot_done`) and a receiver of exactly the frames broadcast after
    /// it. `None` for a disabled hub.
    pub(crate) fn attach(&self) -> Option<(Vec<DebugFrame>, broadcast::Receiver<DebugFrame>)> {
        let shared = self.shared.as_ref()?;
        let (items, receiver) = {
            let mut state = shared.lock();
            let mut removed = Vec::new();
            state.expire(now_ms(), true, &mut removed);
            shared.broadcast(removed);
            (state.snapshot_items(), shared.tx.subscribe())
        };
        // The lock is released: the copied items are shared pointers plus each
        // request's summary and open text tail, serialized here.
        let mut frames = Vec::with_capacity(items.len() + 2);
        frames.push(shared.hello.clone());
        frames.extend(items.into_iter().map(SnapshotItem::into_frame));
        frames.push(shared.snapshot_done.clone());
        Some((frames, receiver))
    }

    /// The stored image whose SHA-256 is `hash_hex`.
    pub(crate) fn image(&self, hash_hex: &str) -> Option<DebugImage> {
        let shared = self.shared.as_ref()?;
        let mut hash = ImageHash::default();
        hex::decode_to_slice(hash_hex, &mut hash).ok()?;
        let state = shared.lock();
        let image = state.retained.images.get(&hash)?;
        Some(DebugImage {
            mime_type: image.mime_type.clone(),
            bytes: image.bytes.clone(),
        })
    }
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, MonitorState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Send `frames` to live subscribers. Called with the state lock held, so
    /// broadcast order equals the order frames enter the records and a
    /// subscriber that attaches sees every frame exactly once.
    fn broadcast(&self, frames: Vec<DebugFrame>) {
        for frame in frames {
            let _ = self.tx.send(frame);
        }
    }

    fn emit(&self, response_id: &str, now: u64, kind: MonitorEventKind) {
        let mut frames = Vec::new();
        match route(kind) {
            Routed::Started { model, stats } => {
                let mut state = self.lock();
                state.start_request(response_id, now, model, stats, &mut frames);
                state.expire(now, false, &mut frames);
                self.broadcast(frames);
            }
            Routed::Live(event) => {
                let mut state = self.lock();
                state.apply_live(response_id, now, event, &mut frames);
                state.expire(now, false, &mut frames);
                self.broadcast(frames);
            }
            Routed::Payload(event) => {
                // A payload frame can be megabytes: serialize it between two
                // short critical sections instead of inside one.
                let reserved = {
                    let mut state = self.lock();
                    let reserved =
                        state.reserve(response_id, now, event.is_upstream_request(), &mut frames);
                    self.broadcast(std::mem::take(&mut frames));
                    reserved
                };
                let Some((at, round)) = reserved else {
                    return;
                };
                let prepared = event.prepare(response_id, at, round);
                let mut state = self.lock();
                state.insert_event(response_id, at, prepared, &mut frames);
                state.expire(now, false, &mut frames);
                self.broadcast(frames);
            }
        }
    }
}

/// An event sorted by how the hub handles it.
enum Routed {
    /// Opens the request's record.
    Started {
        model: String,
        stats: DebugRequestStats,
    },
    /// Small: applied and serialized in one critical section.
    Live(LiveEvent),
    /// Carries a payload body: serialized outside the lock.
    Payload(PayloadEvent),
}

enum LiveEvent {
    Text {
        kind: DebugSegmentKind,
        delta: String,
    },
    FunctionCallArguments {
        call_id: String,
        delta: String,
    },
    ToolPhase {
        phase: String,
        detail: String,
    },
    Usage(DebugUsage),
    Completed,
    Failed {
        message: String,
    },
}

struct PayloadEvent {
    kind: String,
    summary: PayloadSummary,
    preview: String,
    truncated: bool,
    original_chars: Option<usize>,
    entry_count: Option<usize>,
    images: Vec<PayloadImage>,
    /// Streamed text after this event belongs to a new round.
    starts_round: bool,
}

enum PayloadSummary {
    Text(String),
    /// An upstream request, summarized with the round number the hub assigns.
    UpstreamRequest {
        message_count: usize,
        prompt_chars: usize,
    },
}

fn route(kind: MonitorEventKind) -> Routed {
    let text = |kind, delta| Routed::Live(LiveEvent::Text { kind, delta });
    let payload_event = |kind: &str,
                         summary: PayloadSummary,
                         preview: PayloadPreview,
                         entry_count: usize,
                         starts_round: bool| {
        Routed::Payload(PayloadEvent {
            kind: kind.to_string(),
            summary,
            preview: preview.text,
            truncated: preview.truncated,
            original_chars: Some(preview.original_chars),
            entry_count: Some(entry_count),
            images: preview.images,
            starts_round,
        })
    };
    match kind {
        MonitorEventKind::RequestStarted { model, stats } => Routed::Started { model, stats },
        MonitorEventKind::RequestPayload {
            payload,
            entry_count,
        } => payload_event(
            "request_payload",
            PayloadSummary::Text("Responses request".to_string()),
            payload,
            entry_count,
            true,
        ),
        MonitorEventKind::UpstreamRequest {
            message_count,
            prompt_chars,
            payload,
        } => payload_event(
            "upstream_request",
            PayloadSummary::UpstreamRequest {
                message_count,
                prompt_chars,
            },
            payload,
            message_count,
            true,
        ),
        MonitorEventKind::FinalResponse {
            status,
            payload,
            entry_count,
        } => payload_event(
            "final_response",
            PayloadSummary::Text(format!("status={status}")),
            payload,
            entry_count,
            false,
        ),
        MonitorEventKind::ResponseItem {
            event,
            summary,
            payload_preview,
        } => Routed::Payload(PayloadEvent {
            kind: event,
            summary: PayloadSummary::Text(summary),
            preview: payload_preview,
            truncated: false,
            original_chars: None,
            entry_count: None,
            images: Vec::new(),
            starts_round: false,
        }),
        MonitorEventKind::OutputTextDelta { delta } | MonitorEventKind::RefusalDelta { delta } => {
            text(DebugSegmentKind::Output, delta)
        }
        MonitorEventKind::ReasoningTextDelta { delta } => text(DebugSegmentKind::Reasoning, delta),
        MonitorEventKind::FunctionCallArgumentsDelta { call_id, delta } => {
            Routed::Live(LiveEvent::FunctionCallArguments { call_id, delta })
        }
        MonitorEventKind::ToolPhase { phase, detail } => {
            Routed::Live(LiveEvent::ToolPhase { phase, detail })
        }
        MonitorEventKind::Usage {
            prompt,
            completion,
            total,
            cached,
            reasoning,
        } => Routed::Live(LiveEvent::Usage(DebugUsage {
            prompt,
            completion,
            total,
            cached,
            reasoning,
        })),
        MonitorEventKind::Completed => Routed::Live(LiveEvent::Completed),
        MonitorEventKind::Failed { message } => Routed::Live(LiveEvent::Failed { message }),
    }
}

/// A payload event serialized and ready to enter a record.
struct PreparedEvent {
    frame: DebugFrame,
    /// The same event without its body and images, stored in place of
    /// `frame` when a budget drops the body.
    omitted_frame: DebugFrame,
    images: Vec<PayloadImage>,
    starts_round: bool,
}

impl PayloadEvent {
    fn is_upstream_request(&self) -> bool {
        matches!(self.summary, PayloadSummary::UpstreamRequest { .. })
    }

    fn prepare(self, response_id: &str, at: Stamp, round: usize) -> PreparedEvent {
        let retained_chars = self
            .original_chars
            .unwrap_or_else(|| self.preview.chars().count());
        let mut event = DebugTimelineEvent {
            sequence: at.sequence,
            timestamp_ms: at.timestamp_ms,
            kind: self.kind,
            summary: match self.summary {
                PayloadSummary::Text(summary) => summary,
                PayloadSummary::UpstreamRequest {
                    message_count,
                    prompt_chars,
                } => format!("round={round} messages={message_count} prompt_chars={prompt_chars}"),
            },
            payload_preview: Some(self.preview),
            payload_truncated: self.truncated,
            payload_original_chars: self.original_chars,
            payload_entry_count: self.entry_count,
            payload_retention_omitted: false,
            images: self.images.iter().map(|image| image.meta.clone()).collect(),
        };
        let frame = event_append_frame(response_id, &event);
        event.payload_preview = None;
        event.payload_original_chars = Some(retained_chars);
        event.payload_retention_omitted = true;
        event.images.clear();
        PreparedEvent {
            frame,
            omitted_frame: event_append_frame(response_id, &event),
            images: self.images,
            starts_round: self.starts_round,
        }
    }
}

struct StoredImage {
    mime_type: String,
    bytes: Bytes,
    /// Requests with a retained payload that references the image.
    requests: usize,
}

/// Image bytes keyed by SHA-256, each held while at least one request
/// references it.
#[derive(Default)]
struct ImageStore {
    images: HashMap<ImageHash, StoredImage>,
    bytes: usize,
}

impl ImageStore {
    fn get(&self, hash: &ImageHash) -> Option<&StoredImage> {
        self.images.get(hash)
    }

    fn retain(&mut self, image: &PayloadImage) {
        let stored = self.images.entry(image.hash).or_insert_with(|| {
            self.bytes += image.bytes.len();
            StoredImage {
                mime_type: image.meta.mime_type.clone(),
                bytes: image.bytes.clone(),
                requests: 0,
            }
        });
        stored.requests += 1;
    }

    fn release(&mut self, hash: &ImageHash) {
        let Some(stored) = self.images.get_mut(hash) else {
            return;
        };
        stored.requests -= 1;
        if stored.requests == 0 {
            self.bytes -= stored.bytes.len();
            self.images.remove(hash);
        }
    }
}

/// What the hub-wide byte budget counts.
#[derive(Default)]
struct Retained {
    /// Bytes of event frames that carry a payload body, across all requests.
    payload_bytes: usize,
    images: ImageStore,
}

impl Retained {
    fn bytes(&self) -> usize {
        self.payload_bytes + self.images.bytes
    }
}

struct MonitorState {
    limits: Limits,
    last_sequence: u64,
    records: HashMap<Arc<str>, RequestRecord>,
    /// Response ids of `records` in arrival order, oldest first.
    order: VecDeque<Arc<str>>,
    retained: Retained,
    /// Ids of requests that were removed while running. Their later events are
    /// dropped instead of creating a record without a start.
    removed_running: HashSet<Arc<str>>,
    next_expiry_scan_ms: u64,
}

struct RequestRecord {
    id: Arc<str>,
    limits: Limits,
    /// Summary sent as `request_upsert`. Shared with snapshots in flight, so
    /// it is copied on write.
    request: Arc<DebugRequest>,
    /// Stored frames in arrival order: sealed text and timeline events.
    entries: VecDeque<Entry>,
    /// Streamed text not yet sealed into `entries`.
    tail: Option<DebugSegment>,
    usage_frame: Option<DebugFrame>,
    status_frame: Option<DebugFrame>,
    event_count: usize,
    /// Bytes of the text frames in `entries`.
    text_bytes: usize,
    /// Bytes of the event frames in `entries` that carry a payload body.
    payload_bytes: usize,
    /// Images referenced by retained payloads, with the number of such
    /// payloads.
    image_refs: HashMap<ImageHash, usize>,
    /// Sequence of the latest request or upstream-request payload event.
    payload_sequence: u64,
    upstream_request_count: usize,
    active_function_call_id: Option<String>,
    /// Kind of the latest streamed text and whether it ended with a newline.
    last_text: Option<(DebugSegmentKind, bool)>,
}

struct Entry {
    frame: DebugFrame,
    content: EntryContent,
}

enum EntryContent {
    Text {
        chars: usize,
    },
    Event {
        /// Present while the frame carries its payload body.
        payload: Option<RetainedPayload>,
    },
}

struct RetainedPayload {
    omitted_frame: DebugFrame,
    images: Vec<ImageHash>,
}

impl Entry {
    fn is_text(&self) -> bool {
        matches!(self.content, EntryContent::Text { .. })
    }

    fn is_event(&self) -> bool {
        matches!(self.content, EntryContent::Event { .. })
    }
}

/// One element of a snapshot, copied under the state lock.
enum SnapshotItem {
    Frame(DebugFrame),
    Request(Arc<DebugRequest>),
    Tail(Arc<str>, DebugSegment),
}

impl SnapshotItem {
    fn into_frame(self) -> DebugFrame {
        match self {
            SnapshotItem::Frame(frame) => frame,
            SnapshotItem::Request(request) => request_upsert_frame(&request),
            SnapshotItem::Tail(response_id, segment) => {
                segment_append_frame(&response_id, &segment)
            }
        }
    }
}

impl MonitorState {
    fn new(limits: Limits) -> Self {
        Self {
            limits,
            last_sequence: 0,
            records: HashMap::new(),
            order: VecDeque::new(),
            retained: Retained::default(),
            removed_running: HashSet::new(),
            next_expiry_scan_ms: 0,
        }
    }

    fn stamp(&mut self, now: u64) -> Stamp {
        self.last_sequence += 1;
        Stamp {
            sequence: self.last_sequence,
            timestamp_ms: now,
        }
    }

    /// Apply any event in one step. The hub itself splits payload events into
    /// [`reserve`](Self::reserve) and [`insert_event`](Self::insert_event)
    /// around serialization.
    #[cfg(test)]
    fn apply(
        &mut self,
        response_id: &str,
        now: u64,
        kind: MonitorEventKind,
        frames: &mut Vec<DebugFrame>,
    ) {
        match route(kind) {
            Routed::Started { model, stats } => {
                self.start_request(response_id, now, model, stats, frames);
            }
            Routed::Live(event) => self.apply_live(response_id, now, event, frames),
            Routed::Payload(event) => {
                let upstream = event.is_upstream_request();
                if let Some((at, round)) = self.reserve(response_id, now, upstream, frames) {
                    let prepared = event.prepare(response_id, at, round);
                    self.insert_event(response_id, at, prepared, frames);
                }
            }
        }
    }

    fn apply_live(
        &mut self,
        response_id: &str,
        now: u64,
        event: LiveEvent,
        frames: &mut Vec<DebugFrame>,
    ) {
        if self.removed_running.contains(response_id) {
            if matches!(event, LiveEvent::Completed | LiveEvent::Failed { .. }) {
                self.removed_running.remove(response_id);
            }
            return;
        }
        let at = self.stamp(now);
        self.ensure_record(response_id, now, frames);
        let record = self
            .records
            .get_mut(response_id)
            .expect("record was ensured");
        let retained = &mut self.retained;
        match event {
            LiveEvent::Text { kind, delta } => record.append_delta(at, kind, &delta, frames),
            LiveEvent::FunctionCallArguments { call_id, delta } => {
                record.append_function_call_delta(at, &call_id, &delta, frames);
            }
            LiveEvent::ToolPhase { phase, detail } => {
                if let Some(line) = tool_phase_line(&phase, &detail) {
                    record.append_line(at, DebugSegmentKind::Tool, &line, frames);
                }
                record.push_timeline_event(at, phase, detail, retained, frames);
            }
            LiveEvent::Usage(usage) => {
                Arc::make_mut(&mut record.request).usage = Some(usage);
                let frame = DebugFrame::encode(&DebugWsMessage::Usage {
                    response_id: response_id.to_string(),
                    prompt: usage.prompt,
                    completion: usage.completion,
                    total: usage.total,
                    cached: usage.cached,
                    reasoning: usage.reasoning,
                });
                record.usage_frame = Some(frame.clone());
                frames.push(frame);
            }
            LiveEvent::Completed => record.finish(at, None, retained, frames),
            LiveEvent::Failed { message } => record.finish(at, Some(message), retained, frames),
        }
    }

    fn start_request(
        &mut self,
        response_id: &str,
        now: u64,
        model: String,
        stats: DebugRequestStats,
        frames: &mut Vec<DebugFrame>,
    ) {
        // A second start under one id replaces the record of the first.
        if self.records.contains_key(response_id)
            && let Some(index) = self.order.iter().position(|id| &**id == response_id)
        {
            self.remove_record(index, "replaced", frames);
        }
        self.removed_running.remove(response_id);
        let at = self.stamp(now);
        let summary = format!(
            "model={model} input_items={} tools={}",
            stats.input_items, stats.tool_count
        );
        self.insert_record(response_id, now, model, stats, frames);
        let record = self
            .records
            .get_mut(response_id)
            .expect("record was inserted");
        record.push_timeline_event(
            at,
            "request_started".to_string(),
            summary,
            &mut self.retained,
            frames,
        );
    }

    /// First critical section of a payload event: make sure its record
    /// exists, and assign the event's sequence and, for an upstream request,
    /// its round. `None` when the request's events are being dropped.
    fn reserve(
        &mut self,
        response_id: &str,
        now: u64,
        upstream_request: bool,
        frames: &mut Vec<DebugFrame>,
    ) -> Option<(Stamp, usize)> {
        if self.removed_running.contains(response_id) {
            return None;
        }
        let at = self.stamp(now);
        self.ensure_record(response_id, now, frames);
        let record = self
            .records
            .get_mut(response_id)
            .expect("record was ensured");
        if upstream_request {
            record.upstream_request_count += 1;
        }
        Some((at, record.upstream_request_count))
    }

    /// Second critical section of a payload event: store and broadcast the
    /// serialized frame, then enforce the payload budgets.
    fn insert_event(
        &mut self,
        response_id: &str,
        at: Stamp,
        prepared: PreparedEvent,
        frames: &mut Vec<DebugFrame>,
    ) {
        if self.removed_running.contains(response_id) {
            return;
        }
        self.ensure_record(response_id, at.timestamp_ms, frames);
        let record = self
            .records
            .get_mut(response_id)
            .expect("record was ensured");
        frames.push(prepared.frame.clone());
        record.push_event(
            prepared.frame,
            Some((prepared.omitted_frame, prepared.images)),
            &mut self.retained,
        );
        if prepared.starts_round {
            record.payload_sequence = at.sequence;
        }
        self.enforce_hub_budget(response_id);
    }

    /// Drop payload bodies, oldest request first, until the hub-wide budget
    /// holds. The newest event of `newest_request` keeps its body.
    fn enforce_hub_budget(&mut self, newest_request: &str) {
        for id in &self.order {
            if self.retained.bytes() <= self.limits.hub_payload_bytes {
                return;
            }
            if let Some(record) = self.records.get_mut(id) {
                let keep_newest = &**id == newest_request;
                record.omit_payloads(&mut self.retained, keep_newest, true);
            }
        }
    }

    fn ensure_record(&mut self, response_id: &str, now: u64, frames: &mut Vec<DebugFrame>) {
        match self.records.get_mut(response_id) {
            Some(record) => Arc::make_mut(&mut record.request).updated_at_ms = now,
            None => self.insert_record(
                response_id,
                now,
                String::new(),
                DebugRequestStats::default(),
                frames,
            ),
        }
    }

    fn insert_record(
        &mut self,
        response_id: &str,
        now: u64,
        model: String,
        stats: DebugRequestStats,
        frames: &mut Vec<DebugFrame>,
    ) {
        while self.records.len() >= self.limits.requests {
            // The oldest finished request goes first; a running request is
            // removed only when every retained request is running.
            let index = self
                .order
                .iter()
                .position(|id| {
                    self.records
                        .get(id)
                        .is_none_or(|record| record.request.status != DebugRequestStatus::Running)
                })
                .unwrap_or(0);
            self.remove_record(index, "capacity", frames);
        }
        let id: Arc<str> = Arc::from(response_id);
        let record = RequestRecord::new(Arc::clone(&id), self.limits, now, model, stats);
        frames.push(request_upsert_frame(&record.request));
        self.order.push_back(Arc::clone(&id));
        self.records.insert(id, record);
    }

    fn remove_record(&mut self, index: usize, reason: &str, frames: &mut Vec<DebugFrame>) {
        let Some(id) = self.order.remove(index) else {
            return;
        };
        if let Some(mut record) = self.records.remove(&id) {
            record.release_payloads(&mut self.retained);
            if record.request.status == DebugRequestStatus::Running {
                // Bound the set: an id whose request never reports a terminal
                // event would otherwise stay forever.
                if self.removed_running.len() >= self.limits.requests {
                    self.removed_running.clear();
                }
                self.removed_running.insert(Arc::clone(&id));
            }
        }
        frames.push(request_remove_frame(&id, reason));
    }

    /// Remove requests whose latest event is older than the retention window.
    /// Unless `force` is set, the scan runs at most once per
    /// [`EXPIRY_SCAN_INTERVAL_MS`].
    fn expire(&mut self, now: u64, force: bool, frames: &mut Vec<DebugFrame>) {
        if !force && now < self.next_expiry_scan_ms {
            return;
        }
        self.next_expiry_scan_ms = now.saturating_add(EXPIRY_SCAN_INTERVAL_MS);
        let cutoff = now.saturating_sub(self.limits.retention_ms);
        let mut index = 0;
        while index < self.order.len() {
            let expired = self
                .records
                .get(&self.order[index])
                .is_none_or(|record| record.request.updated_at_ms < cutoff);
            if expired {
                self.remove_record(index, "expired", frames);
            } else {
                index += 1;
            }
        }
    }

    /// The contents of a snapshot: per request its summary, latest usage,
    /// stored frames, open text tail and terminal status. Only shared pointers
    /// and the open tails are copied.
    fn snapshot_items(&self) -> Vec<SnapshotItem> {
        let capacity = self
            .records
            .values()
            .map(|record| record.entries.len() + 4)
            .sum();
        let mut items = Vec::with_capacity(capacity);
        for id in &self.order {
            let Some(record) = self.records.get(id) else {
                continue;
            };
            items.push(SnapshotItem::Request(Arc::clone(&record.request)));
            items.extend(record.usage_frame.iter().cloned().map(SnapshotItem::Frame));
            items.extend(
                record
                    .entries
                    .iter()
                    .map(|entry| SnapshotItem::Frame(entry.frame.clone())),
            );
            if let Some(tail) = &record.tail {
                items.push(SnapshotItem::Tail(Arc::clone(id), tail.clone()));
            }
            items.extend(record.status_frame.iter().cloned().map(SnapshotItem::Frame));
        }
        items
    }
}

impl RequestRecord {
    fn new(
        id: Arc<str>,
        limits: Limits,
        now: u64,
        model: String,
        stats: DebugRequestStats,
    ) -> Self {
        Self {
            limits,
            request: Arc::new(DebugRequest {
                response_id: id.to_string(),
                model,
                started_at_ms: now,
                updated_at_ms: now,
                completed_at_ms: None,
                status: DebugRequestStatus::Running,
                stats,
                error: None,
                usage: None,
                segments_omitted_chars: 0,
                events_omitted: 0,
                payload_previews_omitted: 0,
            }),
            id,
            entries: VecDeque::new(),
            tail: None,
            usage_frame: None,
            status_frame: None,
            event_count: 0,
            text_bytes: 0,
            payload_bytes: 0,
            image_refs: HashMap::new(),
            payload_sequence: 0,
            upstream_request_count: 0,
            active_function_call_id: None,
            last_text: None,
        }
    }

    /// Streamed output, reasoning or refusal text.
    fn append_delta(
        &mut self,
        at: Stamp,
        kind: DebugSegmentKind,
        delta: &str,
        frames: &mut Vec<DebugFrame>,
    ) {
        // Text that follows tool arguments or text of another kind starts on
        // its own line.
        let after_tool_arguments = self.active_function_call_id.take().is_some();
        if let Some((last_kind, false)) = self.last_text
            && (after_tool_arguments || last_kind != kind)
        {
            self.append_text(at, kind, "\n", frames);
        }
        self.append_text(at, kind, delta, frames);
    }

    fn append_function_call_delta(
        &mut self,
        at: Stamp,
        call_id: &str,
        delta: &str,
        frames: &mut Vec<DebugFrame>,
    ) {
        if self.active_function_call_id.as_deref() != Some(call_id) {
            self.ensure_newline(at, DebugSegmentKind::Tool, frames);
            self.append_text(
                at,
                DebugSegmentKind::Tool,
                &format!("tool arguments {}:\n", short_id(call_id)),
                frames,
            );
            self.active_function_call_id = Some(call_id.to_string());
        }
        self.append_text(at, DebugSegmentKind::Tool, delta, frames);
    }

    /// A complete line of its own.
    fn append_line(
        &mut self,
        at: Stamp,
        kind: DebugSegmentKind,
        line: &str,
        frames: &mut Vec<DebugFrame>,
    ) {
        self.active_function_call_id = None;
        self.ensure_newline(at, kind, frames);
        self.append_text(at, kind, line, frames);
        self.append_text(at, kind, "\n", frames);
    }

    fn ensure_newline(&mut self, at: Stamp, kind: DebugSegmentKind, frames: &mut Vec<DebugFrame>) {
        if matches!(self.last_text, Some((_, false))) {
            self.append_text(at, kind, "\n", frames);
        }
    }

    /// Broadcast `text` as its own frame and append it to the open tail.
    fn append_text(
        &mut self,
        at: Stamp,
        kind: DebugSegmentKind,
        text: &str,
        frames: &mut Vec<DebugFrame>,
    ) {
        if text.is_empty() {
            return;
        }
        let segment = DebugSegment {
            sequence: at.sequence,
            timestamp_ms: at.timestamp_ms,
            payload_sequence: self.payload_sequence,
            kind,
            text: text.to_string(),
        };
        frames.push(segment_append_frame(&self.id, &segment));
        match &mut self.tail {
            Some(tail) if tail.kind == kind && tail.payload_sequence == self.payload_sequence => {
                tail.text.push_str(text);
            }
            _ => {
                self.seal_tail();
                self.tail = Some(segment);
            }
        }
        self.last_text = Some((kind, text.ends_with('\n')));
        if self
            .tail
            .as_ref()
            .is_some_and(|tail| tail.text.len() >= self.limits.text_chunk_bytes)
        {
            self.seal_tail();
        }
    }

    /// Move the open tail into stored frames of at most the text-chunk limit
    /// each (one character at least), then enforce the text budget.
    fn seal_tail(&mut self) {
        let Some(mut tail) = self.tail.take() else {
            return;
        };
        while tail.text.len() > self.limits.text_chunk_bytes {
            let mut cut = self.limits.text_chunk_bytes;
            while !tail.text.is_char_boundary(cut) {
                cut -= 1;
            }
            if cut == 0 {
                cut = tail
                    .text
                    .chars()
                    .next()
                    .map_or(tail.text.len(), char::len_utf8);
            }
            let rest = tail.text.split_off(cut);
            self.push_text(&tail);
            tail.text = rest;
        }
        self.push_text(&tail);
        while self.text_bytes > self.limits.request_text_bytes {
            let Some(entry) = self
                .entries
                .iter()
                .position(Entry::is_text)
                .and_then(|index| self.entries.remove(index))
            else {
                break;
            };
            self.text_bytes -= entry.frame.len();
            if let EntryContent::Text { chars } = entry.content {
                Arc::make_mut(&mut self.request).segments_omitted_chars += chars;
            }
        }
    }

    fn push_text(&mut self, segment: &DebugSegment) {
        let frame = segment_append_frame(&self.id, segment);
        self.text_bytes += frame.len();
        self.entries.push_back(Entry {
            frame,
            content: EntryContent::Text {
                chars: segment.text.chars().count(),
            },
        });
    }

    /// Store and broadcast a timeline event without a payload.
    fn push_timeline_event(
        &mut self,
        at: Stamp,
        kind: String,
        summary: String,
        retained: &mut Retained,
        frames: &mut Vec<DebugFrame>,
    ) {
        let frame = event_append_frame(
            &self.id,
            &DebugTimelineEvent {
                sequence: at.sequence,
                timestamp_ms: at.timestamp_ms,
                kind,
                summary,
                payload_preview: None,
                payload_truncated: false,
                payload_original_chars: None,
                payload_entry_count: None,
                payload_retention_omitted: false,
                images: Vec::new(),
            },
        );
        frames.push(frame.clone());
        self.push_event(frame, None, retained);
    }

    /// Store an event frame, then enforce the request's event and payload
    /// budgets. The open text tail is sealed first, so stored frames keep the
    /// order in which they were broadcast.
    fn push_event(
        &mut self,
        frame: DebugFrame,
        payload: Option<(DebugFrame, Vec<PayloadImage>)>,
        retained: &mut Retained,
    ) {
        self.seal_tail();
        let payload = payload.map(|(omitted_frame, images)| {
            self.payload_bytes += frame.len();
            retained.payload_bytes += frame.len();
            let mut hashes = Vec::with_capacity(images.len());
            for image in &images {
                if hashes.contains(&image.hash) {
                    continue;
                }
                hashes.push(image.hash);
                let payloads = self.image_refs.entry(image.hash).or_insert(0);
                if *payloads == 0 {
                    retained.images.retain(image);
                }
                *payloads += 1;
            }
            RetainedPayload {
                omitted_frame,
                images: hashes,
            }
        });
        self.entries.push_back(Entry {
            frame,
            content: EntryContent::Event { payload },
        });
        self.event_count += 1;
        while self.event_count > self.limits.request_events {
            let Some(entry) = self
                .entries
                .iter()
                .position(Entry::is_event)
                .and_then(|index| self.entries.remove(index))
            else {
                break;
            };
            self.event_count -= 1;
            Arc::make_mut(&mut self.request).events_omitted += 1;
            if let EntryContent::Event {
                payload: Some(payload),
            } = entry.content
            {
                self.release_payload(entry.frame.len(), &payload, retained);
            }
        }
        self.omit_payloads(retained, true, false);
    }

    /// Drop payload bodies, oldest first, while the request is over its own
    /// payload budget or, with `for_hub_budget`, the hub is over its budget.
    /// With `keep_newest`, the newest entry keeps its body.
    fn omit_payloads(&mut self, retained: &mut Retained, keep_newest: bool, for_hub_budget: bool) {
        let candidates = self.entries.len() - usize::from(keep_newest && !self.entries.is_empty());
        for index in 0..candidates {
            let hub_over_budget =
                for_hub_budget && retained.bytes() > self.limits.hub_payload_bytes;
            if self.payload_bytes <= self.limits.request_payload_bytes && !hub_over_budget {
                return;
            }
            let entry = &mut self.entries[index];
            let EntryContent::Event { payload } = &mut entry.content else {
                continue;
            };
            let Some(payload) = payload.take() else {
                continue;
            };
            let frame_len = entry.frame.len();
            entry.frame = payload.omitted_frame.clone();
            Arc::make_mut(&mut self.request).payload_previews_omitted += 1;
            self.release_payload(frame_len, &payload, retained);
        }
    }

    /// Stop counting a payload body of `frame_len` bytes and release the
    /// images only it referenced.
    fn release_payload(
        &mut self,
        frame_len: usize,
        payload: &RetainedPayload,
        retained: &mut Retained,
    ) {
        self.payload_bytes -= frame_len;
        retained.payload_bytes -= frame_len;
        for hash in &payload.images {
            let Some(payloads) = self.image_refs.get_mut(hash) else {
                continue;
            };
            *payloads -= 1;
            if *payloads == 0 {
                self.image_refs.remove(hash);
                retained.images.release(hash);
            }
        }
    }

    /// Release everything the record counts against the hub-wide budget.
    fn release_payloads(&mut self, retained: &mut Retained) {
        retained.payload_bytes -= self.payload_bytes;
        self.payload_bytes = 0;
        for (hash, _) in self.image_refs.drain() {
            retained.images.release(&hash);
        }
    }

    /// Record the terminal status: completed, or failed with `error`.
    fn finish(
        &mut self,
        at: Stamp,
        error: Option<String>,
        retained: &mut Retained,
        frames: &mut Vec<DebugFrame>,
    ) {
        self.active_function_call_id = None;
        let status = match &error {
            Some(message) => {
                self.append_line(
                    at,
                    DebugSegmentKind::Tool,
                    &format!("failed: {message}"),
                    frames,
                );
                DebugRequestStatus::Failed
            }
            None => DebugRequestStatus::Completed,
        };
        let request = Arc::make_mut(&mut self.request);
        request.status = status;
        request.completed_at_ms = Some(at.timestamp_ms);
        if error.is_some() {
            request.error = error.clone();
        }
        let status_frame = DebugFrame::encode(&DebugWsMessage::RequestStatus {
            response_id: self.id.to_string(),
            status,
            completed_at_ms: Some(at.timestamp_ms),
            error: error.clone(),
        });
        self.status_frame = Some(status_frame.clone());
        frames.push(status_frame);
        let (kind, summary) = match error {
            Some(message) => ("failed", message),
            None => ("completed", "completed".to_string()),
        };
        self.push_timeline_event(at, kind.to_string(), summary, retained, frames);
    }
}

fn tool_phase_line(phase: &str, detail: &str) -> Option<String> {
    match phase {
        "provider_tool_detected" => None,
        "client_tool_handoff"
        | "client_tool_result"
        | "provider_tool_running"
        | "provider_tool_completed" => Some(detail.to_string()),
        _ => Some(format!("{phase}: {detail}")),
    }
}

fn short_id(call_id: &str) -> String {
    const LIMIT: usize = 18;
    // The id comes from the upstream and may hold multi-byte characters, so
    // cut it on a character boundary.
    match call_id.char_indices().nth(LIMIT) {
        Some((byte_index, _)) => format!("{}...", &call_id[..byte_index]),
        None => call_id.to_string(),
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| u64::try_from(duration.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

#[cfg(test)]
mod tests;
