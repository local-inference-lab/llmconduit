use super::DebugFrame;
use super::DebugRequestStats;
use super::DebugRequestStatus;
use super::DebugSegment;
use super::DebugSegmentKind;
use super::DebugTimelineEvent;
use super::DebugWsMessage;
use super::EntryContent;
use super::IMAGE_REFERENCE_PREFIX;
use super::Limits;
use super::MonitorEventKind;
use super::MonitorHub;
use super::MonitorState;
use super::PayloadPreview;
use super::REQUEST_EVENT_LIMIT;
use super::REQUEST_RETENTION_MS;
use super::REQUEST_TEXT_BYTE_LIMIT;
use super::SnapshotItem;
use super::payload::ImageHash;
use super::segment_append_frame;
use pretty_assertions::assert_eq;
use serde_json::Value;
use serde_json::json;
use sha2::Digest;
use sha2::Sha256;
use std::collections::HashMap;
use tokio::sync::broadcast;

fn started(model: &str) -> MonitorEventKind {
    MonitorEventKind::RequestStarted {
        model: model.to_string(),
        stats: DebugRequestStats {
            input_items: 1,
            turn_count: 1,
            user_messages: 1,
            input_chars: 5,
            ..DebugRequestStats::default()
        },
    }
}

fn output(text: &str) -> MonitorEventKind {
    MonitorEventKind::OutputTextDelta {
        delta: text.to_string(),
    }
}

fn reasoning(text: &str) -> MonitorEventKind {
    MonitorEventKind::ReasoningTextDelta {
        delta: text.to_string(),
    }
}

fn request_payload(body: &Value) -> MonitorEventKind {
    MonitorEventKind::RequestPayload {
        payload: PayloadPreview::of(body),
        entry_count: 0,
    }
}

fn upstream_request(body: &Value) -> MonitorEventKind {
    MonitorEventKind::UpstreamRequest {
        message_count: 0,
        prompt_chars: 0,
        payload: PayloadPreview::of(body),
    }
}

fn response_item(preview: &str) -> MonitorEventKind {
    MonitorEventKind::ResponseItem {
        event: "response.output_item.done".to_string(),
        summary: "item".to_string(),
        payload_preview: preview.to_string(),
    }
}

fn usage(total: i64) -> MonitorEventKind {
    MonitorEventKind::Usage {
        prompt: total - 40,
        completion: 40,
        total,
        cached: 10,
        reasoning: 7,
    }
}

/// Budgets small enough that a short test history exceeds each of them.
fn small_limits() -> Limits {
    Limits {
        requests: 4,
        retention_ms: 10_000,
        request_events: 6,
        request_text_bytes: 600,
        text_chunk_bytes: 32,
        request_payload_bytes: 2_500,
        hub_payload_bytes: 6_000,
    }
}

fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut encoded = String::new();
    for chunk in bytes.chunks(3) {
        let group = chunk
            .iter()
            .fold(0u32, |group, byte| (group << 8) | u32::from(*byte))
            << (8 * (3 - chunk.len()));
        for index in 0..4 {
            if index <= chunk.len() {
                encoded.push(ALPHABET[((group >> (18 - 6 * index)) & 63) as usize] as char);
            } else {
                encoded.push('=');
            }
        }
    }
    encoded
}

/// Distinct image bytes for `seed`, their data URI, and their hash.
fn image(seed: u8) -> (Vec<u8>, String, ImageHash) {
    let bytes = [b"\x89PNG\r\n\x1a\n".as_slice(), &[seed; 40]].concat();
    let uri = format!("data:image/png;base64,{}", base64(&bytes));
    let hash = Sha256::digest(&bytes).into();
    (bytes, uri, hash)
}

fn drain(receiver: &mut broadcast::Receiver<DebugFrame>) -> Vec<DebugFrame> {
    let mut frames = Vec::new();
    while let Ok(frame) = receiver.try_recv() {
        frames.push(frame);
    }
    frames
}

fn snapshot_frames(hub: &MonitorHub) -> Vec<DebugFrame> {
    hub.attach().expect("hub is enabled").0
}

fn state_frames(state: &MonitorState) -> Vec<DebugFrame> {
    state
        .snapshot_items()
        .into_iter()
        .map(SnapshotItem::into_frame)
        .collect()
}

fn segments(frames: &[DebugFrame]) -> Vec<DebugSegment> {
    frames
        .iter()
        .filter_map(|frame| match frame.decode() {
            DebugWsMessage::SegmentAppend { segment, .. } => Some(segment),
            _ => None,
        })
        .collect()
}

fn events(frames: &[DebugFrame]) -> Vec<DebugTimelineEvent> {
    frames
        .iter()
        .filter_map(|frame| match frame.decode() {
            DebugWsMessage::EventAppend { event, .. } => Some(event),
            _ => None,
        })
        .collect()
}

fn removals(frames: &[DebugFrame]) -> Vec<(String, String)> {
    frames
        .iter()
        .filter_map(|frame| match frame.decode() {
            DebugWsMessage::RequestRemove {
                response_id,
                reason,
            } => Some((response_id, reason)),
            _ => None,
        })
        .collect()
}

fn retained_ids(state: &MonitorState) -> Vec<&str> {
    state.order.iter().map(|id| &**id).collect()
}

/// Recount every running counter from the stored entries and compare.
fn assert_counters_consistent(state: &MonitorState) {
    let limits = state.limits;
    assert_eq!(state.order.len(), state.records.len());
    assert!(state.records.len() <= limits.requests);
    let mut hub_payload_bytes = 0;
    let mut hub_payload_bodies = 0;
    let mut requests_per_image: HashMap<ImageHash, usize> = HashMap::new();
    for id in &state.order {
        let record = state.records.get(id).expect("ordered id has a record");
        let mut event_count = 0;
        let mut text_bytes = 0;
        let mut payload_bytes = 0;
        let mut payload_bodies = 0;
        let mut image_refs: HashMap<ImageHash, usize> = HashMap::new();
        for entry in &record.entries {
            match &entry.content {
                EntryContent::Text { chars } => {
                    text_bytes += entry.frame.len();
                    let DebugWsMessage::SegmentAppend { segment, .. } = entry.frame.decode() else {
                        panic!("text entry holds a segment frame");
                    };
                    assert_eq!(*chars, segment.text.chars().count());
                }
                EntryContent::Event { payload } => {
                    event_count += 1;
                    let DebugWsMessage::EventAppend { event, .. } = entry.frame.decode() else {
                        panic!("event entry holds an event frame");
                    };
                    match payload {
                        Some(payload) => {
                            assert!(event.payload_preview.is_some());
                            payload_bytes += entry.frame.len();
                            payload_bodies += 1;
                            for hash in &payload.images {
                                *image_refs.entry(*hash).or_default() += 1;
                            }
                        }
                        None => assert!(event.payload_preview.is_none()),
                    }
                }
            }
        }
        assert_eq!(record.event_count, event_count, "{id}: event count");
        assert_eq!(record.text_bytes, text_bytes, "{id}: text bytes");
        assert_eq!(record.payload_bytes, payload_bytes, "{id}: payload bytes");
        assert_eq!(record.image_refs, image_refs, "{id}: image references");
        assert!(event_count <= limits.request_events, "{id}: event budget");
        assert!(text_bytes <= limits.request_text_bytes, "{id}: text budget");
        assert!(
            payload_bytes <= limits.request_payload_bytes || payload_bodies == 1,
            "{id}: payload budget"
        );
        if let Some(tail) = &record.tail {
            assert!(tail.text.len() < limits.text_chunk_bytes, "{id}: open tail");
        }
        hub_payload_bytes += payload_bytes;
        hub_payload_bodies += payload_bodies;
        for hash in image_refs.keys() {
            *requests_per_image.entry(*hash).or_default() += 1;
        }
    }
    assert_eq!(state.retained.payload_bytes, hub_payload_bytes);
    let stored: HashMap<ImageHash, usize> = state
        .retained
        .images
        .images
        .iter()
        .map(|(hash, image)| (*hash, image.requests))
        .collect();
    assert_eq!(stored, requests_per_image, "image reference counts");
    let image_bytes: usize = state
        .retained
        .images
        .images
        .values()
        .map(|image| image.bytes.len())
        .sum();
    assert_eq!(state.retained.images.bytes, image_bytes);
    assert!(
        state.retained.bytes() <= limits.hub_payload_bytes || hub_payload_bodies <= 1,
        "hub payload budget"
    );
}

#[test]
fn disabled_hub_does_nothing() {
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;
    let hub = MonitorHub::disabled();
    assert!(!hub.is_enabled());
    let mut receiver = hub.subscribe();
    let invoked = AtomicBool::new(false);
    hub.emit_with("resp_1", || {
        invoked.store(true, Ordering::SeqCst);
        started("model-a")
    });
    hub.emit("resp_1", output("text"));
    assert!(
        !invoked.load(Ordering::SeqCst),
        "a disabled hub must not build the event"
    );
    assert!(hub.attach().is_none());
    assert!(hub.snapshot().messages.is_empty());
    assert!(hub.image(&"0".repeat(64)).is_none());
    assert!(matches!(
        receiver.try_recv(),
        Err(broadcast::error::TryRecvError::Closed)
    ));
}

#[test]
fn enabled_hub_builds_the_event_and_reaches_subscriber_and_snapshot() {
    let hub = MonitorHub::new(8);
    let mut receiver = hub.subscribe();
    let mut invoked = false;
    hub.emit_with("resp_1", || {
        invoked = true;
        started("model-a")
    });
    assert!(invoked);
    let is_upsert = |message: &DebugWsMessage| {
        matches!(
            message,
            DebugWsMessage::RequestUpsert { request }
                if request.response_id == "resp_1" && request.model == "model-a"
        )
    };
    assert!(
        drain(&mut receiver)
            .iter()
            .any(|frame| is_upsert(&frame.decode()))
    );
    assert!(hub.snapshot().messages.iter().any(is_upsert));
}

#[test]
fn snapshot_is_framed_by_hello_and_snapshot_done() {
    let hub = MonitorHub::new(8);
    hub.emit("resp_1", started("model-a"));
    hub.emit("resp_1", output("hello"));
    hub.emit("resp_1", MonitorEventKind::Completed);

    let messages = hub.snapshot().messages;
    assert!(matches!(
        messages.first(),
        Some(DebugWsMessage::Hello {
            protocol_version: 3,
            history_limit: 8,
            history_retention_ms: REQUEST_RETENTION_MS,
        })
    ));
    assert!(matches!(
        messages.last(),
        Some(DebugWsMessage::SnapshotDone)
    ));
    assert!(messages.iter().any(|message| matches!(
        message,
        DebugWsMessage::RequestUpsert { request }
            if request.response_id == "resp_1"
                && request.status == DebugRequestStatus::Completed
                && request.completed_at_ms.is_some()
    )));
    assert!(messages.iter().any(|message| matches!(
        message,
        DebugWsMessage::SegmentAppend { response_id, segment }
            if response_id == "resp_1"
                && segment.kind == DebugSegmentKind::Output
                && segment.text == "hello"
    )));
    assert!(messages.iter().any(|message| matches!(
        message,
        DebugWsMessage::RequestStatus {
            status: DebugRequestStatus::Completed,
            error: None,
            ..
        }
    )));
}

#[test]
fn frames_built_from_borrowed_parts_decode_as_their_message() {
    let hub = MonitorHub::new(8);
    let mut receiver = hub.subscribe();
    hub.emit("resp_1", started("model-a"));
    hub.emit("resp_1", output("text"));
    hub.emit("resp_1", request_payload(&json!({ "input": [] })));
    let live: Vec<_> = drain(&mut receiver)
        .iter()
        .map(|frame| serde_json::to_value(frame.decode()).expect("message serializes"))
        .collect();
    let types: Vec<_> = live
        .iter()
        .map(|message| message["type"].as_str().expect("type tag"))
        .collect();
    assert_eq!(
        types,
        [
            "request_upsert",
            "event_append",
            "segment_append",
            "event_append"
        ]
    );
    // The typed message serializes back to the frame's own JSON.
    for frame in snapshot_frames(&hub) {
        let reencoded = serde_json::to_string(&frame.decode()).expect("message serializes");
        assert_eq!(reencoded, frame.as_str());
    }
}

#[test]
fn usage_reaches_live_subscribers_and_the_snapshot_keeps_the_latest() {
    let hub = MonitorHub::new(8);
    let mut receiver = hub.subscribe();
    hub.emit("resp_u", started("model-a"));
    hub.emit("resp_u", usage(100));
    hub.emit("resp_u", usage(140));

    let live_totals: Vec<_> = drain(&mut receiver)
        .iter()
        .filter_map(|frame| match frame.decode() {
            DebugWsMessage::Usage { total, .. } => Some(total),
            _ => None,
        })
        .collect();
    assert_eq!(live_totals, [100, 140]);

    let messages = hub.snapshot().messages;
    let replayed: Vec<_> = messages
        .iter()
        .filter_map(|message| match message {
            DebugWsMessage::Usage {
                response_id,
                prompt,
                completion,
                total,
                cached,
                reasoning,
            } => Some((
                response_id.as_str(),
                *prompt,
                *completion,
                *total,
                *cached,
                *reasoning,
            )),
            _ => None,
        })
        .collect();
    assert_eq!(replayed, [("resp_u", 100, 40, 140, 10, 7)]);
    assert!(messages.iter().any(|message| matches!(
        message,
        DebugWsMessage::RequestUpsert { request }
            if request.usage.is_some_and(|usage| usage.total == 140)
    )));
}

#[test]
fn streamed_text_is_stored_as_sent() {
    let hub = MonitorHub::new(8);
    let mut receiver = hub.subscribe();
    let text = "first\\nsecond \\ see https://signed.example/i.png?sig=TOKEN \
                and data:image/png;base64,QUJD";
    hub.emit("resp_1", started("model-a"));
    hub.emit("resp_1", output(text));
    hub.emit("resp_1", output("\\"));
    hub.emit("resp_1", output("n"));
    hub.emit(
        "resp_1",
        MonitorEventKind::ToolPhase {
            phase: "provider_tool_running".to_string(),
            detail: "fetched https://example.com/a".to_string(),
        },
    );

    let expected_output = format!("{text}\\n");
    let live = drain(&mut receiver);
    for frames in [live, snapshot_frames(&hub)] {
        let segments = segments(&frames);
        let stored_output: String = segments
            .iter()
            .filter(|segment| segment.kind == DebugSegmentKind::Output)
            .map(|segment| segment.text.as_str())
            .collect();
        assert_eq!(stored_output, expected_output);
        let tool: String = segments
            .iter()
            .filter(|segment| segment.kind == DebugSegmentKind::Tool)
            .map(|segment| segment.text.as_str())
            .collect();
        assert_eq!(tool, "\nfetched https://example.com/a\n");
    }
}

#[test]
fn text_of_another_kind_and_tool_arguments_start_on_their_own_line() {
    let hub = MonitorHub::new(8);
    hub.emit("resp_1", started("model-a"));
    hub.emit("resp_1", reasoning("thinking"));
    hub.emit("resp_1", output("answer"));
    for delta in ["{\"q\":", "1}"] {
        hub.emit(
            "resp_1",
            MonitorEventKind::FunctionCallArgumentsDelta {
                call_id: "café_☕_überlang_call_id_9876543210".to_string(),
                delta: delta.to_string(),
            },
        );
    }
    hub.emit(
        "resp_1",
        MonitorEventKind::RefusalDelta {
            delta: "no".to_string(),
        },
    );
    hub.emit(
        "resp_1",
        MonitorEventKind::Failed {
            message: "boom".to_string(),
        },
    );

    let messages = hub.snapshot().messages;
    let runs: Vec<_> = messages
        .iter()
        .filter_map(|message| match message {
            DebugWsMessage::SegmentAppend { segment, .. } => {
                Some((segment.kind, segment.text.as_str()))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        runs,
        [
            (DebugSegmentKind::Reasoning, "thinking"),
            (DebugSegmentKind::Output, "\nanswer"),
            (
                DebugSegmentKind::Tool,
                "\ntool arguments café_☕_überlang_ca...:\n{\"q\":1}"
            ),
            (DebugSegmentKind::Output, "\nno"),
            (DebugSegmentKind::Tool, "\nfailed: boom\n"),
        ]
    );
    assert!(messages.iter().any(|message| matches!(
        message,
        DebugWsMessage::RequestStatus { status: DebugRequestStatus::Failed, error: Some(error), .. }
            if error == "boom"
    )));
    assert!(messages.iter().any(|message| matches!(
        message,
        DebugWsMessage::RequestUpsert { request }
            if request.status == DebugRequestStatus::Failed
                && request.error.as_deref() == Some("boom")
    )));
}

#[test]
fn short_id_cuts_on_a_character_boundary() {
    let multibyte = "café_☕_tool_call_überlang_id_0123456789";
    let expected: String = multibyte.chars().take(18).collect();
    assert_eq!(super::short_id(multibyte), format!("{expected}..."));
    assert_eq!(super::short_id("call_123"), "call_123");
    let exactly_18 = "é".repeat(18);
    assert_eq!(super::short_id(&exactly_18), exactly_18);
}

#[test]
fn adjacent_deltas_of_one_kind_are_coalesced_and_sealed_at_the_chunk_limit() {
    let mut state = MonitorState::new(small_limits());
    let mut live = Vec::new();
    state.apply("resp_1", 1, started("model-a"), &mut live);
    for _ in 0..10 {
        state.apply("resp_1", 2, output("aaaaaaaa"), &mut live);
    }
    state.apply("resp_1", 3, reasoning("bbbb"), &mut live);

    // Ten 8-byte deltas: each reaches a live subscriber as its own frame.
    let live_output: Vec<_> = segments(&live)
        .into_iter()
        .filter(|segment| segment.kind == DebugSegmentKind::Output)
        .map(|segment| segment.text)
        .collect();
    assert_eq!(live_output, vec!["aaaaaaaa"; 10]);

    // The record keeps them as 32-byte chunks plus the remainder, which the
    // reasoning delta sealed, and the open reasoning tail.
    let stored: Vec<_> = segments(&state_frames(&state))
        .into_iter()
        .map(|segment| (segment.kind, segment.text))
        .collect();
    assert_eq!(
        stored,
        [
            (DebugSegmentKind::Output, "a".repeat(32)),
            (DebugSegmentKind::Output, "a".repeat(32)),
            (DebugSegmentKind::Output, "a".repeat(16)),
            (DebugSegmentKind::Reasoning, "\nbbbb".to_string()),
        ]
    );
    let record = state.records.get("resp_1").expect("record");
    assert_eq!(
        record.tail.as_ref().map(|tail| tail.text.as_str()),
        Some("\nbbbb")
    );
    assert_counters_consistent(&state);
}

#[test]
fn one_large_delta_is_split_into_chunks_on_character_boundaries() {
    let mut state = MonitorState::new(Limits {
        request_text_bytes: 10_000,
        ..small_limits()
    });
    let mut live = Vec::new();
    state.apply("resp_1", 1, started("model-a"), &mut live);
    // 3-byte characters do not divide the 32-byte chunk limit.
    let text = "€".repeat(50);
    state.apply("resp_1", 2, output(&text), &mut live);

    let stored = segments(&state_frames(&state));
    assert!(stored.len() > 1);
    assert!(stored.iter().all(|segment| segment.text.len() <= 32));
    let joined: String = stored.iter().map(|segment| segment.text.as_str()).collect();
    assert_eq!(joined, text);
    assert_counters_consistent(&state);
}

#[test]
fn snapshot_replays_the_frames_a_live_subscriber_saw() {
    let hub = MonitorHub::new(8);
    let mut receiver = hub.subscribe();
    let (_, image_uri, _) = image(1);

    hub.emit("resp_a", started("model-a"));
    hub.emit(
        "resp_a",
        request_payload(&json!({ "input": [{ "image_url": image_uri }] })),
    );
    hub.emit("resp_b", started("model-b"));
    hub.emit("resp_a", upstream_request(&json!({ "messages": [] })));
    for delta in ["think", "ing ", "hard"] {
        hub.emit("resp_a", reasoning(delta));
        hub.emit("resp_b", output("interleaved "));
    }
    hub.emit("resp_a", usage(100));
    for delta in ["an", "swer"] {
        hub.emit("resp_a", output(delta));
    }
    hub.emit("resp_a", response_item("{\"type\":\"message\"}"));
    hub.emit("resp_a", output(" more"));
    for delta in ["{\"q\"", ":1}"] {
        hub.emit(
            "resp_a",
            MonitorEventKind::FunctionCallArgumentsDelta {
                call_id: "call_1".to_string(),
                delta: delta.to_string(),
            },
        );
    }
    hub.emit(
        "resp_a",
        MonitorEventKind::ToolPhase {
            phase: "client_tool_handoff".to_string(),
            detail: "handing off".to_string(),
        },
    );
    hub.emit("resp_a", upstream_request(&json!({ "messages": [1] })));
    hub.emit("resp_a", output("second round"));
    hub.emit("resp_a", usage(180));
    hub.emit(
        "resp_a",
        MonitorEventKind::FinalResponse {
            status: "completed".to_string(),
            payload: PayloadPreview::of(&json!({ "output": [] })),
            entry_count: 0,
        },
    );
    hub.emit("resp_a", MonitorEventKind::Completed);
    hub.emit(
        "resp_b",
        MonitorEventKind::Failed {
            message: "upstream closed".to_string(),
        },
    );
    hub.emit("resp_c", started("model-c"));
    hub.emit("resp_c", output("still streaming"));

    let live = drain(&mut receiver);
    let snapshot = snapshot_frames(&hub);
    assert!(matches!(snapshot[0].decode(), DebugWsMessage::Hello { .. }));
    assert!(matches!(
        snapshot[snapshot.len() - 1].decode(),
        DebugWsMessage::SnapshotDone
    ));

    for response_id in ["resp_a", "resp_b", "resp_c"] {
        let live = RequestFrames::of(&live, response_id);
        let replayed = RequestFrames::of(&snapshot, response_id);
        // Events and text, in order: the stored frames are the live frames,
        // with each run of adjacent text deltas joined into one frame.
        assert_eq!(
            replayed.timeline,
            coalesce_text(response_id, &live.timeline),
            "{response_id}: timeline"
        );
        assert_eq!(
            replayed.usage.last(),
            live.usage.last(),
            "{response_id}: usage"
        );
        assert!(replayed.usage.len() <= 1);
        assert_eq!(replayed.status, live.status, "{response_id}: status");
        assert_eq!(replayed.upserts.len(), 1);
    }
    let timeline = RequestFrames::of(&snapshot, "resp_a").timeline;
    assert!(
        timeline.len() < RequestFrames::of(&live, "resp_a").timeline.len(),
        "the snapshot holds fewer, coalesced text frames"
    );
}

/// The frames of one request, as serialized text.
struct RequestFrames {
    upserts: Vec<String>,
    /// `event_append` and `segment_append` frames in order.
    timeline: Vec<String>,
    usage: Vec<String>,
    status: Vec<String>,
}

impl RequestFrames {
    fn of(frames: &[DebugFrame], wanted: &str) -> Self {
        let mut request = RequestFrames {
            upserts: Vec::new(),
            timeline: Vec::new(),
            usage: Vec::new(),
            status: Vec::new(),
        };
        for frame in frames {
            let text = frame.as_str().to_string();
            match frame.decode() {
                DebugWsMessage::RequestUpsert { request: upsert }
                    if upsert.response_id == wanted =>
                {
                    request.upserts.push(text);
                }
                DebugWsMessage::SegmentAppend { response_id, .. }
                | DebugWsMessage::EventAppend { response_id, .. }
                    if response_id == wanted =>
                {
                    request.timeline.push(text);
                }
                DebugWsMessage::Usage { response_id, .. } if response_id == wanted => {
                    request.usage.push(text);
                }
                DebugWsMessage::RequestStatus { response_id, .. } if response_id == wanted => {
                    request.status.push(text);
                }
                _ => {}
            }
        }
        request
    }
}

/// Join each run of adjacent text frames of one kind and round into the frame
/// the hub stores for it: the first delta's sequence and time, all the text.
fn coalesce_text(response_id: &str, timeline: &[String]) -> Vec<String> {
    let mut coalesced = Vec::new();
    let mut run: Option<DebugSegment> = None;
    let flush = |run: &mut Option<DebugSegment>, coalesced: &mut Vec<String>| {
        if let Some(segment) = run.take() {
            coalesced.push(
                segment_append_frame(response_id, &segment)
                    .as_str()
                    .to_string(),
            );
        }
    };
    for text in timeline {
        match serde_json::from_str(text).expect("frame decodes") {
            DebugWsMessage::SegmentAppend { segment, .. } => match &mut run {
                Some(open)
                    if open.kind == segment.kind
                        && open.payload_sequence == segment.payload_sequence =>
                {
                    open.text.push_str(&segment.text);
                }
                _ => {
                    flush(&mut run, &mut coalesced);
                    run = Some(segment);
                }
            },
            _ => {
                flush(&mut run, &mut coalesced);
                coalesced.push(text.clone());
            }
        }
    }
    flush(&mut run, &mut coalesced);
    coalesced
}

#[test]
fn payload_events_separate_the_text_of_two_rounds() {
    let hub = MonitorHub::new(8);
    hub.emit("resp_1", started("model-a"));
    hub.emit("resp_1", request_payload(&json!({ "input": [] })));
    hub.emit("resp_1", output("before"));
    hub.emit("resp_1", upstream_request(&json!({ "messages": [] })));
    hub.emit("resp_1", upstream_request(&json!({ "messages": [] })));
    hub.emit("resp_1", output("after"));

    let frames = snapshot_frames(&hub);
    let order: Vec<_> = frames
        .iter()
        .filter_map(|frame| match frame.decode() {
            DebugWsMessage::EventAppend { event, .. } if event.kind != "request_started" => {
                Some(event.summary)
            }
            DebugWsMessage::SegmentAppend { segment, .. } => Some(segment.text),
            _ => None,
        })
        .collect();
    assert_eq!(
        order,
        [
            "Responses request",
            "before",
            "round=1 messages=0 prompt_chars=0",
            "round=2 messages=0 prompt_chars=0",
            "after"
        ]
    );

    let events = events(&frames);
    let sequence_of = |summary: &str| {
        events
            .iter()
            .find(|event| event.summary == summary)
            .expect("event")
            .sequence
    };
    let segments = segments(&frames);
    assert_eq!(
        segments[0].payload_sequence,
        sequence_of("Responses request")
    );
    assert_eq!(
        segments[1].payload_sequence,
        sequence_of("round=2 messages=0 prompt_chars=0")
    );
}

#[test]
fn text_and_event_budgets_drop_the_oldest_and_report_the_loss() {
    let hub = MonitorHub::new(8);
    hub.emit("resp_loss", started("model-a"));
    hub.emit(
        "resp_loss",
        output(&"x".repeat(REQUEST_TEXT_BYTE_LIMIT + 37)),
    );
    for index in 0..=REQUEST_EVENT_LIMIT {
        hub.emit(
            "resp_loss",
            MonitorEventKind::ToolPhase {
                phase: "provider_tool_detected".to_string(),
                detail: format!("event {index}"),
            },
        );
    }

    let frames = snapshot_frames(&hub);
    let request = frames
        .iter()
        .find_map(|frame| match frame.decode() {
            DebugWsMessage::RequestUpsert { request } => Some(request),
            _ => None,
        })
        .expect("retained request");
    let retained_chars: usize = segments(&frames)
        .iter()
        .map(|segment| segment.text.len())
        .sum();
    assert!(request.segments_omitted_chars >= 37);
    assert_eq!(
        request.segments_omitted_chars + retained_chars,
        REQUEST_TEXT_BYTE_LIMIT + 37
    );
    // `request_started` plus the tool phases is two events over the limit.
    assert_eq!(request.events_omitted, 2);
    let events = events(&frames);
    assert_eq!(events.len(), REQUEST_EVENT_LIMIT);
    assert_eq!(
        events.last().map(|event| event.summary.as_str()),
        Some(format!("event {REQUEST_EVENT_LIMIT}").as_str())
    );
    let state = hub.shared.as_ref().expect("enabled").lock();
    assert_counters_consistent(&state);
}

#[test]
fn request_payload_budget_drops_the_oldest_bodies_and_keeps_the_newest() {
    let mut state = MonitorState::new(small_limits());
    let mut live = Vec::new();
    state.apply("resp_1", 1, started("model-a"), &mut live);
    for index in 0..4 {
        let body = json!({ "round": index, "text": "p".repeat(900) });
        state.apply("resp_1", 2, upstream_request(&body), &mut live);
        assert_counters_consistent(&state);
    }

    // Live subscribers saw every body.
    assert_eq!(
        events(&live)
            .iter()
            .filter(|event| event.payload_preview.is_some())
            .count(),
        4
    );
    let stored: Vec<_> = events(&state_frames(&state))
        .into_iter()
        .filter(|event| event.kind == "upstream_request")
        .collect();
    let bodies: Vec<_> = stored
        .iter()
        .map(|event| event.payload_preview.is_some())
        .collect();
    assert_eq!(bodies, [false, false, true, true]);
    let omitted = &stored[0];
    assert!(omitted.payload_retention_omitted);
    assert_eq!(omitted.summary, "round=1 messages=0 prompt_chars=0");
    assert!(
        omitted
            .payload_original_chars
            .is_some_and(|chars| chars > 900)
    );
    assert!(!stored[3].payload_retention_omitted);
    let record = state.records.get("resp_1").expect("record");
    assert_eq!(record.request.payload_previews_omitted, 2);

    // A single body over the whole budget is still kept while it is newest.
    let giant = json!({ "text": "g".repeat(4_000) });
    state.apply("resp_1", 3, upstream_request(&giant), &mut live);
    assert_counters_consistent(&state);
    let stored = events(&state_frames(&state));
    assert_eq!(
        stored
            .iter()
            .filter(|event| event.payload_preview.is_some())
            .count(),
        1
    );
    assert!(
        stored
            .last()
            .and_then(|event| event.payload_preview.as_deref())
            .is_some_and(|preview| preview.contains(&"g".repeat(4_000)))
    );
}

#[test]
fn hub_payload_budget_drops_bodies_of_the_oldest_requests_first() {
    // Each body's frame is between a quarter and a third of the hub budget,
    // so three bodies fit and a fourth does not.
    let mut state = MonitorState::new(Limits {
        request_payload_bytes: 10_000,
        hub_payload_bytes: 6_000,
        ..small_limits()
    });
    let mut live = Vec::new();
    for id in ["resp_old", "resp_mid", "resp_new"] {
        state.apply(id, 1, started("model-a"), &mut live);
        for round in 0..2 {
            let body = json!({ "id": id, "round": round, "text": "p".repeat(1_300) });
            state.apply(id, 2, upstream_request(&body), &mut live);
            assert_counters_consistent(&state);
        }
    }

    let bodies = |id: &str| {
        let record = state.records.get(id).expect("record");
        record
            .entries
            .iter()
            .filter(|entry| matches!(entry.content, EntryContent::Event { payload: Some(_) }))
            .count()
    };
    assert_eq!(
        (bodies("resp_old"), bodies("resp_mid"), bodies("resp_new")),
        (0, 1, 2)
    );
    assert_eq!(
        state.records["resp_old"].request.payload_previews_omitted,
        2
    );
    assert_eq!(
        state.records["resp_mid"].request.payload_previews_omitted,
        1
    );
    assert!(state.retained.bytes() <= state.limits.hub_payload_bytes);
}

#[test]
fn capacity_removes_the_oldest_finished_request_before_any_running_one() {
    let mut state = MonitorState::new(small_limits());
    let mut live = Vec::new();
    for id in ["resp_1", "resp_2", "resp_3", "resp_4"] {
        state.apply(id, 1, started("model-a"), &mut live);
    }
    state.apply("resp_3", 2, MonitorEventKind::Completed, &mut live);
    state.apply("resp_2", 3, MonitorEventKind::Completed, &mut live);
    live.clear();

    // The oldest finished request goes, not the oldest request.
    state.apply("resp_5", 4, started("model-a"), &mut live);
    assert_eq!(
        removals(&live),
        [("resp_2".to_string(), "capacity".to_string())]
    );
    live.clear();
    state.apply("resp_6", 5, started("model-a"), &mut live);
    assert_eq!(
        removals(&live),
        [("resp_3".to_string(), "capacity".to_string())]
    );
    assert_eq!(
        retained_ids(&state),
        ["resp_1", "resp_4", "resp_5", "resp_6"]
    );

    // Only running requests remain: the oldest of them goes.
    live.clear();
    state.apply("resp_7", 6, started("model-a"), &mut live);
    assert_eq!(
        removals(&live),
        [("resp_1".to_string(), "capacity".to_string())]
    );
    assert_counters_consistent(&state);
}

#[test]
fn a_request_removed_while_running_is_not_recreated_by_its_later_events() {
    let mut state = MonitorState::new(Limits {
        requests: 1,
        ..small_limits()
    });
    let mut live = Vec::new();
    state.apply("resp_old", 1, started("model-a"), &mut live);
    state.apply("resp_new", 2, started("model-b"), &mut live);
    assert_eq!(
        removals(&live),
        [("resp_old".to_string(), "capacity".to_string())]
    );

    live.clear();
    state.apply("resp_old", 3, output("late text"), &mut live);
    state.apply(
        "resp_old",
        3,
        upstream_request(&json!({ "messages": [] })),
        &mut live,
    );
    state.apply("resp_old", 3, usage(100), &mut live);
    state.apply("resp_old", 4, MonitorEventKind::Completed, &mut live);
    assert!(live.is_empty(), "events of the removed request are dropped");
    assert_eq!(retained_ids(&state), ["resp_new"]);
    assert!(state.removed_running.is_empty());

    // An event for an id the hub never saw start still opens a record.
    state.apply("resp_unstarted", 5, output("text"), &mut live);
    assert_eq!(retained_ids(&state), ["resp_unstarted"]);
    assert!(matches!(
        live[0].decode(),
        DebugWsMessage::RequestRemove { response_id, .. } if response_id == "resp_new"
    ));
    assert!(matches!(
        live[1].decode(),
        DebugWsMessage::RequestUpsert { request }
            if request.response_id == "resp_unstarted" && request.model.is_empty()
    ));
}

#[test]
fn restarting_a_response_id_replaces_its_record() {
    let mut state = MonitorState::new(small_limits());
    let mut live = Vec::new();
    state.apply("resp_1", 1, started("model-a"), &mut live);
    state.apply("resp_1", 2, output("first"), &mut live);
    live.clear();
    state.apply("resp_1", 3, started("model-b"), &mut live);
    assert_eq!(
        removals(&live),
        [("resp_1".to_string(), "replaced".to_string())]
    );
    assert!(segments(&state_frames(&state)).is_empty());
    state.apply("resp_1", 4, output("second"), &mut live);
    assert_eq!(segments(&state_frames(&state))[0].text, "second");
    assert_counters_consistent(&state);
}

#[test]
fn requests_expire_after_the_retention_window_and_removals_are_announced() {
    let mut state = MonitorState::new(small_limits());
    let retention = state.limits.retention_ms;
    let mut live = Vec::new();
    state.apply("resp_old", 1_000, started("model-a"), &mut live);
    state.apply(
        "resp_recent",
        1_000 + retention,
        started("model-b"),
        &mut live,
    );
    live.clear();

    state.expire(1_002 + retention, true, &mut live);
    assert_eq!(
        removals(&live),
        [("resp_old".to_string(), "expired".to_string())]
    );
    assert_eq!(retained_ids(&state), ["resp_recent"]);

    // Emit-driven scans are rate limited; a snapshot scan is not.
    live.clear();
    let later = 1_003 + 2 * retention;
    state.next_expiry_scan_ms = later + 1;
    state.expire(later, false, &mut live);
    assert!(live.is_empty());
    state.expire(later, true, &mut live);
    assert_eq!(
        removals(&live),
        [("resp_recent".to_string(), "expired".to_string())]
    );
}

#[test]
fn expiry_found_by_a_snapshot_is_announced_to_live_subscribers() {
    let hub = MonitorHub::new(8);
    let mut receiver = hub.subscribe();
    {
        let mut state = hub.shared.as_ref().expect("enabled").lock();
        let mut frames = Vec::new();
        // A request whose only event is at the epoch is long expired.
        state.apply("resp_ancient", 0, started("model-a"), &mut frames);
    }
    let snapshot = snapshot_frames(&hub);
    assert_eq!(snapshot.len(), 2, "only hello and snapshot_done remain");
    assert_eq!(
        removals(&drain(&mut receiver)),
        [("resp_ancient".to_string(), "expired".to_string())]
    );
}

#[test]
fn an_image_is_stored_once_and_released_with_its_last_reference() {
    let hub = MonitorHub::new(2);
    let (bytes, uri, hash) = image(7);
    let hash_hex = hex::encode(hash);
    let body = json!({ "input": [{ "type": "input_image", "image_url": uri }] });

    hub.emit("resp_1", started("model-a"));
    hub.emit("resp_1", request_payload(&body));
    // The same image again: in a second payload of the request, and in
    // another request.
    hub.emit("resp_1", upstream_request(&body));
    hub.emit("resp_2", started("model-a"));
    hub.emit("resp_2", request_payload(&body));
    hub.emit("resp_1", MonitorEventKind::Completed);

    let stored = hub.image(&hash_hex).expect("image is stored");
    assert_eq!(stored.mime_type, "image/png");
    assert_eq!(&stored.bytes[..], bytes.as_slice());
    {
        let state = hub.shared.as_ref().expect("enabled").lock();
        assert_eq!(state.retained.images.images.len(), 1);
        assert_eq!(state.retained.images.bytes, bytes.len());
        assert_eq!(state.retained.images.images[&hash].requests, 2);
        assert_eq!(state.records["resp_1"].image_refs[&hash], 2);
        assert_counters_consistent(&state);
    }

    // Every payload event refers to the image by hash, in text and metadata.
    let frames = snapshot_frames(&hub);
    let payload_events: Vec<_> = events(&frames)
        .into_iter()
        .filter(|event| event.payload_preview.is_some())
        .collect();
    assert_eq!(payload_events.len(), 3);
    for event in &payload_events {
        let preview = event.payload_preview.as_deref().expect("preview");
        assert!(preview.contains(&format!("{IMAGE_REFERENCE_PREFIX}{hash_hex}")));
        assert!(!preview.contains("base64"));
        assert_eq!(event.images.len(), 1);
        assert_eq!(event.images[0].hash, hash_hex);
        assert_eq!(event.images[0].size_bytes, bytes.len());
        assert_eq!(event.images[0].path, "$.input[0].image_url");
    }

    // Evicting one of the two requests keeps the image; evicting both drops it.
    hub.emit("resp_3", started("model-a"));
    assert!(hub.image(&hash_hex).is_some());
    hub.emit("resp_2", MonitorEventKind::Completed);
    hub.emit("resp_4", started("model-a"));
    assert!(hub.image(&hash_hex).is_none());
    let state = hub.shared.as_ref().expect("enabled").lock();
    assert_eq!(retained_ids(&state), ["resp_3", "resp_4"]);
    assert_eq!(state.retained.images.bytes, 0);
    assert_counters_consistent(&state);
}

#[test]
fn an_image_is_released_when_the_bodies_that_reference_it_are_dropped() {
    let mut state = MonitorState::new(small_limits());
    let mut live = Vec::new();
    let (_, uri, hash) = image(3);
    state.apply("resp_1", 1, started("model-a"), &mut live);
    state.apply(
        "resp_1",
        2,
        request_payload(&json!({ "image": uri })),
        &mut live,
    );
    assert!(state.retained.images.get(&hash).is_some());

    for round in 0..4 {
        let body = json!({ "round": round, "text": "p".repeat(900) });
        state.apply("resp_1", 3, upstream_request(&body), &mut live);
        assert_counters_consistent(&state);
    }
    assert!(state.retained.images.get(&hash).is_none());
    let omitted = &events(&state_frames(&state))[1];
    assert_eq!(omitted.kind, "request_payload");
    assert!(omitted.payload_retention_omitted);
    assert!(omitted.images.is_empty());
}

#[test]
fn image_lookup_rejects_unknown_and_malformed_hashes() {
    let hub = MonitorHub::new(2);
    let (_, uri, hash) = image(1);
    hub.emit("resp_1", request_payload(&json!({ "image": uri })));
    assert!(hub.image(&hex::encode(hash)).is_some());
    assert!(hub.image(&"0".repeat(64)).is_none());
    assert!(hub.image("abc").is_none());
    assert!(hub.image(&"z".repeat(64)).is_none());
    assert!(hub.image("").is_none());
}

#[test]
fn counters_match_a_recount_across_inserts_and_evictions() {
    let mut state = MonitorState::new(small_limits());
    let images: Vec<String> = (0..4).map(|seed| image(seed).1).collect();
    // Deterministic pseudo-random sequence.
    let mut seed = 0x2545_f491_4f6c_dd1d_u64;
    let mut next = |bound: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % bound
    };
    let mut now = 1_000;
    let mut live = Vec::new();
    let mut announced_removals = 0;
    let mut started_requests = 0;
    for _ in 0..6_000 {
        live.clear();
        let id = format!("resp_{}", next(9));
        now += next(40);
        let payload_body = |next: &mut dyn FnMut(u64) -> u64| {
            let image_count = next(3) as usize;
            let attached: Vec<_> = (0..image_count)
                .map(|_| images[next(4) as usize].clone())
                .collect();
            json!({ "text": "p".repeat(next(1_500) as usize), "images": attached })
        };
        let kind = match next(16) {
            0 | 1 => {
                started_requests += 1;
                started("model-a")
            }
            2..=5 => output(&"o".repeat(1 + next(50) as usize)),
            6 => reasoning(&"é".repeat(1 + next(30) as usize)),
            7 => MonitorEventKind::FunctionCallArgumentsDelta {
                call_id: format!("call_{}", next(2)),
                delta: "{}".to_string(),
            },
            8 => MonitorEventKind::ToolPhase {
                phase: "provider_tool_running".to_string(),
                detail: "running".to_string(),
            },
            9 => request_payload(&payload_body(&mut next)),
            10 | 11 => upstream_request(&payload_body(&mut next)),
            12 => response_item(&"i".repeat(next(700) as usize)),
            13 => usage(100),
            14 => MonitorEventKind::Completed,
            _ => MonitorEventKind::Failed {
                message: "failed".to_string(),
            },
        };
        state.apply(&id, now, kind, &mut live);
        if next(50) == 0 {
            now += state.limits.retention_ms / 2;
        }
        state.expire(now, next(4) == 0, &mut live);
        announced_removals += removals(&live).len();
        assert_counters_consistent(&state);
    }
    assert!(started_requests > 100);
    assert!(announced_removals > 100, "the history exercised eviction");
    // Every stored frame still decodes, and nothing leaks once all is removed.
    for frame in state_frames(&state) {
        frame.decode();
    }
    live.clear();
    state.expire(now + 2 * state.limits.retention_ms, true, &mut live);
    assert!(state.records.is_empty() && state.order.is_empty());
    assert_eq!(state.retained.bytes(), 0);
    assert!(state.retained.images.images.is_empty());
}
