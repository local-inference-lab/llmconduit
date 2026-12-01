//! A client disconnect cancels the turn and drops the upstream stream.

mod common;

use common::ChunkThenPendingUpstream;
use common::FloodThenParkUpstream;
use common::PendingChunkUpstream;
use common::base_request;
use common::content_chunk;
use common::debug_terminal;
use common::debug_usage;
use common::gateway;
use common::post_json;
use common::reasoning_chunk;
use common::test_config;
use common::usage_chunk_with_details;
use common::user_message;
use futures::StreamExt;
use llmconduit::config::Config;
use pretty_assertions::assert_eq;
use serde_json::json;
use std::sync::Arc;

#[tokio::test]
async fn midstream_client_hangup_drops_upstream_and_keeps_last_usage() {
    // A client hang-up AFTER a usage chunk, while the engine is parked waiting
    // for the next upstream chunk: the upstream stream is dropped, and the debug
    // hub records the disconnect and RETAINS the last reported cumulative usage.
    let upstream = ChunkThenPendingUpstream::new(vec![
        content_chunk("chat-1", "Hel"),
        usage_chunk_with_details("chat-1", 100, 20, 120, Some(5), None),
    ]);
    let stream_polled = upstream.stream_polled.notified();
    let gateway = gateway().build_with_client(Arc::new(upstream.clone()));

    let request = base_request(vec![user_message("count")]);
    let mut stream = gateway
        .clone()
        .stream_responses(request)
        .await
        .expect("stream");

    // Drain the early SSE events until the upstream is parked waiting for more.
    let mut saw_total = 0;
    while saw_total < 2 {
        if stream.next().await.is_some() {
            saw_total += 1;
        } else {
            break;
        }
    }
    tokio::time::timeout(std::time::Duration::from_secs(2), stream_polled)
        .await
        .expect("upstream parked after its canned chunks");

    // Client hangs up mid-stream.
    let stream_dropped = upstream.stream_dropped.notified();
    drop(stream);
    tokio::time::timeout(std::time::Duration::from_secs(2), stream_dropped)
        .await
        .expect("upstream stream dropped after the client hung up");

    assert_eq!(
        debug_terminal(&gateway).await,
        (
            llmconduit::monitor::DebugRequestStatus::Failed,
            Some("client disconnected".to_string())
        )
    );
    assert_eq!(
        debug_usage(&gateway),
        Some((100, 20, 120, 5, 0)),
        "the hang-up keeps the LAST reported cumulative total"
    );
}

#[tokio::test]
async fn client_hangup_during_blocked_send_drops_upstream() {
    // A client that drops the SSE receiver while the engine is BLOCKED inside
    // `send_event`'s `tx.send().await` (the channel is full because the client
    // never drained it) cancels the turn: the upstream stream is dropped. This
    // is the MID-SEND cancel path, distinct from
    // `midstream_client_hangup_drops_upstream_and_keeps_last_usage`, whose
    // cancel lands while parked in `next_upstream_chunk`.
    use std::sync::atomic::Ordering;

    let flood = 300; // » the 128-slot channel, so the engine blocks on send.
    let upstream = FloodThenParkUpstream::new(flood);
    let yielded = Arc::clone(&upstream.yielded);
    let gateway = gateway().build_with_client(Arc::new(upstream.clone()));

    let request = base_request(vec![user_message("flood")]);
    // Hold the stream but NEVER poll it, so nothing drains the channel.
    let stream = gateway
        .clone()
        .stream_responses(request)
        .await
        .expect("stream");

    // On the current-thread test runtime the spawned `run_turn` can only run while
    // we await. Yield until the upstream's yield-count goes quiescent: that happens
    // EXACTLY when the engine is blocked on a full channel (it cannot pull the next
    // chunk until a send completes, and no send can complete while we never drain).
    // A stable count across a long streak ⇒ the engine is parked mid-send.
    let mut last = usize::MAX;
    let mut stable = 0;
    let mut guard = 0;
    while stable < 200 {
        tokio::task::yield_now().await;
        let now = yielded.load(Ordering::SeqCst);
        if now == last {
            stable += 1;
        } else {
            stable = 0;
            last = now;
        }
        guard += 1;
        assert!(guard < 1_000_000, "engine never went quiescent (mid-send)");
    }
    assert!(
        last > 0 && last < flood,
        "engine blocked on a full channel mid-flood (yielded {last} of {flood}), \
         i.e. parked inside tx.send — not drained to completion, not still at 0"
    );

    // Client hangs up WHILE the engine is blocked inside `tx.send().await`.
    let stream_dropped = upstream.stream_dropped.notified();
    drop(stream);
    // The dropped receiver makes the pending send fail → AppError::cancelled() →
    // the spawned `run_turn` returns and its stream drops.
    tokio::time::timeout(std::time::Duration::from_secs(2), stream_dropped)
        .await
        .expect("upstream stream dropped after the client hung up mid-send");

    assert_eq!(
        debug_terminal(&gateway).await,
        (
            llmconduit::monitor::DebugRequestStatus::Failed,
            Some("client disconnected".to_string())
        )
    );
}

#[tokio::test]
async fn cancels_mid_stream_when_client_disconnects() {
    let upstream = PendingChunkUpstream::new();
    let stream_polled = upstream.stream_polled.notified();
    let config = Config {
        brave_api_key: None,
        ..test_config()
    };
    let gateway = gateway()
        .config(config)
        .build_with_client(Arc::new(upstream.clone()));

    let request = base_request(vec![user_message("count")]);
    let mut stream = gateway.stream_responses(request).await.expect("stream");

    let _event1 = stream.next().await;
    let _event2 = stream.next().await;

    tokio::time::timeout(std::time::Duration::from_secs(1), stream_polled)
        .await
        .expect("upstream stream should be waiting for a chunk");

    let stream_dropped = upstream.stream_dropped.notified();
    drop(stream);

    tokio::time::timeout(std::time::Duration::from_secs(1), stream_dropped)
        .await
        .expect("upstream stream should be dropped after client disconnect");

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1);
}

#[tokio::test]
async fn anthropic_client_disconnect_cancels_the_turn_while_reasoning_is_suppressed() {
    // The request does not enable thinking, so the upstream's reasoning deltas
    // produce no Anthropic events while the upstream keeps streaming.
    let upstream = ChunkThenPendingUpstream::new(vec![reasoning_chunk("chat-1", "thinking")]);
    let stream_polled = upstream.stream_polled.notified();
    let stream_dropped = upstream.stream_dropped.notified();
    let gateway = gateway().build_with_client(Arc::new(upstream.clone()));

    let response = post_json(
        &gateway,
        "/v1/messages",
        &json!({
            "model": "glm-5.1",
            "max_tokens": 1024,
            "stream": true,
            "messages": [{ "role": "user", "content": "think" }]
        }),
    )
    .await;
    assert_eq!(response.status().as_u16(), 200);
    tokio::time::timeout(std::time::Duration::from_secs(1), stream_polled)
        .await
        .expect("upstream stream should be waiting for a chunk");

    drop(response);

    tokio::time::timeout(std::time::Duration::from_secs(1), stream_dropped)
        .await
        .expect("upstream stream should be dropped after the client disconnects");
}

#[tokio::test]
async fn chat_client_disconnect_cancels_the_turn_while_no_events_are_produced() {
    let upstream = PendingChunkUpstream::new();
    let stream_polled = upstream.stream_polled.notified();
    let stream_dropped = upstream.stream_dropped.notified();
    let gateway = gateway().build_with_client(Arc::new(upstream.clone()));

    let response = post_json(
        &gateway,
        "/v1/chat/completions",
        &json!({
            "model": "glm-5.1",
            "stream": true,
            "messages": [{ "role": "user", "content": "count" }]
        }),
    )
    .await;
    assert_eq!(response.status().as_u16(), 200);
    tokio::time::timeout(std::time::Duration::from_secs(1), stream_polled)
        .await
        .expect("upstream stream should be waiting for a chunk");

    drop(response);

    tokio::time::timeout(std::time::Duration::from_secs(1), stream_dropped)
        .await
        .expect("upstream stream should be dropped after the client disconnects");
}
