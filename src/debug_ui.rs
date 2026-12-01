//! The `/debug` page: its HTML shell and static assets, the upstreams report,
//! extracted images and the event WebSocket.
//!
//! The page is embedded in the binary and makes no request outside the
//! gateway. Its scripts and stylesheet are separate assets under `/debug/`, so
//! the Content-Security-Policy allows neither inline scripts nor inline
//! styles. The routes carry no authentication; access control is network
//! placement. `/debug/ws` streams the hub's [`DebugFrame`]s as text messages:
//! a snapshot (`hello` ... `snapshot_done`) followed by live frames.

use crate::engine::Gateway;
use crate::monitor::DebugFrame;
use crate::monitor::MonitorHub;
use crate::upstream::UpstreamDescription;
use axum::Json;
use axum::extract::Path;
use axum::extract::State;
use axum::extract::ws::Message;
use axum::extract::ws::WebSocketUpgrade;
use axum::http::HeaderMap;
use axum::http::HeaderValue;
use axum::http::StatusCode;
use axum::http::header;
use axum::response::IntoResponse;
use axum::response::Response;
use futures::Sink;
use futures::SinkExt;
use futures::Stream;
use futures::StreamExt;
use serde::Serialize;
use std::sync::Arc;
use std::time::Duration;
use std::time::SystemTime;
use std::time::UNIX_EPOCH;
use tokio::sync::broadcast;
use tokio::time::Instant;

const DEBUG_HTML: &str = include_str!("debug/index.html");

/// The static assets of the page by the name they are served under at
/// `/debug/{name}`, each with its media type. `app.js` is the entry module
/// with the socket and the views, `ui.js` holds the widgets it builds them
/// from, and `core.js` is the DOM-free logic both import.
const DEBUG_ASSETS: [(&str, &str, &str); 4] = [
    (
        "app.js",
        "text/javascript; charset=utf-8",
        include_str!("debug/app.js"),
    ),
    (
        "ui.js",
        "text/javascript; charset=utf-8",
        include_str!("debug/ui.js"),
    ),
    (
        "core.js",
        "text/javascript; charset=utf-8",
        include_str!("debug/core.js"),
    ),
    (
        "app.css",
        "text/css; charset=utf-8",
        include_str!("debug/app.css"),
    ),
];

/// Shortest time between two snapshots sent on one socket. A subscriber that
/// keeps falling behind the broadcast ring is resynchronized at most this
/// often.
const RESNAPSHOT_INTERVAL: Duration = Duration::from_secs(1);

/// Content-Security-Policy of every `/debug` response. Scripts and styles
/// load only from the gateway itself, with no inline code of either kind.
/// `connect-src` allows the WebSocket and the upstreams report; `img-src`
/// covers the images served by `/debug/images/{hash}`.
pub const DEBUG_CSP: &str = "default-src 'self'; script-src 'self'; connect-src 'self' ws: wss:; \
     style-src 'self'; img-src 'self' data:; object-src 'none'; \
     base-uri 'self'; frame-ancestors 'none'";

/// `GET /debug`: the page shell.
pub async fn debug_index() -> Response {
    let mut response = (
        [(header::CONTENT_TYPE, "text/html; charset=utf-8")],
        DEBUG_HTML,
    )
        .into_response();
    apply_debug_security_headers(response.headers_mut());
    response
}

/// `GET /debug/{asset}`: one of [`DEBUG_ASSETS`], or 404.
pub async fn debug_asset(Path(name): Path<String>) -> Response {
    let mut response = match DEBUG_ASSETS.iter().find(|(asset, _, _)| *asset == name) {
        Some((_, content_type, body)) => {
            ([(header::CONTENT_TYPE, *content_type)], *body).into_response()
        }
        None => StatusCode::NOT_FOUND.into_response(),
    };
    apply_debug_security_headers(response.headers_mut());
    response
}

/// Body of `GET /debug/upstreams`.
#[derive(Debug, Serialize)]
struct UpstreamsReport {
    /// Wall-clock time the report was built, so ages in it can be anchored.
    generated_at_ms: u64,
    strict_routing: bool,
    /// Seconds between two background probes of one endpoint.
    probe_interval_secs: u64,
    /// mDNS discovery of model servers is on.
    discovery: bool,
    /// Every upstream the gateway dispatches to: primaries with their
    /// fallback chains in configured order, then model-route targets.
    upstreams: Vec<UpstreamDescription>,
}

/// `GET /debug/upstreams`: the configured and discovered upstreams with their
/// current health and model lists. Built from the running configuration and
/// in-memory health state; it performs no network IO and names no API key.
pub async fn debug_upstreams(State(gateway): State<Arc<Gateway>>) -> Response {
    let config = gateway.config();
    let mut upstreams = gateway.upstream_client().describe_upstreams();
    for upstream in &mut upstreams {
        upstream.discovered = config.discovery.discovered.contains(&upstream.name);
    }
    let mut response = Json(UpstreamsReport {
        generated_at_ms: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|elapsed| u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX))
            .unwrap_or(0),
        strict_routing: config.strict_routing,
        probe_interval_secs: config.upstream_probe_interval_secs.max(1),
        discovery: config.discovery.enabled,
        upstreams,
    })
    .into_response();
    apply_debug_security_headers(response.headers_mut());
    response
}

/// `GET /debug/images/{hash}` — the bytes of an image extracted from a request
/// or response payload, addressed by the hex SHA-256 the payload text and the
/// event's image list carry. `404` once no retained payload references it.
pub async fn debug_image(
    State(gateway): State<Arc<Gateway>>,
    Path(hash): Path<String>,
) -> Response {
    let mut response = match gateway.monitor_hub().image(&hash) {
        Some(image) => ([(header::CONTENT_TYPE, image.mime_type)], image.bytes).into_response(),
        None => StatusCode::NOT_FOUND.into_response(),
    };
    apply_debug_security_headers(response.headers_mut());
    response
}

/// Apply `Content-Security-Policy`, `X-Frame-Options: DENY`, `nosniff`,
/// `no-referrer`, and `Cache-Control: no-store` to a `/debug` response.
fn apply_debug_security_headers(headers: &mut HeaderMap) {
    headers.insert(
        header::CONTENT_SECURITY_POLICY,
        HeaderValue::from_static(DEBUG_CSP),
    );
    headers.insert(header::X_FRAME_OPTIONS, HeaderValue::from_static("DENY"));
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(
        header::REFERRER_POLICY,
        HeaderValue::from_static("no-referrer"),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
}

/// `GET /debug/ws` — the monitor WebSocket.
pub async fn debug_ws(State(gateway): State<Arc<Gateway>>, upgrade: WebSocketUpgrade) -> Response {
    let hub = gateway.monitor_hub();
    upgrade
        .on_upgrade(move |socket| async move {
            let (sink, peer) = socket.split();
            serve_debug_socket(sink, peer, hub).await;
        })
        .into_response()
}

/// Stream the hub to one subscriber: a snapshot, then live frames, until the
/// peer closes its side or a send fails. `sink` carries frames to the peer and
/// `peer` yields what the peer sends; nothing the peer sends is acted on
/// except a close.
///
/// A subscriber that falls behind the broadcast ring gets a fresh snapshot on
/// the same connection, at most once per [`RESNAPSHOT_INTERVAL`]: frames lost
/// while waiting for the interval are covered by the one snapshot that
/// follows it.
async fn serve_debug_socket<Tx, Rx, E>(mut sink: Tx, mut peer: Rx, hub: MonitorHub)
where
    Tx: Sink<Message> + Unpin,
    Rx: Stream<Item = Result<Message, E>> + Unpin,
{
    let Some((mut snapshot, mut receiver)) = hub.attach() else {
        return;
    };
    loop {
        if !send_frames(&mut sink, &mut peer, snapshot).await {
            return;
        }
        let next_snapshot_at = Instant::now() + RESNAPSHOT_INTERVAL;
        snapshot = loop {
            let received = tokio::select! {
                biased;
                () = peer_closed(&mut peer) => return,
                received = receiver.recv() => received,
            };
            match received {
                Ok(frame) => {
                    if !send_frames(&mut sink, &mut peer, [frame]).await {
                        return;
                    }
                }
                Err(broadcast::error::RecvError::Lagged(_)) => {
                    tokio::select! {
                        biased;
                        () = peer_closed(&mut peer) => return,
                        () = tokio::time::sleep_until(next_snapshot_at) => {}
                    }
                    let Some((frames, fresh)) = hub.attach() else {
                        return;
                    };
                    receiver = fresh;
                    break frames;
                }
                Err(broadcast::error::RecvError::Closed) => return,
            }
        };
    }
}

/// Send `frames` in order and flush. `false` when the send failed or the peer
/// closed while the send was pending.
async fn send_frames<Tx, Rx, E>(
    sink: &mut Tx,
    peer: &mut Rx,
    frames: impl IntoIterator<Item = DebugFrame>,
) -> bool
where
    Tx: Sink<Message> + Unpin,
    Rx: Stream<Item = Result<Message, E>> + Unpin,
{
    let send = async {
        for frame in frames {
            sink.feed(Message::Text(frame.into_text())).await?;
        }
        sink.flush().await
    };
    tokio::select! {
        biased;
        sent = send => sent.is_ok(),
        () = peer_closed(peer) => false,
    }
}

/// Resolves when the peer closes its side: a close frame, a read error, or the
/// end of the stream. Other incoming frames are read and dropped.
async fn peer_closed<Rx, E>(peer: &mut Rx)
where
    Rx: Stream<Item = Result<Message, E>> + Unpin,
{
    loop {
        match peer.next().await {
            None | Some(Err(_)) | Some(Ok(Message::Close(_))) => return,
            Some(Ok(_)) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::RESNAPSHOT_INTERVAL;
    use super::serve_debug_socket;
    use crate::monitor::DebugWsMessage;
    use crate::monitor::MonitorEventKind;
    use crate::monitor::MonitorHub;
    use axum::extract::ws::Message;
    use futures::StreamExt;
    use futures::channel::mpsc;
    use std::convert::Infallible;
    use std::io::Write;
    use std::process::Command;
    use std::time::Duration;

    #[test]
    fn page_logic_behavior() {
        if Command::new("node").arg("--version").output().is_err() {
            // The test harness captures `eprintln!`; write to the stream itself
            // so the skip shows up in a passing run.
            let _ = writeln!(
                std::io::stderr(),
                "note: node is not installed; skipped tests/debug_app.test.cjs"
            );
            return;
        }
        let output = Command::new("node")
            .arg("tests/debug_app.test.cjs")
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .output()
            .expect("run the page logic test");
        assert!(
            output.status.success(),
            "tests/debug_app.test.cjs failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }

    type Outgoing = mpsc::UnboundedReceiver<Message>;
    type Peer = mpsc::UnboundedSender<Result<Message, Infallible>>;

    /// A socket task on `hub` whose outgoing frames land in the returned
    /// receiver and whose peer side is the returned sender.
    fn connect(hub: &MonitorHub) -> (tokio::task::JoinHandle<()>, Outgoing, Peer) {
        let (sink, outgoing) = mpsc::unbounded();
        let (peer, incoming) = mpsc::unbounded();
        let task = tokio::spawn(serve_debug_socket(sink, incoming, hub.clone()));
        (task, outgoing, peer)
    }

    fn decode(message: Message) -> DebugWsMessage {
        match message {
            Message::Text(text) => serde_json::from_str(text.as_str()).expect("frame is JSON"),
            other => panic!("debug frames are text messages, got {other:?}"),
        }
    }

    /// Read frames up to and including the next `snapshot_done`.
    async fn read_snapshot(outgoing: &mut Outgoing) -> Vec<DebugWsMessage> {
        let mut messages = Vec::new();
        loop {
            let message = decode(outgoing.next().await.expect("socket task is sending"));
            let done = matches!(message, DebugWsMessage::SnapshotDone);
            messages.push(message);
            if done {
                return messages;
            }
        }
    }

    /// Let the socket task run until it has nothing left to do.
    async fn settle() {
        for _ in 0..32 {
            tokio::task::yield_now().await;
        }
    }

    fn text_delta(text: &str) -> MonitorEventKind {
        MonitorEventKind::OutputTextDelta {
            delta: text.to_string(),
        }
    }

    /// Emit more frames than the broadcast ring holds without letting the
    /// socket task run, so its receiver falls behind.
    fn overflow_broadcast_ring(hub: &MonitorHub) {
        for _ in 0..=crate::monitor::BROADCAST_FRAME_CAPACITY {
            hub.emit("resp_lag", text_delta("x"));
        }
    }

    #[tokio::test]
    async fn peer_close_ends_the_socket_task_without_a_pending_send() {
        let hub = MonitorHub::new(8);
        let (task, mut outgoing, peer) = connect(&hub);
        let snapshot = read_snapshot(&mut outgoing).await;
        assert!(matches!(snapshot[0], DebugWsMessage::Hello { .. }));

        // No event is emitted: only reading the peer can end the task.
        peer.unbounded_send(Ok(Message::Close(None)))
            .expect("task is reading the peer");
        tokio::time::timeout(Duration::from_secs(5), task)
            .await
            .expect("the task ends when the peer closes")
            .expect("task does not panic");
        assert!(
            outgoing.next().await.is_none(),
            "nothing is sent after the snapshot"
        );
    }

    #[tokio::test]
    async fn peer_stream_end_ends_a_task_blocked_in_a_send() {
        let hub = MonitorHub::new(8);
        hub.emit("resp_1", text_delta("hello"));
        // A full zero-capacity sink that is never drained: the snapshot send
        // stays pending.
        let (mut sink, _outgoing) = mpsc::channel::<Message>(0);
        sink.try_send(Message::Text("occupies the only slot".into()))
            .expect("first message fits");
        let (peer, incoming) = mpsc::unbounded::<Result<Message, Infallible>>();
        let task = tokio::spawn(serve_debug_socket(sink, incoming, hub.clone()));
        settle().await;
        assert!(!task.is_finished(), "the send is pending");

        drop(peer);
        tokio::time::timeout(Duration::from_secs(5), task)
            .await
            .expect("the task ends when the peer stream ends")
            .expect("task does not panic");
    }

    #[tokio::test(start_paused = true)]
    async fn lag_triggers_one_resnapshot_and_lag_within_the_window_is_coalesced() {
        let hub = MonitorHub::new(8);
        let (task, mut outgoing, _peer) = connect(&hub);
        read_snapshot(&mut outgoing).await;
        let connected_at = tokio::time::Instant::now();

        overflow_broadcast_ring(&hub);
        settle().await;
        assert!(
            outgoing.try_recv().is_err(),
            "a lagging subscriber is not sent stale frames or an immediate snapshot"
        );

        // More lag inside the window does not produce another snapshot.
        tokio::time::advance(RESNAPSHOT_INTERVAL / 2).await;
        overflow_broadcast_ring(&hub);
        settle().await;
        assert!(outgoing.try_recv().is_err(), "still inside the window");

        tokio::time::advance(RESNAPSHOT_INTERVAL / 2).await;
        let snapshot = read_snapshot(&mut outgoing).await;
        assert!(tokio::time::Instant::now() - connected_at >= RESNAPSHOT_INTERVAL);
        assert!(matches!(snapshot[0], DebugWsMessage::Hello { .. }));
        assert!(
            snapshot.iter().any(|message| matches!(
                message,
                DebugWsMessage::RequestUpsert { request } if request.response_id == "resp_lag"
            )),
            "the snapshot carries the request that was missed"
        );
        settle().await;
        assert!(
            outgoing.try_recv().is_err(),
            "both bursts are covered by the one snapshot"
        );

        // The socket is live again: a later frame arrives on its own.
        hub.emit("resp_lag", text_delta("after"));
        let live = decode(outgoing.next().await.expect("live frame"));
        assert!(matches!(
            live,
            DebugWsMessage::SegmentAppend { segment, .. } if segment.text == "after"
        ));

        // A second lag right after a snapshot waits out the interval again.
        let resynchronized_at = tokio::time::Instant::now();
        overflow_broadcast_ring(&hub);
        let snapshot = read_snapshot(&mut outgoing).await;
        assert!(matches!(snapshot[0], DebugWsMessage::Hello { .. }));
        assert!(tokio::time::Instant::now() - resynchronized_at >= RESNAPSHOT_INTERVAL);
        task.abort();
    }
}
