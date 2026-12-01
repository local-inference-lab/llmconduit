//! `/debug` HTML + `/debug/app.js` + `/debug/ws` handlers.
//!
//! The page loads its client logic from `/debug/app.js` so it can ship a strict
//! Content-Security-Policy (`script-src 'self'`, no `'unsafe-inline'`). The
//! routes carry no authentication; access control is network placement.
//! `/debug/ws` streams bare [`DebugWsMessage`] frames.

use crate::engine::Gateway;
use crate::monitor::DebugWsMessage;
use axum::extract::State;
use axum::extract::ws::Message;
use axum::extract::ws::WebSocket;
use axum::extract::ws::WebSocketUpgrade;
use axum::http::HeaderMap;
use axum::http::HeaderValue;
use axum::http::header;
use axum::response::IntoResponse;
use axum::response::Response;
use std::sync::Arc;
use tokio::sync::broadcast;

const DEBUG_HTML: &str = include_str!("debug.html");
/// The debug client logic, served verbatim at `/debug/app.js` so `/debug` can
/// use `script-src 'self'`.
const DEBUG_APP_JS: &str = include_str!("debug_app.js");

/// Strict CSP for `/debug`. The script is served from `/debug/app.js`, so
/// `script-src 'self'` needs NO `'unsafe-inline'`. Styles remain inline
/// (`<style>` in `debug.html`), so `style-src` keeps `'unsafe-inline'`.
/// `connect-src` allows the WS upgrade.
pub const DEBUG_CSP: &str = "default-src 'self'; script-src 'self'; connect-src 'self' ws: wss:; \
     style-src 'self' 'unsafe-inline'; img-src 'self' data:; object-src 'none'; \
     base-uri 'self'; frame-ancestors 'none'";

/// `GET /debug` — the debug UI shell. Carries the strict CSP + the standard
/// security headers + `no-store` (transcripts must not be cached).
pub async fn debug_index() -> Response {
    let mut response = (
        [(header::CONTENT_TYPE, "text/html; charset=utf-8")],
        DEBUG_HTML,
    )
        .into_response();
    apply_debug_security_headers(response.headers_mut());
    response
}

/// `GET /debug/app.js` — the client module. Same security headers so the JS is
/// served under the same hardened policy.
pub async fn debug_app_js() -> Response {
    let mut response = (
        [(header::CONTENT_TYPE, "text/javascript; charset=utf-8")],
        DEBUG_APP_JS,
    )
        .into_response();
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
    upgrade
        .on_upgrade(move |socket| debug_socket(socket, gateway))
        .into_response()
}

async fn debug_socket(mut socket: WebSocket, gateway: Arc<Gateway>) {
    let mut receiver = gateway.subscribe_monitor();
    let snapshot = gateway.debug_snapshot();
    let mut last_sequence = snapshot.last_sequence;
    if !send_messages(&mut socket, &snapshot.messages).await {
        return;
    }

    loop {
        match receiver.recv().await {
            Ok(update) if update.sequence <= last_sequence => {}
            Ok(update) => {
                if !send_messages(&mut socket, &update.messages).await {
                    return;
                }
            }
            Err(broadcast::error::RecvError::Lagged(_)) => {
                // Rebuild the client from authoritative retained state on
                // the SAME socket. Closing here made the browser reconnect,
                // clear a more complete live transcript, and provide no
                // indication that the replacement snapshot had retention
                // omissions. Protocol-v2 RequestUpsert/EventAppend frames
                // carry explicit omission counters and payload metadata.
                let replacement = gateway.debug_snapshot();
                if !send_messages(&mut socket, &replacement.messages).await {
                    return;
                }
                last_sequence = replacement.last_sequence;
            }
            Err(broadcast::error::RecvError::Closed) => return,
        }
    }
}

/// Send `messages` in order; `false` means the peer is gone.
async fn send_messages(socket: &mut WebSocket, messages: &[DebugWsMessage]) -> bool {
    for message in messages {
        if !send_message(socket, message).await {
            return false;
        }
    }
    true
}

async fn send_message(socket: &mut WebSocket, message: &DebugWsMessage) -> bool {
    let Ok(payload) = serde_json::to_string(message) else {
        return true;
    };
    socket.send(Message::Text(payload.into())).await.is_ok()
}

#[cfg(test)]
mod tests {
    use std::process::Command;

    #[test]
    fn debug_app_turn_reconstruction_regressions() {
        if Command::new("node").arg("--version").output().is_err() {
            eprintln!("node is unavailable; skipping debug_app.js behavior test");
            return;
        }
        let output = Command::new("node")
            .arg("tests/debug_app.test.cjs")
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .output()
            .expect("run debug_app.js behavior test");
        assert!(
            output.status.success(),
            "debug_app.js behavior test failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }
}
