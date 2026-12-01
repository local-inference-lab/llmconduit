//! A minimal WebSocket client over a raw TCP stream.
//!
//! `tower::ServiceExt::oneshot` cannot upgrade a connection, because the
//! `WebSocketUpgrade` extractor needs the `OnUpgrade` extension that hyper adds
//! when it serves a real connection. These helpers serve the router with
//! `axum::serve` on an ephemeral port and speak RFC 6455 framing by hand.

use axum::Router;
use tokio::io::AsyncReadExt;
use tokio::io::AsyncWriteExt;
use tokio::net::TcpListener;
use tokio::net::TcpStream;
use tokio::task::JoinHandle;

/// Serve `router` and upgrade a connection to `path`, sending neither a
/// `Cookie` nor an `Origin` header. Returns the stream positioned after the
/// `101` response, and the server task. Panics when the upgrade is refused.
pub async fn ws_connect(router: Router, path: &str) -> (TcpStream, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, router.into_make_service()).await;
    });

    let request = format!(
        "GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: Upgrade\r\nUpgrade: websocket\r\n\
         Sec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n"
    );
    let mut stream = TcpStream::connect(addr).await.unwrap();
    stream.write_all(request.as_bytes()).await.unwrap();

    // The 101 response has no body. Reading stops at the end of the headers
    // so that the bytes after them are left for the frame reader.
    let mut head = Vec::new();
    let mut byte = [0u8; 1];
    loop {
        let n = stream.read(&mut byte).await.unwrap();
        assert!(
            n == 1,
            "connection closed before the upgrade response completed"
        );
        head.push(byte[0]);
        if head.ends_with(b"\r\n\r\n") {
            break;
        }
    }
    let head = String::from_utf8_lossy(&head);
    let code = head
        .split_whitespace()
        .nth(1)
        .and_then(|c| c.parse::<u16>().ok())
        .unwrap_or(0);
    assert_eq!(code, 101, "expected a 101 WS upgrade, got {code}: {head}");
    (stream, server)
}

/// Read one server frame as `(opcode, payload)`. Panics at end of stream.
pub async fn ws_read_frame(stream: &mut TcpStream) -> (u8, Vec<u8>) {
    ws_try_read_frame(stream)
        .await
        .expect("expected a WS frame, got EOF")
}

/// Read one server frame as `(opcode, payload)`, or `None` when the server
/// closed the connection. Frames are assumed unfragmented; a server frame is
/// never masked.
pub async fn ws_try_read_frame(stream: &mut TcpStream) -> Option<(u8, Vec<u8>)> {
    let mut hdr = [0u8; 2];
    if stream.read_exact(&mut hdr).await.is_err() {
        return None;
    }
    let opcode = hdr[0] & 0x0f;
    assert_eq!(hdr[1] & 0x80, 0, "server frames must NOT be masked");
    let len = match hdr[1] & 0x7f {
        126 => {
            let mut ext = [0u8; 2];
            stream.read_exact(&mut ext).await.ok()?;
            u16::from_be_bytes(ext) as usize
        }
        127 => {
            let mut ext = [0u8; 8];
            stream.read_exact(&mut ext).await.ok()?;
            u64::from_be_bytes(ext) as usize
        }
        n => n as usize,
    };
    let mut payload = vec![0u8; len];
    stream.read_exact(&mut payload).await.ok()?;
    Some((opcode, payload))
}

/// Write one masked frame with `opcode`. A client frame must be masked; the
/// server accepts any masking key.
pub async fn ws_write_frame(
    stream: &mut TcpStream,
    opcode: u8,
    payload: &[u8],
) -> std::io::Result<()> {
    let len = payload.len();
    let masking_key = [0x11u8, 0x22, 0x33, 0x44];
    // FIN with the opcode, then the mask bit with the payload length.
    let mut frame = vec![0x80 | opcode];
    if len < 126 {
        frame.push(0x80 | len as u8);
    } else if len < 65536 {
        frame.push(0x80 | 126);
        frame.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        frame.push(0x80 | 127);
        frame.extend_from_slice(&(len as u64).to_be_bytes());
    }
    frame.extend_from_slice(&masking_key);
    frame.extend(
        payload
            .iter()
            .enumerate()
            .map(|(i, byte)| byte ^ masking_key[i % 4]),
    );
    stream.write_all(&frame).await
}

/// Write one masked text frame.
pub async fn ws_write_text_frame(stream: &mut TcpStream, text: &str) {
    ws_write_frame(stream, 0x1, text.as_bytes())
        .await
        .expect("write masked frame");
}

/// Open a WebSocket to `/v1/responses` on a served `router`, send `payload`
/// as one masked frame with `opcode`, and return the text frames the server
/// sends before the connection ends.
pub async fn responses_ws_turn(router: Router, opcode: u8, payload: &[u8]) -> Vec<String> {
    let (mut stream, server) = ws_connect(router, "/v1/responses").await;
    // The server may close the connection before it has read an oversized
    // frame to its end.
    let _ = ws_write_frame(&mut stream, opcode, payload).await;
    let mut frames = Vec::new();
    while let Some((opcode, payload)) = ws_try_read_frame(&mut stream).await {
        match opcode {
            0x1 => frames.push(String::from_utf8(payload).unwrap()),
            0x8 => break,
            _ => {}
        }
    }
    server.abort();
    frames
}
