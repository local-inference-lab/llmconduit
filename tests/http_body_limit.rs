//! Inbound request-body size cap (`max_request_body_bytes`).
//!
//! llmconduit replaces axum's stock 2 MiB `DefaultBodyLimit` with a configurable
//! cap (default 10 MiB). A body larger than the cap is rejected with HTTP 413 by
//! the JSON extractor BEFORE model resolution or any upstream call; a body under
//! the cap passes the size gate and is handled normally. These tests pin the
//! default, the 413 rejection, and that the real-incident size (~3 MiB, which the
//! 2 MiB default used to reject) now passes.

use axum::body::Body;
use axum::body::Bytes;
use axum::http::Request;
use llmconduit::config::Config;
use llmconduit::config::PersistedConfig;
use serde_json::json;
use tower::ServiceExt;

/// A config with the given inbound body cap whose upstream points at a closed
/// port. Any request that passes the size gate then fails fast with a connection
/// error (5xx) — never 413 — so a 413 unambiguously means the body cap fired.
fn config_with_limit(max_request_body_bytes: usize) -> Config {
    let persisted = PersistedConfig {
        upstream_base_url: "http://127.0.0.1:1/v1".to_string(),
        max_request_body_bytes,
        ..PersistedConfig::default()
    };
    Config::from_persisted(&persisted).expect("resolve config")
}

fn chat_body(content_len: usize) -> String {
    json!({
        "model": "test-model",
        "stream": false,
        "messages": [{"role": "user", "content": "x".repeat(content_len)}],
    })
    .to_string()
}

async fn post_chat_status(app: axum::Router, body: String) -> u16 {
    app.oneshot(
        Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(body))
            .expect("request"),
    )
    .await
    .expect("response")
    .status()
    .as_u16()
}

#[test]
fn default_request_body_limit_is_10_mib() {
    let config = Config::from_persisted(&PersistedConfig::default()).expect("resolve config");
    assert_eq!(config.max_request_body_bytes, 10 * 1024 * 1024);
}

#[tokio::test]
async fn body_over_configured_limit_is_rejected_with_413() {
    let app = llmconduit::build_app(config_with_limit(4096)).await;
    let body = chat_body(8192);
    assert!(
        body.len() > 4096,
        "test body must exceed the configured cap"
    );

    let status = post_chat_status(app, body).await;

    assert_eq!(
        status, 413,
        "body over the configured cap must be rejected with 413"
    );
}

#[tokio::test]
async fn three_mib_body_within_default_limit_is_not_size_rejected() {
    // The real incident: a ~3.1 MiB body that axum's stock 2 MiB default rejected
    // with 413. Under the 10 MiB default it must clear the size gate (then fail
    // downstream against the closed upstream) — any status but 413 proves the cap
    // did not fire.
    let app = llmconduit::build_app(config_with_limit(10 * 1024 * 1024)).await;
    let body = chat_body(3 * 1024 * 1024);

    let status = post_chat_status(app, body).await;

    assert_ne!(status, 413, "a 3 MiB body must pass the 10 MiB size gate");
}

#[tokio::test]
async fn content_length_over_limit_is_rejected_before_routing() {
    // Hard-cap boundary: a declared Content-Length over the cap is refused with
    // 413 by the logging middleware BEFORE routing or body buffering, even on a
    // route that never reads a body. This is what makes the cap a real
    // memory-DoS bound rather than merely the JSON extractor's default.
    let app = llmconduit::build_app(config_with_limit(4096)).await;
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/health")
                .header("content-length", "1000000")
                .body(Body::from("x"))
                .expect("request"),
        )
        .await
        .expect("response");

    assert_eq!(
        response.status().as_u16(),
        413,
        "over-limit Content-Length must be 413"
    );
}

#[tokio::test]
async fn length_less_body_over_limit_on_raw_bytes_route_is_413_not_400() {
    // No Content-Length header (length-less / chunked) on the raw-`Bytes` route:
    // the capped buffered read must classify the oversize as 413, not the
    // generic 400 used for genuinely broken / truncated streams.
    let app = llmconduit::build_app(config_with_limit(4096)).await;
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from("x".repeat(8192)))
                .expect("request"),
        )
        .await
        .expect("response");

    assert_eq!(
        response.status().as_u16(),
        413,
        "length-less oversize must be 413, not 400"
    );
}

#[tokio::test]
async fn broken_under_limit_stream_is_400_not_413() {
    // A body that fails mid-read WITHOUT exceeding the cap is a truncated/broken
    // stream, not an oversize: it must map to 400, not 413. Proves the
    // classification keys on the actual `LengthLimitError`, not on whether a
    // Content-Length was present.
    let app = llmconduit::build_app(config_with_limit(1024 * 1024)).await;
    let stream = futures::stream::iter(vec![
        Ok::<_, std::io::Error>(Bytes::from_static(b"partial")),
        Err(std::io::Error::other("connection reset")),
    ]);
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from_stream(stream))
                .expect("request"),
        )
        .await
        .expect("response");

    assert_eq!(
        response.status().as_u16(),
        400,
        "broken under-cap stream must be 400, not 413"
    );
}

fn compress(encoding: &str, data: &[u8]) -> Vec<u8> {
    use std::io::Read as _;
    let mut out = Vec::new();
    match encoding {
        "gzip" => {
            flate2::read::GzEncoder::new(data, flate2::Compression::default())
                .read_to_end(&mut out)
                .expect("gzip encode");
        }
        "deflate" => {
            flate2::read::ZlibEncoder::new(data, flate2::Compression::default())
                .read_to_end(&mut out)
                .expect("deflate encode");
        }
        "br" => {
            brotli::CompressorReader::new(data, 4096, 5, 22)
                .read_to_end(&mut out)
                .expect("brotli encode");
        }
        "zstd" => out = zstd::encode_all(data, 3).expect("zstd encode"),
        other => panic!("no encoder for {other}"),
    }
    out
}

async fn encoded_request_status(
    app: axum::Router,
    method: &str,
    uri: &str,
    encoding: &str,
    body: Vec<u8>,
) -> u16 {
    app.oneshot(
        Request::builder()
            .method(method)
            .uri(uri)
            .header("content-type", "application/json")
            .header("content-encoding", encoding)
            .body(Body::from(body))
            .expect("request"),
    )
    .await
    .expect("response")
    .status()
    .as_u16()
}

async fn post_encoded_chat_status(app: axum::Router, encoding: &str, body: Vec<u8>) -> u16 {
    encoded_request_status(app, "POST", "/v1/chat/completions", encoding, body).await
}

#[tokio::test]
async fn compressed_body_that_decodes_over_the_limit_is_rejected_with_413() {
    // The compressed body is far below the cap and the decoded body far above
    // it, so only a bound on the decoded size can reject the request.
    let decoded = chat_body(256 * 1024);
    for encoding in ["gzip", "deflate", "br", "zstd"] {
        let encoded = compress(encoding, decoded.as_bytes());
        assert!(encoded.len() < 4096, "{encoding}: {}", encoded.len());
        let app = llmconduit::build_app(config_with_limit(4096)).await;

        let status = post_encoded_chat_status(app.clone(), encoding, encoded.clone()).await;
        assert_eq!(status, 413, "{encoding}");

        // The bound is applied where the body is decoded, before routing: a
        // route that never reads its body rejects the request too.
        let status = encoded_request_status(app, "GET", "/health", encoding, encoded).await;
        assert_eq!(status, 413, "{encoding}");
    }
}

#[tokio::test]
async fn compressed_body_that_decodes_within_the_limit_passes_the_size_gate() {
    let decoded = chat_body(1024);
    for encoding in ["gzip", "deflate", "br", "zstd"] {
        let encoded = compress(encoding, decoded.as_bytes());
        let app = llmconduit::build_app(config_with_limit(4096)).await;

        let status = post_encoded_chat_status(app, encoding, encoded).await;

        // The upstream is a closed port, so a decoded and parsed request ends
        // in an upstream error.
        assert_eq!(status, 502, "{encoding}");
    }
}

#[tokio::test]
async fn corrupt_compressed_body_is_400_and_unsupported_encoding_is_415() {
    for encoding in ["gzip", "deflate", "br", "zstd"] {
        let app = llmconduit::build_app(config_with_limit(4096)).await;
        let status =
            post_encoded_chat_status(app, encoding, b"not compressed data at all".to_vec()).await;
        assert_eq!(status, 400, "{encoding}");
    }

    // A truncated stream is corrupt data too.
    let mut truncated = compress("gzip", chat_body(1024).as_bytes());
    truncated.truncate(truncated.len() / 2);
    let app = llmconduit::build_app(config_with_limit(4096)).await;
    assert_eq!(post_encoded_chat_status(app, "gzip", truncated).await, 400);

    for encoding in ["compress", "snappy", "gzip, br"] {
        let app = llmconduit::build_app(config_with_limit(4096)).await;
        let status = post_encoded_chat_status(app, encoding, chat_body(16).into_bytes()).await;
        assert_eq!(status, 415, "{encoding}");
    }
}

/// Open a WebSocket to `/v1/responses` on a served `app`, send `payload` as
/// one masked frame with `opcode`, and return the text frames the server sends
/// before the connection ends.
async fn responses_ws_turn(app: axum::Router, opcode: u8, payload: &[u8]) -> Vec<String> {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app.into_make_service()).await;
    });
    let mut stream = tokio::net::TcpStream::connect(address).await.unwrap();
    stream
        .write_all(
            b"GET /v1/responses HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: Upgrade\r\n\
              Upgrade: websocket\r\nSec-WebSocket-Version: 13\r\n\
              Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n",
        )
        .await
        .unwrap();
    let mut head = Vec::new();
    while !head.ends_with(b"\r\n\r\n") {
        head.push(stream.read_u8().await.unwrap());
    }
    assert!(
        head.starts_with(b"HTTP/1.1 101"),
        "{}",
        String::from_utf8_lossy(&head)
    );

    let mask = [0x11u8, 0x22, 0x33, 0x44];
    let mut frame = vec![0x80 | opcode];
    match payload.len() {
        len if len < 126 => frame.push(0x80 | len as u8),
        len if len < 65536 => {
            frame.push(0x80 | 126);
            frame.extend_from_slice(&(len as u16).to_be_bytes());
        }
        len => {
            frame.push(0x80 | 127);
            frame.extend_from_slice(&(len as u64).to_be_bytes());
        }
    }
    frame.extend_from_slice(&mask);
    frame.extend(
        payload
            .iter()
            .enumerate()
            .map(|(i, byte)| byte ^ mask[i % 4]),
    );
    // The server may close the connection before it has read an oversized
    // frame to its end.
    let _ = stream.write_all(&frame).await;

    let mut frames = Vec::new();
    loop {
        let mut header = [0u8; 2];
        if stream.read_exact(&mut header).await.is_err() {
            break;
        }
        let len = match header[1] & 0x7f {
            126 => stream.read_u16().await.unwrap() as usize,
            127 => stream.read_u64().await.unwrap() as usize,
            len => len as usize,
        };
        let mut payload = vec![0u8; len];
        if stream.read_exact(&mut payload).await.is_err() {
            break;
        }
        match header[0] & 0x0f {
            0x1 => frames.push(String::from_utf8(payload).unwrap()),
            0x8 => break,
            _ => {}
        }
    }
    server.abort();
    frames
}

fn responses_body(input_len: usize) -> String {
    json!({"model": "test-model", "input": "x".repeat(input_len)}).to_string()
}

#[tokio::test]
async fn websocket_zstd_frame_that_decodes_over_the_limit_is_refused() {
    let encoded = compress("zstd", responses_body(256 * 1024).as_bytes());
    assert!(encoded.len() < 4096, "{}", encoded.len());
    let app = llmconduit::build_app(config_with_limit(4096)).await;

    let frames = responses_ws_turn(app, 0x2, &encoded).await;

    assert_eq!(frames.len(), 1, "{frames:?}");
    let failed: serde_json::Value = serde_json::from_str(&frames[0]).expect("frame JSON");
    assert_eq!(failed["type"], "response.failed");
    assert_eq!(
        failed["response"]["error"]["message"],
        "request body exceeds the 4096-byte limit"
    );
}

#[tokio::test]
async fn websocket_frame_over_the_limit_ends_the_connection_without_a_turn() {
    let app = llmconduit::build_app(config_with_limit(4096)).await;

    let frames = responses_ws_turn(app, 0x1, responses_body(8192).as_bytes()).await;

    assert_eq!(frames, Vec::<String>::new());
}

#[tokio::test]
async fn websocket_frames_within_the_limit_start_a_turn() {
    // The upstream is a closed port, so a request that passes the size bounds
    // runs a turn that fails upstream: the frames end in a failed response
    // whose message is not the size refusal.
    for (opcode, payload) in [
        (0x1, responses_body(1024).into_bytes()),
        (0x2, compress("zstd", responses_body(1024).as_bytes())),
    ] {
        let app = llmconduit::build_app(config_with_limit(4096)).await;

        let frames = responses_ws_turn(app, opcode, &payload).await;

        let last: serde_json::Value =
            serde_json::from_str(frames.last().expect("a terminal frame")).expect("frame JSON");
        assert_eq!(last["type"], "response.failed", "{frames:?}");
        let message = last["response"]["error"]["message"]
            .as_str()
            .unwrap_or_default();
        assert!(!message.contains("limit"), "{frames:?}");
        assert!(!message.contains("invalid request body"), "{frames:?}");
    }
}
