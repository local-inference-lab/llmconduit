use crate::adapters::anthropic_to_responses;
use crate::adapters::chat_completions;
use crate::adapters::chat_completions::ChatCompletionCollector;
use crate::adapters::chat_completions::ChatCompletionStreamConverter;
use crate::adapters::responses_to_anthropic::AnthropicStreamCollector;
use crate::adapters::responses_to_anthropic::AnthropicStreamConverter;
use crate::adapters::responses_to_chat;
use crate::debug_ui::debug_asset;
use crate::debug_ui::debug_image;
use crate::debug_ui::debug_index;
use crate::debug_ui::debug_upstreams;
use crate::debug_ui::debug_ws;
use crate::engine::Gateway;
use crate::error::AppError;
use crate::error::AppResult;
use crate::models::anthropic::AnthropicRequest;
use crate::models::anthropic::AnthropicThinking;
use crate::models::chat::ChatCompletionRequest;
use crate::models::chat::normalize_stop;
use crate::models::responses::ResponsesRequest;
use crate::monitor::ClientCapture;
use crate::monitor::DebugOrigin;
use crate::monitor::DebugPath;
use crate::monitor::DebugProtocol;
use crate::monitor::MonitorEventKind;
use crate::monitor::MonitorHub;
use crate::native::NativeRequest;
use crate::native::sse::SseEventReader;
use crate::native::sse::is_plain_event_stream;
use crate::proxy_headers::header_name_eq;
use crate::proxy_headers::is_hop_by_hop_header;
use crate::upstream::BackendChatRequest;
use crate::upstream::ProxyBody;
use crate::upstream::ProxyPayload;
use crate::upstream::ProxyRequest;
use crate::upstream::ProxyResponse;
use crate::upstream::ProxySurface;
use crate::upstream::RetryHint;
use axum::Json;
use axum::Router;
use axum::body::Body;
use axum::body::Bytes;
use axum::body::to_bytes;
use axum::extract::DefaultBodyLimit;
use axum::extract::FromRequest;
use axum::extract::Query;
use axum::extract::Request;
use axum::extract::State;
use axum::extract::ws::Message;
use axum::extract::ws::WebSocket;
use axum::extract::ws::WebSocketUpgrade;
use axum::extract::ws::rejection::WebSocketUpgradeRejection;
use axum::http::HeaderMap;
use axum::http::HeaderName;
use axum::http::HeaderValue;
use axum::http::StatusCode;
use axum::http::header;
use axum::middleware;
use axum::middleware::Next;
use axum::response::IntoResponse;
use axum::response::Response;
use axum::response::Sse;
use axum::routing::MethodFilter;
use axum::routing::get;
use axum::routing::on;
use axum::routing::post;
use futures::SinkExt;
use futures::StreamExt;
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::Value;
use sha2::Digest;
use sha2::Sha256;
use std::collections::BTreeMap;
use std::convert::Infallible;
use std::io::Read;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use uuid::Uuid;

const API_LOG_PAYLOAD_DUMP_LIMIT_BYTES: usize = 16 * 1024;
const API_LOG_PREVIEW_CHARS: usize = 160;
const UNKNOWN_MODEL_CREATED_AT: &str = "1970-01-01T00:00:00Z";

#[derive(Debug, Clone, Copy, Default)]
pub struct RouterOptions {
    pub with_debug_ui: bool,
}

pub fn build_router(gateway: Arc<Gateway>, options: RouterOptions) -> Router {
    // Read before `gateway` is moved into `.with_state(...)` below. The
    // configured cap (default 10 MiB) replaces axum's stock 2 MiB
    // `DefaultBodyLimit`, so the inbound body limit is the operator's choice.
    let max_request_body_bytes = gateway.config().max_request_body_bytes;
    let router = Router::new()
        .route("/v1/responses", post(post_responses).get(get_responses))
        .route("/v1/messages", post(post_messages))
        .route("/v1/messages/count_tokens", post(post_count_tokens))
        .route("/v1/messages", on(MethodFilter::HEAD, probe_messages))
        .route("/v1/messages", on(MethodFilter::OPTIONS, probe_messages))
        .route("/v1/chat/completions", post(post_chat_completions))
        .route("/v1/completions", post(post_completions))
        .route("/v1/models", get(get_models))
        .route("/health", get(get_health))
        .route("/", get(get_root));

    let router = if options.with_debug_ui {
        router
            .route("/debug", get(debug_index))
            .route("/debug/{asset}", get(debug_asset))
            .route("/debug/images/{hash}", get(debug_image))
            .route("/debug/upstreams", get(debug_upstreams))
            .route("/debug/ws", get(debug_ws))
    } else {
        router
    };

    router
        .fallback(api_not_found)
        // `log_api_call` enforces the inbound body cap as a hard memory bound for
        // every route (Content-Length precheck + capped buffered read), so an
        // oversized upload is rejected with 413 before it can be buffered. The
        // `DefaultBodyLimit` makes the POST handlers' JSON/Bytes extractors agree
        // on that same ceiling instead of axum's stock 2 MiB default. Both read
        // the single configured value (`max_request_body_bytes`, which the
        // middleware reads from the same gateway config).
        .layer(middleware::from_fn_with_state(
            Arc::clone(&gateway),
            log_api_call,
        ))
        .layer(DefaultBodyLimit::max(max_request_body_bytes))
        .with_state(gateway)
}

/// Why a compressed request body was not decoded.
#[derive(Debug, PartialEq, Eq)]
enum DecodeError {
    /// The `Content-Encoding` names a coding this gateway does not decode.
    Unsupported(String),
    /// The body is not valid data in the declared coding.
    Corrupt(String),
    /// The decoded body is larger than the limit.
    TooLarge,
}

/// Inbound `Content-Encoding` decompression. codex-tui 0.145+ zstd-compresses
/// Responses request bodies (`enable_request_compression`); without this the
/// `Json` extractor parses still-compressed bytes and rejects with
/// `expected value at line 1 column 1`. Bodies are already fully buffered by
/// `log_api_call`, so this decodes synchronously in place. `identity`/absent ⇒
/// passthrough.
///
/// The decoded body is at most `limit` bytes: decoding stops one byte past the
/// limit, so a small body that expands without bound is rejected without being
/// held in memory.
fn decode_content_encoding(
    body: &Bytes,
    encoding: &str,
    limit: usize,
) -> Result<Bytes, DecodeError> {
    let enc = encoding.trim().to_ascii_lowercase();
    if enc.is_empty() || enc == "identity" {
        return Ok(body.clone());
    }
    let decoded = match enc.as_str() {
        "gzip" => read_bounded(flate2::read::GzDecoder::new(&body[..]), limit),
        "deflate" => read_bounded(flate2::read::ZlibDecoder::new(&body[..]), limit),
        "br" => read_bounded(brotli::Decompressor::new(&body[..], 4096), limit),
        "zstd" => read_bounded(
            zstd::stream::read::Decoder::new(&body[..])
                .map_err(|err| DecodeError::Corrupt(err.to_string()))?,
            limit,
        ),
        other => return Err(DecodeError::Unsupported(other.to_string())),
    }?;
    Ok(Bytes::from(decoded))
}

/// Read `decoder` to its end, failing once it yields more than `limit` bytes.
fn read_bounded(decoder: impl Read, limit: usize) -> Result<Vec<u8>, DecodeError> {
    let mut decoded = Vec::new();
    // Reading one byte past the limit tells a body of exactly `limit` bytes
    // from a larger one.
    decoder
        .take((limit as u64).saturating_add(1))
        .read_to_end(&mut decoded)
        .map_err(|err| DecodeError::Corrupt(err.to_string()))?;
    if decoded.len() > limit {
        return Err(DecodeError::TooLarge);
    }
    Ok(decoded)
}

/// Parse the inbound `Content-Length` as a byte count, if present and valid.
fn content_length(headers: &HeaderMap) -> Option<u64> {
    headers
        .get(header::CONTENT_LENGTH)?
        .to_str()
        .ok()?
        .trim()
        .parse::<u64>()
        .ok()
}

/// 413 response for an inbound body that exceeds `limit_bytes`.
fn payload_too_large(limit_bytes: usize) -> Response {
    (
        StatusCode::PAYLOAD_TOO_LARGE,
        format!("request body exceeds the {limit_bytes}-byte limit"),
    )
        .into_response()
}

/// True when an `axum::body::to_bytes` error is an over-cap length-limit
/// rejection (the inbound body exceeded the configured byte cap), as opposed to
/// a truncated or otherwise broken stream. `to_bytes` collects the body through
/// `http_body_util::Limited`, which surfaces a `LengthLimitError` in the error
/// source chain on overflow — so the classification is exact and does not depend
/// on whether a `Content-Length` was sent.
fn is_length_limit_error(err: &axum::Error) -> bool {
    let mut source = std::error::Error::source(err);
    while let Some(cause) = source {
        if cause.is::<http_body_util::LengthLimitError>() {
            return true;
        }
        source = cause.source();
    }
    false
}

async fn log_api_call(
    State(gateway): State<Arc<Gateway>>,
    request: Request,
    next: Next,
) -> Response {
    let api_call_id = format!("api_{}", Uuid::new_v4().simple());
    let method = request.method().clone();
    let uri = request.uri().clone();
    let headers = request.headers().clone();
    let started_at = Instant::now();

    // The configurable inbound body cap (default 10 MiB), read from the gateway
    // config — the same value `build_router` hands `DefaultBodyLimit::max`, so the
    // middleware's buffered-read cap and the POST extractors' ceiling never diverge.
    let max_request_body_bytes = gateway.config().max_request_body_bytes;

    // Reject before buffering when the declared Content-Length already exceeds
    // the inbound cap: a hostile multi-hundred-MiB upload is refused with 413
    // without reading a byte. `DefaultBodyLimit` (checked later by the JSON
    // extractor) cannot bound memory here because this middleware buffers the
    // whole body for logging first — so the cap is also enforced at the read
    // below for bodies that arrive without a (trustworthy) Content-Length.
    let declared_length = content_length(&headers);
    if let Some(declared) = declared_length
        && declared > max_request_body_bytes as u64
    {
        tracing::warn!(
            api_call_id = %api_call_id,
            method = %method,
            path = %uri.path(),
            content_length = declared,
            limit_bytes = max_request_body_bytes,
            "rejected oversized inbound API request: Content-Length over limit"
        );
        return payload_too_large(max_request_body_bytes);
    }

    let (mut parts, body) = request.into_parts();
    // Cap the buffered read at the configured limit (not a fixed ceiling) so a
    // chunked / length-less body cannot grow memory past the cap. An over-cap
    // body surfaces a `LengthLimitError` -> 413 oversize; any other read failure
    // (truncated / broken stream) -> 400. The classification is exact, so it is
    // correct even for length-less bodies that lacked the Content-Length precheck.
    let body_bytes = match to_bytes(body, max_request_body_bytes).await {
        Ok(bytes) => bytes,
        Err(err) => {
            if is_length_limit_error(&err) {
                tracing::warn!(
                    api_call_id = %api_call_id,
                    method = %method,
                    path = %uri.path(),
                    limit_bytes = max_request_body_bytes,
                    error = %err,
                    "rejected inbound API request: body exceeded limit"
                );
                return payload_too_large(max_request_body_bytes);
            }
            tracing::warn!(
                api_call_id = %api_call_id,
                method = %method,
                path = %uri.path(),
                error = %err,
                "failed to read inbound API request body"
            );
            return (
                StatusCode::BAD_REQUEST,
                format!("failed to read request body: {err}"),
            )
                .into_response();
        }
    };

    // Inbound `Content-Encoding` decompression (codex-tui 0.145+ sends
    // `Content-Encoding: zstd` for Responses bodies). Decoded here, before the
    // log and body-summary seams, so every downstream
    // consumer — including the `Json<...>` extractor on the rebuilt request —
    // sees plain JSON bytes. The `Content-Encoding` header is stripped and
    // `Content-Length` is corrected so the rebuilt request is self-consistent
    // (the upstream builds its own request from the parsed body, so forwarding
    // the inbound `Content-Encoding` would make the upstream double-decode).
    let body_bytes = match headers
        .get(header::CONTENT_ENCODING)
        .and_then(|v| v.to_str().ok())
    {
        Some(encoding) if !encoding.trim().eq_ignore_ascii_case("identity") => {
            match decode_content_encoding(&body_bytes, encoding, max_request_body_bytes) {
                Ok(decoded) => decoded,
                Err(err) => {
                    tracing::warn!(
                        api_call_id = %api_call_id,
                        method = %method,
                        path = %uri.path(),
                        content_encoding = %encoding,
                        limit_bytes = max_request_body_bytes,
                        error = ?err,
                        "rejected inbound API request: Content-Encoding not decoded"
                    );
                    return match err {
                        DecodeError::Unsupported(encoding) => (
                            StatusCode::UNSUPPORTED_MEDIA_TYPE,
                            format!("unsupported Content-Encoding: {encoding}"),
                        )
                            .into_response(),
                        DecodeError::Corrupt(detail) => (
                            StatusCode::BAD_REQUEST,
                            format!("failed to decode Content-Encoding {encoding}: {detail}"),
                        )
                            .into_response(),
                        DecodeError::TooLarge => payload_too_large(max_request_body_bytes),
                    };
                }
            }
        }
        _ => body_bytes,
    };
    // `parts.headers` owns the headers of the rebuilt request; strip
    // `Content-Encoding` (already decoded) and fix `Content-Length` so the
    // axum extractors and any downstream reader see the true decoded size.
    parts.headers.remove(header::CONTENT_ENCODING);
    if let Ok(len) = HeaderValue::from_str(&body_bytes.len().to_string()) {
        parts.headers.insert(header::CONTENT_LENGTH, len);
    }

    let body_sha256 = hex::encode(Sha256::digest(&body_bytes));
    let body_summary = summarize_api_body(uri.path(), &body_bytes);
    tracing::info!(
        api_call_id = %api_call_id,
        method = %method,
        path = %uri.path(),
        query = uri.query().unwrap_or(""),
        content_type = %header_for_log(&headers, header::CONTENT_TYPE.as_str()),
        user_agent = %header_for_log(&headers, header::USER_AGENT.as_str()),
        anthropic_version = %header_for_log(&headers, "anthropic-version"),
        anthropic_beta = %header_for_log(&headers, "anthropic-beta"),
        openai_beta = %header_for_log(&headers, "openai-beta"),
        request_id = %header_for_log(&headers, "x-request-id"),
        authorization_present = headers.contains_key(header::AUTHORIZATION),
        x_api_key_present = headers.contains_key("x-api-key"),
        body_bytes = body_bytes.len(),
        body_sha256 = %body_sha256,
        body_summary = %body_summary,
        "inbound API request"
    );
    if body_bytes.len() <= API_LOG_PAYLOAD_DUMP_LIMIT_BYTES {
        tracing::info!(
            api_call_id = %api_call_id,
            method = %method,
            path = %uri.path(),
            body_payload = %payload_for_log(&body_bytes),
            "inbound API request payload"
        );
    }

    let request = Request::from_parts(parts, Body::from(body_bytes));
    let response = next.run(request).await;
    // Per-request model-resolution audit: the handler tags the response with the
    // served model (and the requested model when it differs) via
    // `with_model_headers`; echo both here so every response record shows whether
    // a model fell back — un-throttled, unlike the engine WARN. `requested_model`
    // is empty when the requested model was served as-is.
    let served_model = header_for_log(response.headers(), "x-llmconduit-model").to_string();
    let requested_model = header_for_log(response.headers(), "x-llmconduit-requested").to_string();
    tracing::info!(
        api_call_id = %api_call_id,
        method = %method,
        path = %uri.path(),
        status = response.status().as_u16(),
        served_model = %served_model,
        requested_model = %requested_model,
        elapsed_ms = started_at.elapsed().as_millis(),
        "inbound API response prepared"
    );
    response
}

async fn api_not_found() -> Response {
    (StatusCode::NOT_FOUND, "not found").into_response()
}

fn probe_response(allow: &str) -> Response {
    let mut response = StatusCode::NO_CONTENT.into_response();
    response.headers_mut().insert(
        header::ALLOW,
        HeaderValue::try_from(allow).expect("valid header value"),
    );
    response
}

async fn probe_messages() -> Response {
    probe_response("POST, HEAD, OPTIONS")
}

async fn get_health() -> Response {
    (
        StatusCode::OK,
        Json(serde_json::json!({"status": "healthy"})),
    )
        .into_response()
}

async fn get_root() -> Response {
    (StatusCode::OK, Json(serde_json::json!({"status": "ok"}))).into_response()
}

fn header_for_log(headers: &HeaderMap, name: &str) -> String {
    headers
        .get(name)
        .and_then(|value| value.to_str().ok())
        .map(compact_for_log)
        .unwrap_or_default()
}

fn summarize_api_body(path: &str, body: &Bytes) -> String {
    if body.is_empty() {
        return "empty".to_string();
    }
    match serde_json::from_slice::<Value>(body) {
        Ok(value) => summarize_json_api_body(path, &value),
        Err(err) => {
            // Redact image URIs from the raw preview before logging: a
            // non-JSON body can embed a `data:`/signed image URL.
            let preview = crate::redaction::redact_image_uris(&String::from_utf8_lossy(body));
            format!(
                "non_json parse_error={} preview={}",
                compact_for_log(&err.to_string()),
                compact_for_log(&preview)
            )
        }
    }
}

fn payload_for_log(body: &Bytes) -> String {
    match serde_json::from_slice::<Value>(body) {
        Ok(mut value) => {
            redact_payload_secrets(&mut value);
            // An inbound body under the dump limit would otherwise log raw
            // `data:` image bytes / signed `image_url`s. Strip image URIs from
            // every remaining string via the shared redactor before
            // serializing, so no logged surface carries request image content.
            crate::redaction::redact_image_uris_in_value(&mut value);
            serde_json::to_string(&value)
                .unwrap_or_else(|_| "<failed to serialize json>".to_string())
        }
        Err(_) => {
            // Non-JSON body: strip image URIs from the raw text so a
            // `data:`/signed URL in a malformed/odd payload is not logged raw.
            crate::redaction::redact_image_uris(&String::from_utf8_lossy(body))
        }
    }
}

fn redact_payload_secrets(value: &mut Value) {
    // The sensitive-key list and the tree walk live in `crate::redaction`.
    crate::redaction::redact_payload_secrets_in_value(value);
}

fn summarize_json_api_body(path: &str, value: &Value) -> String {
    let Some(map) = value.as_object() else {
        return format!("json_type={}", json_type(value));
    };

    let mut parts = Vec::new();
    parts.push(format!(
        "keys={}",
        summarized_list(map.keys().cloned().collect(), 24)
    ));
    append_common_json_fields(&mut parts, map);

    if path.contains("/messages") {
        append_anthropic_json_summary(&mut parts, map);
    } else if path.contains("/responses") {
        append_responses_json_summary(&mut parts, map);
    } else if path.contains("/chat/completions") || path.ends_with("/completions") {
        append_chat_json_summary(&mut parts, map);
    } else {
        append_generic_json_summary(&mut parts, map);
    }

    parts.join(" ")
}

fn append_common_json_fields(parts: &mut Vec<String>, map: &serde_json::Map<String, Value>) {
    for key in [
        "model",
        "stream",
        "max_tokens",
        "max_output_tokens",
        "max_completion_tokens",
        "store",
        "parallel_tool_calls",
        "temperature",
        "top_p",
    ] {
        append_scalar_field(parts, map, key);
    }
    append_typed_field(parts, map, "tool_choice");
    append_typed_field(parts, map, "thinking");
    append_typed_field(parts, map, "reasoning");
}

fn append_anthropic_json_summary(parts: &mut Vec<String>, map: &serde_json::Map<String, Value>) {
    append_anthropic_system_summary(parts, map.get("system"));
    if let Some(messages) = map.get("messages").and_then(Value::as_array) {
        parts.push(format!("messages={}", messages.len()));
        append_anthropic_message_summary(parts, messages);
    }
    if let Some(tools) = map.get("tools").and_then(Value::as_array) {
        append_tool_summary(parts, "tools", tools);
    }
    append_metadata_summary(parts, map.get("metadata"));
    append_array_len(parts, map, "stop_sequences");
}

fn append_responses_json_summary(parts: &mut Vec<String>, map: &serde_json::Map<String, Value>) {
    if let Some(instructions) = map.get("instructions").and_then(Value::as_str) {
        parts.push(format!(
            "instructions_chars={}",
            instructions.chars().count()
        ));
    }
    match map.get("input") {
        Some(Value::String(text)) => {
            parts.push("input=string".to_string());
            parts.push(format!("input_chars={}", text.chars().count()));
        }
        Some(Value::Array(items)) => {
            parts.push(format!("input_items={}", items.len()));
            append_responses_input_summary(parts, items);
        }
        Some(other) => {
            parts.push(format!("input_type={}", json_type(other)));
        }
        None => {}
    }
    if let Some(tools) = map.get("tools").and_then(Value::as_array) {
        append_tool_summary(parts, "tools", tools);
    }
    append_array_len(parts, map, "include");
    append_metadata_summary(parts, map.get("metadata"));
}

fn append_chat_json_summary(parts: &mut Vec<String>, map: &serde_json::Map<String, Value>) {
    if let Some(messages) = map.get("messages").and_then(Value::as_array) {
        parts.push(format!("messages={}", messages.len()));
        append_chat_message_summary(parts, messages);
    }
    if let Some(tools) = map.get("tools").and_then(Value::as_array) {
        append_tool_summary(parts, "tools", tools);
    }
    append_typed_field(parts, map, "response_format");
    append_typed_field(parts, map, "stream_options");
}

fn append_generic_json_summary(parts: &mut Vec<String>, map: &serde_json::Map<String, Value>) {
    if let Some(messages) = map.get("messages").and_then(Value::as_array) {
        parts.push(format!("messages={}", messages.len()));
        append_chat_message_summary(parts, messages);
    }
    match map.get("input") {
        Some(Value::String(text)) => {
            parts.push("input=string".to_string());
            parts.push(format!("input_chars={}", text.chars().count()));
        }
        Some(Value::Array(items)) => {
            parts.push(format!("input_items={}", items.len()));
        }
        _ => {}
    }
    if let Some(tools) = map.get("tools").and_then(Value::as_array) {
        append_tool_summary(parts, "tools", tools);
    }
}

fn append_anthropic_system_summary(parts: &mut Vec<String>, system: Option<&Value>) {
    match system {
        Some(Value::String(text)) => {
            parts.push("system=string".to_string());
            parts.push(format!("system_chars={}", text.chars().count()));
        }
        Some(Value::Array(blocks)) => {
            let mut text_chars = 0usize;
            let mut counts = BTreeMap::new();
            for block in blocks {
                let kind = typed_json_value(block);
                increment_count(&mut counts, kind);
                if let Some(text) = block.get("text").and_then(Value::as_str) {
                    text_chars += text.chars().count();
                }
            }
            parts.push(format!("system_blocks={}", blocks.len()));
            parts.push(format!("system_chars={text_chars}"));
            push_counts(parts, "system_block_types", &counts);
        }
        Some(other) => {
            parts.push(format!("system_type={}", json_type(other)));
        }
        None => {}
    }
}

fn append_anthropic_message_summary(parts: &mut Vec<String>, messages: &[Value]) {
    let mut roles = Vec::new();
    let mut content_counts = BTreeMap::new();
    let mut text_chars = 0usize;

    for message in messages {
        roles.push(
            message
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_string(),
        );
        if let Some(content) = message.get("content") {
            accumulate_anthropic_content(content, &mut text_chars, &mut content_counts);
        }
    }

    parts.push(format!("message_roles={}", summarized_list(roles, 16)));
    parts.push(format!("message_text_chars={text_chars}"));
    push_counts(parts, "message_content", &content_counts);
}

fn append_chat_message_summary(parts: &mut Vec<String>, messages: &[Value]) {
    let mut roles = Vec::new();
    let mut content_counts = BTreeMap::new();
    let mut text_chars = 0usize;
    let mut tool_calls = 0usize;

    for message in messages {
        roles.push(
            message
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_string(),
        );
        if let Some(content) = message.get("content") {
            accumulate_chat_content(content, &mut text_chars, &mut content_counts);
        }
        tool_calls += message
            .get("tool_calls")
            .and_then(Value::as_array)
            .map(Vec::len)
            .unwrap_or(0);
    }

    parts.push(format!("message_roles={}", summarized_list(roles, 16)));
    parts.push(format!("message_text_chars={text_chars}"));
    parts.push(format!("message_tool_calls={tool_calls}"));
    push_counts(parts, "message_content", &content_counts);
}

fn append_responses_input_summary(parts: &mut Vec<String>, items: &[Value]) {
    let mut roles = Vec::new();
    let mut item_counts = BTreeMap::new();
    let mut text_chars = 0usize;

    for item in items {
        let item_type = item.get("type").and_then(Value::as_str).unwrap_or_else(|| {
            if item.get("role").is_some() {
                "message"
            } else {
                "unknown"
            }
        });
        increment_count(&mut item_counts, item_type.to_string());
        if let Some(role) = item.get("role").and_then(Value::as_str) {
            roles.push(role.to_string());
        }
        if let Some(content) = item.get("content") {
            accumulate_responses_content(content, &mut text_chars);
        }
    }

    parts.push(format!("input_roles={}", summarized_list(roles, 16)));
    parts.push(format!("input_text_chars={text_chars}"));
    push_counts(parts, "input_item_types", &item_counts);
}

fn accumulate_anthropic_content(
    content: &Value,
    text_chars: &mut usize,
    counts: &mut BTreeMap<String, usize>,
) {
    match content {
        Value::String(text) => {
            *text_chars += text.chars().count();
            increment_count(counts, "string".to_string());
        }
        Value::Array(blocks) => {
            for block in blocks {
                let kind = typed_json_value(block);
                increment_count(counts, kind.clone());
                match kind.as_str() {
                    "text" => {
                        if let Some(text) = block.get("text").and_then(Value::as_str) {
                            *text_chars += text.chars().count();
                        }
                    }
                    "thinking" => {
                        if let Some(text) = block.get("thinking").and_then(Value::as_str) {
                            *text_chars += text.chars().count();
                        }
                    }
                    "tool_result" => {
                        if let Some(nested) = block.get("content") {
                            accumulate_anthropic_content(nested, text_chars, counts);
                        }
                    }
                    _ => {}
                }
            }
        }
        other => {
            increment_count(counts, json_type(other).to_string());
        }
    }
}

fn accumulate_chat_content(
    content: &Value,
    text_chars: &mut usize,
    counts: &mut BTreeMap<String, usize>,
) {
    match content {
        Value::String(text) => {
            *text_chars += text.chars().count();
            increment_count(counts, "string".to_string());
        }
        Value::Array(parts) => {
            for part in parts {
                let kind = typed_json_value(part);
                increment_count(counts, kind.clone());
                if let Some(text) = part.get("text").and_then(Value::as_str) {
                    *text_chars += text.chars().count();
                }
            }
        }
        other => {
            increment_count(counts, json_type(other).to_string());
        }
    }
}

fn accumulate_responses_content(content: &Value, text_chars: &mut usize) {
    match content {
        Value::String(text) => {
            *text_chars += text.chars().count();
        }
        Value::Array(parts) => {
            for part in parts {
                for key in ["text", "input_text", "output_text"] {
                    if let Some(text) = part.get(key).and_then(Value::as_str) {
                        *text_chars += text.chars().count();
                    }
                }
            }
        }
        _ => {}
    }
}

fn append_tool_summary(parts: &mut Vec<String>, label: &str, tools: &[Value]) {
    let names = tools
        .iter()
        .filter_map(tool_name_for_summary)
        .collect::<Vec<_>>();
    parts.push(format!("{label}={}", tools.len()));
    if !names.is_empty() {
        parts.push(format!("{label}_names={}", summarized_list(names, 12)));
    }
}

fn tool_name_for_summary(tool: &Value) -> Option<String> {
    tool.get("name")
        .and_then(Value::as_str)
        .or_else(|| {
            tool.get("function")
                .and_then(|function| function.get("name"))
                .and_then(Value::as_str)
        })
        .map(ToString::to_string)
}

fn append_metadata_summary(parts: &mut Vec<String>, metadata: Option<&Value>) {
    if let Some(Value::Object(map)) = metadata {
        parts.push(format!(
            "metadata_keys={}",
            summarized_list(map.keys().cloned().collect(), 16)
        ));
    }
}

fn append_array_len(parts: &mut Vec<String>, map: &serde_json::Map<String, Value>, key: &str) {
    if let Some(values) = map.get(key).and_then(Value::as_array) {
        parts.push(format!("{key}={}", values.len()));
    }
}

fn append_scalar_field(parts: &mut Vec<String>, map: &serde_json::Map<String, Value>, key: &str) {
    if let Some(value) = map.get(key).and_then(scalar_for_log) {
        parts.push(format!("{key}={value}"));
    }
}

fn append_typed_field(parts: &mut Vec<String>, map: &serde_json::Map<String, Value>, key: &str) {
    if let Some(value) = map.get(key) {
        parts.push(format!("{key}={}", typed_json_value(value)));
    }
}

fn typed_json_value(value: &Value) -> String {
    match value {
        Value::Object(map) => map
            .get("type")
            .and_then(Value::as_str)
            .map(ToString::to_string)
            .unwrap_or_else(|| "object".to_string()),
        Value::Array(_) => "array".to_string(),
        Value::String(text) => compact_for_log(text),
        other => json_type(other).to_string(),
    }
}

fn scalar_for_log(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => Some(compact_for_log(text)),
        Value::Number(number) => Some(number.to_string()),
        Value::Bool(flag) => Some(flag.to_string()),
        Value::Null => Some("null".to_string()),
        Value::Array(_) | Value::Object(_) => None,
    }
}

fn push_counts(parts: &mut Vec<String>, label: &str, counts: &BTreeMap<String, usize>) {
    if counts.is_empty() {
        return;
    }
    let values = counts
        .iter()
        .map(|(key, count)| format!("{key}:{count}"))
        .collect::<Vec<_>>();
    parts.push(format!("{label}={}", summarized_list(values, 16)));
}

fn increment_count(counts: &mut BTreeMap<String, usize>, key: String) {
    *counts.entry(key).or_default() += 1;
}

fn summarized_list(mut values: Vec<String>, max: usize) -> String {
    let total = values.len();
    values.truncate(max);
    if total > max {
        values.push(format!("+{}", total - max));
    }
    format!("[{}]", values.join(","))
}

fn compact_for_log(value: &str) -> String {
    let mut compact = String::new();
    for ch in value.chars().take(API_LOG_PREVIEW_CHARS) {
        if ch.is_control() {
            compact.push(' ');
        } else {
            compact.push(ch);
        }
    }
    if value.chars().count() > API_LOG_PREVIEW_CHARS {
        compact.push_str("...");
    }
    compact
}

fn json_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "bool",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// The buffered body of an inbound request with the rest of the request. The
/// `log_api_call` middleware has already read and decoded the body, so this
/// only takes the bytes back out.
async fn split_request(request: Request) -> Result<(http::request::Parts, Bytes), Response> {
    let (parts, body) = request.into_parts();
    match to_bytes(body, usize::MAX).await {
        Ok(bytes) => Ok((parts, bytes)),
        Err(err) => Err((
            StatusCode::BAD_REQUEST,
            format!("failed to read request body: {err}"),
        )
            .into_response()),
    }
}

/// Deserialize a request body through axum's `Json` extractor, so a request
/// that is not forwarded natively is rejected with the extractor's own status
/// codes and bodies.
async fn typed_json<T: DeserializeOwned>(
    parts: http::request::Parts,
    body: Bytes,
) -> Result<T, Response> {
    Json::<T>::from_request(Request::from_parts(parts, Body::from(body)), &())
        .await
        .map(|Json(value)| value)
        .map_err(IntoResponse::into_response)
}

/// Whether `headers` declare a JSON body, by the rule of axum's `Json`
/// extractor: `application/json` or an `application/*+json` type.
fn has_json_content_type(headers: &HeaderMap) -> bool {
    headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .map(|value| {
            value
                .split(';')
                .next()
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase()
        })
        .is_some_and(|mime| {
            mime == "application/json"
                || (mime.starts_with("application/") && mime.ends_with("+json"))
        })
}

/// A request that is forwarded to an upstream in the client's own protocol.
struct NativePlan {
    /// The model the client named.
    requested: String,
    /// The model the gateway resolved it to. The upstream is selected for it.
    served: String,
    /// The client asked for a streamed response.
    stream: bool,
    request: NativeRequest,
}

/// Decide whether a request on `surface` is forwarded natively, before any
/// conversion. It is when all of these hold:
/// - every upstream that may receive a request for the model lists the
///   surface in `native_apis`;
/// - the request carries no hosted web-search tool while a search backend is
///   configured, because only the engine runs that tool (without a search
///   backend the tool is stripped from the forwarded body);
/// - the model's profile has no `roles` policy, which reshapes messages and
///   exists only on the engine path.
///
/// `None` sends the request down the engine path, which also reports every
/// problem with the request itself.
///
/// A natively forwarded request gets none of the engine's turn handling:
/// context-overflow shrink-and-retry, unknown-tool repair, context budgeting,
/// and reasoning suppression. The response is the upstream's own, including
/// the model name in its body.
async fn native_plan(gateway: &Gateway, surface: ProxySurface, body: &Bytes) -> Option<NativePlan> {
    let config = gateway.config();
    if !config.lists_native_api(surface.native_api()?) {
        return None;
    }
    let Value::Object(body) = serde_json::from_slice::<Value>(body).ok()? else {
        return None;
    };
    let requested = match body.get("model") {
        None => String::new(),
        Some(Value::String(model)) => model.clone(),
        Some(_) => return None,
    };
    let served = gateway.resolve_request_model(&requested).await.ok()?;
    if !gateway.upstream_client().serves_natively(&served, surface) {
        return None;
    }
    if config
        .resolve_roles_config_for_resolved_model(&requested, &served)
        .is_some()
    {
        return None;
    }
    let hosted_search = crate::native::has_hosted_search(surface, &body);
    if hosted_search && config.brave_api_key.is_some() {
        return None;
    }
    Some(NativePlan {
        stream: body.get("stream").and_then(Value::as_bool).unwrap_or(false),
        request: NativeRequest {
            system_prompt_prefix: config
                .resolve_system_prompt_prefix_for_resolved_model(&requested, &served),
            strip_hosted_search: hosted_search,
            body,
        },
        requested,
        served,
    })
}

/// The client's `User-Agent`, or an empty string.
fn user_agent(headers: &HeaderMap) -> &str {
    headers
        .get(header::USER_AGENT)
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default()
}

/// What the debug hub is told about a request that arrived on `protocol` and
/// is not forwarded natively. `None` while the hub is disabled.
fn client_capture(
    gateway: &Gateway,
    protocol: DebugProtocol,
    user_agent: &str,
    body: &Bytes,
) -> Option<ClientCapture> {
    gateway.monitor_hub().is_enabled().then(|| ClientCapture {
        origin: DebugOrigin::new(protocol, DebugPath::Engine, user_agent, false),
        body: body.clone(),
    })
}

/// Report a request that was refused with `status` before any turn started.
/// `capture` is `None` when the hub is disabled or the turn that did start
/// reports itself.
fn report_refused(
    gateway: &Gateway,
    capture: Option<ClientCapture>,
    status: StatusCode,
    message: &str,
) {
    let Some(capture) = capture else {
        return;
    };
    let monitor = gateway.monitor_hub();
    let response_id = format!("resp_{}", Uuid::new_v4().simple());
    monitor.emit(
        &response_id,
        crate::monitor::bytes_started_event(&capture.body, capture.origin),
    );
    monitor.emit(
        &response_id,
        crate::monitor::client_request_event(&capture.body),
    );
    monitor.emit(
        &response_id,
        MonitorEventKind::ResponseMeta {
            http_status: Some(status.as_u16()),
            finish_reason: None,
        },
    );
    monitor.emit(
        &response_id,
        MonitorEventKind::Failed {
            message: message.to_string(),
        },
    );
}

/// Longest rejection body quoted in the debug hub's report of it.
const REJECTION_BODY_LIMIT: usize = 16 * 1024;

/// [`report_refused`] for a request whose body the typed extractor rejected.
/// Returns the rejection with its body intact.
async fn report_rejection(
    gateway: &Gateway,
    capture: Option<ClientCapture>,
    rejection: Response,
) -> Response {
    if capture.is_none() {
        return rejection;
    }
    let (parts, body) = rejection.into_parts();
    let bytes = to_bytes(body, REJECTION_BODY_LIMIT)
        .await
        .unwrap_or_default();
    report_refused(
        gateway,
        capture,
        parts.status,
        &String::from_utf8_lossy(&bytes),
    );
    Response::from_parts(parts, Body::from(bytes))
}

/// The debug-hub protocol of a request forwarded on `surface` over HTTP.
fn debug_protocol(surface: ProxySurface) -> DebugProtocol {
    match surface {
        ProxySurface::Completions => DebugProtocol::Completions,
        ProxySurface::Chat => DebugProtocol::Chat,
        ProxySurface::Messages | ProxySurface::MessagesCountTokens => DebugProtocol::Messages,
        ProxySurface::Responses => DebugProtocol::Responses,
    }
}

/// Report the response to a forwarded request to the debug hub under
/// `response_id`: a relayed response is observed as its body passes, and a
/// request no upstream answered is reported as failed. Without a response id
/// the result is returned as it is.
fn observe_forwarded(
    monitor: MonitorHub,
    response_id: Option<String>,
    surface: ProxySurface,
    result: AppResult<ProxyResponse>,
) -> AppResult<ProxyResponse> {
    let Some(response_id) = response_id else {
        return result;
    };
    match result {
        Ok(mut response) => {
            let body = std::mem::replace(&mut response.body, Box::pin(futures::stream::empty()));
            response.body = crate::native::observe::observe_response(
                monitor,
                response_id,
                surface,
                response.status,
                is_plain_event_stream(&response.headers),
                body,
            );
            Ok(response)
        }
        Err(err) => {
            monitor.emit(
                &response_id,
                MonitorEventKind::ResponseMeta {
                    http_status: Some(err.status.as_u16()),
                    finish_reason: None,
                },
            );
            monitor.emit(
                response_id,
                MonitorEventKind::Failed {
                    message: err.to_string(),
                },
            );
            Err(err)
        }
    }
}

/// Forward a native request and return the upstream's response. With the
/// debug UI on, the request and the relayed response are reported to it under
/// a generated response id as arriving on `protocol` from `client_agent`, or
/// from the `User-Agent` among `headers` when none is given; a token count is
/// not a generation and is not reported.
async fn forward_native(
    gateway: &Gateway,
    surface: ProxySurface,
    protocol: DebugProtocol,
    client_agent: Option<&HeaderValue>,
    headers: HeaderMap,
    plan: NativePlan,
) -> AppResult<ProxyResponse> {
    let monitor = gateway.monitor_hub();
    let response_id = (monitor.is_enabled() && surface != ProxySurface::MessagesCountTokens)
        .then(|| format!("resp_{}", Uuid::new_v4().simple()));
    if let Some(response_id) = &response_id {
        crate::native::observe::emit_request(
            &monitor,
            response_id,
            &plan.request.body,
            DebugOrigin::new(
                protocol,
                DebugPath::Native,
                client_agent
                    .and_then(|agent| agent.to_str().ok())
                    .unwrap_or_else(|| user_agent(&headers)),
                plan.stream,
            ),
        );
    }
    tracing::info!(
        surface = ?surface,
        requested_model = %plan.requested,
        served_model = %plan.served,
        stream = plan.stream,
        "forwarding request to the upstream in the client's protocol"
    );
    let result = gateway
        .upstream_client()
        .proxy(ProxyRequest {
            surface,
            headers,
            payload: ProxyPayload::Native(Arc::new(plan.request)),
            model: plan.served,
            stream: plan.stream,
            request_timeout: gateway.config().request_timeout,
            response_id: response_id.clone(),
            further_candidate: false,
            retry: RetryHint::default(),
        })
        .await;
    observe_forwarded(monitor, response_id, surface, result)
}

/// Forward a native request and relay the upstream's status, headers and body
/// bytes to the client.
async fn relay_native(
    gateway: &Gateway,
    surface: ProxySurface,
    headers: HeaderMap,
    plan: NativePlan,
) -> AppResult<Response> {
    let requested = plan.requested.clone();
    let served = plan.served.clone();
    let response = forward_native(
        gateway,
        surface,
        debug_protocol(surface),
        None,
        headers,
        plan,
    )
    .await?;
    Ok(with_model_headers(
        proxy_upstream_response(response),
        &requested,
        &served,
    ))
}

async fn post_responses(State(gateway): State<Arc<Gateway>>, request: Request) -> Response {
    let (parts, body) = match split_request(request).await {
        Ok(split) => split,
        Err(response) => return response,
    };
    if has_json_content_type(&parts.headers)
        && let Some(plan) = native_plan(&gateway, ProxySurface::Responses, &body).await
    {
        return relay_native(&gateway, ProxySurface::Responses, parts.headers, plan)
            .await
            .into_response();
    }
    let mut capture = client_capture(
        &gateway,
        DebugProtocol::Responses,
        user_agent(&parts.headers),
        &body,
    );
    match typed_json(parts, body).await {
        Ok(request) => match engine_responses(gateway.clone(), request, &mut capture).await {
            Ok(response) => response,
            Err(err) => {
                report_refused(&gateway, capture, err.status, &err.to_string());
                err.into_response()
            }
        },
        Err(rejection) => report_rejection(&gateway, capture, rejection).await,
    }
}

async fn engine_responses(
    gateway: Arc<Gateway>,
    request: ResponsesRequest,
    capture: &mut Option<ClientCapture>,
) -> AppResult<Response> {
    let requested = request.model.clone();
    let wants_stream = request.stream;
    if let Some(capture) = capture {
        capture.origin.stream = wants_stream;
    }
    let served = gateway.resolve_request_model(&request.model).await?;
    let stream = gateway.stream_responses_from(request, capture).await?;
    let response = if wants_stream {
        stream_responses_response(stream)
    } else {
        collect_responses_response(stream).await?
    };
    Ok(with_model_headers(response, &requested, &served))
}

/// `GET /v1/responses` — the OpenAI Responses WebSockets beta
/// (`openai-beta: responses_websockets=2026-02-06`). codex-tui 0.145+ attempts a
/// WS upgrade here first; on any non-101 it falls back to HTTPS POST, so the
/// SSE path remains the fallback.
///
/// Protocol (best-effort, reverse-engineered from the codex binary — the beta is
/// undocumented): after the 101, the client sends one frame carrying the
/// `ResponsesRequest` JSON — either a text frame (plain JSON) or a binary frame
/// (zstd-compressed JSON, mirroring codex's `enable_request_compression` HTTP
/// path). The server then streams `response.*` events as text frames, each a
/// single JSON object whose `type` field names the event (identical to the SSE
/// `data:` payload of the HTTP path), terminating on `response.completed`/
/// `failed`/`incomplete`/`error` and closing the socket.
///
/// A request that qualifies for native forwarding is POSTed to the upstream's
/// own `/v1/responses` and that stream's events become the frames
/// (`responses_ws_relay_native`). Every other request reuses the same engine
/// path as `post_responses` (`stream_responses`), so model resolution,
/// failover, and the tool loop are identical.
async fn get_responses(
    State(gateway): State<Arc<Gateway>>,
    headers: HeaderMap,
    upgrade: Result<WebSocketUpgrade, WebSocketUpgradeRejection>,
) -> Response {
    match upgrade {
        Ok(upgrade) => {
            // A request frame is bounded like a POST body.
            let max_request_body_bytes = gateway.config().max_request_body_bytes;
            // The upgrade request's `User-Agent` identifies the client of the
            // turn that follows on the socket to the debug hub.
            let user_agent = gateway
                .monitor_hub()
                .is_enabled()
                .then(|| headers.get(header::USER_AGENT).cloned())
                .flatten();
            upgrade
                .max_message_size(max_request_body_bytes)
                .max_frame_size(max_request_body_bytes)
                .on_upgrade(move |socket| responses_ws_serve(socket, gateway, user_agent))
                .into_response()
        }
        Err(_) => {
            // Plain GET without an `Upgrade: websocket` header. 426 tells the
            // client it must upgrade (or use POST); codex's WS attempt always
            // sends the upgrade header, so it takes the 101 branch.
            let mut resp = StatusCode::UPGRADE_REQUIRED.into_response();
            resp.headers_mut()
                .insert(header::ALLOW, HeaderValue::from_static("POST, GET"));
            resp
        }
    }
}

/// zstd magic number (`28 b5 2f fd`) — codex's compressed WS request frames
/// start with this. Used to decide whether a binary frame is zstd-compressed
/// JSON or raw JSON bytes.
const ZSTD_MAGIC: [u8; 4] = [0x28, 0xb5, 0x2f, 0xfd];

/// The Responses-WS socket loop. See [`get_responses`] for the protocol rationale.
async fn responses_ws_serve(
    socket: WebSocket,
    gateway: Arc<Gateway>,
    user_agent: Option<HeaderValue>,
) {
    // `split` so the inbound `recv` and outbound `send` can be raced in the same
    // `select!` without a double-`&mut` borrow conflict.
    let (mut sink, mut ws_rx) = socket.split();

    // 1. Read the request frame. Respond to Ping; ignore Pong; bail on
    //    Close/EOF. codex sends a single Text (JSON) or Binary (zstd JSON).
    //    The frame itself is bounded by the upgrade's message-size limit; a
    //    zstd frame is also bounded after decoding.
    let max_request_body_bytes = gateway.config().max_request_body_bytes;
    let request_bytes: Bytes = loop {
        match ws_rx.next().await {
            Some(Ok(Message::Text(t))) => break Bytes::copy_from_slice(t.as_bytes()),
            Some(Ok(Message::Binary(b))) => {
                break if b.starts_with(&ZSTD_MAGIC) {
                    match decode_content_encoding(&b, "zstd", max_request_body_bytes) {
                        Ok(decoded) => decoded,
                        Err(DecodeError::TooLarge) => {
                            let _ = send_responses_ws_error(
                                &mut sink,
                                "invalid_request",
                                &format!(
                                    "request body exceeds the {max_request_body_bytes}-byte limit"
                                ),
                            )
                            .await;
                            let _ = sink.send(Message::Close(None)).await;
                            return;
                        }
                        // Not actually zstd — let JSON parsing produce the error.
                        Err(_) => b,
                    }
                } else {
                    b
                };
            }
            Some(Ok(Message::Ping(p))) => {
                let _ = sink.send(Message::Pong(p)).await;
            }
            Some(Ok(Message::Pong(_))) => {}
            Some(Ok(Message::Close(_))) | None | Some(Err(_)) => return,
        }
    };

    // A request the upstream can take in the Responses protocol is forwarded
    // there, and the upstream's own events become the text frames.
    if let Some(plan) = native_plan(&gateway, ProxySurface::Responses, &request_bytes).await {
        responses_ws_relay_native(sink, ws_rx, &gateway, plan, user_agent).await;
        return;
    }
    let mut capture = client_capture(
        &gateway,
        DebugProtocol::ResponsesWs,
        user_agent
            .as_ref()
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default(),
        &request_bytes,
    );
    if let Some(capture) = &mut capture {
        capture.origin.stream = true;
    }

    // 2. Parse + force streaming (WS is inherently streaming; a non-stream
    //    `ResponsesRequest` would make the engine emit only the terminal
    //    `response.completed`, which is legal but not what a WS client expects).
    let mut request: ResponsesRequest = match serde_json::from_slice(&request_bytes) {
        Ok(r) => r,
        Err(err) => {
            let message = format!("invalid request body: {err}");
            report_refused(&gateway, capture, StatusCode::BAD_REQUEST, &message);
            let _ = send_responses_ws_error(&mut sink, "invalid_request", &message).await;
            let _ = sink.send(Message::Close(None)).await;
            return;
        }
    };
    request.stream = true;

    // 3. Run the turn through the same engine path as the HTTP POST.
    let event_stream = match gateway
        .clone()
        .stream_responses_from(request, &mut capture)
        .await
    {
        Ok(s) => s,
        Err(err) => {
            tracing::error!(status = %err.status, detail = %err, "request error");
            report_refused(&gateway, capture, err.status, &err.to_string());
            let _ = send_responses_ws_error(&mut sink, "internal_error", &err.client_message).await;
            let _ = sink.send(Message::Close(None)).await;
            return;
        }
    };

    // 4. Forward each `SseEvent` as a WS text frame (the JSON `data` object,
    //    which already carries `"type": "<event>"`). Race the engine stream
    //    against the client side so a client hang-up / Close cancels the turn
    //    promptly — mirrors the engine's `tx.closed()` cancellation invariant.
    let mut events = std::pin::pin!(event_stream);
    loop {
        tokio::select! {
            ev = events.next() => {
                match ev {
                    Some(event) => {
                        let terminal = matches!(
                            event.event.as_str(),
                            "response.completed"
                                | "response.failed"
                                | "response.incomplete"
                                | "response.error"
                        );
                        let payload = responses_wire_event_data(&event);
                        if sink.send(Message::Text(payload.into())).await.is_err() {
                            break;
                        }
                        if terminal {
                            let _ = sink.send(Message::Close(None)).await;
                            break;
                        }
                    }
                    None => {
                        // Engine stream ended without a terminal event (shouldn't
                        // happen for a well-formed turn, but don't hang).
                        let _ = sink.send(Message::Close(None)).await;
                        break;
                    }
                }
            }
            msg = ws_rx.next() => {
                match msg {
                    Some(Ok(Message::Ping(p))) => {
                        let _ = sink.send(Message::Pong(p)).await;
                    }
                    Some(Ok(Message::Pong(_))) => {}
                    Some(Ok(Message::Close(_))) | None | Some(Err(_)) => break,
                    // A mid-turn Text/Binary frame from the client is unexpected;
                    // ignore it rather than tearing down a working turn.
                    Some(Ok(_)) => {}
                }
            }
        }
    }
}

/// Longest upstream error body quoted in a WebSocket `response.failed` frame.
const WS_UPSTREAM_ERROR_BODY_LIMIT: usize = 16 * 1024;

/// Serve one Responses WebSocket turn from an upstream that speaks the
/// Responses protocol: POST the request there as a streamed request, send the
/// `data` payload of each upstream event as one text frame, and close after a
/// terminal event (`response.completed`, `response.failed`,
/// `response.incomplete` or `error`).
async fn responses_ws_relay_native(
    mut sink: futures::stream::SplitSink<WebSocket, Message>,
    mut ws_rx: futures::stream::SplitStream<WebSocket>,
    gateway: &Gateway,
    mut plan: NativePlan,
    user_agent: Option<HeaderValue>,
) {
    plan.stream = true;
    plan.request
        .body
        .insert("stream".to_string(), Value::Bool(true));
    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    headers.insert(
        header::ACCEPT,
        HeaderValue::from_static("text/event-stream"),
    );
    let response = match forward_native(
        gateway,
        ProxySurface::Responses,
        DebugProtocol::ResponsesWs,
        user_agent.as_ref(),
        headers,
        plan,
    )
    .await
    {
        Ok(response) => response,
        Err(err) => {
            tracing::error!(status = %err.status, detail = %err, "request error");
            let _ = send_responses_ws_error(&mut sink, "upstream_error", &err.client_message).await;
            let _ = sink.send(Message::Close(None)).await;
            return;
        }
    };
    let status = response.status;
    let mut body = response.body;
    if !status.is_success() {
        let detail = read_body_prefix(&mut body, WS_UPSTREAM_ERROR_BODY_LIMIT).await;
        let message = format!("upstream responses failed with {status}: {detail}");
        let _ = send_responses_ws_error(&mut sink, "upstream_error", &message).await;
        let _ = sink.send(Message::Close(None)).await;
        return;
    }
    let mut reader = SseEventReader::default();
    loop {
        tokio::select! {
            chunk = body.next() => {
                let chunk = match chunk {
                    Some(Ok(chunk)) => chunk,
                    Some(Err(err)) => {
                        tracing::error!(status = %err.status, detail = %err, "request error");
                        let _ = send_responses_ws_error(
                            &mut sink,
                            "upstream_error",
                            &err.client_message,
                        )
                        .await;
                        let _ = sink.send(Message::Close(None)).await;
                        return;
                    }
                    None => {
                        let _ = sink.send(Message::Close(None)).await;
                        return;
                    }
                };
                let mut events = Vec::new();
                reader.push(&chunk, |event| events.push(event));
                for event in events {
                    if event.data.trim() == "[DONE]" {
                        continue;
                    }
                    let kind = event.event.clone().or_else(|| {
                        serde_json::from_str::<Value>(&event.data)
                            .ok()?
                            .get("type")?
                            .as_str()
                            .map(str::to_string)
                    });
                    if sink.send(Message::Text(event.data.into())).await.is_err() {
                        return;
                    }
                    if matches!(
                        kind.as_deref(),
                        Some(
                            "response.completed"
                                | "response.failed"
                                | "response.incomplete"
                                | "error"
                        )
                    ) {
                        let _ = sink.send(Message::Close(None)).await;
                        return;
                    }
                }
            }
            msg = ws_rx.next() => {
                match msg {
                    Some(Ok(Message::Ping(p))) => {
                        let _ = sink.send(Message::Pong(p)).await;
                    }
                    Some(Ok(Message::Close(_))) | None | Some(Err(_)) => return,
                    Some(Ok(_)) => {}
                }
            }
        }
    }
}

/// Up to `limit` bytes from the start of `body` as text.
async fn read_body_prefix(body: &mut ProxyBody, limit: usize) -> String {
    let mut prefix = Vec::new();
    while prefix.len() < limit
        && let Some(Ok(chunk)) = body.next().await
    {
        let take = chunk.len().min(limit - prefix.len());
        prefix.extend_from_slice(&chunk[..take]);
    }
    String::from_utf8_lossy(&prefix).into_owned()
}

/// Emit a `response.failed` text frame on the WS socket. codex treats
/// `response.failed` as terminal and stops, so a parse/engine-setup error
/// surfaces as a normal failure rather than a silent socket close.
async fn send_responses_ws_error(
    sink: &mut futures::stream::SplitSink<WebSocket, Message>,
    code: &str,
    message: &str,
) -> bool {
    let payload = serde_json::json!({
        "type": "response.failed",
        "response": {
            "error": { "code": code, "message": message }
        }
    });
    let Ok(text) = serde_json::to_string(&payload) else {
        return true;
    };
    sink.send(Message::Text(text.into())).await.is_ok()
}

async fn post_messages(State(gateway): State<Arc<Gateway>>, request: Request) -> Response {
    let (parts, body) = match split_request(request).await {
        Ok(split) => split,
        Err(response) => return response,
    };
    if has_json_content_type(&parts.headers)
        && let Some(plan) = native_plan(&gateway, ProxySurface::Messages, &body).await
    {
        return relay_native(&gateway, ProxySurface::Messages, parts.headers, plan)
            .await
            .unwrap_or_else(anthropic_error_response);
    }
    let mut capture = client_capture(
        &gateway,
        DebugProtocol::Messages,
        user_agent(&parts.headers),
        &body,
    );
    let request = match typed_json(parts, body).await {
        Ok(request) => request,
        Err(rejection) => return report_rejection(&gateway, capture, rejection).await,
    };
    match handle_post_messages(gateway.clone(), request, &mut capture).await {
        Ok(response) => response,
        Err(err) => {
            report_refused(&gateway, capture, err.status, &err.to_string());
            anthropic_error_response(err)
        }
    }
}

async fn post_count_tokens(
    State(gateway): State<Arc<Gateway>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    // An upstream that speaks the Messages protocol counts the tokens itself.
    if let Some(plan) = native_plan(&gateway, ProxySurface::MessagesCountTokens, &body).await {
        return relay_native(&gateway, ProxySurface::MessagesCountTokens, headers, plan)
            .await
            .unwrap_or_else(anthropic_error_response);
    }
    let request: AnthropicRequest = match serde_json::from_slice(&body) {
        Ok(request) => request,
        Err(err) => {
            return anthropic_error_response(AppError::bad_request(format!(
                "invalid request body: {err}"
            )));
        }
    };
    match handle_count_tokens(gateway, request).await {
        Ok(response) => response,
        Err(err) => anthropic_error_response(err),
    }
}

async fn handle_count_tokens(
    gateway: Arc<Gateway>,
    request: AnthropicRequest,
) -> AppResult<Response> {
    let original_model = request.model.clone();
    let responses_request = anthropic_to_responses::convert_request(request)?;
    let resolved_model = gateway.resolve_request_model(&original_model).await?;
    let responses_request = gateway.apply_system_prompt_prefix(responses_request, &resolved_model);
    let roles = gateway
        .config()
        .resolve_roles_config_for_resolved_model(&original_model, &resolved_model);
    let lowered = responses_to_chat::lower_request_with_roles(&responses_request, roles)?;
    let client_chat_template_kwargs = responses_request
        .extra_body
        .get("chat_template_kwargs")
        .and_then(Value::as_object)
        .cloned();
    let thinking_override = responses_request.thinking;
    let backend = BackendChatRequest::new(
        ChatCompletionRequest {
            model: resolved_model,
            messages: lowered.messages,
            stream: false,
            tools: (!lowered.tools.is_empty()).then_some(lowered.tools),
            tool_choice: Some(responses_request.tool_choice),
            parallel_tool_calls: responses_request.parallel_tool_calls,
            reasoning_effort: lowered.reasoning_effort,
            response_format: lowered.response_format,
            stream_options: None,
            temperature: responses_request.temperature,
            top_p: responses_request.top_p,
            max_output_tokens: None,
            frequency_penalty: lowered.frequency_penalty,
            presence_penalty: lowered.presence_penalty,
            stop: normalize_stop(responses_request.stop)?,
            extra_body: responses_request.extra_body,
        },
        client_chat_template_kwargs,
        None,
        None,
    )
    .with_thinking_override(thinking_override);

    // `None` is the upstream's standing answer that it has no tokenize API,
    // remembered per endpoint by the upstream client. A failed call is an
    // error of this request alone.
    match gateway.upstream_client().count_tokens(&backend).await? {
        Some(count) => Ok((
            StatusCode::OK,
            Json(serde_json::json!({ "input_tokens": count })),
        )
            .into_response()),
        None => Err(AppError::not_found("upstream does not support /tokenize")),
    }
}

async fn post_chat_completions(State(gateway): State<Arc<Gateway>>, request: Request) -> Response {
    let (parts, body) = match split_request(request).await {
        Ok(split) => split,
        Err(response) => return response,
    };
    if has_json_content_type(&parts.headers)
        && let Some(plan) = native_plan(&gateway, ProxySurface::Chat, &body).await
    {
        return relay_native(&gateway, ProxySurface::Chat, parts.headers, plan)
            .await
            .into_response();
    }
    let mut capture = client_capture(
        &gateway,
        DebugProtocol::Chat,
        user_agent(&parts.headers),
        &body,
    );
    match typed_json(parts, body).await {
        Ok(request) => {
            match engine_chat_completions(gateway.clone(), request, &mut capture).await {
                Ok(response) => response,
                Err(err) => {
                    report_refused(&gateway, capture, err.status, &err.to_string());
                    err.into_response()
                }
            }
        }
        Err(rejection) => report_rejection(&gateway, capture, rejection).await,
    }
}

async fn engine_chat_completions(
    gateway: Arc<Gateway>,
    request: ChatCompletionRequest,
    capture: &mut Option<ClientCapture>,
) -> AppResult<Response> {
    let requested = request.model.clone();
    let wants_stream = request.stream;
    if let Some(capture) = capture {
        capture.origin.stream = wants_stream;
    }
    let model = gateway.resolve_request_model(&request.model).await?;
    let include_usage = request
        .stream_options
        .as_ref()
        .is_some_and(|options| options.include_usage);
    let responses_request = chat_completions::convert_request(request)?;
    let stream = gateway
        .stream_responses_from(responses_request, capture)
        .await?;

    let response = if wants_stream {
        stream_chat_completions_response(model.clone(), include_usage, stream)
    } else {
        collect_chat_completions_response(model.clone(), stream).await?
    };
    Ok(with_model_headers(response, &requested, &model))
}

/// `POST /v1/completions`: the body is forwarded to the upstream the model
/// resolves to and the response is relayed unchanged. With `strict_routing`
/// the body must be a JSON object whose `model` resolves under the strict
/// rules; otherwise any body is forwarded and an unreadable one selects the
/// default upstream.
async fn post_completions(
    State(gateway): State<Arc<Gateway>>,
    headers: HeaderMap,
    body: Bytes,
) -> AppResult<Response> {
    let strict = gateway.config().strict_routing;
    let (model, stream) = match serde_json::from_slice::<Value>(&body) {
        Ok(Value::Object(object)) => {
            let requested = match object.get("model") {
                Some(Value::String(model)) => model.as_str(),
                Some(_) if strict => return Err(AppError::bad_request("model must be a string")),
                _ => "",
            };
            let model = if strict {
                gateway.resolve_request_model(requested).await?
            } else {
                requested.trim().to_string()
            };
            let stream = object
                .get("stream")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            (model, stream)
        }
        Ok(_) if strict => {
            return Err(AppError::bad_request("request body must be a JSON object"));
        }
        Err(err) if strict => {
            return Err(AppError::bad_request(format!(
                "invalid request body: {err}"
            )));
        }
        _ => (String::new(), false),
    };
    let monitor = gateway.monitor_hub();
    let response_id = monitor
        .is_enabled()
        .then(|| format!("resp_{}", Uuid::new_v4().simple()));
    if let Some(response_id) = &response_id {
        let origin = DebugOrigin::new(
            DebugProtocol::Completions,
            DebugPath::Native,
            user_agent(&headers),
            stream,
        );
        monitor.emit(
            response_id,
            crate::monitor::bytes_started_event(&body, origin),
        );
        monitor.emit(response_id, crate::monitor::client_request_event(&body));
    }
    let result = gateway
        .upstream_client()
        .proxy(ProxyRequest {
            surface: ProxySurface::Completions,
            headers,
            payload: ProxyPayload::Raw(body),
            model,
            stream,
            request_timeout: gateway.config().request_timeout,
            response_id: response_id.clone(),
            further_candidate: false,
            retry: RetryHint::default(),
        })
        .await;
    let response = observe_forwarded(monitor, response_id, ProxySurface::Completions, result)?;
    Ok(proxy_upstream_response(response))
}

async fn handle_post_messages(
    gateway: Arc<Gateway>,
    request: AnthropicRequest,
    capture: &mut Option<ClientCapture>,
) -> AppResult<Response> {
    let requested = request.model.clone();
    let wants_stream = request.stream;
    if let Some(capture) = capture {
        capture.origin.stream = wants_stream;
    }
    let model = gateway.resolve_request_model(&request.model).await?;
    let suppress_reasoning = !matches!(
        request.thinking.as_ref(),
        Some(AnthropicThinking::Enabled { .. } | AnthropicThinking::Adaptive { .. })
    );
    let responses_request = anthropic_to_responses::convert_request(request)?;
    let stream = gateway
        .stream_responses_from(responses_request, capture)
        .await?;

    let response = if wants_stream {
        stream_anthropic_response(model.clone(), suppress_reasoning, stream)?
    } else {
        collect_anthropic_response(model.clone(), suppress_reasoning, stream).await?
    };
    Ok(with_model_headers(response, &requested, &model))
}

/// Tag a response with the model that actually served it, so a model mismatch
/// (requested model not served → fell back to the loaded model) is visible
/// per request to anyone inspecting the response (`curl -v`, a proxy, or
/// response logging) without tailing the throttled engine WARN. The
/// `x-llmconduit-requested` header is added only when the requested model
/// differs from the served one (the mismatch signal); an exact/canonical match
/// omits it to keep the common case quiet. The `log_api_call` middleware echoes
/// both headers into the per-request "response prepared" log line.
fn with_model_headers(mut response: Response, requested: &str, served: &str) -> Response {
    let headers = response.headers_mut();
    if !served.is_empty()
        && let Ok(value) = HeaderValue::from_str(served)
    {
        headers.insert(HeaderName::from_static("x-llmconduit-model"), value);
    }
    if !requested.is_empty()
        && !requested.eq_ignore_ascii_case(served)
        && let Ok(value) = HeaderValue::from_str(requested)
    {
        headers.insert(HeaderName::from_static("x-llmconduit-requested"), value);
    }
    response
}

fn stream_chat_completions_response(
    model: String,
    include_usage: bool,
    stream: ReceiverStream<crate::engine::SseEvent>,
) -> Response {
    let (tx, rx) = mpsc::channel(128);
    tokio::spawn(async move {
        let mut converter = ChatCompletionStreamConverter::new(model, include_usage);
        let mut stream = std::pin::pin!(stream);
        'streaming: loop {
            // A closed channel means the client is gone. Leaving the loop drops
            // the engine stream, which cancels the turn, even while the
            // converter is producing nothing to send.
            let event = tokio::select! {
                biased;
                _ = tx.closed() => break 'streaming,
                event = stream.next() => event,
            };
            let Some(event) = event else {
                break 'streaming;
            };
            let chat_events = converter.convert(&event);
            for chat_event in chat_events {
                if tx.send(chat_event).await.is_err() {
                    break 'streaming;
                }
            }
        }
    });

    let mapped = ReceiverStream::new(rx).map(|event| {
        Ok::<_, Infallible>(axum::response::sse::Event::default().data(event.to_sse_data()))
    });

    let mut response = Sse::new(mapped)
        .keep_alive(axum::response::sse::KeepAlive::new())
        .into_response();
    response.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("no-cache, no-transform"),
    );
    response.headers_mut().insert(
        HeaderName::from_static("x-accel-buffering"),
        HeaderValue::from_static("no"),
    );
    response
        .headers_mut()
        .insert(header::CONNECTION, HeaderValue::from_static("keep-alive"));
    response
}

fn stream_anthropic_response(
    model: String,
    suppress_reasoning: bool,
    stream: ReceiverStream<crate::engine::SseEvent>,
) -> AppResult<Response> {
    let (tx, rx) = mpsc::channel(128);
    tokio::spawn(async move {
        let mut converter =
            AnthropicStreamConverter::with_reasoning_suppression(model, suppress_reasoning);
        let mut stream = std::pin::pin!(stream);
        loop {
            // A closed channel means the client is gone. Returning drops the
            // engine stream, which cancels the turn, even while the converter
            // is producing nothing to send.
            let event = tokio::select! {
                biased;
                _ = tx.closed() => return,
                event = stream.next() => event,
            };
            let Some(event) = event else {
                break;
            };
            let anthropic_events = converter.convert(&event);
            for anthropic_event in anthropic_events {
                if tx.send(anthropic_event).await.is_err() {
                    return;
                }
            }
        }
        // The upstream event stream ended. If it never produced a
        // `response.completed` (engine error, dropped/stalled turn, aborted
        // web-search round-trip), emit a terminal `message_delta` +
        // `message_stop` so the client is not left hanging behind the SSE
        // keep-alive forever.
        for anthropic_event in converter.finalize() {
            if tx.send(anthropic_event).await.is_err() {
                return;
            }
        }
    });

    let mapped = ReceiverStream::new(rx).map(|event| {
        Ok::<_, Infallible>(
            axum::response::sse::Event::default()
                .event(event.sse_event_type())
                .data(event.to_json()),
        )
    });

    let mut response = Sse::new(mapped)
        .keep_alive(axum::response::sse::KeepAlive::new())
        .into_response();
    response.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("no-cache, no-transform"),
    );
    response.headers_mut().insert(
        HeaderName::from_static("x-accel-buffering"),
        HeaderValue::from_static("no"),
    );
    response
        .headers_mut()
        .insert(header::CONNECTION, HeaderValue::from_static("keep-alive"));
    Ok(response)
}

/// The client response for a forwarded request: the upstream's status, its
/// headers without the hop-by-hop set and `Content-Length`, and its body bytes
/// as they arrive. An error in the body stream ends the response.
fn proxy_upstream_response(response: ProxyResponse) -> Response {
    let mut builder = Response::builder().status(response.status);
    if let Some(headers) = builder.headers_mut() {
        copy_proxy_response_headers(&response.headers, headers);
    }
    builder
        .body(Body::from_stream(response.body))
        .expect("valid upstream proxy response")
}

fn copy_proxy_response_headers(source: &HeaderMap, target: &mut HeaderMap) {
    for (name, value) in source {
        if should_proxy_response_header(name) {
            target.append(name.clone(), value.clone());
        }
    }
}

fn should_proxy_response_header(name: &HeaderName) -> bool {
    !is_hop_by_hop_header(name) && !header_name_eq(name, "content-length")
}

/// Serialize an engine event for the `/v1/responses` wire, without the
/// internal `estimated_input_tokens` hint.
///
/// The engine sets `estimated_input_tokens` on the canonical
/// `response.created` event for `AnthropicStreamConverter::handle_created`,
/// which seeds `message_start.usage.input_tokens` from it. The other egresses
/// convert `response.created` into their own wire shape and do not copy the
/// field; this function forwards `event.data` as-is, so it removes the field,
/// which OpenAI's Responses API does not define. Only `response.created` can
/// carry it (`response.in_progress` reuses `ResponseStub` with `None`, which
/// `skip_serializing_if` omits), so every other event is serialized without
/// a clone.
fn responses_wire_event_data(event: &crate::engine::SseEvent) -> String {
    if event.event != "response.created" {
        return event.data.to_string();
    }
    let mut data = event.data.clone();
    if let Some(response) = data.get_mut("response").and_then(Value::as_object_mut) {
        response.remove("estimated_input_tokens");
    }
    data.to_string()
}

fn stream_responses_response(stream: ReceiverStream<crate::engine::SseEvent>) -> Response {
    let mapped = stream.map(|event| {
        let data = responses_wire_event_data(&event);
        Ok::<_, Infallible>(
            axum::response::sse::Event::default()
                .event(event.event)
                .data(data),
        )
    });
    let mut response = Sse::new(mapped)
        .keep_alive(axum::response::sse::KeepAlive::new())
        .into_response();
    response.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("no-cache, no-transform"),
    );
    response.headers_mut().insert(
        HeaderName::from_static("x-accel-buffering"),
        HeaderValue::from_static("no"),
    );
    response
        .headers_mut()
        .insert(header::CONNECTION, HeaderValue::from_static("keep-alive"));
    response
}

async fn collect_responses_response(
    stream: ReceiverStream<crate::engine::SseEvent>,
) -> AppResult<Response> {
    let mut final_payload: Option<Value> = None;
    let mut stream = std::pin::pin!(stream);
    while let Some(event) = stream.next().await {
        match event.event.as_str() {
            "response.completed" | "response.incomplete" => {
                final_payload = event.data.get("response").cloned();
            }
            "response.failed" => {
                let message = event
                    .data
                    .get("response")
                    .and_then(|response| response.get("error"))
                    .and_then(|error| error.get("message"))
                    .and_then(Value::as_str)
                    .unwrap_or("upstream request failed");
                return Err(AppError::upstream(message));
            }
            _ => {}
        }
    }

    match final_payload {
        Some(payload) => Ok(Json(payload).into_response()),
        None => Err(AppError::upstream(
            "stream ended before a final response resource was emitted",
        )),
    }
}

async fn collect_chat_completions_response(
    model: String,
    stream: ReceiverStream<crate::engine::SseEvent>,
) -> AppResult<Response> {
    let mut collector = ChatCompletionCollector::new(model);
    let mut stream = std::pin::pin!(stream);
    while let Some(event) = stream.next().await {
        collector.process(&event);
    }
    Ok(Json(collector.into_response()?).into_response())
}

async fn collect_anthropic_response(
    model: String,
    suppress_reasoning: bool,
    stream: ReceiverStream<crate::engine::SseEvent>,
) -> AppResult<Response> {
    let mut collector =
        AnthropicStreamCollector::with_reasoning_suppression(model, suppress_reasoning);
    let mut stream = std::pin::pin!(stream);
    while let Some(event) = stream.next().await {
        collector.process(&event);
    }
    match collector.into_response() {
        Ok(msg) => Ok(Json(msg).into_response()),
        Err(err) => Ok(anthropic_error_response(AppError::upstream(err.message))),
    }
}

fn anthropic_error_response(err: AppError) -> Response {
    tracing::error!(status = %err.status, detail = %err.message, "request error");
    let status = err.status_code();
    let error_type = match err.status_code() {
        axum::http::StatusCode::BAD_REQUEST => "invalid_request_error",
        axum::http::StatusCode::CONFLICT => "invalid_request_error",
        axum::http::StatusCode::NOT_FOUND => "not_found_error",
        _ => "api_error",
    };
    let body = serde_json::json!({
        "type": "error",
        "error": {
            "type": error_type,
            "message": err.client_message,
        }
    });
    (status, Json(body)).into_response()
}

#[derive(Debug, Default, Deserialize)]
struct ModelsListQuery {
    after_id: Option<String>,
    before_id: Option<String>,
    limit: Option<String>,
}

async fn get_models(
    headers: HeaderMap,
    Query(query): Query<ModelsListQuery>,
    State(gateway): State<Arc<Gateway>>,
) -> AppResult<Response> {
    let anthropic_models = is_anthropic_models_request(&headers);
    let (status, body, etag) = gateway.list_models().await?;
    let body = if anthropic_models {
        transform_models_response_for_anthropic(body, &query, gateway.config())?
    } else {
        body
    };
    let mut headers = HeaderMap::new();
    if !anthropic_models && let Some(etag) = etag {
        headers.insert(
            http::header::ETAG,
            HeaderValue::from_str(&etag)
                .map_err(|err| AppError::internal(format!("invalid ETag header: {err}")))?,
        );
    }
    Ok((status, headers, Json(body)).into_response())
}

fn is_anthropic_models_request(headers: &HeaderMap) -> bool {
    headers.contains_key("anthropic-version") || headers.contains_key("anthropic-beta")
}

fn transform_models_response_for_anthropic(
    body: Value,
    query: &ModelsListQuery,
    config: &crate::config::Config,
) -> AppResult<Value> {
    if query.after_id.is_some() && query.before_id.is_some() {
        return Err(AppError::bad_request(
            "after_id and before_id cannot both be specified",
        ));
    }

    let limit = parse_anthropic_models_limit(query.limit.as_deref())?;
    let models = extract_model_entries(&body)
        .into_iter()
        .filter_map(|entry| anthropic_model_entry(&entry, config))
        .collect::<Vec<_>>();

    let (page, has_more) = page_anthropic_models(&models, query, limit)?;
    let first_id = page
        .first()
        .and_then(model_id_from_value)
        .map(Value::String)
        .unwrap_or(Value::Null);
    let last_id = page
        .last()
        .and_then(model_id_from_value)
        .map(Value::String)
        .unwrap_or(Value::Null);

    Ok(serde_json::json!({
        "data": page,
        "first_id": first_id,
        "has_more": has_more,
        "last_id": last_id,
    }))
}

fn parse_anthropic_models_limit(limit: Option<&str>) -> AppResult<usize> {
    match limit {
        Some(raw) => {
            let parsed = raw
                .parse::<usize>()
                .map_err(|_| AppError::bad_request("limit must be an integer from 1 to 1000"))?;
            if !(1..=1000).contains(&parsed) {
                return Err(AppError::bad_request("limit must be between 1 and 1000"));
            }
            Ok(parsed)
        }
        None => Ok(20),
    }
}

fn extract_model_entries(body: &Value) -> Vec<Value> {
    match body {
        Value::Array(entries) => entries.clone(),
        Value::Object(map) => map
            .get("data")
            .or_else(|| map.get("models"))
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default(),
        _ => Vec::new(),
    }
}

fn anthropic_model_entry(entry: &Value, config: &crate::config::Config) -> Option<Value> {
    match entry {
        Value::String(id) => {
            let caps =
                merge_configured_capabilities(config, id, infer_capabilities_from_model_id(id));
            Some(build_anthropic_model_entry(
                id,
                id,
                UNKNOWN_MODEL_CREATED_AT,
                None,
                None,
                Some(&caps),
            ))
        }
        Value::Object(map) => {
            let id = map.get("id").and_then(Value::as_str)?;
            let display_name = map
                .get("display_name")
                .and_then(Value::as_str)
                .or_else(|| map.get("id").and_then(Value::as_str))
                .unwrap_or(id);
            let created_at =
                parse_created_at(map).unwrap_or_else(|| UNKNOWN_MODEL_CREATED_AT.to_string());

            let max_input_tokens = map
                .get("max_input_tokens")
                .or_else(|| map.get("context_length"))
                .or_else(|| map.get("context_window"))
                .or_else(|| map.get("max_context_length"))
                .or_else(|| map.get("max_model_len"));
            let max_tokens = map
                .get("max_tokens")
                .or_else(|| map.get("max_output_tokens"));
            let capabilities = map
                .get("capabilities")
                .filter(|value| value.is_object())
                .cloned()
                .unwrap_or_else(|| infer_capabilities_from_model_id(id));
            let capabilities = merge_configured_capabilities(config, id, capabilities);

            Some(build_anthropic_model_entry(
                id,
                display_name,
                &created_at,
                max_input_tokens,
                max_tokens,
                Some(&capabilities),
            ))
        }
        _ => None,
    }
}

/// Parse a creation timestamp from common upstream formats.
///
/// - `created_at` → ISO 8601 string (passed through).
/// - `created`    → Unix epoch integer / float (⇒ ISO 8601 string).
fn parse_created_at(map: &serde_json::Map<String, Value>) -> Option<String> {
    match map.get("created_at").and_then(Value::as_str) {
        Some(iso) => Some(iso.to_string()),
        None => {
            let epoch = map.get("created").and_then(|v| {
                v.as_u64()
                    .or_else(|| v.as_f64().and_then(|f| (f as u64).checked_add(0)))
            })?;
            chrono::DateTime::from_timestamp(epoch as i64, 0)
                .map(|dt| dt.to_rfc3339_opts(chrono::SecondsFormat::Secs, true))
        }
    }
}

fn infer_capabilities_from_model_id(_id: &str) -> Value {
    default_anthropic_model_capabilities()
}

fn merge_configured_capabilities(config: &crate::config::Config, id: &str, base: Value) -> Value {
    config
        .resolve_capabilities_for_upstream(id)
        .map_or(base.clone(), |capabilities| capabilities.merge_into(base))
}

fn build_anthropic_model_entry(
    id: &str,
    display_name: &str,
    created_at: &str,
    max_input_tokens: Option<&Value>,
    max_tokens: Option<&Value>,
    capabilities: Option<&Value>,
) -> Value {
    serde_json::json!({
        "id": id,
        "capabilities": capabilities
            .filter(|value| value.is_object())
            .cloned()
            .unwrap_or_else(default_anthropic_model_capabilities),
        "created_at": created_at,
        "display_name": display_name,
        "max_input_tokens": numeric_field_or_zero(max_input_tokens),
        "max_tokens": numeric_field_or_zero(max_tokens),
        "type": "model",
    })
}

fn numeric_field_or_zero(value: Option<&Value>) -> Value {
    value
        .and_then(Value::as_u64)
        .map(|number| serde_json::json!(number))
        .unwrap_or_else(|| serde_json::json!(0))
}

fn default_anthropic_model_capabilities() -> Value {
    let unsupported = || serde_json::json!({ "supported": false });
    serde_json::json!({
        "batch": unsupported(),
        "citations": unsupported(),
        "code_execution": unsupported(),
        "context_management": {
            "clear_thinking_20251015": unsupported(),
            "clear_tool_uses_20250919": unsupported(),
            "compact_20260112": unsupported(),
            "supported": false
        },
        "effort": {
            "high": unsupported(),
            "low": unsupported(),
            "max": unsupported(),
            "medium": unsupported(),
            "supported": false
        },
        "image_input": unsupported(),
        "pdf_input": unsupported(),
        "structured_outputs": unsupported(),
        "thinking": {
            "supported": false,
            "types": {
                "adaptive": unsupported(),
                "enabled": unsupported()
            }
        }
    })
}

fn page_anthropic_models(
    models: &[Value],
    query: &ModelsListQuery,
    limit: usize,
) -> AppResult<(Vec<Value>, bool)> {
    if let Some(before_id) = query.before_id.as_deref() {
        let end = model_index(models, before_id)?;
        let start = end.saturating_sub(limit);
        return Ok((models[start..end].to_vec(), start > 0));
    }

    let start = match query.after_id.as_deref() {
        Some(after_id) => model_index(models, after_id)? + 1,
        None => 0,
    };
    let end = (start + limit).min(models.len());
    Ok((models[start..end].to_vec(), end < models.len()))
}

fn model_index(models: &[Value], id: &str) -> AppResult<usize> {
    models
        .iter()
        .position(|model| model_id_from_value(model).as_deref() == Some(id))
        .ok_or_else(|| AppError::bad_request(format!("model cursor not found: {id}")))
}

fn model_id_from_value(model: &Value) -> Option<String> {
    model
        .as_object()
        .and_then(|map| map.get("id"))
        .and_then(Value::as_str)
        .map(ToString::to_string)
}

#[cfg(test)]
mod tests {
    use super::responses_wire_event_data;
    use super::should_proxy_response_header;
    use axum::body::Bytes;
    use axum::http::HeaderName;

    /// The full RFC 7230 §6.1 hop-by-hop set; must match the canonical list and
    /// the request-direction parity test in `upstream.rs`.
    const HOP_BY_HOP: [&str; 8] = [
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    ];

    #[test]
    fn response_direction_strips_full_hop_by_hop_set() {
        for header in HOP_BY_HOP {
            let name = HeaderName::from_bytes(header.as_bytes()).unwrap();
            assert!(
                !should_proxy_response_header(&name),
                "response proxy must strip hop-by-hop header {header}",
            );
        }
    }

    #[test]
    fn response_direction_strips_content_length() {
        let name = HeaderName::from_static("content-length");
        assert!(!should_proxy_response_header(&name));
    }

    #[test]
    fn response_direction_passes_representative_passthrough_header() {
        let name = HeaderName::from_static("content-type");
        assert!(should_proxy_response_header(&name));
    }

    /// `response.created` is the only event that can carry the internal
    /// `estimated_input_tokens` hint, and the `/v1/responses` egress must
    /// strip it before it reaches the wire. The rest of the `response` object
    /// survives untouched, and a different event carrying a field of the same
    /// name is passed through byte-identical: the strip is scoped to
    /// `response.created`, not a blanket key filter.
    #[test]
    fn responses_wire_event_data_strips_estimate_from_created_only() {
        let created = crate::engine::SseEvent {
            event: "response.created".to_string(),
            data: serde_json::json!({
                "type": "response.created",
                "response": { "id": "resp_1", "estimated_input_tokens": 42 }
            }),
        };
        let stripped: serde_json::Value =
            serde_json::from_str(&responses_wire_event_data(&created)).expect("valid json");
        assert_eq!(stripped["response"]["id"], "resp_1");
        assert!(
            stripped["response"].get("estimated_input_tokens").is_none(),
            "estimated_input_tokens must be stripped from response.created: {stripped}"
        );

        let other = crate::engine::SseEvent {
            event: "response.in_progress".to_string(),
            data: serde_json::json!({
                "type": "response.in_progress",
                "response": { "id": "resp_1" }
            }),
        };
        assert_eq!(
            responses_wire_event_data(&other),
            other.data.to_string(),
            "non-created events must pass through untouched"
        );
    }

    /// A `response.created` event with no `response` object at all
    /// (malformed/unexpected shape) must not panic: it serializes through
    /// unchanged.
    #[test]
    fn responses_wire_event_data_tolerates_missing_response_object() {
        let event = crate::engine::SseEvent {
            event: "response.created".to_string(),
            data: serde_json::json!({ "type": "response.created" }),
        };
        assert_eq!(responses_wire_event_data(&event), event.data.to_string());
    }

    /// Round-trips every supported `Content-Encoding`. codex-tui 0.145+ ships
    /// `Content-Encoding: zstd`; the gzip/deflate/br arms cover generic HTTP
    /// clients.
    #[test]
    fn decode_content_encoding_roundtrips_all_supported_encodings() {
        use std::io::Read as _;
        let original = br#"{"model":"glm-5.1","input":[]}"#;
        let original_bytes = Bytes::copy_from_slice(original);

        // zstd (the codex path — magic 28 b5 2f fd).
        let z = zstd::encode_all(&original[..], 3).expect("zstd encode");
        assert_eq!(
            super::decode_content_encoding(&Bytes::from(z), "zstd", 1024).expect("zstd decode"),
            original_bytes
        );

        // gzip.
        let mut gz = flate2::read::GzEncoder::new(
            std::io::Cursor::new(original),
            flate2::Compression::default(),
        );
        let mut out = Vec::new();
        gz.read_to_end(&mut out).expect("gz encode");
        assert_eq!(
            super::decode_content_encoding(&Bytes::from(out), "gzip", 1024).expect("gzip decode"),
            original_bytes
        );

        // deflate (zlib-wrapped).
        let mut zlib = flate2::read::ZlibEncoder::new(
            std::io::Cursor::new(original),
            flate2::Compression::default(),
        );
        let mut out = Vec::new();
        zlib.read_to_end(&mut out).expect("zlib encode");
        assert_eq!(
            super::decode_content_encoding(&Bytes::from(out), "deflate", 1024)
                .expect("deflate decode"),
            original_bytes
        );

        // brotli.
        let mut br = brotli::CompressorReader::new(std::io::Cursor::new(original), 4096, 11, 22);
        let mut out = Vec::new();
        br.read_to_end(&mut out).expect("br encode");
        assert_eq!(
            super::decode_content_encoding(&Bytes::from(out), "br", 1024).expect("br decode"),
            original_bytes
        );
    }

    /// `identity` and a missing/blank encoding are passthroughs, and the lookup
    /// is case-insensitive (HTTP header values are case-insensitive). An unknown
    /// encoding is `Unsupported` so the middleware can surface 415 instead of
    /// forwarding opaque bytes.
    #[test]
    fn decode_content_encoding_identity_blank_case_insensitive_and_unknown() {
        let body = Bytes::from_static(b"hello");
        assert_eq!(
            super::decode_content_encoding(&body, "identity", 1024).unwrap(),
            body
        );
        assert_eq!(
            super::decode_content_encoding(&body, "", 1024).unwrap(),
            body
        );
        assert_eq!(
            super::decode_content_encoding(&body, "  ", 1024).unwrap(),
            body
        );
        // Header values are case-insensitive — codex sends lowercase, but a
        // generic client may send `ZSTD` / `GZIP`.
        let z = zstd::encode_all(&b"hello"[..], 3).unwrap();
        assert_eq!(
            super::decode_content_encoding(&Bytes::from(z), "ZSTD", 1024).unwrap(),
            body
        );
        assert_eq!(
            super::decode_content_encoding(&body, "snappy", 1024),
            Err(super::DecodeError::Unsupported("snappy".to_string()))
        );
    }

    /// A body in each supported coding decodes when its decoded size equals
    /// the limit and is `TooLarge` one byte past it. Bytes that are not valid
    /// data in the declared coding are `Corrupt`.
    #[test]
    fn decode_content_encoding_bounds_the_decoded_size_and_reports_corrupt_data() {
        use std::io::Read as _;
        let original = vec![b'a'; 64 * 1024];
        let mut gzip = Vec::new();
        flate2::read::GzEncoder::new(&original[..], flate2::Compression::default())
            .read_to_end(&mut gzip)
            .unwrap();
        let mut deflate = Vec::new();
        flate2::read::ZlibEncoder::new(&original[..], flate2::Compression::default())
            .read_to_end(&mut deflate)
            .unwrap();
        let mut br = Vec::new();
        brotli::CompressorReader::new(&original[..], 4096, 5, 22)
            .read_to_end(&mut br)
            .unwrap();
        let zstd = zstd::encode_all(&original[..], 3).unwrap();

        for (encoding, encoded) in [
            ("gzip", gzip),
            ("deflate", deflate),
            ("br", br),
            ("zstd", zstd),
        ] {
            assert!(encoded.len() < 4096, "{encoding}: {}", encoded.len());
            let encoded = Bytes::from(encoded);
            assert_eq!(
                super::decode_content_encoding(&encoded, encoding, original.len())
                    .map(|decoded| decoded.len()),
                Ok(original.len()),
                "{encoding}"
            );
            assert_eq!(
                super::decode_content_encoding(&encoded, encoding, original.len() - 1),
                Err(super::DecodeError::TooLarge),
                "{encoding}"
            );
            let corrupt = Bytes::from_static(b"this is not compressed data at all");
            assert!(
                matches!(
                    super::decode_content_encoding(&corrupt, encoding, 1024),
                    Err(super::DecodeError::Corrupt(_))
                ),
                "{encoding}"
            );
        }
    }

    /// Rejecting a body that decodes far past the limit makes no allocation of
    /// the decoded size: the buffer stops growing just past the limit.
    #[test]
    fn decode_content_encoding_rejects_an_oversized_body_without_buffering_it() {
        use std::io::Read as _;
        const LIMIT: usize = 64 * 1024;
        const LARGE_ALLOCATION: usize = 512 * 1024;
        const ORIGINAL: usize = 4 * 1024 * 1024;
        let original = vec![0u8; ORIGINAL];
        let mut gzip = Vec::new();
        flate2::read::GzEncoder::new(&original[..], flate2::Compression::default())
            .read_to_end(&mut gzip)
            .unwrap();
        let mut deflate = Vec::new();
        flate2::read::ZlibEncoder::new(&original[..], flate2::Compression::default())
            .read_to_end(&mut deflate)
            .unwrap();
        // A 64 KiB window keeps the decoder's own ring buffer small.
        let mut br = Vec::new();
        brotli::CompressorReader::new(&original[..], 4096, 5, 16)
            .read_to_end(&mut br)
            .unwrap();
        let zstd = zstd::encode_all(&original[..], 3).unwrap();
        drop(original);

        for (encoding, encoded) in [
            ("gzip", gzip),
            ("deflate", deflate),
            ("br", br),
            ("zstd", zstd),
        ] {
            let encoded = Bytes::from(encoded);
            let (result, largest) =
                crate::test_alloc_probe::peak_alloc_during(LARGE_ALLOCATION, || {
                    super::decode_content_encoding(&encoded, encoding, LIMIT)
                });
            assert_eq!(result, Err(super::DecodeError::TooLarge), "{encoding}");
            assert_eq!(largest, 0, "{encoding}: allocated {largest} bytes at once");

            // The same measurement sees the buffer of a body that is allowed
            // to decode in full.
            let (result, largest) =
                crate::test_alloc_probe::peak_alloc_during(LARGE_ALLOCATION, || {
                    super::decode_content_encoding(&encoded, encoding, ORIGINAL)
                });
            assert_eq!(result.map(|decoded| decoded.len()), Ok(ORIGINAL));
            assert!(largest >= LARGE_ALLOCATION, "{encoding}: {largest}");
        }
    }

    #[tokio::test]
    async fn anthropic_error_body_carries_the_client_message_only() {
        let response = super::anthropic_error_response(super::AppError::internal("secret detail"));
        assert_eq!(response.status(), 500);
        let bytes = super::to_bytes(response.into_body(), 1024).await.unwrap();
        let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            body,
            serde_json::json!({
                "type": "error",
                "error": {"type": "api_error", "message": "internal server error"}
            })
        );
    }
}
