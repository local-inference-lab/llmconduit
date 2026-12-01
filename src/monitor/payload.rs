//! Event payloads for the debug hub: request statistics, JSON previews of
//! request and response bodies, and extraction of inline base64 images.

use super::DebugEventImage;
use super::DebugOrigin;
use super::DebugRequestStats;
use super::DebugUpstream;
use super::MonitorEventKind;
use super::PREVIEW_CHAR_LIMIT;
use crate::models::chat::ChatCompletionRequest;
use crate::models::responses::ContentItem;
use crate::models::responses::LocalShellAction;
use crate::models::responses::ReasoningContentItem;
use crate::models::responses::ResponseItem;
use crate::models::responses::ResponseResource;
use crate::models::responses::ResponsesRequest;
use crate::models::responses::WebSearchAction;
use axum::body::Bytes;
use serde::Serialize;
use serde_json::Map as JsonMap;
use serde_json::Value;
use sha2::Digest;
use sha2::Sha256;

/// Character budget of one request, upstream-request or final-response
/// preview. A payload that fits is shown in full. A larger one keeps every
/// object and array entry while long string values carry an omission marker,
/// so a preview is always valid JSON.
pub(crate) const PAYLOAD_PREVIEW_CHAR_LIMIT: usize = 8 * 1024 * 1024;

/// Character budget of one response-item preview on the event timeline.
const ITEM_PREVIEW_CHAR_LIMIT: usize = 64 * 1024;

/// Prefix of the string that stands in for an extracted image inside a payload
/// preview. The lowercase hex SHA-256 of the image bytes follows it, and
/// `GET /debug/images/{hash}` serves those bytes.
pub const IMAGE_REFERENCE_PREFIX: &str = "llmconduit-image:";

/// SHA-256 of an extracted image's bytes.
pub(crate) type ImageHash = [u8; 32];

/// An image taken out of a payload: its descriptor for the debug page and the
/// decoded bytes the hub stores.
#[derive(Debug, Clone)]
pub struct PayloadImage {
    pub meta: DebugEventImage,
    pub(crate) hash: ImageHash,
    pub(crate) bytes: Bytes,
}

/// Pretty-printed JSON of a request or response body, with inline base64
/// images replaced by [`IMAGE_REFERENCE_PREFIX`] references.
#[derive(Debug, Clone)]
pub struct PayloadPreview {
    pub text: String,
    /// Long string values were shortened to fit the preview budget.
    pub truncated: bool,
    /// Characters of the complete pretty-printed body, after image extraction.
    pub original_chars: usize,
    pub images: Vec<PayloadImage>,
}

impl PayloadPreview {
    /// Preview `value` within [`PAYLOAD_PREVIEW_CHAR_LIMIT`].
    pub fn of<T>(value: &T) -> Self
    where
        T: Serialize,
    {
        Self::within(value, PAYLOAD_PREVIEW_CHAR_LIMIT)
    }

    fn within<T>(value: &T, limit: usize) -> Self
    where
        T: Serialize,
    {
        let mut images = Vec::new();
        let rendered = match serde_json::to_value(value) {
            Ok(mut value) => {
                extract_images(&mut value, &mut "$".to_string(), &mut images);
                render(&value, limit)
            }
            Err(err) => serialization_error(&err),
        };
        Self {
            text: rendered.text,
            truncated: rendered.truncated,
            original_chars: rendered.original_chars,
            images,
        }
    }
}

/// Preview of one response item for the event timeline. Images stay inline as
/// text, subject to the same shortening of long string values.
pub(crate) fn preview_json<T>(value: &T) -> String
where
    T: Serialize,
{
    match serde_json::to_value(value) {
        Ok(value) => render(&value, ITEM_PREVIEW_CHAR_LIMIT),
        Err(err) => serialization_error(&err),
    }
    .text
}

struct Rendered {
    text: String,
    truncated: bool,
    original_chars: usize,
}

fn serialization_error(err: &serde_json::Error) -> Rendered {
    let text = serde_json::to_string_pretty(&serde_json::json!({
        "serialization_error": err.to_string(),
    }))
    .expect("serialization error diagnostic serializes");
    Rendered {
        original_chars: text.chars().count(),
        text,
        truncated: false,
    }
}

fn render(value: &Value, limit: usize) -> Rendered {
    let original =
        serde_json::to_string_pretty(value).expect("serde_json::Value always serializes");
    let original_chars = original.chars().count();
    if original_chars <= limit {
        return Rendered {
            text: original,
            truncated: false,
            original_chars,
        };
    }

    // Shorten string values progressively while keeping the complete JSON
    // structure, so every messages[]/input[] entry survives.
    let leaf_caps = [
        (limit / 4).max(64),
        (limit / 16).max(64),
        (limit / 64).max(64),
        (limit / 256).max(64),
        4 * 1024,
        1024,
        256,
        64,
    ];
    let mut previous_cap = usize::MAX;
    for cap in leaf_caps {
        if cap >= previous_cap {
            continue;
        }
        previous_cap = cap;
        let mut candidate = value.clone();
        elide_long_strings(&mut candidate, cap);
        let Ok(text) = serde_json::to_string_pretty(&candidate) else {
            continue;
        };
        if text.chars().count() <= limit {
            return Rendered {
                text,
                truncated: true,
                original_chars,
            };
        }
    }

    // The object and array structure alone exceeds the budget: report that as
    // a small valid JSON document instead of cutting through the structure.
    let text = serde_json::to_string_pretty(&serde_json::json!({
        "_llmconduit_debug_preview": {
            "omitted": true,
            "reason": "JSON structure exceeds the debug preview budget",
            "original_chars": original_chars,
        }
    }))
    .expect("debug preview diagnostic serializes");
    Rendered {
        text,
        truncated: true,
        original_chars,
    }
}

/// Shorten every string value longer than `cap` characters to `cap` characters
/// plus a `… [+N chars]` marker. Object keys are left alone.
fn elide_long_strings(value: &mut Value, cap: usize) {
    match value {
        Value::String(text) => {
            let total = text.chars().count();
            if total > cap {
                let end = text
                    .char_indices()
                    .nth(cap)
                    .map(|(index, _)| index)
                    .unwrap_or(text.len());
                let omitted = total - cap;
                text.truncate(end);
                text.push_str(&format!("… [+{omitted} chars]"));
            }
        }
        Value::Array(items) => {
            for item in items {
                elide_long_strings(item, cap);
            }
        }
        Value::Object(map) => {
            for (_, item) in map.iter_mut() {
                elide_long_strings(item, cap);
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

/// Replace every inline base64 image under `value` with a reference string and
/// collect the decoded images. Two shapes carry one: a string that is a
/// `data:image/...;base64,...` URI, and an Anthropic image source object
/// (`{"type":"base64","media_type":"image/...","data":"..."}`), whose `data`
/// is replaced. `path` is the JSON path of `value` and is restored on return.
fn extract_images(value: &mut Value, path: &mut String, images: &mut Vec<PayloadImage>) {
    match value {
        Value::String(text) => {
            if let Some((mime_type, bytes)) = decode_image_data_uri(text) {
                *text = push_image(images, path, mime_type, bytes);
            }
        }
        Value::Array(items) => {
            for (index, item) in items.iter_mut().enumerate() {
                let parent_len = path.len();
                path.push_str(&format!("[{index}]"));
                extract_images(item, path, images);
                path.truncate(parent_len);
            }
        }
        Value::Object(map) => {
            let source = decode_base64_image_source(map);
            for (key, item) in map.iter_mut() {
                let parent_len = path.len();
                push_json_path_key(path, key);
                match (&source, key.as_str()) {
                    (Some((mime_type, bytes)), "data") => {
                        *item = Value::String(push_image(
                            images,
                            path,
                            mime_type.clone(),
                            bytes.clone(),
                        ));
                    }
                    _ => extract_images(item, path, images),
                }
                path.truncate(parent_len);
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

/// Record one extracted image and return the reference string that replaces
/// it in the preview.
fn push_image(
    images: &mut Vec<PayloadImage>,
    path: &str,
    mime_type: String,
    bytes: Bytes,
) -> String {
    let hash: ImageHash = Sha256::digest(&bytes).into();
    let hash_hex = hex::encode(hash);
    let index = images.len() + 1;
    let reference = format!("{IMAGE_REFERENCE_PREFIX}{hash_hex}");
    images.push(PayloadImage {
        meta: DebugEventImage {
            id: format!("image-{index}"),
            label: format!("image {index}"),
            path: path.to_string(),
            mime_type,
            size_bytes: bytes.len(),
            hash: hash_hex,
        },
        hash,
        bytes,
    });
    reference
}

/// The media type and decoded bytes of a `data:image/...;base64,...` URI.
/// `None` for any other string, for a payload that is not valid base64, and
/// for an empty image.
fn decode_image_data_uri(value: &str) -> Option<(String, Bytes)> {
    const PREFIX: &[u8] = b"data:image/";
    // The value is untrusted text: compare bytes so a multi-byte character
    // straddling the prefix length cannot split a slice.
    if !value
        .as_bytes()
        .get(..PREFIX.len())
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(PREFIX))
    {
        return None;
    }
    let comma = value.find(',')?;
    let mut parameters = value["data:".len()..comma].split(';');
    let mime_type = image_mime_type(parameters.next()?)?;
    if !parameters.any(|parameter| parameter.eq_ignore_ascii_case("base64")) {
        return None;
    }
    let bytes = decode_base64(&value[comma + 1..])?;
    (!bytes.is_empty()).then(|| (mime_type, Bytes::from(bytes)))
}

/// The media type and decoded bytes of an Anthropic base64 image source
/// object.
fn decode_base64_image_source(map: &JsonMap<String, Value>) -> Option<(String, Bytes)> {
    if map.get("type")?.as_str()? != "base64" {
        return None;
    }
    let mime_type = image_mime_type(map.get("media_type")?.as_str()?)?;
    let bytes = decode_base64(map.get("data")?.as_str()?)?;
    (!bytes.is_empty()).then(|| (mime_type, Bytes::from(bytes)))
}

/// `candidate` lowercased when it is an `image/<subtype>` media type made of
/// characters that are safe in a `Content-Type` header.
fn image_mime_type(candidate: &str) -> Option<String> {
    let mime_type = candidate.trim().to_ascii_lowercase();
    let subtype = mime_type.strip_prefix("image/")?;
    let valid = !subtype.is_empty()
        && subtype
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'+' | b'-'));
    valid.then_some(mime_type)
}

/// Decode standard or URL-safe base64. ASCII whitespace is skipped and padding
/// is optional. `None` when the text holds any other character, data after
/// padding, or a length no byte sequence encodes to.
fn decode_base64(encoded: &str) -> Option<Vec<u8>> {
    let mut decoded = Vec::with_capacity(encoded.len() / 4 * 3 + 3);
    let mut buffer = 0u32;
    let mut bits = 0u32;
    let mut padded = false;
    for byte in encoded.bytes() {
        let sextet = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' => {
                padded = true;
                continue;
            }
            b' ' | b'\t' | b'\r' | b'\n' => continue,
            _ => return None,
        };
        if padded {
            return None;
        }
        buffer = (buffer << 6) | u32::from(sextet);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            decoded.push((buffer >> bits) as u8);
            buffer &= (1 << bits) - 1;
        }
    }
    // Six leftover bits are a lone trailing character, which encodes nothing.
    (bits < 6).then_some(decoded)
}

fn push_json_path_key(path: &mut String, key: &str) {
    if key
        .chars()
        .all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
    {
        path.push('.');
        path.push_str(key);
    } else {
        path.push('[');
        path.push_str(&serde_json::to_string(key).unwrap_or_default());
        path.push(']');
    }
}

/// The [`MonitorEventKind::RequestStarted`] event for a Responses request: its
/// model, the shape of its input, and where the request came from.
pub(crate) fn request_started_event(
    request: &ResponsesRequest,
    origin: Option<DebugOrigin>,
) -> MonitorEventKind {
    let messages_with_role = |wanted: &str| {
        request
            .input
            .iter()
            .filter(|item| matches!(item, ResponseItem::Message { role, .. } if role == wanted))
            .count()
    };
    let items_matching = |matches: fn(&ResponseItem) -> bool| {
        request.input.iter().filter(|item| matches(item)).count()
    };
    let user_messages = messages_with_role("user");
    MonitorEventKind::RequestStarted {
        model: request.model.clone(),
        stats: DebugRequestStats {
            input_items: request.input.len(),
            tool_count: request.tools.len(),
            turn_count: user_messages,
            user_messages,
            assistant_messages: messages_with_role("assistant"),
            system_messages: messages_with_role("system"),
            developer_messages: messages_with_role("developer"),
            reasoning_items: items_matching(|item| matches!(item, ResponseItem::Reasoning { .. })),
            function_calls: items_matching(|item| {
                matches!(item, ResponseItem::FunctionCall { .. })
            }),
            function_outputs: items_matching(|item| {
                matches!(item, ResponseItem::FunctionCallOutput { .. })
            }),
            tool_items: items_matching(|item| {
                matches!(
                    item,
                    ResponseItem::FunctionCall { .. }
                        | ResponseItem::FunctionCallOutput { .. }
                        | ResponseItem::CustomToolCall { .. }
                        | ResponseItem::CustomToolCallOutput { .. }
                        | ResponseItem::ToolSearchCall { .. }
                        | ResponseItem::ToolSearchOutput { .. }
                        | ResponseItem::LocalShellCall { .. }
                        | ResponseItem::WebSearchCall { .. }
                        | ResponseItem::ImageGenerationCall { .. }
                )
            }),
            input_chars: request.input.iter().map(response_item_chars).sum(),
            instructions_chars: request.instructions.chars().count(),
        },
        origin,
        preview: request
            .input
            .iter()
            .rev()
            .filter_map(|item| match item {
                ResponseItem::Message { role, content, .. } if role == "user" => Some(
                    content
                        .iter()
                        .filter_map(|content| match content {
                            ContentItem::InputText { text } => Some(text.as_str()),
                            _ => None,
                        })
                        .collect::<Vec<_>>()
                        .join(" "),
                ),
                _ => None,
            })
            .map(|text| preview_of(&text))
            .find(|preview| !preview.is_empty())
            .unwrap_or_default(),
    }
}

/// The start of `text` as a one-line preview: runs of whitespace collapsed,
/// at most [`PREVIEW_CHAR_LIMIT`] characters.
fn preview_of(text: &str) -> String {
    let mut preview = String::new();
    for word in text.split_whitespace() {
        if !preview.is_empty() {
            preview.push(' ');
        }
        preview.push_str(word);
        if preview.len() >= PREVIEW_CHAR_LIMIT * 4 {
            break;
        }
    }
    if let Some((byte_index, _)) = preview.char_indices().nth(PREVIEW_CHAR_LIMIT) {
        preview.truncate(byte_index);
    }
    preview
}

/// The text of a message's content in any of the client protocols: a string,
/// or the text parts of a content array.
fn content_text(content: &Value) -> String {
    match content {
        Value::String(text) => text.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|part| match part {
                Value::String(text) => Some(text.as_str()),
                other => other.get("text").and_then(Value::as_str),
            })
            .collect::<Vec<_>>()
            .join(" "),
        _ => String::new(),
    }
}

/// A preview of the last user message of a request body: the last `user`
/// entry of `messages` or `input` that carries text, a string `input`, or a
/// legacy `prompt`. A user entry that only returns tool results has no text
/// and is passed over.
fn body_preview(body: &JsonMap<String, Value>) -> String {
    let last_user = body_entries(body)
        .iter()
        .rev()
        .filter(|entry| entry.get("role").and_then(Value::as_str) == Some("user"))
        .filter_map(|entry| entry.get("content"))
        .map(content_text)
        .find(|text| !text.trim().is_empty());
    let text = last_user.or_else(|| {
        ["input", "prompt"]
            .into_iter()
            .find_map(|key| body.get(key).and_then(Value::as_str))
            .map(str::to_string)
    });
    text.map(|text| preview_of(&text)).unwrap_or_default()
}

fn chars(text: &str) -> usize {
    text.chars().count()
}

fn optional_chars(text: &Option<String>) -> usize {
    text.as_deref().map_or(0, chars)
}

/// Characters of `value` serialized as compact JSON.
fn serialized_chars<T>(value: &T) -> usize
where
    T: Serialize,
{
    chars(&serde_json::to_string(value).unwrap_or_default())
}

/// Characters of the text one input item carries.
fn response_item_chars(item: &ResponseItem) -> usize {
    match item {
        ResponseItem::Message { content, .. } => content.iter().map(content_item_chars).sum(),
        ResponseItem::Reasoning { content, .. } => content
            .iter()
            .flatten()
            .map(|item| match item {
                ReasoningContentItem::ReasoningText { text }
                | ReasoningContentItem::Text { text } => chars(text),
            })
            .sum(),
        ResponseItem::FunctionCall {
            name, arguments, ..
        } => chars(name) + chars(arguments),
        ResponseItem::FunctionCallOutput { call_id, output } => {
            chars(call_id) + chars(&output.to_string())
        }
        ResponseItem::CustomToolCall { name, input, .. } => chars(name) + chars(input),
        ResponseItem::CustomToolCallOutput {
            call_id,
            name,
            output,
        } => chars(call_id) + optional_chars(name) + chars(&output.to_string()),
        ResponseItem::ToolSearchCall { arguments, .. } => chars(&arguments.to_string()),
        ResponseItem::ToolSearchOutput { tools, .. } => {
            tools.iter().map(|tool| chars(&tool.to_string())).sum()
        }
        ResponseItem::LocalShellCall { action, .. } => match action {
            LocalShellAction::Exec(exec) => exec.command.iter().map(|part| chars(part)).sum(),
        },
        ResponseItem::WebSearchCall { action, .. } => match action {
            Some(WebSearchAction::Search { query, queries }) => {
                optional_chars(query)
                    + queries
                        .iter()
                        .flatten()
                        .map(|query| chars(query))
                        .sum::<usize>()
            }
            Some(WebSearchAction::OpenPage { url }) => optional_chars(url),
            Some(WebSearchAction::FindInPage { url, pattern }) => {
                optional_chars(url) + optional_chars(pattern)
            }
            Some(WebSearchAction::Other) | None => 0,
        },
        ResponseItem::ImageGenerationCall {
            revised_prompt,
            result,
            ..
        } => optional_chars(revised_prompt) + chars(result),
    }
}

fn content_item_chars(content: &ContentItem) -> usize {
    match content {
        ContentItem::InputText { text } | ContentItem::OutputText { text } => chars(text),
        ContentItem::InputImage {
            image_url,
            file_id,
            detail,
        } => optional_chars(image_url) + optional_chars(file_id) + optional_chars(detail),
        ContentItem::InputFile {
            file_id,
            file_url,
            filename,
            file_data,
        } => {
            optional_chars(file_id)
                + optional_chars(file_url)
                + optional_chars(filename)
                + optional_chars(file_data)
        }
        ContentItem::Other(value) => chars(&value.to_string()),
    }
}

/// The [`MonitorEventKind::RequestPayload`] event for a Responses request.
pub(crate) fn request_payload_event(request: &ResponsesRequest) -> MonitorEventKind {
    MonitorEventKind::RequestPayload {
        payload: PayloadPreview::of(request),
        entry_count: request.input.len(),
    }
}

/// The [`MonitorEventKind::FinalResponse`] event for a finished response.
pub(crate) fn final_response_event(resource: &ResponseResource) -> MonitorEventKind {
    MonitorEventKind::FinalResponse {
        status: resource.status.clone(),
        payload: PayloadPreview::of(resource),
        entry_count: resource.output.len(),
    }
}

/// The conversation entries of a request body: chat or Messages `messages`,
/// or Responses `input` items.
fn body_entries(body: &JsonMap<String, Value>) -> &[Value] {
    body.get("messages")
        .or_else(|| body.get("input"))
        .and_then(Value::as_array)
        .map_or(&[], Vec::as_slice)
}

fn value_chars(value: &Value) -> usize {
    match value {
        Value::String(text) => chars(text),
        Value::Null => 0,
        other => chars(&other.to_string()),
    }
}

/// The [`MonitorEventKind::RequestStarted`] event for a request body in any
/// of the client protocols: its model and the shape of its conversation.
pub(crate) fn body_started_event(
    body: &JsonMap<String, Value>,
    origin: DebugOrigin,
) -> MonitorEventKind {
    let entries = body_entries(body);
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
        stats: DebugRequestStats {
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
                Some(Value::String(text)) => chars(text),
                _ => entries
                    .iter()
                    .filter_map(|entry| entry.get("content").or_else(|| entry.get("output")))
                    .map(value_chars)
                    .sum(),
            },
            instructions_chars: body
                .get("instructions")
                .or_else(|| body.get("system"))
                .map_or(0, value_chars),
        },
        origin: Some(origin),
        preview: body_preview(body),
    }
}

/// [`body_started_event`] for a body as received. A body that is not a JSON
/// object reports no model and an empty conversation.
pub(crate) fn bytes_started_event(body: &[u8], origin: DebugOrigin) -> MonitorEventKind {
    match serde_json::from_slice::<Value>(body) {
        Ok(Value::Object(body)) => body_started_event(&body, origin),
        _ => MonitorEventKind::RequestStarted {
            model: String::new(),
            stats: DebugRequestStats::default(),
            origin: Some(origin),
            preview: String::new(),
        },
    }
}

/// The [`MonitorEventKind::RequestPayload`] event for a parsed request body
/// in any of the client protocols.
pub(crate) fn body_payload_event(body: &JsonMap<String, Value>) -> MonitorEventKind {
    MonitorEventKind::RequestPayload {
        payload: PayloadPreview::of(body),
        entry_count: body_entries(body).len(),
    }
}

/// The [`MonitorEventKind::RequestPayload`] event for a request body as the
/// client sent it. A body that is not JSON is shown as one string.
pub(crate) fn client_request_event(body: &[u8]) -> MonitorEventKind {
    let value = serde_json::from_slice::<Value>(body)
        .unwrap_or_else(|_| Value::String(String::from_utf8_lossy(body).into_owned()));
    MonitorEventKind::RequestPayload {
        entry_count: value
            .get("messages")
            .or_else(|| value.get("input"))
            .and_then(Value::as_array)
            .map_or(0, Vec::len),
        payload: PayloadPreview::of(&value),
    }
}

/// The [`MonitorEventKind::UpstreamRequest`] event for one chat POST to
/// `target`, built from the request body that goes on the wire.
pub(crate) fn upstream_request_event(
    request: &ChatCompletionRequest,
    target: DebugUpstream,
) -> MonitorEventKind {
    let message_chars: usize = request
        .messages
        .iter()
        .map(|message| {
            chars(&message.role)
                + optional_chars(&message.name)
                + optional_chars(&message.tool_call_id)
                + optional_chars(&message.reasoning_content)
                + message
                    .content
                    .as_ref()
                    .map_or(0, |content| chars(&content.to_string()))
                + message
                    .tool_calls
                    .iter()
                    .flatten()
                    .map(serialized_chars)
                    .sum::<usize>()
        })
        .sum();
    let tool_chars: usize = request.tools.iter().flatten().map(serialized_chars).sum();
    let extra_chars: usize = request
        .extra_body
        .values()
        .map(|value| chars(&value.to_string()))
        .sum();
    MonitorEventKind::UpstreamRequest {
        message_count: request.messages.len(),
        prompt_chars: message_chars + tool_chars + extra_chars,
        payload: PayloadPreview::of(request),
        target: Some(target),
    }
}

/// The [`MonitorEventKind::UpstreamRequest`] event for a request body that is
/// forwarded to `target` in the client's own protocol: a chat or Messages
/// body with `messages`, or a Responses body with `input`.
pub(crate) fn forwarded_request_event(body: &Value, target: DebugUpstream) -> MonitorEventKind {
    let field_chars = |key: &str| match body.get(key) {
        None | Some(Value::Null) => 0,
        Some(Value::String(text)) => chars(text),
        Some(other) => chars(&other.to_string()),
    };
    MonitorEventKind::UpstreamRequest {
        message_count: body
            .get("messages")
            .or_else(|| body.get("input"))
            .and_then(Value::as_array)
            .map_or(0, Vec::len),
        prompt_chars: ["messages", "input", "system", "instructions", "tools"]
            .into_iter()
            .map(field_chars)
            .sum(),
        payload: PayloadPreview::of(body),
        target: Some(target),
    }
}

/// [`forwarded_request_event`] for a body forwarded as the bytes the client
/// sent. A body that is not JSON is shown as one string.
pub(crate) fn forwarded_bytes_event(body: &[u8], target: DebugUpstream) -> MonitorEventKind {
    let value = serde_json::from_slice::<Value>(body)
        .unwrap_or_else(|_| Value::String(String::from_utf8_lossy(body).into_owned()));
    forwarded_request_event(&value, target)
}

#[cfg(test)]
mod tests;
