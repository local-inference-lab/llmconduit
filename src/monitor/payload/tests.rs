use super::IMAGE_REFERENCE_PREFIX;
use super::ITEM_PREVIEW_CHAR_LIMIT;
use super::PayloadPreview;
use super::decode_base64;
use super::decode_image_data_uri;
use super::preview_json;
use super::request_started_event;
use crate::models::responses::ResponsesRequest;
use crate::monitor::DebugRequestStats;
use crate::monitor::MonitorEventKind;
use pretty_assertions::assert_eq;
use serde_json::Value;
use serde_json::json;
use sha2::Digest;
use sha2::Sha256;

const PNG_BASE64: &str = "iVBORw0KGgoAAAANSUhEUg==";
const PNG_BYTES: &[u8] = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR";

fn reference(bytes: &[u8]) -> String {
    format!(
        "{IMAGE_REFERENCE_PREFIX}{}",
        hex::encode(Sha256::digest(bytes))
    )
}

#[test]
fn payload_preview_keeps_long_message_text_in_full() {
    let value = json!({
        "model": "m",
        "messages": [{ "role": "user", "content": "y".repeat(200_000) }]
    });
    let preview = PayloadPreview::of(&value);
    assert!(!preview.truncated);
    assert!(!preview.text.contains("… [+"), "no elision marker");
    assert!(
        preview.text.contains(&"y".repeat(200_000)),
        "full text present"
    );
}

#[test]
fn payload_preview_shows_urls_and_data_text_as_sent() {
    let value = json!({
        "image_url": "https://signed.example.com/i.png?sig=TOKEN",
        "note": "see data:text/plain;base64,QUJD and http://example.com/a?b=c",
    });
    let preview = PayloadPreview::of(&value);
    let parsed: Value = serde_json::from_str(&preview.text).expect("valid JSON");
    assert_eq!(parsed, value);
    assert!(preview.images.is_empty());
}

#[test]
fn item_preview_elides_an_oversized_string_and_stays_valid_json() {
    let oversized = ITEM_PREVIEW_CHAR_LIMIT + 4_000;
    let value = json!({ "text": format!("{}éβ", "a".repeat(oversized)) });
    let preview = preview_json(&value);
    let parsed: Value = serde_json::from_str(&preview).expect("valid JSON");
    let text = parsed["text"].as_str().expect("string leaf");
    assert!(text.contains("… [+"), "elision marker present");
    assert!(text.chars().count() < oversized);
}

#[test]
fn item_preview_elision_keeps_every_conversation_turn() {
    let giant = "x".repeat(ITEM_PREVIEW_CHAR_LIMIT + 10_000);
    let mut messages = vec![json!({ "role": "user", "content": giant })];
    for index in 0..20 {
        messages.push(json!({ "role": "assistant", "content": format!("turn {index}") }));
    }
    let preview = preview_json(&json!({ "model": "m", "messages": messages }));
    let parsed: Value = serde_json::from_str(&preview).expect("valid JSON");
    assert_eq!(parsed["messages"].as_array().expect("messages").len(), 21);
    assert!(preview.contains("turn 19"), "last turn visible");
}

#[test]
fn item_preview_under_budget_is_not_elided() {
    let value = json!({ "text": "b".repeat(2_000) });
    let preview = preview_json(&value);
    assert!(!preview.contains("… [+"));
    assert!(preview.contains(&"b".repeat(2_000)));
}

#[test]
fn preview_elides_many_strings_progressively_without_losing_entries() {
    let per_leaf = 99;
    let count = ITEM_PREVIEW_CHAR_LIMIT / per_leaf + 100;
    let items: Vec<_> = (0..count)
        .map(|_| json!(format!("{}é", "a".repeat(per_leaf))))
        .collect();
    let preview = PayloadPreview::within(&json!(items), ITEM_PREVIEW_CHAR_LIMIT);
    assert!(preview.truncated);
    assert!(preview.original_chars > ITEM_PREVIEW_CHAR_LIMIT);
    let parsed: Value = serde_json::from_str(&preview.text).expect("valid JSON");
    assert_eq!(parsed.as_array().expect("array").len(), count);
    assert!(preview.text.contains("… [+"));
}

#[test]
fn preview_reports_structure_larger_than_the_budget_as_valid_json() {
    let items: Vec<_> = (0..200).map(|index| json!({ "n": index })).collect();
    let preview = PayloadPreview::within(&json!(items), 256);
    assert!(preview.truncated);
    let parsed: Value = serde_json::from_str(&preview.text).expect("valid JSON");
    assert_eq!(parsed["_llmconduit_debug_preview"]["omitted"], json!(true));
}

#[test]
fn data_uri_image_is_extracted_and_replaced_by_a_reference() {
    let value = json!({
        "input": [{
            "role": "user",
            "content": [
                { "type": "input_text", "text": "keep me visible" },
                {
                    "type": "input_image",
                    "image_url": format!("data:image/png;base64,{PNG_BASE64}")
                }
            ]
        }]
    });
    let preview = PayloadPreview::of(&value);
    let parsed: Value = serde_json::from_str(&preview.text).expect("valid JSON");
    assert_eq!(
        parsed["input"][0]["content"][1]["image_url"],
        json!(reference(PNG_BYTES))
    );
    assert_eq!(
        parsed["input"][0]["content"][0]["text"],
        json!("keep me visible")
    );
    assert!(!preview.text.contains(PNG_BASE64));

    assert_eq!(preview.images.len(), 1);
    let image = &preview.images[0];
    assert_eq!(&image.bytes[..], PNG_BYTES);
    assert_eq!(image.meta.id, "image-1");
    assert_eq!(image.meta.label, "image 1");
    assert_eq!(image.meta.path, "$.input[0].content[1].image_url");
    assert_eq!(image.meta.mime_type, "image/png");
    assert_eq!(image.meta.size_bytes, PNG_BYTES.len());
    assert_eq!(image.meta.hash, hex::encode(Sha256::digest(PNG_BYTES)));
    assert_eq!(image.hash.as_slice(), Sha256::digest(PNG_BYTES).as_slice());
}

#[test]
fn anthropic_base64_image_source_is_extracted() {
    let value = json!({
        "messages": [{
            "role": "user",
            "content": [{
                "type": "image",
                "source": { "type": "base64", "media_type": "image/png", "data": PNG_BASE64 }
            }]
        }]
    });
    let preview = PayloadPreview::of(&value);
    let parsed: Value = serde_json::from_str(&preview.text).expect("valid JSON");
    let source = &parsed["messages"][0]["content"][0]["source"];
    assert_eq!(source["data"], json!(reference(PNG_BYTES)));
    assert_eq!(source["media_type"], json!("image/png"));
    assert_eq!(preview.images.len(), 1);
    assert_eq!(
        preview.images[0].meta.path,
        "$.messages[0].content[0].source.data"
    );
    assert_eq!(&preview.images[0].bytes[..], PNG_BYTES);
}

#[test]
fn every_image_in_a_payload_gets_its_own_descriptor() {
    let uri = format!("DATA:IMAGE/PNG;BASE64,{PNG_BASE64}");
    let value = json!({ "a": uri, "nested": { "odd key": [uri, "data:image/gif;base64,R0lG"] } });
    let preview = PayloadPreview::of(&value);
    let described: Vec<_> = preview
        .images
        .iter()
        .map(|image| {
            (
                image.meta.id.as_str(),
                image.meta.path.as_str(),
                image.meta.mime_type.as_str(),
            )
        })
        .collect();
    assert_eq!(
        described,
        [
            ("image-1", "$.a", "image/png"),
            ("image-2", "$.nested[\"odd key\"][0]", "image/png"),
            ("image-3", "$.nested[\"odd key\"][1]", "image/gif"),
        ]
    );
    assert_eq!(preview.images[0].hash, preview.images[1].hash);
    assert_eq!(&preview.images[2].bytes[..], b"GIF");
}

#[test]
fn strings_that_are_not_base64_images_stay_in_place() {
    let value = json!({
        "not_base64": "data:image/png;base64,***",
        "no_base64_parameter": "data:image/svg+xml,<svg/>",
        "empty": "data:image/png;base64,",
        "other_media": "data:application/pdf;base64,QUJD",
        "embedded": "an image: data:image/png;base64,QUJD",
        "wrong_prefix": "data:imageé;base64,QUJD",
        "short": "dáta",
        "source": { "type": "base64", "media_type": "application/pdf", "data": "QUJD" },
    });
    let preview = PayloadPreview::of(&value);
    assert!(preview.images.is_empty());
    let parsed: Value = serde_json::from_str(&preview.text).expect("valid JSON");
    assert_eq!(parsed, value);
}

#[test]
fn data_uri_prefix_check_handles_multibyte_text() {
    // Byte 11, the end of the `data:image/` prefix, falls inside `é`.
    let straddling = "data:imageé;base64,QUJD";
    assert!(!straddling.is_char_boundary(11));
    assert!(decode_image_data_uri(straddling).is_none());
    // Multi-byte text after the comma is not base64.
    assert!(decode_image_data_uri("data:image/png;base64,QUJDé").is_none());
}

#[test]
fn item_preview_leaves_images_inline() {
    let uri = format!("data:image/png;base64,{PNG_BASE64}");
    let preview = preview_json(&json!({ "image_url": uri }));
    assert!(preview.contains(&uri));
    assert!(!preview.contains(IMAGE_REFERENCE_PREFIX));
}

#[test]
fn base64_decoder_accepts_both_alphabets_whitespace_and_missing_padding() {
    assert_eq!(decode_base64("QUJD").as_deref(), Some(&b"ABC"[..]));
    assert_eq!(decode_base64("QUI=").as_deref(), Some(&b"AB"[..]));
    assert_eq!(decode_base64("QUI").as_deref(), Some(&b"AB"[..]));
    assert_eq!(decode_base64("QQ==").as_deref(), Some(&b"A"[..]));
    assert_eq!(decode_base64("QU\r\nJD ").as_deref(), Some(&b"ABC"[..]));
    assert_eq!(
        decode_base64("+/+/").as_deref(),
        Some(&[0xfb, 0xff, 0xbf][..])
    );
    assert_eq!(
        decode_base64("-_-_").as_deref(),
        Some(&[0xfb, 0xff, 0xbf][..])
    );
    assert_eq!(decode_base64("").as_deref(), Some(&b""[..]));
    assert_eq!(decode_base64("Q"), None, "one character encodes no byte");
    assert_eq!(
        decode_base64("QUJD*"),
        None,
        "character outside the alphabet"
    );
    assert_eq!(decode_base64("QQ==QQ"), None, "data after padding");
}

#[test]
fn request_started_event_counts_the_request_shape() {
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "model-a",
        "instructions": "be brief",
        "tools": [{ "type": "function", "name": "lookup", "description": "d", "parameters": {} }],
        "input": [
            { "type": "message", "role": "developer", "content": [{ "type": "input_text", "text": "dev" }] },
            { "type": "message", "role": "system", "content": [{ "type": "input_text", "text": "sys" }] },
            { "type": "message", "role": "user", "content": [
                { "type": "input_text", "text": "héllo" },
                { "type": "input_image", "image_url": "data:image/png;base64,QUJD", "detail": "low" }
            ] },
            { "type": "reasoning", "summary": [], "content": [{ "type": "reasoning_text", "text": "think" }] },
            { "type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": "{\"q\":1}" },
            { "type": "function_call_output", "call_id": "call_1", "output": "found" },
            { "type": "message", "role": "assistant", "content": [{ "type": "output_text", "text": "done" }] },
            { "type": "message", "role": "user", "content": [{ "type": "input_text", "text": "more" }] }
        ]
    }))
    .expect("request deserializes");
    let MonitorEventKind::RequestStarted { model, stats, .. } =
        request_started_event(&request, None)
    else {
        panic!("request_started_event builds RequestStarted");
    };
    assert_eq!(model, "model-a");
    assert_eq!(
        stats,
        DebugRequestStats {
            input_items: 8,
            tool_count: 1,
            turn_count: 2,
            user_messages: 2,
            assistant_messages: 1,
            system_messages: 1,
            developer_messages: 1,
            reasoning_items: 1,
            function_calls: 1,
            function_outputs: 1,
            tool_items: 2,
            // dev + sys + (héllo + data URI + low) + think + (lookup + {"q":1})
            // + (call_1 + "found" as JSON) + done + more.
            input_chars: 3 + 3 + (5 + 26 + 3) + 5 + (6 + 7) + (6 + 7) + 4 + 4,
            instructions_chars: 8,
        }
    );
}
