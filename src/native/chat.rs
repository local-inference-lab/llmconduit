//! Patches for a `/v1/chat/completions` body forwarded without conversion.

use super::Shaping;
use crate::upstream::BackendFinalizationPolicies;
use crate::upstream::content_parts_are_text_only;
use crate::upstream::detect_model_family;
use crate::upstream::flatten_content_parts;
use crate::upstream::merge_json_value_prefer_source;
use crate::upstream::reasoning_effort_fragment;
use crate::upstream::write_family_kwargs;
use serde_json::Map as JsonMap;
use serde_json::Value;
use serde_json::json;

/// Top-level keys the gap-fill never writes: the request's identity and
/// transport, which configured sampling defaults do not own.
const REQUEST_OWNED_KEYS: [&str; 3] = ["model", "messages", "stream"];

pub(super) fn patch(
    body: &mut JsonMap<String, Value>,
    model: &str,
    prefix: Option<&str>,
    shaping: &Shaping<'_>,
) {
    if let Some(prefix) = prefix {
        prefix_system_message(body, prefix);
    }
    // Captured before any default lands in `chat_template_kwargs`, so the
    // client's own keys can be put back over the family and effort-map values.
    let client_template_kwargs = body
        .get("chat_template_kwargs")
        .and_then(Value::as_object)
        .cloned();
    let mut defaults = super::sampling_defaults(shaping, model);
    for key in REQUEST_OWNED_KEYS {
        defaults.shift_remove(key);
    }
    super::gap_fill(body, &defaults);
    let fragment = apply_effort(body, model, shaping.policies);
    apply_family_kwargs(
        body,
        model,
        shaping.policies,
        client_template_kwargs.as_ref(),
    );
    if let Some(fragment) = fragment {
        apply_effort_fragment(body, &fragment, client_template_kwargs.as_ref());
    }
    if shaping.flatten_content {
        flatten_text_content(body);
    }
}

/// Put `prefix` before the first `system` message's text, as a leading text
/// part when that message's content is an array. Without a `system` message a
/// new one leads the conversation.
fn prefix_system_message(body: &mut JsonMap<String, Value>, prefix: &str) {
    let Some(messages) = body.get_mut("messages").and_then(Value::as_array_mut) else {
        return;
    };
    let system = messages
        .iter_mut()
        .find(|message| message.get("role").and_then(Value::as_str) == Some("system"))
        .and_then(Value::as_object_mut);
    let Some(system) = system else {
        messages.insert(0, json!({"role": "system", "content": prefix}));
        return;
    };
    match system.get_mut("content") {
        Some(Value::String(text)) => *text = super::join_prefix(prefix, text),
        Some(Value::Array(parts)) => parts.insert(0, json!({"type": "text", "text": prefix})),
        _ => {
            system.insert("content".to_string(), Value::String(prefix.to_string()));
        }
    }
}

/// Resolve the model's reasoning-effort policy against the body's
/// `reasoning_effort`. A mapped level clears the field and returns the map
/// fragment, which is merged after the family kwargs. Without a mapped level the
/// profile default fills an unset field. The client's own level is forwarded as
/// sent: the upstream speaks the protocol and reads the full vocabulary.
fn apply_effort(
    body: &mut JsonMap<String, Value>,
    model: &str,
    policies: &BackendFinalizationPolicies,
) -> Option<Value> {
    let client_effort = body
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .map(str::to_string);
    let fragment = reasoning_effort_fragment(policies, model, client_effort.as_deref());
    if fragment.is_some() {
        body.shift_remove("reasoning_effort");
        return fragment;
    }
    if client_effort.is_none()
        && let Some(default) = policies
            .effort_policy(model)
            .and_then(|policy| policy.default.clone())
    {
        body.insert("reasoning_effort".to_string(), Value::String(default));
    }
    None
}

/// Write the template kwargs of the model's configured `template_family` into
/// `chat_template_kwargs` and put the client's own kwargs back over them. A
/// forwarded request gets them only when a family is configured for the model;
/// the model name alone adds nothing, because an upstream that serves the
/// protocol itself owns its chat template.
fn apply_family_kwargs(
    body: &mut JsonMap<String, Value>,
    model: &str,
    policies: &BackendFinalizationPolicies,
    client_kwargs: Option<&JsonMap<String, Value>>,
) {
    let Some(configured) = policies.resolve_family_override(model) else {
        return;
    };
    let Some(family) = detect_model_family(model, Some(&configured)) else {
        return;
    };
    let reasoning_effort = body
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .map(str::to_string);
    let entry = body
        .entry("chat_template_kwargs")
        .or_insert_with(|| Value::Object(JsonMap::new()));
    if !entry.is_object() {
        *entry = Value::Object(JsonMap::new());
    }
    if let Value::Object(kwargs) = entry {
        write_family_kwargs(kwargs, family, &reasoning_effort, None);
        overlay(kwargs, client_kwargs);
    }
}

/// Merge an effort-map fragment over the body, then put the client's own
/// template kwargs back over it.
fn apply_effort_fragment(
    body: &mut JsonMap<String, Value>,
    fragment: &Value,
    client_kwargs: Option<&JsonMap<String, Value>>,
) {
    let Value::Object(fragment) = fragment else {
        return;
    };
    for (key, value) in fragment {
        match body.get_mut(key) {
            Some(existing) => merge_json_value_prefer_source(existing, value),
            None => {
                body.insert(key.clone(), value.clone());
            }
        }
    }
    if let Some(Value::Object(kwargs)) = body.get_mut("chat_template_kwargs") {
        overlay(kwargs, client_kwargs);
    }
}

fn overlay(kwargs: &mut JsonMap<String, Value>, client_kwargs: Option<&JsonMap<String, Value>>) {
    for (key, value) in client_kwargs.into_iter().flatten() {
        match kwargs.get_mut(key) {
            Some(existing) => merge_json_value_prefer_source(existing, value),
            None => {
                kwargs.insert(key.clone(), value.clone());
            }
        }
    }
}

/// Replace each message content array that holds only text parts with the
/// joined text.
fn flatten_text_content(body: &mut JsonMap<String, Value>) {
    let Some(messages) = body.get_mut("messages").and_then(Value::as_array_mut) else {
        return;
    };
    for message in messages {
        if let Some(content) = message.get_mut("content")
            && let Value::Array(parts) = content
            && content_parts_are_text_only(parts)
        {
            *content = Value::String(flatten_content_parts(parts));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::NativeRequest;
    use super::super::test_support::*;
    use crate::upstream::ProxySurface;
    use pretty_assertions::assert_eq;
    use serde_json::Value;
    use serde_json::json;

    fn chat(request: &NativeRequest, model: &str, config: Value, flatten: bool) -> Value {
        patched(
            request,
            ProxySurface::Chat,
            model,
            &policies(config),
            flatten,
        )
    }

    fn user() -> Value {
        json!({"role": "user", "content": "hi"})
    }

    #[test]
    fn model_is_rewritten_in_place_and_unknown_keys_keep_their_order() {
        let request = request(json!({
            "zeta": 1, "model": "alias", "messages": [user()], "alpha": {"b": 1, "a": 2}
        }));
        let body = chat(&request, "served", json!({}), false);
        assert_eq!(keys(&body), ["zeta", "model", "messages", "alpha"]);
        assert_eq!(keys(&body["alpha"]), ["b", "a"]);
        assert_eq!(body["model"], "served");
    }

    #[test]
    fn prefix_joins_string_system_content() {
        let mut request = request(json!({"model": "m", "messages": [
            user(), {"role": "system", "content": "Be brief."}
        ]}));
        request.system_prompt_prefix = Some("PREFIX".to_string());
        let body = chat(&request, "m", json!({}), false);
        assert_eq!(body["messages"][1]["content"], "PREFIX\n\nBe brief.");
        assert_eq!(body["messages"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn prefix_leads_array_system_content_as_a_text_part() {
        let mut request = request(json!({"model": "m", "messages": [
            {"role": "system", "content": [{"type": "text", "text": "Be brief."}]}, user()
        ]}));
        request.system_prompt_prefix = Some("PREFIX".to_string());
        let body = chat(&request, "m", json!({}), false);
        assert_eq!(
            body["messages"][0]["content"],
            json!([{"type": "text", "text": "PREFIX"}, {"type": "text", "text": "Be brief."}])
        );
    }

    #[test]
    fn prefix_becomes_a_leading_system_message_when_there_is_none() {
        let mut request = request(json!({"model": "m", "messages": [user()]}));
        request.system_prompt_prefix = Some("PREFIX".to_string());
        let body = chat(&request, "m", json!({}), false);
        assert_eq!(
            body["messages"],
            json!([{"role": "system", "content": "PREFIX"}, user()])
        );
    }

    #[test]
    fn sampling_defaults_fill_gaps_and_client_keys_win() {
        let config = json!({"upstream_chat_kwargs": {
            "temperature": 0.2, "top_p": 0.8, "stream": true,
            "chat_template_kwargs": {"a": 1, "b": 2}
        }});
        let request = request(json!({
            "model": "m", "messages": [user()], "temperature": 0.9,
            "chat_template_kwargs": {"b": 5}
        }));
        let body = chat(&request, "m", config, false);
        assert_eq!(body["temperature"], 0.9);
        assert_eq!(body["top_p"], 0.8);
        assert_eq!(body["chat_template_kwargs"], json!({"b": 5, "a": 1}));
        assert!(body.get("stream").is_none());
    }

    #[test]
    fn a_client_max_token_alias_blocks_every_default_alias() {
        let config = json!({"upstream_chat_kwargs": {"max_completion_tokens": 64}});
        let client = request(json!({"model": "m", "messages": [user()], "max_tokens": 8}));
        let body = chat(&client, "m", config.clone(), false);
        assert_eq!(body["max_tokens"], 8);
        assert!(body.get("max_completion_tokens").is_none());

        let unset = request(json!({"model": "m", "messages": [user()]}));
        let body = chat(&unset, "m", config, false);
        assert_eq!(body["max_completion_tokens"], 64);
    }

    #[test]
    fn effort_default_fills_an_unset_field_and_a_client_level_is_forwarded_as_sent() {
        let config = json!({"model_profiles": {"m": {
            "reasoning_effort_default": "low",
            "reasoning_effort_map": {"max": {"chat_template_kwargs": {"budget": 9}}}
        }}});
        let unset = request(json!({"model": "m", "messages": [user()]}));
        assert_eq!(
            chat(&unset, "m", config.clone(), false)["reasoning_effort"],
            "low"
        );
        let set = request(json!({
            "model": "m", "messages": [user()], "reasoning_effort": "medium"
        }));
        assert_eq!(chat(&set, "m", config, false)["reasoning_effort"], "medium");
    }

    #[test]
    fn effort_map_fragment_replaces_the_field_and_client_template_kwargs_win() {
        let config = json!({"model_profiles": {"m": {"reasoning_effort_map": {
            "high": {"chat_template_kwargs": {"budget": 9, "mode": "deep"}}
        }}}});
        let request = request(json!({
            "model": "m", "messages": [user()], "reasoning_effort": "high",
            "chat_template_kwargs": {"mode": "client"}
        }));
        let body = chat(&request, "m", config, false);
        assert!(body.get("reasoning_effort").is_none());
        assert_eq!(
            body["chat_template_kwargs"],
            json!({"mode": "client", "budget": 9})
        );
    }

    #[test]
    fn family_kwargs_follow_the_configured_family_and_client_kwargs_win() {
        let families = json!({"model_profiles": {
            "kimi-k2": {"template_family": "kimi"},
            "deepseek-v3": {"template_family": "deepseek"}
        }});
        let kimi = request(json!({"model": "alias", "messages": [user()]}));
        let body = chat(&kimi, "kimi-k2", families.clone(), false);
        assert_eq!(
            body["chat_template_kwargs"],
            json!({"thinking": true, "preserve_thinking": true})
        );

        let deepseek = request(json!({
            "model": "alias", "messages": [user()], "reasoning_effort": "high",
            "chat_template_kwargs": {"enable_thinking": false}
        }));
        let body = chat(&deepseek, "deepseek-v3", families, false);
        assert_eq!(
            body["chat_template_kwargs"],
            json!({"enable_thinking": false, "reasoning_effort": "high"})
        );
    }

    #[test]
    fn a_model_name_alone_adds_no_template_kwargs() {
        for model in ["kimi-k2", "deepseek-v3", "glm-5"] {
            let plain = request(json!({"model": "alias", "messages": [user()]}));
            assert!(
                chat(&plain, model, json!({}), false)
                    .get("chat_template_kwargs")
                    .is_none(),
                "{model}"
            );
        }
    }

    #[test]
    fn the_wildcard_profile_applies_only_to_a_model_without_a_named_profile() {
        let config = json!({
            "upstream_chat_kwargs": {"top_k": 1},
            "model_profiles": {
                "*": {
                    "template_family": "kimi",
                    "reasoning_effort_default": "low",
                    "reasoning_effort_map": {"max": {"chat_template_kwargs": {"budget": 9}}},
                    "upstream_chat_kwargs": {"top_k": 9, "min_p": 0.1}
                },
                "named": {"system_prompt_prefix": "Named."}
            }
        });
        let request = request(json!({"model": "alias", "messages": [user()]}));

        let unnamed = chat(&request, "other", config.clone(), false);
        assert_eq!(unnamed["reasoning_effort"], "low");
        assert_eq!(unnamed["top_k"], 9);
        assert_eq!(unnamed["min_p"], 0.1);
        assert_eq!(
            unnamed["chat_template_kwargs"],
            json!({"thinking": true, "preserve_thinking": true})
        );

        // The named profile sets none of these, so the global values apply.
        for model in ["named", "NAMED"] {
            let named = chat(&request, model, config.clone(), false);
            assert_eq!(named["top_k"], 1);
            for wildcard_only in ["reasoning_effort", "min_p", "chat_template_kwargs"] {
                assert!(named.get(wildcard_only).is_none(), "{model}: {named}");
            }
        }
    }

    #[test]
    fn flatten_content_joins_text_only_arrays_and_leaves_mixed_content() {
        let request = request(json!({"model": "m", "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "a"}, {"type": "text", "text": "b"}
            ]},
            {"role": "user", "content": [
                {"type": "text", "text": "a"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
            ]}
        ]}));
        let flattened = chat(&request, "m", json!({}), true);
        assert_eq!(flattened["messages"][0]["content"], "a\nb");
        assert!(flattened["messages"][1]["content"].is_array());
        let kept = chat(&request, "m", json!({}), false);
        assert!(kept["messages"][0]["content"].is_array());
    }
}
