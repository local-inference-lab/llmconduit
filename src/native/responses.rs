//! Patches for a `/v1/responses` body forwarded without conversion.

use super::Shaping;
use crate::engine::relax_tool_choice_after_stripping_tool;
use crate::upstream::BackendFinalizationPolicies;
use serde_json::Map as JsonMap;
use serde_json::Value;

/// Sampling fields the Responses protocol defines at the top level.
const SAMPLING_FIELDS: [&str; 2] = ["temperature", "top_p"];

pub(super) fn patch(
    body: &mut JsonMap<String, Value>,
    model: &str,
    prefix: Option<&str>,
    strip_hosted_search: bool,
    shaping: &Shaping<'_>,
) {
    if let Some(prefix) = prefix {
        prefix_instructions(body, prefix);
    }
    super::gap_fill_fields(
        body,
        &super::sampling_defaults(shaping, model),
        &SAMPLING_FIELDS,
        "max_output_tokens",
    );
    apply_effort(body, model, shaping.policies);
    if strip_hosted_search {
        strip_hosted_search_tools(body);
    }
    // The gateway keeps no response store, and no upstream is asked to keep one.
    if body.get("store") == Some(&Value::Bool(true)) {
        body.insert("store".to_string(), Value::Bool(false));
    }
}

fn prefix_instructions(body: &mut JsonMap<String, Value>, prefix: &str) {
    match body.get_mut("instructions") {
        Some(Value::String(text)) => *text = super::join_prefix(prefix, text),
        _ => {
            body.insert(
                "instructions".to_string(),
                Value::String(prefix.to_string()),
            );
        }
    }
}

/// Write the profile's effort into `reasoning.effort`.
fn apply_effort(
    body: &mut JsonMap<String, Value>,
    model: &str,
    policies: &BackendFinalizationPolicies,
) {
    let client_effort = body
        .get("reasoning")
        .and_then(|reasoning| reasoning.get("effort"))
        .and_then(Value::as_str)
        .map(str::to_string);
    let Some(level) = super::resolved_effort_level(policies, model, client_effort.as_deref(), true)
    else {
        return;
    };
    let reasoning = body
        .entry("reasoning")
        .or_insert_with(|| Value::Object(JsonMap::new()));
    if reasoning.is_null() {
        *reasoning = Value::Object(JsonMap::new());
    }
    if let Value::Object(reasoning) = reasoning {
        reasoning.insert("effort".to_string(), Value::String(level));
    }
}

/// A hosted web-search tool or tool choice: type `web_search` or one of its
/// dated and preview variants.
fn is_hosted_search(value: &Value) -> bool {
    value
        .get("type")
        .and_then(Value::as_str)
        .is_some_and(|kind| kind == "web_search" || kind.starts_with("web_search_"))
}

pub(super) fn has_hosted_search(body: &JsonMap<String, Value>) -> bool {
    body.get("tools")
        .and_then(Value::as_array)
        .is_some_and(|tools| tools.iter().any(is_hosted_search))
}

/// Remove hosted web-search tools and relax a `tool_choice` the removal left
/// unsatisfiable. `tools` is dropped when no tool is left.
fn strip_hosted_search_tools(body: &mut JsonMap<String, Value>) {
    let Some(tools) = body.get_mut("tools").and_then(Value::as_array_mut) else {
        return;
    };
    let before = tools.len();
    tools.retain(|tool| !is_hosted_search(tool));
    if tools.len() == before {
        return;
    }
    let no_tools_remaining = tools.is_empty();
    if no_tools_remaining {
        body.shift_remove("tools");
    }
    if let Some(choice) = body.get_mut("tool_choice") {
        if is_hosted_search(choice) {
            *choice = Value::String("auto".to_string());
        } else {
            relax_tool_choice_after_stripping_tool(choice, "web_search", no_tools_remaining);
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

    fn responses(request: &NativeRequest, model: &str, config: Value) -> Value {
        patched(
            request,
            ProxySurface::Responses,
            model,
            &policies(config),
            true,
        )
    }

    fn with(extra: Value) -> NativeRequest {
        let mut body = object(json!({"model": "alias", "input": "hi"}));
        body.extend(object(extra));
        NativeRequest {
            body,
            system_prompt_prefix: None,
            strip_hosted_search: false,
        }
    }

    #[test]
    fn model_is_rewritten_and_key_order_is_kept() {
        let request = request(json!({
            "stream": true, "model": "alias", "input": "hi", "client_metadata": {"b": 1, "a": 2}
        }));
        let body = responses(&request, "served", json!({}));
        assert_eq!(keys(&body), ["stream", "model", "input", "client_metadata"]);
        assert_eq!(keys(&body["client_metadata"]), ["b", "a"]);
        assert_eq!(body["model"], "served");
    }

    #[test]
    fn prefix_joins_or_creates_instructions() {
        let prefixed = |extra| {
            let mut request = with(extra);
            request.system_prompt_prefix = Some("PREFIX".to_string());
            responses(&request, "m", json!({}))["instructions"].clone()
        };
        assert_eq!(
            prefixed(json!({"instructions": "Be brief."})),
            "PREFIX\n\nBe brief."
        );
        assert_eq!(prefixed(json!({})), "PREFIX");
        assert_eq!(prefixed(json!({"instructions": null})), "PREFIX");
    }

    #[test]
    fn only_protocol_sampling_fields_are_filled_and_client_values_win() {
        let config = json!({"upstream_chat_kwargs": {
            "temperature": 0.2, "top_p": 0.8, "top_k": 40, "max_tokens": 512,
            "chat_template_kwargs": {"enable_thinking": true}
        }});
        let body = responses(&with(json!({"top_p": 0.5})), "m", config.clone());
        assert_eq!(body["temperature"], 0.2);
        assert_eq!(body["top_p"], 0.5);
        assert_eq!(body["max_output_tokens"], 512);
        for key in ["top_k", "max_tokens", "chat_template_kwargs"] {
            assert!(body.get(key).is_none(), "{key}");
        }
        let body = responses(&with(json!({"max_output_tokens": 9})), "m", config);
        assert_eq!(body["max_output_tokens"], 9);
    }

    #[test]
    fn effort_default_and_bare_level_map_write_reasoning_effort() {
        let config = json!({"model_profiles": {"m": {
            "reasoning_effort": {"default": "low", "map": {"xhigh": "high"}}
        }}});
        let reasoning = |extra| responses(&with(extra), "m", config.clone())["reasoning"].clone();
        assert_eq!(reasoning(json!({})), json!({"effort": "low"}));
        assert_eq!(
            reasoning(json!({"reasoning": {"summary": "auto", "effort": "xhigh"}})),
            json!({"summary": "auto", "effort": "high"})
        );
        assert_eq!(
            reasoning(json!({"reasoning": {"effort": "medium"}})),
            json!({"effort": "medium"})
        );
    }

    #[test]
    fn hosted_search_is_stripped_and_tool_choice_relaxed() {
        let function = json!({"type": "function", "name": "lookup", "description": "",
            "parameters": {"type": "object"}});
        let strip = |tools: Value, choice: Value| {
            let mut request = with(json!({"tools": tools, "tool_choice": choice}));
            assert!(super::has_hosted_search(&request.body));
            request.strip_hosted_search = true;
            responses(&request, "m", json!({}))
        };
        let body = strip(json!([{"type": "web_search"}]), json!("required"));
        assert!(body.get("tools").is_none());
        assert_eq!(body["tool_choice"], "auto");

        let body = strip(
            json!([{"type": "web_search_preview"}, function]),
            json!({"type": "web_search_preview"}),
        );
        assert_eq!(body["tools"], json!([function]));
        assert_eq!(body["tool_choice"], "auto");

        let body = strip(json!([{"type": "web_search"}, function]), json!("required"));
        assert_eq!(body["tool_choice"], "required");
    }

    #[test]
    fn a_function_tool_named_web_search_is_a_client_tool() {
        let function = json!({"type": "function", "name": "web_search", "description": "",
            "parameters": {"type": "object"}});
        let mut request = with(json!({"tools": [function]}));
        assert!(!super::has_hosted_search(&request.body));
        request.strip_hosted_search = true;
        assert_eq!(
            responses(&request, "m", json!({}))["tools"],
            json!([function])
        );
    }

    #[test]
    fn store_true_becomes_false_and_other_values_are_untouched() {
        assert_eq!(
            responses(&with(json!({"store": true})), "m", json!({}))["store"],
            false
        );
        assert_eq!(
            responses(&with(json!({"store": false})), "m", json!({}))["store"],
            false
        );
        assert!(
            responses(&with(json!({})), "m", json!({}))
                .get("store")
                .is_none()
        );
    }
}
