//! Patches for `/v1/messages` and `/v1/messages/count_tokens` bodies forwarded
//! without conversion.

use super::Shaping;
use crate::upstream::BackendFinalizationPolicies;
use serde_json::Map as JsonMap;
use serde_json::Value;
use serde_json::json;

/// Sampling fields the Messages protocol defines at the top level.
const SAMPLING_FIELDS: [&str; 3] = ["temperature", "top_p", "top_k"];

pub(super) fn patch(
    body: &mut JsonMap<String, Value>,
    model: &str,
    prefix: Option<&str>,
    strip_hosted_search: bool,
    shaping: &Shaping<'_>,
) {
    if let Some(prefix) = prefix {
        prefix_system(body, prefix);
    }
    super::gap_fill_fields(
        body,
        &super::sampling_defaults(shaping, model),
        &SAMPLING_FIELDS,
        "max_tokens",
    );
    apply_effort(body, model, shaping.policies);
    if strip_hosted_search {
        strip_hosted_search_tools(body);
    }
}

/// A token count depends on the prompt only, so sampling and effort are left
/// alone.
pub(super) fn patch_count_tokens(
    body: &mut JsonMap<String, Value>,
    prefix: Option<&str>,
    strip_hosted_search: bool,
) {
    if let Some(prefix) = prefix {
        prefix_system(body, prefix);
    }
    if strip_hosted_search {
        strip_hosted_search_tools(body);
    }
}

/// Put `prefix` before the `system` text, as a leading text block when
/// `system` is an array.
fn prefix_system(body: &mut JsonMap<String, Value>, prefix: &str) {
    match body.get_mut("system") {
        Some(Value::String(text)) => *text = super::join_prefix(prefix, text),
        Some(Value::Array(blocks)) => blocks.insert(0, json!({"type": "text", "text": prefix})),
        _ => {
            body.insert("system".to_string(), Value::String(prefix.to_string()));
        }
    }
}

/// Write the profile's effort into `output_config.effort`. An explicit
/// thinking budget or a disabled thinking block is the client's own effort
/// choice, so the profile default does not fill in next to it.
fn apply_effort(
    body: &mut JsonMap<String, Value>,
    model: &str,
    policies: &BackendFinalizationPolicies,
) {
    let client_effort = body
        .get("output_config")
        .and_then(|config| config.get("effort"))
        .and_then(Value::as_str)
        .map(str::to_string);
    let thinking = body.get("thinking");
    let thinking_decides = thinking.is_some_and(|thinking| {
        thinking.get("type").and_then(Value::as_str) == Some("disabled")
            || thinking
                .get("budget_tokens")
                .is_some_and(|budget| !budget.is_null())
    });
    let Some(level) =
        super::resolved_effort_level(policies, model, client_effort.as_deref(), !thinking_decides)
    else {
        return;
    };
    let config = body
        .entry("output_config")
        .or_insert_with(|| Value::Object(JsonMap::new()));
    if config.is_null() {
        *config = Value::Object(JsonMap::new());
    }
    if let Value::Object(config) = config {
        config.insert("effort".to_string(), Value::String(level));
    }
}

/// A hosted web-search tool: a `web_search_*` tool type, by the same rule as
/// the typed Messages adapter. A tool that is only named `web_search` is a
/// client tool.
fn is_hosted_search_tool(tool: &Value) -> bool {
    tool.get("type")
        .and_then(Value::as_str)
        .is_some_and(crate::models::anthropic::is_hosted_web_search_tool_type)
}

pub(super) fn has_hosted_search(body: &JsonMap<String, Value>) -> bool {
    body.get("tools")
        .and_then(Value::as_array)
        .is_some_and(|tools| tools.iter().any(is_hosted_search_tool))
}

/// Remove hosted web-search tools. A `tool_choice` that forces a removed tool,
/// or that requires a tool when none is left, becomes `auto`; `tools` and an
/// `auto` choice are dropped when no tool is left.
fn strip_hosted_search_tools(body: &mut JsonMap<String, Value>) {
    let Some(tools) = body.get_mut("tools").and_then(Value::as_array_mut) else {
        return;
    };
    let mut stripped_names = Vec::new();
    tools.retain(|tool| {
        let hosted = is_hosted_search_tool(tool);
        if hosted {
            stripped_names.push(
                tool.get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("web_search")
                    .to_string(),
            );
        }
        !hosted
    });
    if stripped_names.is_empty() {
        return;
    }
    let no_tools_remaining = tools.is_empty();
    if no_tools_remaining {
        body.shift_remove("tools");
    }
    let Some(choice) = body.get("tool_choice") else {
        return;
    };
    let kind = choice.get("type").and_then(Value::as_str);
    let forces_stripped = kind == Some("tool")
        && choice
            .get("name")
            .and_then(Value::as_str)
            .is_some_and(|name| stripped_names.iter().any(|stripped| stripped == name));
    let relaxed = forces_stripped || (kind == Some("any") && no_tools_remaining);
    if no_tools_remaining && (relaxed || kind == Some("auto")) {
        body.shift_remove("tool_choice");
    } else if relaxed {
        body.insert("tool_choice".to_string(), json!({"type": "auto"}));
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

    fn messages(request: &NativeRequest, model: &str, config: Value) -> Value {
        patched(
            request,
            ProxySurface::Messages,
            model,
            &policies(config),
            true,
        )
    }

    fn base() -> Value {
        json!({
            "model": "alias", "max_tokens": 16, "metadata": {"z": 1, "a": 2},
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
        })
    }

    fn with(extra: Value) -> NativeRequest {
        let mut body = object(base());
        body.extend(object(extra));
        NativeRequest {
            body,
            system_prompt_prefix: None,
            strip_hosted_search: false,
        }
    }

    #[test]
    fn model_is_rewritten_and_nothing_else_changes() {
        let body = messages(&request(base()), "served", json!({}));
        assert_eq!(keys(&body), ["model", "max_tokens", "metadata", "messages"]);
        assert_eq!(keys(&body["metadata"]), ["z", "a"]);
        let mut expected = base();
        expected["model"] = json!("served");
        assert_eq!(body, expected);
    }

    #[test]
    fn prefix_joins_a_string_system_leads_an_array_system_and_creates_a_missing_one() {
        let prefixed = |extra| {
            let mut request = with(extra);
            request.system_prompt_prefix = Some("PREFIX".to_string());
            messages(&request, "m", json!({}))["system"].clone()
        };
        assert_eq!(
            prefixed(json!({"system": "Be brief."})),
            "PREFIX\n\nBe brief."
        );
        assert_eq!(
            prefixed(json!({"system": [{"type": "text", "text": "Be brief.",
                "cache_control": {"type": "ephemeral"}}]})),
            json!([{"type": "text", "text": "PREFIX"},
                {"type": "text", "text": "Be brief.", "cache_control": {"type": "ephemeral"}}])
        );
        assert_eq!(prefixed(json!({})), "PREFIX");
    }

    #[test]
    fn only_protocol_sampling_fields_are_filled_and_client_values_win() {
        let config = json!({"upstream_chat_kwargs": {
            "temperature": 0.2, "top_p": 0.8, "top_k": 40, "max_completion_tokens": 999,
            "chat_template_kwargs": {"enable_thinking": true}, "presence_penalty": 1
        }});
        let body = messages(&with(json!({"temperature": 0.9})), "m", config.clone());
        assert_eq!(body["temperature"], 0.9);
        assert_eq!(body["top_p"], 0.8);
        assert_eq!(body["top_k"], 40);
        assert_eq!(body["max_tokens"], 16);
        for key in [
            "max_completion_tokens",
            "chat_template_kwargs",
            "presence_penalty",
        ] {
            assert!(body.get(key).is_none(), "{key}");
        }

        let mut unset = object(base());
        unset.shift_remove("max_tokens");
        let request = NativeRequest {
            body: unset,
            system_prompt_prefix: None,
            strip_hosted_search: false,
        };
        assert_eq!(messages(&request, "m", config)["max_tokens"], 999);
    }

    #[test]
    fn effort_default_and_bare_level_map_write_output_config_effort() {
        let config = json!({"model_profiles": {"m": {
            "reasoning_effort_default": "medium",
            "reasoning_effort_map": {"medium": "high", "max": {"chat_template_kwargs": {"x": 1}}}
        }}});
        let effort = |extra| messages(&with(extra), "m", config.clone())["output_config"].clone();
        assert_eq!(effort(json!({})), json!({"effort": "high"}));
        assert_eq!(
            effort(json!({"output_config": {"format": {"type": "text"}, "effort": "medium"}})),
            json!({"format": {"type": "text"}, "effort": "high"})
        );
        assert_eq!(
            effort(json!({"output_config": {"effort": "max"}})),
            json!({"effort": "max"})
        );
        assert_eq!(
            effort(json!({"thinking": {"type": "enabled", "budget_tokens": 2048}})),
            Value::Null
        );
        assert_eq!(
            effort(json!({"thinking": {"type": "disabled"}})),
            Value::Null
        );
    }

    #[test]
    fn hosted_search_tools_are_recognised_by_type() {
        let hosted = |tools| super::has_hosted_search(&with(json!({"tools": tools})).body);
        assert!(hosted(
            json!([{"type": "web_search_20250305", "name": "web_search"}])
        ));
        assert!(hosted(
            json!([{"type": "web_search_20260209", "name": "web_search"}])
        ));
        assert!(!hosted(json!([{"name": "web_search"}])));
        assert!(!hosted(
            json!([{"name": "web_search", "input_schema": {"type": "object"}}])
        ));
        assert!(!hosted(json!([{
            "type": "custom", "name": "web_search", "input_schema": {"type": "object"}
        }])));
        assert!(!hosted(
            json!([{"name": "lookup", "input_schema": {"type": "object"}}])
        ));
    }

    #[test]
    fn stripping_the_only_tool_drops_tools_and_the_forced_choice() {
        let mut request = with(json!({
            "tools": [{"type": "web_search_20250305", "name": "web_search"}],
            "tool_choice": {"type": "tool", "name": "web_search"}
        }));
        request.strip_hosted_search = true;
        let body = messages(&request, "m", json!({}));
        assert!(body.get("tools").is_none());
        assert!(body.get("tool_choice").is_none());

        let mut required = with(json!({
            "tools": [{"type": "web_search_20250305", "name": "web_search"}],
            "tool_choice": {"type": "any"}
        }));
        required.strip_hosted_search = true;
        assert!(
            messages(&required, "m", json!({}))
                .get("tool_choice")
                .is_none()
        );
    }

    #[test]
    fn stripping_one_of_several_tools_relaxes_only_a_choice_that_forced_it() {
        let lookup = json!({"name": "lookup", "input_schema": {"type": "object"}});
        let strip = |choice: Value| {
            let mut request = with(json!({
                "tools": [{"type": "web_search_20250305", "name": "web_search"}, lookup],
                "tool_choice": choice
            }));
            request.strip_hosted_search = true;
            messages(&request, "m", json!({}))
        };
        let body = strip(json!({"type": "tool", "name": "web_search"}));
        assert_eq!(body["tools"], json!([lookup]));
        assert_eq!(body["tool_choice"], json!({"type": "auto"}));
        assert_eq!(
            strip(json!({"type": "any"}))["tool_choice"],
            json!({"type": "any"})
        );
        assert_eq!(
            strip(json!({"type": "tool", "name": "lookup"}))["tool_choice"],
            json!({"type": "tool", "name": "lookup"})
        );
    }

    #[test]
    fn count_tokens_gets_the_model_and_prefix_but_no_sampling_or_effort() {
        let config = json!({
            "upstream_chat_kwargs": {"temperature": 0.2},
            "model_profiles": {"m": {"reasoning_effort": {"default": "high"}}}
        });
        let mut request = with(json!({"system": "Be brief."}));
        request.system_prompt_prefix = Some("PREFIX".to_string());
        let body = patched(
            &request,
            ProxySurface::MessagesCountTokens,
            "m",
            &policies(config),
            true,
        );
        assert_eq!(body["model"], "m");
        assert_eq!(body["system"], "PREFIX\n\nBe brief.");
        assert!(body.get("temperature").is_none());
        assert!(body.get("output_config").is_none());
    }
}
