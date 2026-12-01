//! Shaping of request bodies forwarded to an upstream that speaks the client's
//! protocol.
//!
//! A forwarded body is the client's JSON object with a fixed set of patches
//! applied for the provider model the request is finally sent to. Each patch is
//! a pure function over the object and changes nothing when it has nothing to
//! do. [`sse`] reads the events of a relayed stream and [`observe`] reports a
//! relayed response to the debug UI.

pub(crate) mod chat;
pub(crate) mod messages;
pub(crate) mod observe;
pub(crate) mod responses;
pub(crate) mod sse;

use crate::upstream::BackendFinalizationPolicies;
use crate::upstream::MAX_TOKEN_ALIAS_KEYS;
use crate::upstream::ProxySurface;
use crate::upstream::merge_json_value_preserve_destination;
use crate::upstream::policy_for_model;
use serde_json::Map as JsonMap;
use serde_json::Value;

/// A client request that is forwarded without conversion, with the inputs of
/// the patches that do not depend on the provider it reaches.
#[derive(Debug, Clone)]
pub struct NativeRequest {
    /// The client's request body.
    pub body: JsonMap<String, Value>,
    /// Text placed before the client's own system text.
    pub system_prompt_prefix: Option<String>,
    /// Remove hosted web-search tools from the body. Set when the gateway has
    /// no search backend, so neither the gateway nor the upstream runs them.
    pub strip_hosted_search: bool,
}

/// What the provider that receives a forwarded request contributes to its
/// shaping.
pub(crate) struct Shaping<'a> {
    /// Per-model policies, looked up by the model the request is sent with.
    pub policies: &'a BackendFinalizationPolicies,
    /// The provider's own `upstream_chat_kwargs`.
    pub provider_kwargs: &'a JsonMap<String, Value>,
    /// Collapse text-only content arrays of chat messages to strings.
    pub flatten_content: bool,
}

impl NativeRequest {
    /// The body to send to a provider as `model`. Patches run in a fixed
    /// order: model, system prompt prefix, sampling defaults, reasoning
    /// effort, the chat-only template kwargs and content flattening, hosted
    /// search removal, and the Responses `store` flag.
    pub(crate) fn patched_body(
        &self,
        surface: ProxySurface,
        model: &str,
        shaping: &Shaping<'_>,
    ) -> JsonMap<String, Value> {
        let mut body = self.body.clone();
        // Without a resolved model the body keeps whatever the client sent.
        if !model.is_empty() {
            body.insert("model".to_string(), Value::String(model.to_string()));
        }
        let prefix = self.system_prompt_prefix.as_deref();
        match surface {
            ProxySurface::Chat => chat::patch(&mut body, model, prefix, shaping),
            ProxySurface::Messages => {
                messages::patch(&mut body, model, prefix, self.strip_hosted_search, shaping);
            }
            ProxySurface::MessagesCountTokens => {
                messages::patch_count_tokens(&mut body, prefix, self.strip_hosted_search);
            }
            ProxySurface::Responses => {
                responses::patch(&mut body, model, prefix, self.strip_hosted_search, shaping);
            }
            ProxySurface::Completions => {}
        }
        body
    }
}

/// Whether `body` asks for a hosted web-search tool, which only the gateway's
/// search backend can run.
pub(crate) fn has_hosted_search(surface: ProxySurface, body: &JsonMap<String, Value>) -> bool {
    match surface {
        ProxySurface::Messages | ProxySurface::MessagesCountTokens => {
            messages::has_hosted_search(body)
        }
        ProxySurface::Responses => responses::has_hosted_search(body),
        ProxySurface::Chat | ProxySurface::Completions => false,
    }
}

/// `prefix`, a blank line, then the client's own text.
fn join_prefix(prefix: &str, existing: &str) -> String {
    if existing.is_empty() {
        prefix.to_string()
    } else {
        format!("{prefix}\n\n{existing}")
    }
}

/// Whether `key` carries a value in `body`. An explicit `null` counts as unset.
fn is_set(body: &JsonMap<String, Value>, key: &str) -> bool {
    body.get(key).is_some_and(|value| !value.is_null())
}

/// The configured sampling defaults for a request sent as `model`: the
/// provider's own kwargs over the model's kwargs. The max-token aliases are one
/// setting, so a provider alias suppresses every model alias.
fn sampling_defaults(shaping: &Shaping<'_>, model: &str) -> JsonMap<String, Value> {
    let mut defaults = shaping.provider_kwargs.clone();
    gap_fill(&mut defaults, &shaping.policies.resolve_chat_kwargs(model));
    defaults
}

/// Fill `body` from `defaults` without overriding anything the body sets.
/// Nested objects merge key by key. When the body sets any max-token alias,
/// no alias is filled.
fn gap_fill(body: &mut JsonMap<String, Value>, defaults: &JsonMap<String, Value>) {
    let max_tokens_set = MAX_TOKEN_ALIAS_KEYS.iter().any(|alias| is_set(body, alias));
    for (key, value) in defaults {
        if max_tokens_set && MAX_TOKEN_ALIAS_KEYS.contains(&key.as_str()) {
            continue;
        }
        match body.get_mut(key) {
            Some(existing) if !existing.is_null() => {
                merge_json_value_preserve_destination(existing, value);
            }
            _ => {
                body.insert(key.clone(), value.clone());
            }
        }
    }
}

/// Fill the top-level fields a protocol defines from chat-vocabulary
/// `defaults`: each of `fields` under its own name, and the first configured
/// max-token alias as `max_token_field`. Keys the body sets are kept, and a
/// body that sets any max-token alias gets none filled.
fn gap_fill_fields(
    body: &mut JsonMap<String, Value>,
    defaults: &JsonMap<String, Value>,
    fields: &[&str],
    max_token_field: &str,
) {
    for field in fields {
        if let Some(value) = defaults.get(*field).filter(|value| !value.is_null())
            && !is_set(body, field)
        {
            body.insert((*field).to_string(), value.clone());
        }
    }
    if MAX_TOKEN_ALIAS_KEYS.iter().any(|alias| is_set(body, alias)) {
        return;
    }
    if let Some(value) = MAX_TOKEN_ALIAS_KEYS
        .iter()
        .find_map(|alias| defaults.get(*alias).filter(|value| !value.is_null()))
    {
        body.insert(max_token_field.to_string(), value.clone());
    }
}

/// The level an effort-map entry stands for when the entry is a bare level: a
/// JSON string, or an object whose only key is `reasoning_effort` with a
/// string value. Other entries are chat request fragments.
fn fragment_level(fragment: &Value) -> Option<&str> {
    match fragment {
        Value::String(level) => Some(level),
        Value::Object(map) if map.len() == 1 => map.get("reasoning_effort")?.as_str(),
        _ => None,
    }
}

/// The effort level to write into a protocol whose effort is one field, or
/// `None` to leave the body as it is. The model's effort map translates the
/// client's level (or the profile default when `fill_default` and the client
/// set none) when the entry is a bare level. Without such an entry the profile
/// default fills an unset level.
fn resolved_effort_level(
    policies: &BackendFinalizationPolicies,
    model: &str,
    client_effort: Option<&str>,
    fill_default: bool,
) -> Option<String> {
    let policy = policy_for_model(&policies.effort, model)?;
    let client_level = client_effort
        .map(str::trim)
        .filter(|level| !level.is_empty())
        .map(str::to_ascii_lowercase);
    let default = policy.default.clone().filter(|_| fill_default);
    let level = client_level.clone().or_else(|| default.clone())?;
    let mapped = policy
        .map
        .get(&level)
        .or_else(|| policy.map.get("*"))
        .and_then(fragment_level);
    match mapped {
        Some(mapped) => Some(mapped.to_string()),
        None if client_level.is_none() => default,
        None => None,
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    use crate::config::Config;
    use crate::config::PersistedConfig;

    /// The leaf policies a gateway configured with `config` applies.
    pub(crate) fn policies(config: Value) -> BackendFinalizationPolicies {
        let persisted: PersistedConfig = serde_json::from_value(config).expect("config");
        BackendFinalizationPolicies::from_config(
            &Config::from_persisted(&persisted).expect("config"),
        )
    }

    pub(crate) fn object(value: Value) -> JsonMap<String, Value> {
        value.as_object().expect("object").clone()
    }

    pub(crate) fn request(body: Value) -> NativeRequest {
        NativeRequest {
            body: object(body),
            system_prompt_prefix: None,
            strip_hosted_search: false,
        }
    }

    /// Patch `request` for `model` under `policies` with no provider kwargs.
    pub(crate) fn patched(
        request: &NativeRequest,
        surface: ProxySurface,
        model: &str,
        policies: &BackendFinalizationPolicies,
        flatten_content: bool,
    ) -> Value {
        Value::Object(request.patched_body(
            surface,
            model,
            &Shaping {
                policies,
                provider_kwargs: &JsonMap::new(),
                flatten_content,
            },
        ))
    }

    pub(crate) fn keys(value: &Value) -> Vec<&str> {
        value
            .as_object()
            .expect("object")
            .keys()
            .map(String::as_str)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::*;
    use super::*;
    use serde_json::json;

    #[test]
    fn provider_kwargs_win_over_model_kwargs_and_share_the_max_token_group() {
        let policies = policies(json!({
            "upstream_chat_kwargs": {"temperature": 0.1, "top_p": 0.9, "max_tokens": 100}
        }));
        let provider = object(json!({"temperature": 0.5, "max_completion_tokens": 7}));
        let defaults = sampling_defaults(
            &Shaping {
                policies: &policies,
                provider_kwargs: &provider,
                flatten_content: false,
            },
            "m",
        );
        assert_eq!(
            Value::Object(defaults),
            json!({"temperature": 0.5, "max_completion_tokens": 7, "top_p": 0.9})
        );
    }

    #[test]
    fn effort_map_entries_that_are_bare_levels_translate_and_fragments_do_not() {
        let policies = policies(json!({"model_profiles": {"m": {
            "reasoning_effort_default": "medium",
            "reasoning_effort_map": {
                "low": "minimal",
                "medium": {"reasoning_effort": "high"},
                "max": {"chat_template_kwargs": {"budget": 9}}
            }
        }}}));
        let level = |client, fill| resolved_effort_level(&policies, "m", client, fill);
        assert_eq!(level(Some("LOW"), true).as_deref(), Some("minimal"));
        assert_eq!(level(None, true).as_deref(), Some("high"));
        assert_eq!(level(None, false), None);
        assert_eq!(level(Some("max"), true), None);
        assert_eq!(level(Some("xhigh"), true), None);
        assert_eq!(resolved_effort_level(&policies, "other", None, true), None);
    }

    #[test]
    fn an_unmapped_default_fills_only_an_unset_level() {
        let policies = policies(json!({"model_profiles": {"m": {
            "reasoning_effort_default": "low",
            "reasoning_effort_map": {"max": "high"}
        }}}));
        assert_eq!(
            resolved_effort_level(&policies, "m", None, true).as_deref(),
            Some("low")
        );
        assert_eq!(
            resolved_effort_level(&policies, "m", Some("medium"), true),
            None
        );
    }
}
