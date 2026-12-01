use crate::discovery::IpNetwork;
use regex::Regex;
use serde::Deserialize;
use serde::Serialize;
use serde::de::{Deserializer, Error as DeError};
use serde::ser::{SerializeMap, Serializer};
use serde_json::Map as JsonMap;
use serde_json::Value as JsonValue;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::net::SocketAddr;
use std::path::Path;
use std::path::PathBuf;
use std::time::Duration;
use url::Url;

/// Upstream-compatible per-profile reasoning shaping. The fork's older
/// `reasoning_effort_map` accepts arbitrary request fragments and remains the
/// more expressive form; this typed form is retained as a convenient shorthand
/// for top-level effort remapping plus a dynamic thinking template kwarg.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ReasoningConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub map: BTreeMap<String, String>,
    #[serde(skip_serializing_if = "is_default_thinking_param_name")]
    pub thinking_param_name: String,
    #[serde(skip_serializing_if = "is_default_thinking_param_value_on")]
    pub thinking_param_value_on: JsonValue,
    #[serde(skip_serializing_if = "is_default_thinking_param_value_off")]
    pub thinking_param_value_off: JsonValue,
}

const DEFAULT_THINKING_PARAM_NAME: &str = "enable_thinking";

fn default_thinking_param_name() -> String {
    DEFAULT_THINKING_PARAM_NAME.to_string()
}

fn default_thinking_param_value_on() -> JsonValue {
    JsonValue::Bool(true)
}

fn default_thinking_param_value_off() -> JsonValue {
    JsonValue::Bool(false)
}

fn is_default_thinking_param_name(name: &str) -> bool {
    name == DEFAULT_THINKING_PARAM_NAME
}

fn is_default_thinking_param_value_on(value: &JsonValue) -> bool {
    matches!(value, JsonValue::Bool(true))
}

fn is_default_thinking_param_value_off(value: &JsonValue) -> bool {
    matches!(value, JsonValue::Bool(false))
}

impl Default for ReasoningConfig {
    fn default() -> Self {
        Self {
            default: None,
            map: BTreeMap::new(),
            thinking_param_name: default_thinking_param_name(),
            thinking_param_value_on: default_thinking_param_value_on(),
            thinking_param_value_off: default_thinking_param_value_off(),
        }
    }
}

impl ReasoningConfig {
    pub fn thinking_param_value(&self, on: bool) -> &JsonValue {
        if on {
            &self.thinking_param_value_on
        } else {
            &self.thinking_param_value_off
        }
    }
}

impl<'de> Deserialize<'de> for ReasoningConfig {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Raw {
            #[serde(default)]
            default: Option<String>,
            #[serde(default)]
            map: BTreeMap<String, String>,
            #[serde(default = "default_thinking_param_name")]
            thinking_param_name: String,
            #[serde(default = "default_thinking_param_value_on")]
            thinking_param_value_on: JsonValue,
            #[serde(default = "default_thinking_param_value_off")]
            thinking_param_value_off: JsonValue,
        }

        let raw = Raw::deserialize(deserializer)?;
        let map = raw
            .map
            .into_iter()
            .filter_map(|(key, value)| {
                let key = key.trim().to_ascii_lowercase();
                let value = value.trim().to_string();
                (!key.is_empty() && !value.is_empty()).then_some((key, value))
            })
            .collect();
        let default = raw.default.and_then(|value| {
            let value = value.trim().to_string();
            (!value.is_empty()).then_some(value)
        });
        let thinking_param_name = if raw.thinking_param_name.trim().is_empty() {
            default_thinking_param_name()
        } else {
            raw.thinking_param_name.trim().to_string()
        };
        Ok(Self {
            default,
            map,
            thinking_param_name,
            thinking_param_value_on: raw.thinking_param_value_on,
            thinking_param_value_off: raw.thinking_param_value_off,
        })
    }
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingType {
    Adaptive,
    Enabled,
}

impl ThinkingType {
    fn as_str(self) -> &'static str {
        match self {
            Self::Adaptive => "adaptive",
            Self::Enabled => "enabled",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EffortLevel {
    Max,
    Xhigh,
    High,
    Medium,
    Low,
    Minimal,
    #[serde(rename = "none")]
    Disabled,
}

impl EffortLevel {
    fn as_str(self) -> &'static str {
        match self {
            Self::Max => "max",
            Self::Xhigh => "xhigh",
            Self::High => "high",
            Self::Medium => "medium",
            Self::Low => "low",
            Self::Minimal => "minimal",
            Self::Disabled => "none",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContextFeature {
    #[serde(rename = "clear_thinking_20251015")]
    ClearThinking20251015,
    #[serde(rename = "clear_tool_uses_20250919")]
    ClearToolUses20250919,
    #[serde(rename = "compact_20260112")]
    Compact20260112,
}

impl ContextFeature {
    fn as_str(self) -> &'static str {
        match self {
            Self::ClearThinking20251015 => "clear_thinking_20251015",
            Self::ClearToolUses20250919 => "clear_tool_uses_20250919",
            Self::Compact20260112 => "compact_20260112",
        }
    }
}

fn supported_obj(supported: bool) -> JsonValue {
    JsonValue::Object(JsonMap::from_iter([(
        "supported".to_string(),
        JsonValue::Bool(supported),
    )]))
}

/// Anthropic capability with a single support flag. A bare boolean is accepted
/// as shorthand for `{ supported: ... }`.
#[derive(Debug, Clone, PartialEq, Default, Serialize)]
pub struct SimpleCap {
    pub supported: bool,
}

impl SimpleCap {
    fn to_wire(&self) -> JsonValue {
        supported_obj(self.supported)
    }
}

impl<'de> Deserialize<'de> for SimpleCap {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = JsonValue::deserialize(deserializer)?;
        if let Some(supported) = value.as_bool() {
            return Ok(Self { supported });
        }
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Raw {
            #[serde(default = "default_true")]
            supported: bool,
        }
        let raw = serde_json::from_value::<Raw>(value)
            .map_err(|err| <D::Error as serde::de::Error>::custom(err.to_string()))?;
        Ok(Self {
            supported: raw.supported,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ThinkingCap {
    #[serde(default = "default_true")]
    pub supported: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub types: Vec<ThinkingType>,
}

impl ThinkingCap {
    fn to_wire(&self) -> JsonValue {
        let types = self
            .types
            .iter()
            .map(|kind| (kind.as_str().to_string(), supported_obj(self.supported)))
            .collect();
        JsonValue::Object(JsonMap::from_iter([
            ("supported".to_string(), JsonValue::Bool(self.supported)),
            ("types".to_string(), JsonValue::Object(types)),
        ]))
    }
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EffortCap {
    #[serde(default = "default_true")]
    pub supported: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub levels: Vec<EffortLevel>,
}

impl EffortCap {
    fn to_wire(&self) -> JsonValue {
        let mut map = JsonMap::new();
        map.insert("supported".to_string(), JsonValue::Bool(self.supported));
        for level in &self.levels {
            map.insert(level.as_str().to_string(), supported_obj(self.supported));
        }
        JsonValue::Object(map)
    }
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContextManagementCap {
    #[serde(default = "default_true")]
    pub supported: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub features: Vec<ContextFeature>,
}

impl ContextManagementCap {
    fn to_wire(&self) -> JsonValue {
        let mut map = JsonMap::new();
        map.insert("supported".to_string(), JsonValue::Bool(self.supported));
        for feature in &self.features {
            map.insert(feature.as_str().to_string(), supported_obj(self.supported));
        }
        JsonValue::Object(map)
    }
}

/// Per-profile capability overrides used by Anthropic-compatible `/v1/models`.
/// Each configured capability replaces that one key while unconfigured keys
/// retain the upstream/default advertisement.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CapabilitiesConfig {
    pub batch: Option<SimpleCap>,
    pub citations: Option<SimpleCap>,
    pub code_execution: Option<SimpleCap>,
    pub image_input: Option<SimpleCap>,
    pub pdf_input: Option<SimpleCap>,
    pub structured_outputs: Option<SimpleCap>,
    pub thinking: Option<ThinkingCap>,
    pub effort: Option<EffortCap>,
    pub context_management: Option<ContextManagementCap>,
}

impl CapabilitiesConfig {
    pub fn merge_into(&self, mut base: JsonValue) -> JsonValue {
        let Some(map) = base.as_object_mut() else {
            return base;
        };
        macro_rules! replace {
            ($field:ident) => {
                if let Some(cap) = &self.$field {
                    map.insert(stringify!($field).to_string(), cap.to_wire());
                }
            };
        }
        replace!(batch);
        replace!(citations);
        replace!(code_execution);
        replace!(image_input);
        replace!(pdf_input);
        replace!(structured_outputs);
        replace!(thinking);
        replace!(effort);
        replace!(context_management);
        base
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Action {
    #[default]
    Accept,
    Reject,
    Drop,
    Rewrite,
}

impl Action {
    fn is_accept(&self) -> bool {
        *self == Self::Accept
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum When {
    Leading,
    Inline,
    Always,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct RoleRule {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub when: Option<When>,
    #[serde(skip_serializing_if = "Action::is_accept")]
    pub action: Action,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tag: Option<String>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub tag_attributes: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RoleRuleSet {
    pub rules: Vec<RoleRule>,
}

impl<'de> Deserialize<'de> for RoleRuleSet {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = JsonValue::deserialize(deserializer)?;
        let rules = if value.is_array() {
            serde_json::from_value(value).map_err(DeError::custom)?
        } else {
            vec![serde_json::from_value(value).map_err(DeError::custom)?]
        };
        Ok(Self { rules })
    }
}

impl Serialize for RoleRuleSet {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        if self.rules.len() == 1 {
            self.rules[0].serialize(serializer)
        } else {
            self.rules.serialize(serializer)
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct RolesConfig {
    pub merge_adjacent: Vec<String>,
    pub rules: BTreeMap<String, RoleRuleSet>,
}

impl<'de> Deserialize<'de> for RolesConfig {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = JsonValue::deserialize(deserializer)?;
        let JsonValue::Object(map) = value else {
            return Err(DeError::custom(
                "roles must be a map of role names to rules",
            ));
        };
        let mut merge_adjacent = Vec::new();
        let mut rules = BTreeMap::new();
        for (key, value) in map {
            if key == "merge_adjacent" {
                merge_adjacent = serde_json::from_value(value).map_err(DeError::custom)?;
            } else {
                rules.insert(key, serde_json::from_value(value).map_err(DeError::custom)?);
            }
        }
        Ok(Self {
            merge_adjacent,
            rules,
        })
    }
}

impl Serialize for RolesConfig {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut map = serializer.serialize_map(Some(
            self.rules.len() + usize::from(!self.merge_adjacent.is_empty()),
        ))?;
        if !self.merge_adjacent.is_empty() {
            map.serialize_entry("merge_adjacent", &self.merge_adjacent)?;
        }
        for (key, rules) in &self.rules {
            map.serialize_entry(key, rules)?;
        }
        map.end()
    }
}

impl RolesConfig {
    pub fn rules_for(&self, role: &str) -> Option<&[RoleRule]> {
        self.rules
            .get(role)
            .or_else(|| self.rules.get("*"))
            .map(|set| set.rules.as_slice())
    }

    fn validate(&self) -> Result<(), String> {
        for (role, set) in &self.rules {
            for rule in &set.rules {
                let has_target = rule
                    .target_role
                    .as_deref()
                    .is_some_and(|target| !target.trim().is_empty());
                if rule.action == Action::Rewrite && !has_target {
                    return Err(format!(
                        "roles[{role}]: action `rewrite` requires a non-empty `target_role`"
                    ));
                }
                if rule.action != Action::Rewrite && rule.target_role.is_some() {
                    return Err(format!(
                        "roles[{role}]: `target_role` is only valid with action `rewrite`"
                    ));
                }
                if rule.tag.as_deref().is_some_and(|tag| !valid_tag_name(tag)) {
                    return Err(format!("roles[{role}]: invalid tag name"));
                }
                if !rule.tag_attributes.is_empty() && rule.tag.is_none() {
                    return Err(format!(
                        "roles[{role}]: `tag_attributes` requires a non-empty `tag`"
                    ));
                }
                if rule.tag_attributes.keys().any(|key| !valid_tag_name(key)) {
                    return Err(format!("roles[{role}]: invalid tag attribute name"));
                }
            }
        }
        // `merge_adjacent` collapses a run of same-role messages into ONE,
        // discarding every non-content field (tool_call_id/name/reasoning/
        // tool_calls). That is lossy for roles that carry those — merging
        // `assistant` drops its tool_calls, merging `tool` orphans a
        // tool_call_id — so restrict merging to content-only roles. This also
        // keeps the merge safe to re-run before every upstream send.
        const MERGE_SAFE_ROLES: [&str; 3] = ["system", "developer", "user"];
        for role in &self.merge_adjacent {
            if !MERGE_SAFE_ROLES.contains(&role.as_str()) {
                return Err(format!(
                    "merge_adjacent[{role}]: only content-only roles {MERGE_SAFE_ROLES:?} may be merged (merging `tool`/`assistant` discards tool_call_id/tool_calls)"
                ));
            }
        }
        Ok(())
    }
}

fn valid_tag_name(name: &str) -> bool {
    let name = name.trim();
    !name.is_empty()
        && name
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | ':' | '.'))
}

#[derive(Debug, Clone)]
pub struct Config {
    pub bind_addr: SocketAddr,
    pub upstream_base_url: Url,
    pub upstream_api_key: Option<String>,
    pub upstream_model: Option<String>,
    pub system_prompt_prefix: Option<String>,
    pub upstream_request_log_path: Option<PathBuf>,
    pub upstream_chat_kwargs: JsonMap<String, JsonValue>,
    /// Client protocols the top-level single upstream speaks natively.
    pub native_apis: Vec<NativeApi>,
    pub upstreams: Vec<UpstreamConfig>,
    pub fallback_upstreams: Vec<FallbackUpstreamConfig>,
    /// Require exact model IDs or configured routes/aliases and disable failover.
    /// Blank model names still select the first catalog model.
    pub strict_routing: bool,
    /// Seconds between background `/v1/models` probes of each upstream
    /// endpoint. The probes maintain endpoint reachability and the model
    /// catalog. Values below 1 are treated as 1.
    pub upstream_probe_interval_secs: u64,
    pub model_profiles: BTreeMap<String, ModelProfile>,
    /// Ad-hoc model routes (G7). Each route maps a request-model *name* (which
    /// may be a glob pattern such as `claude-opus-*`) to a synthetic upstream
    /// (base URL + optional upstream model). Routes turn the gateway into
    /// routing mode and are matched in `RoutingModelCatalog::resolve` strictly
    /// between an exact catalog model id and the canonical-key/default
    /// fallbacks, so an exact upstream model id always beats a glob route.
    /// DECLARATION order is preserved (file order, then CLI `--model-route`
    /// merged in) so the FIRST matching glob wins when two globs overlap.
    pub model_routes: Vec<ModelRoute>,
    /// Forces the backend chat-template contract (`kimi`/`deepseek`) regardless
    /// of the model name, when family auto-detection from the model id is wrong
    /// (G2). Profile-level `template_family` overrides this global value.
    pub template_family: Option<String>,
    pub brave_base_url: Url,
    pub brave_api_key: Option<String>,
    pub brave_max_results: usize,
    pub request_timeout: Duration,
    pub connect_timeout_secs: u64,
    pub max_web_search_rounds: usize,
    pub flatten_content: bool,
    pub debug_log_max_age_hours: Option<u64>,
    /// Floor for the reduced completion budget when retrying a context-window
    /// overflow (G1). A shrink-and-retry never pushes `max_completion_tokens`
    /// below this value, so a near-full prompt still gets a usable (if small)
    /// completion budget instead of being clamped to zero/negative.
    pub min_completion_tokens: i64,
    /// Per-frame byte ceiling for the UPSTREAM SSE read path (G6, DoS guard).
    /// A hostile/buggy upstream that streams an oversized or never-terminated
    /// SSE frame (no `\n\n` event boundary) would otherwise grow the parser
    /// buffer without bound. When the bytes accumulated since the last event
    /// boundary exceed this value, the stream is rejected as an `AppError`
    /// before unbounded accumulation. The inbound-request-body cap in `http.rs`
    /// does NOT cover this response-read path.
    pub max_sse_frame_bytes: usize,
    /// Maximum inbound HTTP request body size in bytes, applied as axum's
    /// `DefaultBodyLimit`. A request whose JSON body exceeds this is rejected
    /// with HTTP 413 before model resolution or any upstream call. Defaults to
    /// 10 MiB (raise for very large prompts). Distinct from `max_sse_frame_bytes`,
    /// which bounds the UPSTREAM response read path, not the inbound request.
    pub max_request_body_bytes: usize,
    /// Zero-configuration discovery of upstream servers.
    pub discovery: DiscoveryConfig,
}

/// Settings of zero-configuration upstream discovery.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DiscoveryConfig {
    /// Browse mDNS for Flare servers and serve each one found as an upstream.
    pub flare: bool,
    /// Bearer key sent to discovered servers that advertise that they require
    /// one. Without it such servers are not used.
    pub api_key: Option<String>,
    /// When present, only servers whose chosen address lies inside one of
    /// these networks are used.
    pub allow: Option<Vec<IpNetwork>>,
    /// Names of the `upstreams` entries that describe discovered servers. A
    /// configuration parsed from a file names none; the discovery overlay
    /// appends one entry per server to `upstreams` and records its name here.
    pub discovered: BTreeSet<String>,
}

impl DiscoveryConfig {
    fn from_persisted(persisted: &PersistedDiscovery) -> Result<Self, String> {
        let allow = persisted
            .allow
            .as_ref()
            .map(|networks| {
                networks
                    .iter()
                    .enumerate()
                    .map(|(index, network)| {
                        network
                            .parse()
                            .map_err(|error| format!("invalid discovery.allow[{index}]: {error}"))
                    })
                    .collect::<Result<Vec<IpNetwork>, String>>()
            })
            .transpose()?;
        Ok(Self {
            flare: persisted.flare,
            api_key: trim_nonempty(persisted.api_key.as_deref()),
            allow,
            discovered: BTreeSet::new(),
        })
    }
}

/// Persisted form of [`DiscoveryConfig`]: the `discovery` table.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(deny_unknown_fields)]
pub struct PersistedDiscovery {
    /// Browse mDNS for Flare servers (`_flare._tcp.local.`).
    #[serde(default)]
    pub flare: bool,
    /// Bearer key for discovered servers that require one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    /// CIDR networks a discovered server's address must lie in, such as
    /// `192.168.1.0/24`. A bare address names that single host.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allow: Option<Vec<String>>,
}

impl PersistedDiscovery {
    fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

/// A client protocol an upstream serves itself. A request arriving on a listed
/// protocol is forwarded to the same path on that upstream instead of being
/// converted to chat completions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeApi {
    /// `/v1/chat/completions`.
    Chat,
    /// `/v1/responses`.
    Responses,
    /// `/v1/messages` and `/v1/messages/count_tokens`.
    Messages,
}

/// Parse a `native_apis` list found at `path`. Duplicates collapse.
fn parse_native_apis(values: &[String], path: &str) -> Result<Vec<NativeApi>, String> {
    let mut apis = Vec::new();
    for value in values {
        let api = match value.trim().to_ascii_lowercase().as_str() {
            "chat" => NativeApi::Chat,
            "responses" => NativeApi::Responses,
            "messages" => NativeApi::Messages,
            _ => {
                return Err(format!(
                    "{path}: unknown native_apis value {value:?}; expected chat, responses or messages"
                ));
            }
        };
        if !apis.contains(&api) {
            apis.push(api);
        }
    }
    Ok(apis)
}

#[derive(Debug, Clone)]
pub struct UpstreamConfig {
    pub name: String,
    pub load_balance_group: Option<String>,
    pub upstream_base_url: Url,
    pub upstream_api_key: Option<String>,
    pub upstream_model: Option<String>,
    pub upstream_chat_kwargs: JsonMap<String, JsonValue>,
    pub upstream_request_log_path: Option<PathBuf>,
    pub native_apis: Vec<NativeApi>,
    pub fallback_upstreams: Vec<FallbackUpstreamConfig>,
}

/// A resolved ad-hoc model route (G7): request-model name → synthetic upstream.
#[derive(Debug, Clone)]
pub struct ModelRoute {
    /// The request-model name this route matches. May be a literal id or a glob
    /// pattern (`*`, `?`, `[...]`) such as `claude-opus-*`.
    pub name: String,
    /// Compiled, case-insensitive matcher when `name` is a glob pattern; `None`
    /// for a literal name (matched with `eq_ignore_ascii_case`). Compiled once
    /// here so an invalid pattern is a clean startup error, not a later panic.
    pub glob: Option<Regex>,
    /// Base URL of the synthetic upstream this route forwards to.
    pub upstream_base_url: Url,
    /// Optional upstream model id to send to that upstream. When `None`, the
    /// request model flows through unchanged.
    pub upstream_model: Option<String>,
    /// Bearer key sent to the route's upstream. A route has only its own key:
    /// without one its requests carry no key, whatever `upstream_api_key` is.
    pub api_key: Option<String>,
    /// Client protocols the route's upstream speaks natively.
    pub native_apis: Vec<NativeApi>,
}

impl PartialEq for ModelRoute {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
            && self.glob.as_ref().map(Regex::as_str) == other.glob.as_ref().map(Regex::as_str)
            && self.upstream_base_url == other.upstream_base_url
            && self.upstream_model == other.upstream_model
            && self.api_key == other.api_key
            && self.native_apis == other.native_apis
    }
}

/// Whether `model` matches ANY of `routes` by exact name (case-insensitive) or
/// glob. The single route-matching primitive shared by config-side route checks
/// and the routing catalog's dispatch (`RoutingModelCatalog::match_route` returns
/// the SPECIFIC matching route for dispatch; this is the boolean projection).
/// Trims + rejects empty input.
pub fn route_matches(routes: &[ModelRoute], model: &str) -> bool {
    let trimmed = model.trim();
    if trimmed.is_empty() {
        return false;
    }
    routes.iter().any(|route| match &route.glob {
        Some(glob) => glob.is_match(trimmed),
        None => route.name.eq_ignore_ascii_case(trimmed),
    })
}

/// Persisted form of a model route. Accepts either a bare URL string
/// (`name = "http://host:8000"`) or a table with `upstream_base_url`/`url`,
/// `upstream_model`/`model`, `api_key` and `native_apis`, mirroring
/// claude-relay's str-or-table coercion.
#[derive(Debug, Clone, Serialize, PartialEq, Default)]
pub struct PersistedModelRoute {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_base_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_model: Option<String>,
    /// Bearer key for the route's upstream. A route does not inherit
    /// `upstream_api_key`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub native_apis: Vec<String>,
}

/// Table form of a model route, with the `url` and `model` aliases.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelRouteTable {
    #[serde(default)]
    upstream_base_url: Option<String>,
    #[serde(default)]
    url: Option<String>,
    #[serde(default)]
    upstream_model: Option<String>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    api_key: Option<String>,
    #[serde(default)]
    native_apis: Vec<String>,
}

impl<'de> Deserialize<'de> for PersistedModelRoute {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct RouteVisitor;

        impl<'de> serde::de::Visitor<'de> for RouteVisitor {
            type Value = PersistedModelRoute;

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("a URL string or a model-route table")
            }

            fn visit_str<E>(self, url: &str) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(PersistedModelRoute {
                    upstream_base_url: Some(url.to_string()),
                    ..PersistedModelRoute::default()
                })
            }

            // The table is read through its own strict type rather than an
            // untagged enum, whose mismatch error would not name an unknown key.
            fn visit_map<M>(self, map: M) -> Result<Self::Value, M::Error>
            where
                M: serde::de::MapAccess<'de>,
            {
                let table = ModelRouteTable::deserialize(
                    serde::de::value::MapAccessDeserializer::new(map),
                )?;
                Ok(PersistedModelRoute {
                    upstream_base_url: table.upstream_base_url.or(table.url),
                    upstream_model: table.upstream_model.or(table.model),
                    api_key: table.api_key,
                    native_apis: table.native_apis,
                })
            }
        }

        deserializer.deserialize_any(RouteVisitor)
    }
}

/// Ordered set of persisted model routes, keyed by request-model name.
///
/// A `Vec` of pairs rather than a `BTreeMap` so glob routes keep their
/// DECLARATION order: overlapping globs are scanned first-match-wins, and a
/// `BTreeMap` would silently re-sort keys alphabetically (e.g. `claude-*`
/// sorting before `claude-opus-*`) and mis-route. Both serde_yaml and the
/// `toml` crate (with `preserve_order`) yield map entries in document order, so
/// the file order is the routing order. CLI `--model-route` specs are merged in
/// declaration order too (replace-in-place on a name match, else append).
///
/// It (de)serializes as a MAP (`name: route`), not a sequence, so a config
/// written by `write_persisted_config` round-trips back through the map
/// deserializer; declaration order is preserved on write.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct OrderedModelRoutes(pub Vec<(String, PersistedModelRoute)>);

impl OrderedModelRoutes {
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Insert a route by name, replacing an existing entry IN PLACE (preserving
    /// its position) or appending when the name is new. Used to layer CLI routes
    /// over file routes — and to collapse duplicate keys to last-wins — without
    /// disturbing declaration order.
    ///
    /// Name comparison is TRIMMED + ASCII-case-insensitive, identical to route
    /// DISPATCH (`Config::matches_model_route` / `RoutingModelCatalog::match_route`),
    /// so e.g. a CLI `claude-*` route overrides a file `Claude-*` route in place
    /// rather than adding a shadowed duplicate. The replacing entry adopts the
    /// new name (CLI/last value wins) but keeps the original position.
    pub fn upsert(&mut self, name: String, route: PersistedModelRoute) {
        let key = name.trim();
        if let Some(existing) = self
            .0
            .iter_mut()
            .find(|(existing, _)| existing.trim().eq_ignore_ascii_case(key))
        {
            existing.0 = name;
            existing.1 = route;
        } else {
            self.0.push((name, route));
        }
    }
}

impl Serialize for OrderedModelRoutes {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        use serde::ser::SerializeMap;
        // Emit as a MAP in declaration order so the written config reloads
        // through `visit_map` (a sequence would not round-trip).
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (name, route) in &self.0 {
            map.serialize_entry(name, route)?;
        }
        map.end()
    }
}

impl<'de> Deserialize<'de> for OrderedModelRoutes {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct RoutesVisitor;

        impl<'de> serde::de::Visitor<'de> for RoutesVisitor {
            type Value = OrderedModelRoutes;

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("a map of model-route name to route definition")
            }

            fn visit_map<M>(self, mut access: M) -> Result<Self::Value, M::Error>
            where
                M: serde::de::MapAccess<'de>,
            {
                let mut routes =
                    OrderedModelRoutes(Vec::with_capacity(access.size_hint().unwrap_or(0)));
                while let Some((name, route)) =
                    access.next_entry::<String, PersistedModelRoute>()?
                {
                    // Collapse duplicate keys to last-wins (replace in place),
                    // matching CLI-override and claude-relay dict semantics,
                    // rather than keeping a shadowed first entry.
                    routes.upsert(name, route);
                }
                Ok(routes)
            }
        }

        deserializer.deserialize_map(RoutesVisitor)
    }
}

/// Typed profile fields that a shorthand key is compared against.
const PROFILE_FIELDS_CHECKED_FOR_MISSPELLING: [&str; 7] = [
    "upstream_model",
    "system_prompt_prefix",
    "template_family",
    "roles",
    "reasoning_effort",
    "extends",
    "capabilities",
];

/// The typed profile field that `key` misspells: one at Levenshtein distance 1
/// or 2. A profile key that names no typed field is a provider chat kwarg, so
/// only such a near-miss distinguishes a misspelled field from a kwarg.
fn misspelled_profile_field(key: &str) -> Option<&'static str> {
    PROFILE_FIELDS_CHECKED_FOR_MISSPELLING
        .into_iter()
        .find(|field| (1..=2).contains(&edit_distance(key, field)))
}

/// Levenshtein distance between `a` and `b`, counted in characters.
fn edit_distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (index, a_char) in a.chars().enumerate() {
        let mut diagonal = row[0];
        row[0] = index + 1;
        for (column, b_char) in b.iter().enumerate() {
            let substitution = diagonal + usize::from(a_char != *b_char);
            diagonal = row[column + 1];
            row[column + 1] = substitution.min(row[column] + 1).min(diagonal + 1);
        }
    }
    row[b.len()]
}

/// A model profile or profile template. Besides the typed fields below, a
/// profile accepts any other key as shorthand for an entry of
/// `upstream_chat_kwargs`, except a key that misspells a typed field (see
/// [`misspelled_profile_field`]), which is a parse error.
#[derive(Debug, Clone, Serialize, PartialEq, Default)]
pub struct PersistedModelProfile {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extends: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt_prefix: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roles: Option<RolesConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub template_family: Option<String>,
    #[serde(default, skip_serializing_if = "JsonMap::is_empty")]
    pub upstream_chat_kwargs: JsonMap<String, JsonValue>,
    /// Per-model map from a canonical reasoning-effort level (`none`/`low`/
    /// `medium`/`high`/`xhigh`/`max`) to a request fragment merged into the
    /// upstream chat request — e.g. `{chat_template_kwargs: {reasoning_effort:
    /// high}}` for GLM, or `{chat_template_kwargs: {enable_thinking: false}}` to
    /// turn reasoning off. When a level matches, the fragment is merged (as a
    /// default; an explicit client/configured value wins) and the top-level
    /// `reasoning_effort` is cleared, so the fragment alone decides placement.
    /// This lets a backend with its own effort vocabulary receive the right knob
    /// instead of the model-agnostic low/high clamp. Empty = use the default.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub reasoning_effort_map: BTreeMap<String, JsonValue>,
    /// Canonical level used when the client requested no effort but this model
    /// has a `reasoning_effort_map` (e.g. GLM's template default is `max`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort_default: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capabilities: Option<CapabilitiesConfig>,
    /// Upstream-compatible shorthand for effort remapping and thinking-kwarg
    /// control. Mutually exclusive with the fragment-based effort fields.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ReasoningConfig>,
}

/// A shorthand profile key that misspells the typed profile field `field`.
struct MisspelledProfileKey {
    key: String,
    field: &'static str,
}

impl MisspelledProfileKey {
    /// The parse error for this key. `owner` names the profile that holds it.
    fn error<E: serde::de::Error>(&self, owner: &str) -> E {
        E::custom(format!(
            "{owner}: unknown key `{}`: did you mean `{}`? A provider chat kwarg of this name goes under `upstream_chat_kwargs`",
            self.key, self.field
        ))
    }
}

/// A profile as parsed, with its first misspelled key not yet rejected. The
/// tables of profiles read their entries through this type so that the
/// rejection names the profile.
struct ParsedModelProfile {
    profile: PersistedModelProfile,
    misspelled: Option<MisspelledProfileKey>,
}

impl<'de> Deserialize<'de> for PersistedModelProfile {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let parsed = ParsedModelProfile::deserialize(deserializer)?;
        match parsed.misspelled {
            Some(key) => Err(key.error("model profile")),
            None => Ok(parsed.profile),
        }
    }
}

/// Deserialize a table of profiles by name, rejecting a key that misspells a
/// typed profile field with an error that names its profile.
fn deserialize_model_profiles<'de, D>(
    deserializer: D,
) -> Result<BTreeMap<String, PersistedModelProfile>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct ProfilesVisitor;

    impl<'de> serde::de::Visitor<'de> for ProfilesVisitor {
        type Value = BTreeMap<String, PersistedModelProfile>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
            formatter.write_str("a map of profile name to model profile")
        }

        fn visit_map<M>(self, mut access: M) -> Result<Self::Value, M::Error>
        where
            M: serde::de::MapAccess<'de>,
        {
            let mut profiles = BTreeMap::new();
            while let Some(name) = access.next_key::<String>()? {
                let parsed = access.next_value::<ParsedModelProfile>()?;
                if let Some(key) = parsed.misspelled {
                    return Err(key.error(&format!("profile `{name}`")));
                }
                profiles.insert(name, parsed.profile);
            }
            Ok(profiles)
        }
    }

    deserializer.deserialize_map(ProfilesVisitor)
}

impl<'de> Deserialize<'de> for ParsedModelProfile {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct RawPersistedModelProfile {
            #[serde(default)]
            extends: Vec<String>,
            #[serde(default)]
            upstream_model: Option<String>,
            #[serde(default)]
            system_prompt_prefix: Option<String>,
            #[serde(default)]
            roles: Option<RolesConfig>,
            #[serde(default)]
            template_family: Option<String>,
            #[serde(default)]
            upstream_chat_kwargs: JsonMap<String, JsonValue>,
            #[serde(default)]
            reasoning_effort_map: BTreeMap<String, JsonValue>,
            #[serde(default)]
            reasoning_effort_default: Option<String>,
            #[serde(default)]
            capabilities: Option<CapabilitiesConfig>,
            #[serde(default)]
            reasoning_effort: Option<ReasoningConfig>,
            #[serde(default, flatten)]
            shorthand_upstream_chat_kwargs: JsonMap<String, JsonValue>,
        }

        let raw = RawPersistedModelProfile::deserialize(deserializer)?;
        let misspelled = raw.shorthand_upstream_chat_kwargs.keys().find_map(|key| {
            misspelled_profile_field(key).map(|field| MisspelledProfileKey {
                key: key.clone(),
                field,
            })
        });
        let mut upstream_chat_kwargs = raw.shorthand_upstream_chat_kwargs;
        // `template_family`/effort knobs are recognized profile
        // fields, not chat-template shorthand kwargs, so drop any copy the
        // `flatten` swept into the shorthand bucket (they live in typed fields).
        upstream_chat_kwargs.remove("template_family");
        upstream_chat_kwargs.remove("reasoning_effort_map");
        upstream_chat_kwargs.remove("reasoning_effort_default");
        upstream_chat_kwargs.remove("reasoning_effort");
        upstream_chat_kwargs.remove("roles");
        upstream_chat_kwargs.remove("capabilities");
        merge_json_maps(&mut upstream_chat_kwargs, &raw.upstream_chat_kwargs);
        let profile = PersistedModelProfile {
            extends: raw.extends,
            upstream_model: raw.upstream_model,
            system_prompt_prefix: raw.system_prompt_prefix,
            roles: raw.roles,
            template_family: raw.template_family,
            upstream_chat_kwargs,
            reasoning_effort_map: raw.reasoning_effort_map,
            reasoning_effort_default: raw.reasoning_effort_default,
            capabilities: raw.capabilities,
            reasoning_effort: raw.reasoning_effort,
        };
        Ok(Self {
            profile,
            misspelled,
        })
    }
}

#[derive(Debug, Clone, Default)]
pub struct ModelProfile {
    pub upstream_model: Option<String>,
    pub system_prompt_prefix: Option<String>,
    pub roles: Option<RolesConfig>,
    pub template_family: Option<String>,
    pub upstream_chat_kwargs: JsonMap<String, JsonValue>,
    /// Per-model reasoning-effort map + default; see `PersistedModelProfile`.
    pub reasoning_effort_map: BTreeMap<String, JsonValue>,
    pub reasoning_effort_default: Option<String>,
    pub capabilities: Option<CapabilitiesConfig>,
    pub reasoning_effort: Option<ReasoningConfig>,
}

/// Resolved reasoning-effort policy for a backend model: canonical effort level
/// → request fragment, plus the default level for an effort-less request.
#[derive(Debug, Clone)]
pub struct ReasoningEffortPolicy {
    pub map: BTreeMap<String, JsonValue>,
    pub default: Option<String>,
    /// Present when the policy came from the upstream-compatible typed syntax.
    /// Unmapped levels pass through verbatim and the dynamic thinking kwarg is
    /// taken from this config.
    pub upstream_reasoning: Option<ReasoningConfig>,
}

#[derive(Debug, Clone)]
pub struct FallbackUpstreamConfig {
    pub name: String,
    pub upstream_base_url: Url,
    pub upstream_api_key: Option<String>,
    pub upstream_model: Option<String>,
    pub exposed_model: Option<String>,
    pub upstream_chat_kwargs: JsonMap<String, JsonValue>,
    pub upstream_request_log_path: Option<PathBuf>,
    pub native_apis: Vec<NativeApi>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(deny_unknown_fields)]
pub struct PersistedFallbackUpstream {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub upstream_base_url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_api_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exposed_model: Option<String>,
    #[serde(default, skip_serializing_if = "JsonMap::is_empty")]
    pub upstream_chat_kwargs: JsonMap<String, JsonValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_request_log_path: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub native_apis: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(deny_unknown_fields)]
pub struct PersistedUpstream {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Balance matching model IDs across upstreams in this group.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load_balance_group: Option<String>,
    pub upstream_base_url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_api_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_model: Option<String>,
    #[serde(default, skip_serializing_if = "JsonMap::is_empty")]
    pub upstream_chat_kwargs: JsonMap<String, JsonValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_request_log_path: Option<String>,
    /// Client protocols this upstream speaks natively: `chat`, `responses`,
    /// `messages`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub native_apis: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fallback_upstreams: Vec<PersistedFallbackUpstream>,
}

/// The configuration file. A key that names no field of this type, of an
/// upstream, of a fallback upstream, of a model-route table or of the
/// `discovery` table is a parse error; a model profile is the one table that
/// accepts other keys (see [`PersistedModelProfile`]).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PersistedConfig {
    #[serde(default = "default_bind_addr")]
    pub bind_addr: String,
    #[serde(default = "default_upstream_base_url")]
    pub upstream_base_url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_api_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt_prefix: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_request_log_path: Option<String>,
    #[serde(default, skip_serializing_if = "JsonMap::is_empty")]
    pub upstream_chat_kwargs: JsonMap<String, JsonValue>,
    /// Client protocols the top-level single upstream speaks natively: `chat`,
    /// `responses`, `messages`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub native_apis: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub upstreams: Vec<PersistedUpstream>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fallback_upstreams: Vec<PersistedFallbackUpstream>,
    #[serde(default)]
    pub strict_routing: bool,
    #[serde(default = "default_upstream_probe_interval_secs")]
    pub upstream_probe_interval_secs: u64,
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        deserialize_with = "deserialize_model_profiles"
    )]
    pub model_profile_templates: BTreeMap<String, PersistedModelProfile>,
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        deserialize_with = "deserialize_model_profiles"
    )]
    pub model_profiles: BTreeMap<String, PersistedModelProfile>,
    /// Ad-hoc model routes (G7): request-model name (possibly a glob) →
    /// synthetic upstream, in DECLARATION order (see `OrderedModelRoutes`). CLI
    /// `--model-route` specs are merged in after these.
    #[serde(default, skip_serializing_if = "OrderedModelRoutes::is_empty")]
    pub model_routes: OrderedModelRoutes,
    /// Global override for the backend chat-template family (`kimi`/`deepseek`).
    /// A matched model profile's `template_family` takes precedence (G2).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub template_family: Option<String>,
    #[serde(default = "default_brave_base_url")]
    pub brave_base_url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub brave_api_key: Option<String>,
    #[serde(default = "default_brave_max_results")]
    pub brave_max_results: usize,
    #[serde(default = "default_request_timeout_secs")]
    pub request_timeout_secs: u64,
    #[serde(default = "default_connect_timeout_secs")]
    pub connect_timeout_secs: u64,
    #[serde(default = "default_max_web_search_rounds")]
    pub max_web_search_rounds: usize,
    #[serde(default = "default_flatten_content")]
    pub flatten_content: bool,
    /// Opt-in age-based cleanup of debug/request-log dump files. `None` (the
    /// default) disables rotation entirely so behavior is opt-in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub debug_log_max_age_hours: Option<u64>,
    #[serde(default = "default_min_completion_tokens")]
    pub min_completion_tokens: i64,
    /// Per-frame byte ceiling for the upstream SSE read path (G6 DoS guard).
    /// Bounds the bytes accumulated between event boundaries; an oversized or
    /// unterminated frame is rejected before unbounded buffer growth.
    #[serde(default = "default_max_sse_frame_bytes")]
    pub max_sse_frame_bytes: usize,
    /// Maximum inbound HTTP request body size in bytes (axum `DefaultBodyLimit`).
    /// Bodies larger than this are rejected with HTTP 413. Defaults to 10 MiB.
    #[serde(default = "default_max_request_body_bytes")]
    pub max_request_body_bytes: usize,
    /// Zero-configuration discovery of upstream servers. Off by default.
    #[serde(default, skip_serializing_if = "PersistedDiscovery::is_default")]
    pub discovery: PersistedDiscovery,
}

fn default_bind_addr() -> String {
    "127.0.0.1:4000".to_string()
}

fn default_upstream_base_url() -> String {
    "http://127.0.0.1:8000/v1".to_string()
}

fn default_brave_base_url() -> String {
    "https://api.search.brave.com/res/v1".to_string()
}

fn default_brave_max_results() -> usize {
    5
}

fn default_request_timeout_secs() -> u64 {
    60
}

fn default_connect_timeout_secs() -> u64 {
    10
}

fn default_max_web_search_rounds() -> usize {
    5
}

fn default_flatten_content() -> bool {
    true
}

fn default_upstream_probe_interval_secs() -> u64 {
    5
}

fn default_min_completion_tokens() -> i64 {
    4096
}

/// Default upstream SSE per-frame cap: 8 MiB. Comfortably above any sane single
/// model-output SSE event (typical chunks are well under 1 MiB) so normal
/// streaming is never affected, while still bounding a hostile/unterminated
/// frame far below the memory a single oversized accumulation could exhaust.
/// Returns [`crate::sse_guard::DEFAULT_MAX_SSE_FRAME_BYTES`], the single source
/// of truth shared with the direct-client default.
fn default_max_sse_frame_bytes() -> usize {
    crate::sse_guard::DEFAULT_MAX_SSE_FRAME_BYTES
}

/// Default inbound request-body cap: 10 MiB. Generous enough for very long
/// prompts and multi-message conversations while bounding per-request memory.
fn default_max_request_body_bytes() -> usize {
    10 * 1024 * 1024
}

impl Default for PersistedConfig {
    fn default() -> Self {
        Self {
            native_apis: Vec::new(),
            bind_addr: default_bind_addr(),
            upstream_base_url: default_upstream_base_url(),
            upstream_api_key: None,
            upstream_model: None,
            system_prompt_prefix: None,
            upstream_request_log_path: None,
            upstream_chat_kwargs: JsonMap::new(),
            upstreams: Vec::new(),
            fallback_upstreams: Vec::new(),
            strict_routing: false,
            upstream_probe_interval_secs: default_upstream_probe_interval_secs(),
            model_profile_templates: BTreeMap::new(),
            model_profiles: BTreeMap::new(),
            model_routes: OrderedModelRoutes::default(),
            template_family: None,
            brave_base_url: default_brave_base_url(),
            brave_api_key: None,
            brave_max_results: default_brave_max_results(),
            request_timeout_secs: default_request_timeout_secs(),
            connect_timeout_secs: 10,
            max_web_search_rounds: 5,
            flatten_content: true,
            debug_log_max_age_hours: None,
            min_completion_tokens: default_min_completion_tokens(),
            max_sse_frame_bytes: default_max_sse_frame_bytes(),
            max_request_body_bytes: default_max_request_body_bytes(),
            discovery: PersistedDiscovery::default(),
        }
    }
}

impl Config {
    pub fn from_env_and_file(path: Option<&Path>) -> Result<Self, String> {
        Self::from_env_file_and_routes(path, &[])
    }

    /// Like `from_env_and_file`, but additionally merges `--model-route` CLI
    /// specs (G7) after the file and env overrides, so a CLI route wins over a
    /// file route with the same name. A malformed spec is a clean `Err`.
    pub fn from_env_file_and_routes(
        path: Option<&Path>,
        route_specs: &[String],
    ) -> Result<Self, String> {
        let persisted = if let Some(path) = path {
            load_persisted_config(path)?
        } else {
            load_default_persisted_config()?
        };
        Self::from_persisted_and_overrides(persisted, route_specs)
    }

    pub(crate) fn from_persisted_and_overrides(
        mut persisted: PersistedConfig,
        route_specs: &[String],
    ) -> Result<Self, String> {
        apply_env_overrides(&mut persisted)?;
        for spec in route_specs {
            let (name, route) = parse_model_route_spec(spec)?;
            // Replace a same-named file route in place (preserve its position),
            // else append — keeps glob declaration order intact while letting
            // CLI win on a name conflict.
            persisted.model_routes.upsert(name, route);
        }
        Self::from_persisted(&persisted)
    }

    pub fn connect_timeout(&self) -> Duration {
        Duration::from_secs(self.connect_timeout_secs)
    }

    /// Deduplicated parent directories of the request-log paths the running
    /// gateway *actually writes to* for the configured mode. Used by debug-log
    /// rotation so it only cleans directories that receive dump files, without
    /// inventing a second log-path concept.
    ///
    /// This mirrors how `build_app_with_gateway_and_options` wires upstreams:
    /// - Routing mode (`upstreams` non-empty): only the per-routing-upstream
    ///   paths and their nested fallbacks are active. The top-level
    ///   `upstream_request_log_path` and the global `fallback_upstreams` are
    ///   ignored by the gateway, so they are excluded here too.
    /// - Single/failover mode (`upstreams` empty): the top-level path plus the
    ///   global `fallback_upstreams` paths are active.
    /// - Explicit-upstream routing (`upstreams` non-empty, no `model_routes`):
    ///   per-routing-upstream primaries and their nested fallbacks.
    /// - Routes-only (`model_routes` non-empty, `upstreams` empty): route
    ///   providers all write the top-level `upstream_request_log_path`, so the
    ///   single/failover branch covers them.
    /// - Mixed (`upstreams` + `model_routes`): per-routing-upstream paths PLUS
    ///   the top-level path (route providers always use the top-level path).
    pub fn debug_log_dirs(&self) -> Vec<PathBuf> {
        let mut dirs: Vec<PathBuf> = Vec::new();
        let mut push_dir = |path: Option<&PathBuf>| {
            if let Some(dir) = path.and_then(|path| path.parent()) {
                // Treat a bare filename (no parent component) as the current dir.
                let dir = if dir.as_os_str().is_empty() {
                    PathBuf::from(".")
                } else {
                    dir.to_path_buf()
                };
                if !dirs.contains(&dir) {
                    dirs.push(dir);
                }
            }
        };

        if self.upstreams.is_empty() {
            // Single/failover OR routes-only mode: top-level primary + global
            // fallbacks. Route providers (G7) all write the top-level path, so
            // this branch covers routes-only configs too.
            push_dir(self.upstream_request_log_path.as_ref());
            for fallback in self
                .fallback_upstreams
                .iter()
                .filter(|_| !self.strict_routing)
            {
                push_dir(fallback.upstream_request_log_path.as_ref());
            }
        } else {
            // Explicit-upstream routing mode: per-routing-upstream primaries and
            // their nested fallbacks.
            for upstream in &self.upstreams {
                push_dir(upstream.upstream_request_log_path.as_ref());
                for fallback in upstream
                    .fallback_upstreams
                    .iter()
                    .filter(|_| !self.strict_routing)
                {
                    push_dir(fallback.upstream_request_log_path.as_ref());
                }
            }
            // In mixed mode (`upstreams` + `model_routes`), route providers
            // still write the top-level `upstream_request_log_path`, which the
            // loop above does not include. Add it so route-log dirs are cleaned
            // too (no-op dedup if it coincides with a routing-upstream path).
            if !self.model_routes.is_empty() {
                push_dir(self.upstream_request_log_path.as_ref());
            }
        }
        dirs
    }

    pub fn from_persisted(config: &PersistedConfig) -> Result<Self, String> {
        let bind_addr = config
            .bind_addr
            .parse()
            .map_err(|err| format!("invalid bind_addr: {err}"))?;
        let upstream_base_url = Url::parse(&config.upstream_base_url)
            .map_err(|err| format!("invalid upstream_base_url: {err}"))?;
        let brave_base_url = Url::parse(&config.brave_base_url)
            .map_err(|err| format!("invalid brave_base_url: {err}"))?;
        let fallback_upstreams = config
            .fallback_upstreams
            .iter()
            .enumerate()
            .map(|(index, provider)| parse_fallback_upstream(provider, index, "fallback_upstreams"))
            .collect::<Result<Vec<_>, String>>()?;
        let upstreams = config
            .upstreams
            .iter()
            .enumerate()
            .map(parse_upstream)
            .collect::<Result<Vec<_>, String>>()?;
        let model_profiles =
            resolve_model_profiles(&config.model_profiles, &config.model_profile_templates)?;
        let model_routes = resolve_model_routes(&config.model_routes)?;
        Ok(Self {
            bind_addr,
            upstream_base_url,
            upstream_api_key: config
                .upstream_api_key
                .as_ref()
                .map(|value| value.trim().to_string())
                .filter(|value| !value.is_empty()),
            upstream_model: config
                .upstream_model
                .as_ref()
                .map(|value| value.trim().to_string())
                .filter(|value| !value.is_empty()),
            system_prompt_prefix: config
                .system_prompt_prefix
                .as_ref()
                .filter(|value| !value.trim().is_empty())
                .cloned(),
            upstream_request_log_path: config
                .upstream_request_log_path
                .as_ref()
                .map(|value| value.trim().to_string())
                .filter(|value| !value.is_empty())
                .map(PathBuf::from),
            upstream_chat_kwargs: config.upstream_chat_kwargs.clone(),
            native_apis: parse_native_apis(&config.native_apis, "native_apis")?,
            upstreams,
            fallback_upstreams,
            strict_routing: config.strict_routing,
            upstream_probe_interval_secs: config.upstream_probe_interval_secs,
            model_profiles,
            model_routes,
            template_family: normalize_template_family(config.template_family.as_deref()),
            brave_base_url,
            brave_api_key: config
                .brave_api_key
                .as_ref()
                .map(|value| value.trim().to_string())
                .filter(|value| !value.is_empty()),
            brave_max_results: config.brave_max_results,
            request_timeout: Duration::from_secs(config.request_timeout_secs),
            connect_timeout_secs: config.connect_timeout_secs,
            max_web_search_rounds: config.max_web_search_rounds,
            flatten_content: config.flatten_content,
            debug_log_max_age_hours: config.debug_log_max_age_hours,
            min_completion_tokens: config.min_completion_tokens.max(1),
            // Floor at 1 KiB so a misconfigured tiny/zero cap cannot reject every
            // normal frame; the default is far larger.
            max_sse_frame_bytes: config.max_sse_frame_bytes.max(1024),
            // Floor at 1 KiB so a misconfigured tiny/zero cap cannot reject every
            // request; the default (10 MiB) is far larger.
            max_request_body_bytes: config.max_request_body_bytes.max(1024),
            discovery: DiscoveryConfig::from_persisted(&config.discovery)?,
        })
    }

    pub fn resolve_upstream_model(&self, request_model: &str) -> String {
        if self.strict_routing {
            let model = request_model.trim();
            // Catch-all rewrites would hide invalid names and replace blank-model
            // catalog selection. Only explicitly named aliases may rewrite here.
            return self
                .model_profiles
                .get(model)
                .filter(|_| !model.is_empty() && model != "*")
                .and_then(|profile| profile.upstream_model.clone())
                .unwrap_or_else(|| model.to_string());
        }
        self.model_profile(request_model)
            .and_then(|profile| profile.upstream_model.clone())
            .or_else(|| self.upstream_model.clone())
            .unwrap_or_else(|| request_model.to_string())
    }

    /// Whether `model` matches an ad-hoc `model_routes` entry by exact name
    /// (case-insensitive) or glob, via the shared [`route_matches`] primitive
    /// (the SAME boolean projection `RoutingModelCatalog::match_route` uses for
    /// dispatch, G7). The engine consults this so a route-bound request model is
    /// NOT pre-collapsed to a catalog/default model before the routing client can
    /// dispatch it. Slots between an exact catalog id and the canonical-key/
    /// default fallbacks: callers must check an exact catalog id FIRST so a
    /// catalog id still beats a route.
    pub fn matches_model_route(&self, model: &str) -> bool {
        route_matches(&self.model_routes, model)
    }

    /// Whether any configured upstream lists `api` in `native_apis`. When none
    /// does, no request on that protocol can be forwarded natively.
    pub fn lists_native_api(&self, api: NativeApi) -> bool {
        self.native_apis.contains(&api)
            || self
                .model_routes
                .iter()
                .any(|route| route.native_apis.contains(&api))
            || self
                .fallback_upstreams
                .iter()
                .any(|fallback| fallback.native_apis.contains(&api))
            || self.upstreams.iter().any(|upstream| {
                upstream.native_apis.contains(&api)
                    || upstream
                        .fallback_upstreams
                        .iter()
                        .any(|fallback| fallback.native_apis.contains(&api))
            })
    }

    /// Whether the top-level upstream (`upstream_base_url`) and the global
    /// `fallback_upstreams` serve requests. They do when `upstreams` is empty:
    /// `model_routes` take the models they match and leave the rest to the
    /// top-level upstream. Any `upstreams` entry, configured or discovered,
    /// takes the top-level upstream and the global fallbacks out of service.
    pub fn serves_top_level_upstream(&self) -> bool {
        self.upstreams.is_empty()
    }

    /// Plain single-provider mode: no `upstreams` (routing), no `model_routes`
    /// (ad-hoc routes), no top-level `fallback_upstreams` (non-routing failover).
    /// In this mode the engine's own `/v1/models` catalog IS the single served
    /// provider, so G3 budgeting may fall back to it when the candidate plan has
    /// no known window. In any other mode the candidate plan is the authoritative
    /// resolver (routing/failover rewrites the model pre-first-chunk), so the
    /// engine union catalog must NOT be used as a budgeting fallback — it could
    /// mask a failover target's smaller window or budget a routed model against
    /// the wrong window (T9).
    pub fn is_plain_single_provider(&self) -> bool {
        self.upstreams.is_empty()
            && self.model_routes.is_empty()
            && self.fallback_upstreams.is_empty()
    }

    /// Per-BACKEND-MODEL reasoning-effort policies, keyed by the resolved model
    /// id (profile name). Applied at the upstream LEAF — the single point that
    /// knows the FINAL provider model after routing/failover/exposed-alias remap
    /// — so a route/failover target gets its OWN model's effort vocabulary rather
    /// than the request alias's. Both the fork's fragment-based map and the
    /// upstream-compatible typed shorthand are compiled into the same leaf
    /// policy, after profile inheritance has resolved.
    pub fn reasoning_effort_policies(&self) -> BTreeMap<String, ReasoningEffortPolicy> {
        self.model_profiles
            .iter()
            .filter(|(_, profile)| {
                !profile.reasoning_effort_map.is_empty() || profile.reasoning_effort.is_some()
            })
            .map(|(name, profile)| {
                let (map, default, upstream_reasoning) =
                    if let Some(reasoning) = &profile.reasoning_effort {
                        let mut map: BTreeMap<String, JsonValue> = reasoning
                            .map
                            .iter()
                            .map(|(level, mapped)| {
                                (
                                    level.trim().to_ascii_lowercase(),
                                    serde_json::json!({"reasoning_effort": mapped}),
                                )
                            })
                            .collect();
                        let default = trim_nonempty(reasoning.default.as_deref())
                            .map(|level| level.to_ascii_lowercase());
                        // Upstream semantics do not run the configured default
                        // back through `map`: the default is emitted verbatim.
                        if let Some(level) = &default {
                            map.insert(
                                level.clone(),
                                serde_json::json!({"reasoning_effort": level}),
                            );
                        }
                        (map, default, Some(reasoning.clone()))
                    } else {
                        (
                            profile
                                .reasoning_effort_map
                                .iter()
                                .map(|(level, fragment)| {
                                    (level.trim().to_ascii_lowercase(), fragment.clone())
                                })
                                .collect(),
                            trim_nonempty(profile.reasoning_effort_default.as_deref())
                                .map(|level| level.to_ascii_lowercase()),
                            None,
                        )
                    };
                (
                    name.clone(),
                    ReasoningEffortPolicy {
                        map,
                        default,
                        upstream_reasoning,
                    },
                )
            })
            .collect()
    }

    /// Per-BACKEND-MODEL `template_family` override policies, keyed by the
    /// resolved model id (profile name). Applied at the upstream LEAF — the
    /// single point that knows the FINAL provider model after routing/failover/
    /// exposed-alias remap — so a route/failover target gets its OWN model's
    /// family override rather than the request alias's (T1). Each profile's
    /// `template_family` is already normalized to `kimi`/`deepseek` at
    /// construction. Only profiles that set a family are included; the GLOBAL
    /// `template_family` is exposed separately by [`global_template_family`]
    /// and the leaf folds it in as the fallback when no per-model policy matches.
    ///
    /// [`global_template_family`]: Config::global_template_family
    pub fn template_family_policies(&self) -> BTreeMap<String, String> {
        self.model_profiles
            .iter()
            .filter_map(|(name, profile)| {
                profile
                    .template_family
                    .clone()
                    .map(|family| (name.clone(), family))
            })
            .collect()
    }

    /// The GLOBAL `template_family` override (already normalized), applied by
    /// the leaf as the fallback when no per-model policy matches the FINAL
    /// model. Exposed so the upstream leaf can resolve family against the
    /// post-routing model without consulting the engine (T1).
    pub fn global_template_family(&self) -> Option<String> {
        self.template_family.clone()
    }

    /// Per-BACKEND-MODEL `upstream_chat_kwargs` policies, keyed by the resolved
    /// model id (profile name). Applied at the upstream LEAF — the single point
    /// that knows the FINAL provider model after routing/failover/exposed-alias
    /// remap — so a route/failover target gets its OWN model's kwargs rather
    /// than the request alias's (T1). Each profile's `upstream_chat_kwargs` is
    /// already extends-merged at construction. Only non-empty profiles are
    /// included; the GLOBAL `upstream_chat_kwargs` is exposed separately by
    /// [`global_upstream_chat_kwargs`] and the leaf merges it as the base layer
    /// under the per-profile policy.
    ///
    /// [`global_upstream_chat_kwargs`]: Config::global_upstream_chat_kwargs
    pub fn upstream_chat_kwargs_policies(&self) -> BTreeMap<String, JsonMap<String, JsonValue>> {
        self.model_profiles
            .iter()
            .filter_map(|(name, profile)| {
                if profile.upstream_chat_kwargs.is_empty() {
                    None
                } else {
                    Some((name.clone(), profile.upstream_chat_kwargs.clone()))
                }
            })
            .collect()
    }

    /// The GLOBAL `upstream_chat_kwargs` (base layer), merged by the leaf under
    /// the per-profile policy for the FINAL model. Exposed for the upstream leaf
    /// (T1); the engine no longer pre-merges profile kwargs.
    pub fn global_upstream_chat_kwargs(&self) -> &JsonMap<String, JsonValue> {
        &self.upstream_chat_kwargs
    }

    pub fn resolve_system_prompt_prefix(&self, request_model: &str) -> Option<String> {
        let upstream_model = self.resolve_upstream_model(request_model);
        self.resolve_system_prompt_prefix_for_resolved_model(request_model, &upstream_model)
    }

    pub fn resolve_system_prompt_prefix_for_resolved_model(
        &self,
        request_model: &str,
        resolved_model: &str,
    ) -> Option<String> {
        let profile_prefix = self
            .model_profiles_for_resolved_model(request_model, resolved_model)
            .into_iter()
            .rev()
            .find_map(|profile| profile.system_prompt_prefix.clone());
        join_prompt_prefixes(
            [self.system_prompt_prefix.clone(), profile_prefix]
                .into_iter()
                .flatten(),
        )
    }

    /// Resolve the capability overrides advertised for an upstream model id.
    /// An id-keyed profile wins, followed by the first alias targeting that id;
    /// the reserved `*` profile is the final fallback.
    pub fn resolve_capabilities_for_upstream(&self, id: &str) -> Option<&CapabilitiesConfig> {
        if let Some(profile) = self.model_profile(id) {
            return profile.capabilities.as_ref();
        }
        for profile in self.model_profiles.values() {
            if profile
                .upstream_model
                .as_deref()
                .is_some_and(|model| model.eq_ignore_ascii_case(id))
            {
                return profile.capabilities.as_ref();
            }
        }
        self.model_profile("*")
            .and_then(|profile| profile.capabilities.as_ref())
    }

    pub fn resolve_roles_config_for_resolved_model(
        &self,
        request_model: &str,
        resolved_model: &str,
    ) -> Option<&RolesConfig> {
        self.model_profiles_for_resolved_model(request_model, resolved_model)
            .into_iter()
            .rev()
            .find_map(|profile| profile.roles.as_ref())
    }

    fn model_profiles_for_resolved_model(
        &self,
        request_model: &str,
        resolved_model: &str,
    ) -> Vec<&ModelProfile> {
        let mut profiles: Vec<&ModelProfile> = Vec::new();
        let configured_model = self.resolve_upstream_model(request_model);
        for model in [resolved_model, configured_model.as_str(), request_model] {
            if let Some(profile) = self.model_profile(model)
                && !profiles
                    .iter()
                    .any(|existing| std::ptr::eq(*existing, profile))
            {
                profiles.push(profile);
            }
        }
        if profiles.is_empty()
            && let Some(profile) = self.model_profile("*")
        {
            profiles.push(profile);
        }
        profiles
    }

    fn model_profile(&self, request_model: &str) -> Option<&ModelProfile> {
        self.model_profiles.get(request_model).or_else(|| {
            self.model_profiles
                .iter()
                .find(|(name, _)| name.eq_ignore_ascii_case(request_model))
                .map(|(_, profile)| profile)
        })
    }
}

#[derive(Debug, Clone, Default)]
struct ResolvedModelProfile {
    upstream_model: Option<String>,
    system_prompt_prefixes: Vec<String>,
    roles: Option<RolesConfig>,
    template_family: Option<String>,
    upstream_chat_kwargs: JsonMap<String, JsonValue>,
    reasoning_effort_map: BTreeMap<String, JsonValue>,
    reasoning_effort_default: Option<String>,
    capabilities: Option<CapabilitiesConfig>,
    reasoning_effort: Option<ReasoningConfig>,
}

impl ResolvedModelProfile {
    fn into_model_profile(self) -> ModelProfile {
        ModelProfile {
            upstream_model: self.upstream_model,
            system_prompt_prefix: join_prompt_prefixes(self.system_prompt_prefixes),
            roles: self.roles,
            template_family: normalize_template_family(self.template_family.as_deref()),
            upstream_chat_kwargs: self.upstream_chat_kwargs,
            reasoning_effort_map: self.reasoning_effort_map,
            reasoning_effort_default: self.reasoning_effort_default,
            capabilities: self.capabilities,
            reasoning_effort: self.reasoning_effort,
        }
    }
}

/// True when a route key contains glob metacharacters and should be matched as
/// a pattern. Mirrors claude-relay's `_is_glob_pattern` (`*`, `?`, `[`).
pub(crate) fn is_glob_pattern(value: &str) -> bool {
    value.contains(['*', '?', '['])
}

/// Translate a glob pattern into an anchored, case-insensitive `Regex`,
/// approximating Python `fnmatch` semantics: `*` → any run, `?` → one char,
/// `[...]` → a character class (with `[!...]` negation), and every other
/// character matched literally. Returns a clean `Err` for an unparseable class
/// so a bad route is rejected at startup instead of panicking later.
pub(crate) fn glob_to_regex(pattern: &str) -> Result<Regex, String> {
    let mut regex = String::with_capacity(pattern.len() + 8);
    regex.push_str("(?i)^");
    let mut chars = pattern.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '*' => regex.push_str(".*"),
            '?' => regex.push('.'),
            '[' => {
                let mut class = String::from("[");
                if matches!(chars.peek(), Some('!')) {
                    chars.next();
                    class.push('^');
                }
                // A `]` immediately after `[` / `[!` is a literal member.
                if matches!(chars.peek(), Some(']')) {
                    chars.next();
                    class.push_str("\\]");
                }
                let mut closed = false;
                for class_ch in chars.by_ref() {
                    if class_ch == ']' {
                        closed = true;
                        break;
                    }
                    if matches!(class_ch, '\\' | '^') {
                        class.push('\\');
                    }
                    class.push(class_ch);
                }
                if !closed {
                    return Err(format!("unterminated character class in glob {pattern:?}"));
                }
                class.push(']');
                regex.push_str(&class);
            }
            other => regex.push_str(&regex::escape(&other.to_string())),
        }
    }
    regex.push('$');
    Regex::new(&regex).map_err(|err| format!("invalid glob {pattern:?}: {err}"))
}

/// Resolve persisted model routes into ordered `ModelRoute`s. A route with a
/// blank key, a missing/invalid `upstream_base_url`, or an uncompilable glob is
/// a clean startup error, never a panic. Order follows DECLARATION order (file
/// order, then CLI specs merged in before this runs), so an earlier route wins
/// when two globs overlap.
fn resolve_model_routes(routes: &OrderedModelRoutes) -> Result<Vec<ModelRoute>, String> {
    let mut resolved = Vec::with_capacity(routes.0.len());
    for (name, route) in &routes.0 {
        let name = name.trim();
        if name.is_empty() {
            return Err("model_routes: route name must not be blank".to_string());
        }
        let base_url = trim_nonempty(route.upstream_base_url.as_deref())
            .ok_or_else(|| format!("model_routes[{name}]: missing upstream_base_url"))?;
        let upstream_base_url = Url::parse(&base_url)
            .map_err(|err| format!("model_routes[{name}]: invalid upstream_base_url: {err}"))?;
        let glob = if is_glob_pattern(name) {
            Some(glob_to_regex(name).map_err(|err| format!("model_routes[{name}]: {err}"))?)
        } else {
            None
        };
        resolved.push(ModelRoute {
            name: name.to_string(),
            glob,
            upstream_base_url,
            upstream_model: trim_nonempty(route.upstream_model.as_deref()),
            api_key: trim_nonempty(route.api_key.as_deref()),
            native_apis: parse_native_apis(
                &route.native_apis,
                &format!("model_routes[{name}].native_apis"),
            )?,
        });
    }
    Ok(resolved)
}

/// Parse a `--model-route "name=url[,upstream]"` CLI spec into a persisted route
/// (G7). Malformed specs return an `Err` so startup fails cleanly instead of
/// panicking. Mirrors claude-relay's `parse_model_route`.
pub fn parse_model_route_spec(spec: &str) -> Result<(String, PersistedModelRoute), String> {
    let (name, value) = spec
        .split_once('=')
        .ok_or_else(|| format!("--model-route {spec:?} must use NAME=URL[,UPSTREAM_MODEL]"))?;
    let name = name.trim();
    if name.is_empty() {
        return Err(format!("--model-route {spec:?} is missing NAME"));
    }
    let (url, upstream_model) = match value.split_once(',') {
        Some((url, upstream_model)) => (url.trim(), upstream_model.trim()),
        None => (value.trim(), ""),
    };
    if url.is_empty() {
        return Err(format!("--model-route {spec:?} is missing URL"));
    }
    // Validate the URL eagerly so a malformed spec is rejected here rather than
    // surfacing later from `from_persisted`.
    Url::parse(url).map_err(|err| format!("--model-route {spec:?}: invalid URL: {err}"))?;
    Ok((
        name.to_string(),
        PersistedModelRoute {
            upstream_base_url: Some(url.to_string()),
            upstream_model: (!upstream_model.is_empty()).then(|| upstream_model.to_string()),
            api_key: None,
            native_apis: Vec::new(),
        },
    ))
}

fn resolve_model_profiles(
    profiles: &BTreeMap<String, PersistedModelProfile>,
    templates: &BTreeMap<String, PersistedModelProfile>,
) -> Result<BTreeMap<String, ModelProfile>, String> {
    let mut resolved = BTreeMap::new();
    for (name, profile) in profiles {
        let name = name.trim();
        if name.is_empty() {
            continue;
        }
        let profile = resolve_persisted_model_profile(profile, templates, &mut Vec::new())
            .map_err(|err| format!("model_profiles[{name}]: {err}"))?;
        let profile = profile.into_model_profile();
        if let Some(roles) = &profile.roles {
            roles
                .validate()
                .map_err(|err| format!("model_profiles[{name}]: {err}"))?;
        }
        if profile.reasoning_effort.is_some()
            && (!profile.reasoning_effort_map.is_empty()
                || profile.reasoning_effort_default.is_some())
        {
            return Err(format!(
                "model_profiles[{name}]: `reasoning_effort` cannot be combined with `reasoning_effort_map` or `reasoning_effort_default`"
            ));
        }
        resolved.insert(name.to_string(), profile);
    }
    Ok(resolved)
}

fn resolve_persisted_model_profile(
    profile: &PersistedModelProfile,
    templates: &BTreeMap<String, PersistedModelProfile>,
    stack: &mut Vec<String>,
) -> Result<ResolvedModelProfile, String> {
    let mut resolved = ResolvedModelProfile::default();
    for template_name in &profile.extends {
        let template_name = template_name.trim();
        if template_name.is_empty() {
            continue;
        }
        if stack.iter().any(|name| name == template_name) {
            let mut cycle = stack.clone();
            cycle.push(template_name.to_string());
            return Err(format!("template cycle: {}", cycle.join(" -> ")));
        }
        let template = templates
            .get(template_name)
            .or_else(|| {
                templates
                    .iter()
                    .find(|(name, _)| name.eq_ignore_ascii_case(template_name))
                    .map(|(_, template)| template)
            })
            .ok_or_else(|| format!("unknown template {template_name:?}"))?;
        stack.push(template_name.to_string());
        let template = resolve_persisted_model_profile(template, templates, stack)?;
        stack.pop();
        merge_resolved_model_profile(&mut resolved, template);
    }
    merge_persisted_model_profile(&mut resolved, profile);
    Ok(resolved)
}

fn merge_resolved_model_profile(
    destination: &mut ResolvedModelProfile,
    source: ResolvedModelProfile,
) {
    if source.upstream_model.is_some() {
        destination.upstream_model = source.upstream_model;
    }
    if source.template_family.is_some() {
        destination.template_family = source.template_family;
    }
    if source.roles.is_some() {
        destination.roles = source.roles;
    }
    if source.capabilities.is_some() {
        destination.capabilities = source.capabilities;
    }
    if source.reasoning_effort.is_some() {
        destination.reasoning_effort = source.reasoning_effort;
        destination.reasoning_effort_map.clear();
        destination.reasoning_effort_default = None;
    } else if !source.reasoning_effort_map.is_empty() || source.reasoning_effort_default.is_some() {
        destination.reasoning_effort = None;
    }
    destination
        .system_prompt_prefixes
        .extend(source.system_prompt_prefixes);
    merge_json_maps(
        &mut destination.upstream_chat_kwargs,
        &source.upstream_chat_kwargs,
    );
    // Effort map merges per-level (child level overrides parent level); default
    // is set-if-some (child wins).
    for (level, fragment) in source.reasoning_effort_map {
        destination.reasoning_effort_map.insert(level, fragment);
    }
    if source.reasoning_effort_default.is_some() {
        destination.reasoning_effort_default = source.reasoning_effort_default;
    }
}

fn merge_persisted_model_profile(
    destination: &mut ResolvedModelProfile,
    source: &PersistedModelProfile,
) {
    if let Some(upstream_model) = trim_nonempty(source.upstream_model.as_deref()) {
        destination.upstream_model = Some(upstream_model);
    }
    if let Some(template_family) = trim_nonempty(source.template_family.as_deref()) {
        destination.template_family = Some(template_family);
    }
    if source.roles.is_some() {
        destination.roles.clone_from(&source.roles);
    }
    if source.capabilities.is_some() {
        destination.capabilities.clone_from(&source.capabilities);
    }
    if source.reasoning_effort.is_some() {
        destination
            .reasoning_effort
            .clone_from(&source.reasoning_effort);
        destination.reasoning_effort_map.clear();
        destination.reasoning_effort_default = None;
    } else if !source.reasoning_effort_map.is_empty() || source.reasoning_effort_default.is_some() {
        destination.reasoning_effort = None;
    }
    if let Some(system_prompt_prefix) = trim_nonempty(source.system_prompt_prefix.as_deref()) {
        destination
            .system_prompt_prefixes
            .push(system_prompt_prefix);
    }
    merge_json_maps(
        &mut destination.upstream_chat_kwargs,
        &source.upstream_chat_kwargs,
    );
    for (level, fragment) in &source.reasoning_effort_map {
        destination
            .reasoning_effort_map
            .insert(level.clone(), fragment.clone());
    }
    if source.reasoning_effort_default.is_some() {
        destination
            .reasoning_effort_default
            .clone_from(&source.reasoning_effort_default);
    }
}

fn join_prompt_prefixes(prefixes: impl IntoIterator<Item = String>) -> Option<String> {
    let prefixes = prefixes
        .into_iter()
        .map(|prefix| prefix.trim().to_string())
        .filter(|prefix| !prefix.is_empty())
        .collect::<Vec<_>>();
    if prefixes.is_empty() {
        None
    } else {
        Some(prefixes.join("\n\n"))
    }
}

fn parse_upstream(
    (index, provider): (usize, &PersistedUpstream),
) -> Result<UpstreamConfig, String> {
    let load_balance_group = provider
        .load_balance_group
        .as_deref()
        .map(|group| {
            trim_nonempty(Some(group))
                .ok_or_else(|| format!("upstreams[{index}].load_balance_group must not be blank"))
        })
        .transpose()?;
    let upstream_base_url = Url::parse(provider.upstream_base_url.trim())
        .map_err(|err| format!("invalid upstreams[{index}].upstream_base_url: {err}"))?;
    let fallback_upstreams = provider
        .fallback_upstreams
        .iter()
        .enumerate()
        .map(|(fallback_index, fallback)| {
            parse_fallback_upstream(
                fallback,
                fallback_index,
                &format!("upstreams[{index}].fallback_upstreams"),
            )
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(UpstreamConfig {
        load_balance_group,
        name: provider
            .name
            .as_ref()
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| format!("upstream-{}", index + 1)),
        upstream_base_url,
        upstream_api_key: trim_nonempty(provider.upstream_api_key.as_deref()),
        upstream_model: trim_nonempty(provider.upstream_model.as_deref()),
        upstream_chat_kwargs: provider.upstream_chat_kwargs.clone(),
        upstream_request_log_path: trim_nonempty(provider.upstream_request_log_path.as_deref())
            .map(PathBuf::from),
        native_apis: parse_native_apis(
            &provider.native_apis,
            &format!("upstreams[{index}].native_apis"),
        )?,
        fallback_upstreams,
    })
}

fn parse_fallback_upstream(
    provider: &PersistedFallbackUpstream,
    index: usize,
    path: &str,
) -> Result<FallbackUpstreamConfig, String> {
    let upstream_base_url = Url::parse(provider.upstream_base_url.trim())
        .map_err(|err| format!("invalid {path}[{index}].upstream_base_url: {err}"))?;
    Ok(FallbackUpstreamConfig {
        name: provider
            .name
            .as_ref()
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| format!("fallback-{}", index + 1)),
        upstream_base_url,
        upstream_api_key: trim_nonempty(provider.upstream_api_key.as_deref()),
        upstream_model: trim_nonempty(provider.upstream_model.as_deref()),
        exposed_model: trim_nonempty(provider.exposed_model.as_deref()),
        upstream_chat_kwargs: provider.upstream_chat_kwargs.clone(),
        upstream_request_log_path: trim_nonempty(provider.upstream_request_log_path.as_deref())
            .map(PathBuf::from),
        native_apis: parse_native_apis(
            &provider.native_apis,
            &format!("{path}[{index}].native_apis"),
        )?,
    })
}

fn trim_nonempty(value: Option<&str>) -> Option<String> {
    value
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToString::to_string)
}

/// Canonicalize a configured `template_family` override to the lowercase forms
/// the family detector understands. Unrecognized / blank values resolve to
/// `None` so a typo silently falls back to name-based auto-detection rather
/// than forcing the wrong contract.
fn normalize_template_family(value: Option<&str>) -> Option<String> {
    match trim_nonempty(value)?.to_ascii_lowercase().as_str() {
        "kimi" => Some("kimi".to_string()),
        "deepseek" => Some("deepseek".to_string()),
        _ => None,
    }
}

pub fn default_config_path() -> Result<PathBuf, String> {
    let config_dir = dirs::config_dir()
        .ok_or_else(|| "unable to determine configuration directory".to_string())?;
    Ok(config_dir.join("llmconduit").join("config.yaml"))
}

pub fn load_default_persisted_config() -> Result<PersistedConfig, String> {
    let path = default_config_path()?;
    load_persisted_config(&path)
}

/// Whether a config path is TOML (by `.toml` extension, case-insensitive). TOML
/// configs are READ-ONLY (G7): they load via the `toml` crate but are never
/// written (see `write_persisted_config`).
pub fn path_is_toml(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("toml"))
}

pub fn load_persisted_config(path: &Path) -> Result<PersistedConfig, String> {
    if !path.exists() {
        return Ok(PersistedConfig::default());
    }
    let contents = fs::read_to_string(path)
        .map_err(|err| format!("failed to read {}: {err}", path.display()))?;
    parse_persisted_config(path, &contents)
        .map_err(|error| format!("failed to parse {}: {error}", path.display()))
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum ConfigParseError {
    #[error(transparent)]
    Yaml(serde_yaml::Error),
    #[error(transparent)]
    Toml(toml::de::Error),
}

impl ConfigParseError {
    pub(crate) fn reload_message(&self, contents: &str) -> String {
        // Parser Display implementations can echo source lines and secret values.
        let (format, location) = match self {
            Self::Yaml(error) => (
                "YAML",
                error
                    .location()
                    .map(|location| (location.line(), location.column())),
            ),
            Self::Toml(error) => (
                "TOML",
                error
                    .span()
                    .and_then(|span| contents.get(..span.start))
                    .map(|prefix| {
                        (
                            prefix.bytes().filter(|&byte| byte == b'\n').count() + 1,
                            prefix.rsplit('\n').next().unwrap_or("").chars().count() + 1,
                        )
                    }),
            ),
        };
        match location {
            Some((line, column)) => {
                format!("invalid {format} config at line {line}, column {column}")
            }
            None => format!("invalid {format} config"),
        }
    }
}

pub(crate) fn parse_persisted_config(
    path: &Path,
    contents: &str,
) -> Result<PersistedConfig, ConfigParseError> {
    // Detect format by extension (G7). `.toml` parses via the `toml` crate;
    // everything else (including `.yaml`/`.yml` and extensionless paths) keeps
    // the existing YAML path byte-identical.
    if path_is_toml(path) {
        toml::from_str(contents).map_err(ConfigParseError::Toml)
    } else {
        serde_yaml::from_str(contents).map_err(ConfigParseError::Yaml)
    }
}

/// Check that `write_persisted_config` can write `path`. `configure` only
/// writes YAML, so a `.toml` path is refused: YAML bytes in a `.toml` file would
/// produce a config that `load_persisted_config` then fails to parse as TOML.
pub fn ensure_config_path_is_writable(path: &Path) -> Result<(), String> {
    if path_is_toml(path) {
        return Err(format!(
            "cannot write config to {}: `configure` writes YAML; `.toml` config files are read-only \u{2014} use a `.yaml`/`.yml` path",
            path.display()
        ));
    }
    Ok(())
}

pub fn write_persisted_config(path: &Path, config: &PersistedConfig) -> Result<(), String> {
    // Reject an unwritable path BEFORE touching the filesystem so no unreadable
    // file is ever created (G7).
    ensure_config_path_is_writable(path)?;
    let parent = path
        .parent()
        .ok_or_else(|| format!("config path has no parent: {}", path.display()))?;
    fs::create_dir_all(parent)
        .map_err(|err| format!("failed to create {}: {err}", parent.display()))?;
    let yaml = serde_yaml::to_string(config)
        .map_err(|err| format!("failed to serialize config: {err}"))?;
    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create(true).truncate(true).mode(0o600);
        let mut file = opts
            .open(path)
            .map_err(|err| format!("failed to write {}: {err}", path.display()))?;
        file.write_all(yaml.as_bytes())
            .map_err(|err| format!("failed to write {}: {err}", path.display()))?;
    }
    #[cfg(not(unix))]
    {
        fs::write(path, yaml)
            .map_err(|err| format!("failed to write {}: {err}", path.display()))?;
    }
    Ok(())
}

/// Apply the environment overrides of the running process to `config`.
fn apply_env_overrides(config: &mut PersistedConfig) -> Result<(), String> {
    apply_overrides(config, &|name| env::var(name).ok())
}

/// The value `lookup` holds for the numeric or boolean variable `name`, parsed
/// as `T` and passed through `accept`. An unset or blank variable is `None`;
/// any other value that does not parse or is not accepted is an error naming
/// the variable.
fn parsed_override<T: std::str::FromStr>(
    lookup: &dyn Fn(&str) -> Option<String>,
    name: &str,
    expected: &str,
    accept: impl Fn(&T) -> bool,
) -> Result<Option<T>, String> {
    let Some(value) = lookup(name).filter(|value| !value.trim().is_empty()) else {
        return Ok(None);
    };
    value
        .trim()
        .parse::<T>()
        .ok()
        .filter(accept)
        .map(Some)
        .ok_or_else(|| format!("invalid {name}: expected {expected}, got {value:?}"))
}

/// Apply the overrides `lookup` returns for the environment variable names to
/// `config`. A variable that is unset or blank leaves its setting unchanged.
fn apply_overrides(
    config: &mut PersistedConfig,
    lookup: &dyn Fn(&str) -> Option<String>,
) -> Result<(), String> {
    let text = |name: &str| lookup(name).filter(|value| !value.trim().is_empty());
    const COUNT: &str = "a non-negative integer";
    const POSITIVE: &str = "an integer of at least 1";

    if let Some(value) = text("LLMCONDUIT_BIND_ADDR") {
        config.bind_addr = value;
    }
    if let Some(value) = text("LLMCONDUIT_UPSTREAM_BASE_URL") {
        config.upstream_base_url = value;
    }
    if let Some(value) = text("LLMCONDUIT_UPSTREAM_API_KEY") {
        config.upstream_api_key = Some(value);
    } else if config.upstream_api_key.is_none()
        && let Some(value) = text("OPENAI_API_KEY")
    {
        config.upstream_api_key = Some(value);
    }
    if let Some(value) = text("LLMCONDUIT_UPSTREAM_MODEL") {
        config.upstream_model = Some(value);
    }
    if let Some(value) = text("LLMCONDUIT_TEMPLATE_FAMILY") {
        config.template_family = Some(value);
    }
    if let Some(value) = text("LLMCONDUIT_SYSTEM_PROMPT_PREFIX") {
        config.system_prompt_prefix = Some(value);
    }
    if let Some(value) = text("LLMCONDUIT_UPSTREAM_REQUEST_LOG_PATH") {
        config.upstream_request_log_path = Some(value);
    }
    if let Some(value) = text("LLMCONDUIT_UPSTREAM_CHAT_KWARGS_JSON") {
        // The parser's message can quote the value, which is not echoed here.
        config.upstream_chat_kwargs = serde_json::from_str(&value).map_err(|_| {
            "invalid LLMCONDUIT_UPSTREAM_CHAT_KWARGS_JSON: expected a JSON object".to_string()
        })?;
    }
    if let Some(parsed) = parsed_override(
        lookup,
        "LLMCONDUIT_UPSTREAM_PROBE_INTERVAL_SECS",
        COUNT,
        |_| true,
    )? {
        config.upstream_probe_interval_secs = parsed;
    }
    if let Some(value) = text("LLMCONDUIT_BRAVE_BASE_URL") {
        config.brave_base_url = value;
    }
    if let Some(value) = text("BRAVE_SEARCH_API_KEY") {
        config.brave_api_key = Some(value);
    }
    if let Some(parsed) = parsed_override(lookup, "LLMCONDUIT_BRAVE_MAX_RESULTS", COUNT, |_| true)?
    {
        config.brave_max_results = parsed;
    }
    if let Some(parsed) =
        parsed_override(lookup, "LLMCONDUIT_REQUEST_TIMEOUT_SECS", COUNT, |_| true)?
    {
        config.request_timeout_secs = parsed;
    }
    if let Some(parsed) =
        parsed_override(lookup, "LLMCONDUIT_CONNECT_TIMEOUT_SECS", COUNT, |_| true)?
    {
        config.connect_timeout_secs = parsed;
    }
    if let Some(parsed) =
        parsed_override(lookup, "LLMCONDUIT_MAX_WEB_SEARCH_ROUNDS", COUNT, |_| true)?
    {
        config.max_web_search_rounds = parsed;
    }
    if let Some(parsed) = parsed_override(
        lookup,
        "LLMCONDUIT_FLATTEN_CONTENT",
        "true or false",
        |_| true,
    )? {
        config.flatten_content = parsed;
    }
    if let Some(parsed) =
        parsed_override(lookup, "LLMCONDUIT_DEBUG_LOG_MAX_AGE_HOURS", COUNT, |_| {
            true
        })?
    {
        config.debug_log_max_age_hours = Some(parsed);
    }
    if let Some(parsed) = parsed_override(
        lookup,
        "LLMCONDUIT_MIN_COMPLETION_TOKENS",
        POSITIVE,
        |value: &i64| *value >= 1,
    )? {
        config.min_completion_tokens = parsed;
    }
    if let Some(parsed) = parsed_override(
        lookup,
        "LLMCONDUIT_MAX_SSE_FRAME_BYTES",
        POSITIVE,
        |value: &usize| *value >= 1,
    )? {
        config.max_sse_frame_bytes = parsed;
    }
    if let Some(parsed) = parsed_override(
        lookup,
        "LLMCONDUIT_MAX_REQUEST_BODY_BYTES",
        POSITIVE,
        |value: &usize| *value >= 1,
    )? {
        config.max_request_body_bytes = parsed;
    }
    Ok(())
}

pub fn merge_json_maps(
    destination: &mut JsonMap<String, JsonValue>,
    source: &JsonMap<String, JsonValue>,
) {
    for (key, source_value) in source {
        match (destination.get_mut(key), source_value) {
            (Some(JsonValue::Object(destination_object)), JsonValue::Object(source_object)) => {
                merge_json_maps(destination_object, source_object);
            }
            _ => {
                destination.insert(key.clone(), source_value.clone());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Config;
    use super::JsonMap;
    use super::JsonValue;
    use super::OrderedModelRoutes;
    use super::PersistedConfig;
    use super::PersistedFallbackUpstream;
    use super::PersistedModelProfile;
    use super::PersistedUpstream;
    use super::RolesConfig;
    use super::apply_env_overrides;
    use super::default_config_path;
    use super::load_persisted_config;
    use super::merge_json_maps;
    use super::write_persisted_config;
    use crate::models::chat::ChatCompletionRequest;
    use crate::upstream::BackendChatRequest;
    use crate::upstream::BackendFinalizationPolicies;
    use crate::upstream::finalize_request_for_backend;
    use pretty_assertions::assert_eq;
    use serde_json::json;
    use std::collections::BTreeMap as StdBTreeMap;

    #[test]
    fn merge_adjacent_rejects_non_content_role() {
        // `merge_adjacent` discards non-content fields, so merging a role that
        // carries tool_calls/tool_call_id (assistant/tool) would corrupt history.
        let roles: RolesConfig = serde_json::from_value(json!({
            "merge_adjacent": ["tool"],
            "tool": {},
        }))
        .expect("parse");
        let err = roles
            .validate()
            .expect_err("tool is not a content-only role");
        assert!(
            err.contains("merge_adjacent"),
            "expected a merge_adjacent guard error, got: {err}"
        );
    }

    #[test]
    fn merge_adjacent_accepts_content_only_roles() {
        let roles: RolesConfig = serde_json::from_value(json!({
            "merge_adjacent": ["system", "developer", "user"],
            "system": {},
            "developer": {},
            "user": {},
        }))
        .expect("parse");
        roles.validate().expect("content-only roles may be merged");
    }

    /// Minimal wire request for leaf-finalization tests. `backend_model` is the
    /// FINAL provider model the leaf sees (after any routing/failover/alias
    /// remap); the leaf resolves per-model policies against THIS id.
    fn leaf_request(backend_model: &str) -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: backend_model.to_string(),
            messages: Vec::new(),
            stream: true,
            tools: None,
            tool_choice: None,
            parallel_tool_calls: Some(false),
            reasoning_effort: None,
            response_format: None,
            stream_options: None,
            temperature: None,
            top_p: None,
            max_output_tokens: None,
            frequency_penalty: None,
            presence_penalty: None,
            stop: None,
            extra_body: StdBTreeMap::new(),
        }
    }

    /// Resolve the FINAL `chat_template_kwargs`-bearing `extra_body` the upstream
    /// LEAF produces for `backend_model`, exercising the REAL production path: the
    /// policies are built via [`BackendFinalizationPolicies::from_config`] (the
    /// single way production builds leaf policies, T1) and applied through the
    /// public [`finalize_request_for_backend`] seam. The request carries an empty
    /// `extra_body` and no `reasoning_effort`, so the resulting `extra_body` is
    /// exactly the leaf's per-model `upstream_chat_kwargs` resolution: the
    /// at-most-one per-model policy (`policy_for_model`, exact-then-canonical-
    /// unique) layered over `global_upstream_chat_kwargs` (per-model wins on
    /// conflict). Pick a `backend_model` that does NOT name-sniff to a family
    /// (kimi/deepseek) so no family `chat_template_kwargs` are injected and the
    /// returned map isolates kwargs precedence.
    fn leaf_chat_kwargs(config: &Config, backend_model: &str) -> JsonMap<String, JsonValue> {
        let policies = BackendFinalizationPolicies::from_config(config);
        let mut backend = BackendChatRequest::new(leaf_request(backend_model), None, None, None);
        finalize_request_for_backend(&mut backend, &policies);
        backend.request.extra_body.into_iter().collect()
    }

    /// The family `chat_template_kwargs` the LEAF injects for `backend_model`,
    /// exercising the REAL path: policies via `from_config`, applied through the
    /// public `finalize_request_for_backend` seam. The resolved `template_family`
    /// override (per-model policy else global) selects the family; the injected
    /// `chat_template_kwargs` object is returned.
    fn leaf_family_kwargs(config: &Config, backend_model: &str) -> JsonValue {
        leaf_chat_kwargs(config, backend_model)
            .get("chat_template_kwargs")
            .cloned()
            .unwrap_or(JsonValue::Null)
    }

    /// Whether the LEAF injected any `chat_template_kwargs` for `backend_model`
    /// (i.e. a family was resolved). `false` means no per-model/global override
    /// matched and the name did not sniff to a family.
    fn leaf_request_has_family_kwargs(config: &Config, backend_model: &str) -> bool {
        leaf_chat_kwargs(config, backend_model).contains_key("chat_template_kwargs")
    }

    #[test]
    fn resolves_reasoning_effort_policy_from_profile_chain() {
        let persisted: PersistedConfig = serde_yaml::from_str(
            r#"
model_profile_templates:
  glm-effort:
    reasoning_effort_default: max
    reasoning_effort_map:
      high: { chat_template_kwargs: { reasoning_effort: high } }
      max: { chat_template_kwargs: { reasoning_effort: max } }
      none: { chat_template_kwargs: { enable_thinking: false } }
model_profiles:
  GLM-5.2-NVFP4-MTP:
    extends: [glm-effort]
    reasoning_effort_map:
      xhigh: { chat_template_kwargs: { reasoning_effort: max } }
"#,
        )
        .expect("yaml");
        let config = Config::from_persisted(&persisted).expect("config");
        let policies = config.reasoning_effort_policies();
        let policy = policies
            .get("GLM-5.2-NVFP4-MTP")
            .expect("GLM policy present");
        // Default + template levels resolve; the profile ADDS xhigh on top.
        assert_eq!(policy.default.as_deref(), Some("max"));
        assert_eq!(
            policy.map["high"]["chat_template_kwargs"]["reasoning_effort"],
            json!("high")
        );
        assert_eq!(
            policy.map["xhigh"]["chat_template_kwargs"]["reasoning_effort"],
            json!("max")
        );
        assert_eq!(
            policy.map["none"]["chat_template_kwargs"]["enable_thinking"],
            json!(false)
        );
        // A profile with no effort map is not included.
        assert!(!policies.contains_key("other"));
    }

    #[test]
    fn upstream_reasoning_syntax_uses_leaf_resolution_and_dynamic_thinking_kwarg() {
        let persisted: PersistedConfig = serde_yaml::from_str(
            r#"
model_profiles:
  served-model:
    reasoning_effort:
      default: medium
      map:
        low: high
        "*": max
      thinking_param_name: thinking_mode
      thinking_param_value_on: enabled
      thinking_param_value_off: disabled
"#,
        )
        .expect("yaml");
        let config = Config::from_persisted(&persisted).expect("config");
        let policies = BackendFinalizationPolicies::from_config(&config);

        let mut request = leaf_request("served-model");
        request.reasoning_effort = Some("low".to_string());
        let mut backend =
            BackendChatRequest::new(request, None, None, None).with_thinking_override(Some(true));
        finalize_request_for_backend(&mut backend, &policies);
        let wire = serde_json::to_value(&backend.request).expect("wire json");
        assert_eq!(wire["reasoning_effort"], json!("high"));
        assert_eq!(
            wire["chat_template_kwargs"]["thinking_mode"],
            json!("enabled")
        );

        let mut request = leaf_request("served-model");
        request.reasoning_effort = Some("unlisted".to_string());
        let mut backend =
            BackendChatRequest::new(request, None, None, None).with_thinking_override(Some(false));
        finalize_request_for_backend(&mut backend, &policies);
        let wire = serde_json::to_value(&backend.request).expect("wire json");
        assert_eq!(wire["reasoning_effort"], json!("max"));
        assert_eq!(
            wire["chat_template_kwargs"]["thinking_mode"],
            json!("disabled")
        );
    }

    #[test]
    fn wildcard_profile_applies_only_when_no_named_profile_matches() {
        let persisted: PersistedConfig = serde_yaml::from_str(
            r#"
template_family: deepseek
upstream_chat_kwargs:
  top_k: 1
model_profiles:
  "*":
    template_family: kimi
    reasoning_effort_default: max
    reasoning_effort_map:
      max: { chat_template_kwargs: { reasoning_effort: max } }
    upstream_chat_kwargs:
      top_k: 9
      min_p: 0.1
  named-model:
    system_prompt_prefix: Named.
  partial-model:
    upstream_chat_kwargs:
      min_p: 0.5
"#,
        )
        .expect("yaml");
        let config = Config::from_persisted(&persisted).expect("config");
        let policies = BackendFinalizationPolicies::from_config(&config);

        // No named profile matches: every attribute comes from the wildcard.
        assert_eq!(
            policies.resolve_family_override("unlisted").as_deref(),
            Some("kimi")
        );
        assert_eq!(
            JsonValue::Object(policies.resolve_chat_kwargs("unlisted")),
            json!({"top_k": 9, "min_p": 0.1})
        );
        assert!(policies.effort_policy("unlisted").is_some());

        // A matched profile that sets none of them gets the global values, by
        // exact id and by canonical key alike.
        for model in ["named-model", "Named_Model"] {
            assert_eq!(
                policies.resolve_family_override(model).as_deref(),
                Some("deepseek"),
                "{model}"
            );
            assert_eq!(
                JsonValue::Object(policies.resolve_chat_kwargs(model)),
                json!({"top_k": 1}),
                "{model}"
            );
            assert!(policies.effort_policy(model).is_none(), "{model}");
        }

        // A matched profile that sets one attribute keeps the global value for
        // the others.
        assert_eq!(
            JsonValue::Object(policies.resolve_chat_kwargs("partial-model")),
            json!({"top_k": 1, "min_p": 0.5})
        );
        assert_eq!(
            policies.resolve_family_override("partial-model").as_deref(),
            Some("deepseek")
        );
        assert!(policies.effort_policy("partial-model").is_none());

        // The same resolution through the leaf finalization of a chat request.
        let named = leaf_chat_kwargs(&config, "named-model");
        assert_eq!(named.get("top_k"), Some(&json!(1)));
        assert_eq!(named.get("min_p"), None);
        assert_eq!(
            named["chat_template_kwargs"].get("reasoning_effort"),
            None,
            "the wildcard effort default must not reach a named profile"
        );
        assert_eq!(named["chat_template_kwargs"].get("thinking"), None);
        let unlisted = leaf_chat_kwargs(&config, "unlisted");
        assert_eq!(unlisted.get("top_k"), Some(&json!(9)));
        assert_eq!(
            unlisted["chat_template_kwargs"]["reasoning_effort"],
            json!("max")
        );
        assert_eq!(unlisted["chat_template_kwargs"]["thinking"], json!(true));
    }

    #[test]
    fn typed_and_fragment_reasoning_syntaxes_are_mutually_exclusive() {
        let persisted: PersistedConfig = serde_yaml::from_str(
            r#"
model_profiles:
  broken:
    reasoning_effort: {default: high}
    reasoning_effort_map:
      high: {reasoning_effort: high}
"#,
        )
        .expect("yaml");
        let error = Config::from_persisted(&persisted).expect_err("ambiguous config must fail");
        assert!(
            error.contains("cannot be combined"),
            "unexpected error: {error}"
        );
    }
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn default_config_path_uses_llmconduit_config_dir() {
        let _guard = ENV_LOCK.lock().expect("env lock");
        let config_home = std::env::temp_dir().join(format!(
            "llmconduit-xdg-config-{}",
            uuid::Uuid::new_v4().simple()
        ));
        let previous_xdg_config_home = std::env::var_os("XDG_CONFIG_HOME");
        unsafe {
            std::env::set_var("XDG_CONFIG_HOME", &config_home);
        }

        let path = default_config_path().expect("default config path");
        assert_eq!(path, config_home.join("llmconduit").join("config.yaml"));

        unsafe {
            match previous_xdg_config_home {
                Some(value) => std::env::set_var("XDG_CONFIG_HOME", value),
                None => std::env::remove_var("XDG_CONFIG_HOME"),
            }
        }
    }

    #[test]
    fn from_persisted_invalid_base_url() {
        let config = PersistedConfig {
            upstream_base_url: "not a url".to_string(),
            ..PersistedConfig::default()
        };
        assert!(Config::from_persisted(&config).is_err());
    }

    #[test]
    fn whitespace_api_key_trimmed() {
        let config = PersistedConfig {
            upstream_api_key: Some("  secret  ".to_string()),
            ..PersistedConfig::default()
        };
        let result = Config::from_persisted(&config).unwrap();
        assert_eq!(result.upstream_api_key, Some("secret".to_string()));

        let config2 = PersistedConfig {
            upstream_api_key: Some("   ".to_string()),
            ..PersistedConfig::default()
        };
        let result2 = Config::from_persisted(&config2).unwrap();
        assert_eq!(result2.upstream_api_key, None);
    }

    #[test]
    fn from_persisted_parses_fallback_upstreams() {
        let config = PersistedConfig {
            fallback_upstreams: vec![
                PersistedFallbackUpstream {
                    native_apis: Vec::new(),
                    name: Some(" backup ".to_string()),
                    upstream_base_url: "  http://127.0.0.1:8001/v1  ".to_string(),
                    upstream_api_key: Some(" backup-secret ".to_string()),
                    upstream_model: Some(" fallback-model ".to_string()),
                    exposed_model: Some(" fallback-alias ".to_string()),
                    upstream_chat_kwargs: JsonMap::from_iter([(
                        "provider".to_string(),
                        json!({
                            "order": ["z-ai"],
                            "allow_fallbacks": true
                        }),
                    )]),
                    upstream_request_log_path: Some(" /tmp/llmconduit-fallback.jsonl ".to_string()),
                },
                PersistedFallbackUpstream {
                    native_apis: Vec::new(),
                    name: Some("   ".to_string()),
                    upstream_base_url: "http://127.0.0.1:8002/v1".to_string(),
                    upstream_api_key: Some("   ".to_string()),
                    upstream_model: None,
                    exposed_model: None,
                    upstream_chat_kwargs: JsonMap::new(),
                    upstream_request_log_path: None,
                },
            ],
            upstream_probe_interval_secs: 12,
            ..PersistedConfig::default()
        };

        let result = Config::from_persisted(&config).expect("config");

        assert_eq!(result.upstream_probe_interval_secs, 12);
        assert_eq!(result.fallback_upstreams.len(), 2);
        assert_eq!(result.fallback_upstreams[0].name, "backup");
        assert_eq!(
            result.fallback_upstreams[0].upstream_base_url.as_str(),
            "http://127.0.0.1:8001/v1"
        );
        assert_eq!(
            result.fallback_upstreams[0].upstream_api_key.as_deref(),
            Some("backup-secret")
        );
        assert_eq!(
            result.fallback_upstreams[0].upstream_model.as_deref(),
            Some("fallback-model")
        );
        assert_eq!(
            result.fallback_upstreams[0].exposed_model.as_deref(),
            Some("fallback-alias")
        );
        assert_eq!(
            result.fallback_upstreams[0]
                .upstream_chat_kwargs
                .get("provider"),
            Some(&json!({
                "order": ["z-ai"],
                "allow_fallbacks": true
            }))
        );
        assert_eq!(
            result.fallback_upstreams[0]
                .upstream_request_log_path
                .as_deref(),
            Some(std::path::Path::new("/tmp/llmconduit-fallback.jsonl"))
        );
        assert_eq!(result.fallback_upstreams[1].name, "fallback-2");
        assert_eq!(result.fallback_upstreams[1].upstream_api_key, None);
    }

    #[test]
    fn from_persisted_parses_explicit_upstreams_with_nested_fallbacks() {
        let config = PersistedConfig {
            upstreams: vec![PersistedUpstream {
                native_apis: Vec::new(),
                name: Some(" local ".to_string()),
                load_balance_group: Some(" local-replicas ".to_string()),
                upstream_base_url: " http://127.0.0.1:8000/v1 ".to_string(),
                upstream_api_key: Some(" local-secret ".to_string()),
                upstream_model: Some(" local-model ".to_string()),
                upstream_chat_kwargs: JsonMap::from_iter([(
                    "chat_template_kwargs".to_string(),
                    json!({"thinking": true}),
                )]),
                upstream_request_log_path: Some(" /tmp/llmconduit-local.jsonl ".to_string()),
                fallback_upstreams: vec![PersistedFallbackUpstream {
                    native_apis: Vec::new(),
                    name: Some(" backup ".to_string()),
                    upstream_base_url: " https://openrouter.ai/api/v1 ".to_string(),
                    upstream_api_key: Some(" backup-secret ".to_string()),
                    upstream_model: Some(" backup-model ".to_string()),
                    exposed_model: Some(" backup-alias ".to_string()),
                    upstream_chat_kwargs: JsonMap::from_iter([(
                        "provider".to_string(),
                        json!({"order": ["openai"]}),
                    )]),
                    upstream_request_log_path: Some(" /tmp/llmconduit-backup.jsonl ".to_string()),
                }],
            }],
            ..PersistedConfig::default()
        };

        let result = Config::from_persisted(&config).expect("config");

        assert_eq!(result.upstreams.len(), 1);
        let upstream = &result.upstreams[0];
        assert_eq!(upstream.name, "local");
        assert_eq!(
            upstream.load_balance_group.as_deref(),
            Some("local-replicas")
        );
        assert_eq!(
            upstream.upstream_base_url.as_str(),
            "http://127.0.0.1:8000/v1"
        );
        assert_eq!(upstream.upstream_api_key.as_deref(), Some("local-secret"));
        assert_eq!(upstream.upstream_model.as_deref(), Some("local-model"));
        assert_eq!(
            upstream.upstream_chat_kwargs.get("chat_template_kwargs"),
            Some(&json!({"thinking": true}))
        );
        assert_eq!(
            upstream.upstream_request_log_path.as_deref(),
            Some(std::path::Path::new("/tmp/llmconduit-local.jsonl"))
        );
        assert_eq!(upstream.fallback_upstreams.len(), 1);
        assert_eq!(upstream.fallback_upstreams[0].name, "backup");
        assert_eq!(
            upstream.fallback_upstreams[0].upstream_model.as_deref(),
            Some("backup-model")
        );
        assert_eq!(
            upstream.fallback_upstreams[0].exposed_model.as_deref(),
            Some("backup-alias")
        );
    }

    #[test]
    fn from_persisted_rejects_invalid_fallback_upstream_url() {
        let config = PersistedConfig {
            fallback_upstreams: vec![PersistedFallbackUpstream {
                upstream_base_url: "not a url".to_string(),
                ..PersistedFallbackUpstream::default()
            }],
            ..PersistedConfig::default()
        };

        let error = Config::from_persisted(&config).expect_err("invalid fallback URL");

        assert!(error.contains("invalid fallback_upstreams[0].upstream_base_url"));
    }

    #[test]
    fn load_persisted_config_missing_file_returns_default() {
        let result = load_persisted_config(std::path::Path::new(
            "/tmp/nonexistent-llmconduit-config-test.yaml",
        ));
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), PersistedConfig::default());
    }

    #[test]
    fn apply_env_overrides_upstream_api_key() {
        let _guard = ENV_LOCK.lock().expect("env lock");
        unsafe {
            std::env::remove_var("OPENAI_API_KEY");
            std::env::remove_var("LLMCONDUIT_UPSTREAM_API_KEY");
            std::env::set_var("LLMCONDUIT_UPSTREAM_API_KEY", "test-key-12345");
        }
        let mut config = PersistedConfig::default();
        apply_env_overrides(&mut config).expect("env overrides");
        assert_eq!(config.upstream_api_key, Some("test-key-12345".to_string()));
        unsafe {
            std::env::remove_var("LLMCONDUIT_UPSTREAM_API_KEY");
            std::env::remove_var("OPENAI_API_KEY");
        };
    }

    #[test]
    fn apply_env_overrides_openai_fallback() {
        let _guard = ENV_LOCK.lock().expect("env lock");
        unsafe {
            std::env::remove_var("LLMCONDUIT_UPSTREAM_API_KEY");
            std::env::remove_var("OPENAI_API_KEY");
            std::env::set_var("OPENAI_API_KEY", "fallback-key-67890");
        }
        let mut config = PersistedConfig {
            upstream_api_key: None,
            ..Default::default()
        };
        apply_env_overrides(&mut config).expect("env overrides");
        assert_eq!(
            config.upstream_api_key,
            Some("fallback-key-67890".to_string())
        );
        unsafe {
            std::env::remove_var("LLMCONDUIT_UPSTREAM_API_KEY");
            std::env::remove_var("OPENAI_API_KEY");
        };
    }

    #[test]
    fn apply_env_overrides_system_prompt_prefix() {
        let _guard = ENV_LOCK.lock().expect("env lock");
        unsafe {
            std::env::set_var("LLMCONDUIT_SYSTEM_PROMPT_PREFIX", "Global prefix.");
        }
        let mut config = PersistedConfig::default();
        apply_env_overrides(&mut config).expect("env overrides");
        assert_eq!(
            config.system_prompt_prefix,
            Some("Global prefix.".to_string())
        );
        unsafe {
            std::env::remove_var("LLMCONDUIT_SYSTEM_PROMPT_PREFIX");
        };
    }

    #[test]
    fn apply_env_overrides_template_family() {
        let _guard = ENV_LOCK.lock().expect("env lock");
        unsafe {
            std::env::set_var("LLMCONDUIT_TEMPLATE_FAMILY", "deepseek");
        }
        let mut config = PersistedConfig::default();
        apply_env_overrides(&mut config).expect("env overrides");
        // Env sets the raw persisted value; normalization happens in
        // `from_persisted`.
        assert_eq!(config.template_family, Some("deepseek".to_string()));
        let resolved = Config::from_persisted(&config).expect("config");
        assert_eq!(resolved.template_family, Some("deepseek".to_string()));
        unsafe {
            std::env::remove_var("LLMCONDUIT_TEMPLATE_FAMILY");
        };
    }

    #[test]
    fn apply_env_overrides_upstream_probe_interval() {
        let _guard = ENV_LOCK.lock().expect("env lock");
        unsafe {
            std::env::set_var("LLMCONDUIT_UPSTREAM_PROBE_INTERVAL_SECS", "7");
        }
        let mut config = PersistedConfig::default();
        apply_env_overrides(&mut config).expect("env overrides");
        assert_eq!(config.upstream_probe_interval_secs, 7);
        unsafe {
            std::env::remove_var("LLMCONDUIT_UPSTREAM_PROBE_INTERVAL_SECS");
        };
    }

    #[test]
    fn persisted_config_roundtrips() {
        let path = std::env::temp_dir().join(format!(
            "llmconduit-config-{}.yaml",
            uuid::Uuid::new_v4().simple()
        ));
        let config = PersistedConfig {
            native_apis: Vec::new(),
            discovery: Default::default(),
            bind_addr: "127.0.0.1:4010".to_string(),
            upstream_base_url: "http://127.0.0.1:8000/v1".to_string(),
            upstream_api_key: Some("upstream-secret".to_string()),
            upstream_model: Some("grok-4".to_string()),
            system_prompt_prefix: Some("Global prefix.".to_string()),
            upstream_request_log_path: Some("/tmp/llmconduit-upstream.jsonl".to_string()),
            upstream_chat_kwargs: JsonMap::from_iter([(
                "clear_thinking".to_string(),
                JsonValue::Bool(false),
            )]),
            upstreams: Vec::new(),
            fallback_upstreams: Vec::new(),
            strict_routing: false,
            upstream_probe_interval_secs: 5,
            model_profile_templates: BTreeMap::from_iter([(
                "streaming-reasoning".to_string(),
                PersistedModelProfile {
                    extends: Vec::new(),
                    upstream_model: None,
                    system_prompt_prefix: None,
                    upstream_chat_kwargs: JsonMap::from_iter([(
                        "stream_reasoning".to_string(),
                        JsonValue::Bool(true),
                    )]),
                    template_family: None,
                    ..Default::default()
                },
            )]),
            model_profiles: BTreeMap::from_iter([(
                "Kimi-K2.6".to_string(),
                PersistedModelProfile {
                    extends: vec!["streaming-reasoning".to_string()],
                    upstream_model: None,
                    system_prompt_prefix: Some("Use Kimi-compatible behavior.".to_string()),
                    upstream_chat_kwargs: JsonMap::from_iter([(
                        "chat_template_kwargs".to_string(),
                        json!({
                            "thinking": true,
                            "preserve_thinking": true
                        }),
                    )]),
                    template_family: None,
                    ..Default::default()
                },
            )]),
            brave_base_url: "https://api.search.brave.com/res/v1".to_string(),
            brave_api_key: Some("secret".to_string()),
            brave_max_results: 7,
            request_timeout_secs: 45,
            connect_timeout_secs: 10,
            max_web_search_rounds: 10,
            flatten_content: false,
            debug_log_max_age_hours: Some(48),
            min_completion_tokens: 4096,
            max_sse_frame_bytes: 8 * 1024 * 1024,
            max_request_body_bytes: 10 * 1024 * 1024,
            model_routes: OrderedModelRoutes::default(),
            template_family: None,
        };
        write_persisted_config(&path, &config).expect("write config");
        let loaded = load_persisted_config(&path).expect("load config");
        assert_eq!(loaded, config);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn resolves_profile_specific_upstream_chat_kwargs() {
        let config = Config::from_persisted(&PersistedConfig {
            native_apis: Vec::new(),
            discovery: Default::default(),
            bind_addr: "127.0.0.1:4010".to_string(),
            upstream_base_url: "http://127.0.0.1:8000/v1".to_string(),
            upstream_api_key: None,
            upstream_model: None,
            system_prompt_prefix: None,
            upstream_request_log_path: None,
            // Non-empty GLOBAL base: a global-only sibling key plus a nested key
            // (`thinking`) that CONFLICTS with the per-model policy below, so the
            // leaf precedence (per-model wins on conflict, global-only survives)
            // is exercised, not just a per-model-over-empty-base lookup.
            upstream_chat_kwargs: JsonMap::from_iter([(
                "chat_template_kwargs".to_string(),
                json!({
                    "thinking": false,
                    "global_only": true
                }),
            )]),
            upstreams: Vec::new(),
            fallback_upstreams: Vec::new(),
            strict_routing: false,
            upstream_probe_interval_secs: 5,
            model_profile_templates: BTreeMap::new(),
            model_profiles: BTreeMap::from_iter([(
                "Reasoner-A26".to_string(),
                PersistedModelProfile {
                    extends: Vec::new(),
                    upstream_model: None,
                    system_prompt_prefix: None,
                    upstream_chat_kwargs: JsonMap::from_iter([(
                        "chat_template_kwargs".to_string(),
                        json!({
                            "thinking": true,
                            "preserve_thinking": true
                        }),
                    )]),
                    template_family: None,
                    ..Default::default()
                },
            )]),
            brave_base_url: "https://api.search.brave.com/res/v1".to_string(),
            brave_api_key: None,
            brave_max_results: 5,
            request_timeout_secs: 60,
            connect_timeout_secs: 10,
            max_web_search_rounds: 5,
            flatten_content: true,
            debug_log_max_age_hours: None,
            min_completion_tokens: 4096,
            max_sse_frame_bytes: 8 * 1024 * 1024,
            max_request_body_bytes: 10 * 1024 * 1024,
            model_routes: OrderedModelRoutes::default(),
            template_family: None,
        })
        .expect("config");

        // The LEAF layers the at-most-one per-model policy OVER the global base
        // for the FINAL backend model (the profile name): the global-only key
        // (`global_only`) survives, while the per-model value wins on the
        // conflicting `thinking` key (per-model `true` beats global `false`).
        assert_eq!(
            config.resolve_upstream_model("Reasoner-A26"),
            "Reasoner-A26".to_string()
        );
        assert_eq!(
            leaf_chat_kwargs(&config, "Reasoner-A26"),
            JsonMap::from_iter([(
                "chat_template_kwargs".to_string(),
                json!({
                    "thinking": true,
                    "preserve_thinking": true,
                    "global_only": true
                }),
            )])
        );
        // An unprofiled (non-family-sniffing) backend model gets ONLY the global
        // base — no per-model policy is layered.
        assert_eq!(
            leaf_chat_kwargs(&config, "unprofiled-plain"),
            JsonMap::from_iter([(
                "chat_template_kwargs".to_string(),
                json!({
                    "thinking": false,
                    "global_only": true
                }),
            )])
        );
    }

    /// Build a `PersistedModelProfile` with only a `template_family` set.
    fn profile_with_family(family: &str) -> PersistedModelProfile {
        PersistedModelProfile {
            template_family: Some(family.to_string()),
            ..PersistedModelProfile::default()
        }
    }

    #[test]
    fn resolves_template_family_override_from_profile_and_global() {
        // Profile key carries an explicit `template_family` but a name that does
        // NOT sniff to any family, so the per-model override (not name sniffing)
        // is what drives injection at the leaf.
        let config = Config::from_persisted(&PersistedConfig {
            template_family: Some("deepseek".to_string()),
            model_profiles: BTreeMap::from_iter([(
                "Router-X".to_string(),
                profile_with_family("KIMI"),
            )]),
            ..PersistedConfig::default()
        })
        .expect("config");

        // The LEAF builds per-model + global `template_family` policies via
        // `from_config`. Per-model wins over global; the value is normalized.
        assert_eq!(
            config.template_family_policies(),
            BTreeMap::from_iter([("Router-X".to_string(), "kimi".to_string())])
        );
        assert_eq!(
            config.global_template_family(),
            Some("deepseek".to_string())
        );

        // Proven on the wire through the public leaf seam: the per-model `kimi`
        // override forces Kimi injection (`thinking: true`) for `Router-X`
        // despite its non-Kimi name; an unmatched model falls back to the global
        // `deepseek` override (`enable_thinking: true`).
        assert_eq!(
            leaf_family_kwargs(&config, "Router-X"),
            json!({"thinking": true, "preserve_thinking": true})
        );
        assert_eq!(
            leaf_family_kwargs(&config, "plain-model"),
            json!({"enable_thinking": true})
        );
    }

    #[test]
    fn template_family_normalizes_and_rejects_unknown_values() {
        // Unknown/blank override values normalize to None (fall back to name
        // sniffing) rather than forcing a wrong contract.
        let config = Config::from_persisted(&PersistedConfig {
            template_family: Some("  Bogus ".to_string()),
            ..PersistedConfig::default()
        })
        .expect("config");
        assert_eq!(config.template_family, None);
        // The leaf sees neither a per-model policy nor a global override, so no
        // family is forced for an unrecognized backend model.
        assert!(config.template_family_policies().is_empty());
        assert_eq!(config.global_template_family(), None);
        assert!(!leaf_request_has_family_kwargs(&config, "m"));

        // A recognized value is canonicalized to lowercase.
        let config = Config::from_persisted(&PersistedConfig {
            template_family: Some("KIMI".to_string()),
            ..PersistedConfig::default()
        })
        .expect("config");
        assert_eq!(config.template_family, Some("kimi".to_string()));
        assert_eq!(config.global_template_family(), Some("kimi".to_string()));
    }

    #[test]
    fn profile_template_family_shorthand_does_not_leak_into_chat_kwargs() {
        // `template_family` provided as a YAML shorthand key must land in the
        // typed field, not the flattened chat-template kwargs bucket.
        let profile: PersistedModelProfile =
            serde_yaml::from_str("template_family: kimi\nthinking: true\n").expect("profile");
        assert_eq!(profile.template_family, Some("kimi".to_string()));
        assert!(!profile.upstream_chat_kwargs.contains_key("template_family"));
        assert_eq!(profile.upstream_chat_kwargs["thinking"], json!(true));
    }

    #[test]
    fn resolves_model_profiles_case_insensitively() {
        let config = Config::from_persisted(&PersistedConfig {
            native_apis: Vec::new(),
            discovery: Default::default(),
            bind_addr: "127.0.0.1:4010".to_string(),
            upstream_base_url: "http://127.0.0.1:8000/v1".to_string(),
            upstream_api_key: None,
            upstream_model: None,
            system_prompt_prefix: None,
            upstream_request_log_path: None,
            upstream_chat_kwargs: JsonMap::new(),
            upstreams: Vec::new(),
            fallback_upstreams: Vec::new(),
            strict_routing: false,
            upstream_probe_interval_secs: 5,
            model_profile_templates: BTreeMap::new(),
            model_profiles: BTreeMap::from_iter([(
                "MiMo-V2.5".to_string(),
                PersistedModelProfile {
                    extends: Vec::new(),
                    upstream_model: Some("mimo-v2.5".to_string()),
                    system_prompt_prefix: Some("Prefer concise answers.".to_string()),
                    upstream_chat_kwargs: JsonMap::from_iter([
                        ("separate_reasoning".to_string(), JsonValue::Bool(true)),
                        (
                            "chat_template_kwargs".to_string(),
                            json!({
                                "enable_thinking": true,
                                "keep_all_reasoning": true
                            }),
                        ),
                    ]),
                    template_family: None,
                    ..Default::default()
                },
            )]),
            brave_base_url: "https://api.search.brave.com/res/v1".to_string(),
            brave_api_key: None,
            brave_max_results: 5,
            request_timeout_secs: 60,
            connect_timeout_secs: 10,
            max_web_search_rounds: 5,
            flatten_content: true,
            debug_log_max_age_hours: None,
            min_completion_tokens: 4096,
            max_sse_frame_bytes: 8 * 1024 * 1024,
            max_request_body_bytes: 10 * 1024 * 1024,
            model_routes: OrderedModelRoutes::default(),
            template_family: None,
        })
        .expect("config");

        // The LEAF's `policy_for_model` matches the profile keyed `MiMo-V2.5`
        // against the FINAL backend model `mimo-v2.5` via canonical key (case-
        // insensitive), surfacing that profile's `upstream_chat_kwargs`.
        assert_eq!(config.resolve_upstream_model("mimo-v2.5"), "mimo-v2.5");
        assert_eq!(
            leaf_chat_kwargs(&config, "mimo-v2.5"),
            JsonMap::from_iter([
                ("separate_reasoning".to_string(), JsonValue::Bool(true)),
                (
                    "chat_template_kwargs".to_string(),
                    json!({
                        "enable_thinking": true,
                        "keep_all_reasoning": true
                    }),
                ),
            ])
        );
    }

    #[test]
    fn resolves_upstream_model_profile_after_global_model_remap() {
        let config = Config::from_persisted(&PersistedConfig {
            native_apis: Vec::new(),
            discovery: Default::default(),
            bind_addr: "127.0.0.1:4010".to_string(),
            upstream_base_url: "https://openrouter.ai/api/v1".to_string(),
            upstream_api_key: None,
            upstream_model: Some("xiaomi/mimo-v2.5-pro".to_string()),
            system_prompt_prefix: None,
            upstream_request_log_path: None,
            upstream_chat_kwargs: JsonMap::new(),
            upstreams: Vec::new(),
            fallback_upstreams: Vec::new(),
            strict_routing: false,
            upstream_probe_interval_secs: 5,
            model_profile_templates: BTreeMap::new(),
            model_profiles: BTreeMap::from_iter([(
                "xiaomi/mimo-v2.5-pro".to_string(),
                PersistedModelProfile {
                    extends: Vec::new(),
                    upstream_model: None,
                    system_prompt_prefix: Some("Use MiMo-compatible behavior.".to_string()),
                    upstream_chat_kwargs: JsonMap::from_iter([(
                        "reasoning".to_string(),
                        json!({
                            "enabled": true
                        }),
                    )]),
                    template_family: None,
                    ..Default::default()
                },
            )]),
            brave_base_url: "https://api.search.brave.com/res/v1".to_string(),
            brave_api_key: None,
            brave_max_results: 5,
            request_timeout_secs: 60,
            connect_timeout_secs: 10,
            max_web_search_rounds: 5,
            flatten_content: true,
            debug_log_max_age_hours: None,
            min_completion_tokens: 4096,
            max_sse_frame_bytes: 8 * 1024 * 1024,
            max_request_body_bytes: 10 * 1024 * 1024,
            model_routes: OrderedModelRoutes::default(),
            template_family: None,
        })
        .expect("config");

        assert_eq!(
            config.resolve_upstream_model("client-default-model"),
            "xiaomi/mimo-v2.5-pro"
        );
        // The engine remaps the request model to the configured upstream model,
        // and the LEAF resolves kwargs against that FINAL backend id — the
        // profile keyed on the remap target supplies the kwargs.
        assert_eq!(
            leaf_chat_kwargs(&config, "xiaomi/mimo-v2.5-pro"),
            JsonMap::from_iter([(
                "reasoning".to_string(),
                json!({
                    "enabled": true
                }),
            )])
        );
        assert_eq!(
            config
                .resolve_system_prompt_prefix("client-default-model")
                .as_deref(),
            Some("Use MiMo-compatible behavior.")
        );
    }

    #[test]
    fn leaf_resolves_only_final_model_profile_not_request_alias() {
        // The OLD config merge layered the request-alias profile over the
        // backend profile and produced `{enabled:true, effort:high}` — a merge
        // the gateway NEVER runs. The REAL leaf keys kwargs by the FINAL backend
        // model ONLY (at-most-one per-model policy over the global base), so the
        // request-alias profile's kwargs do NOT bleed into the backend request.
        let config = Config::from_persisted(&PersistedConfig {
            native_apis: Vec::new(),
            discovery: Default::default(),
            bind_addr: "127.0.0.1:4010".to_string(),
            upstream_base_url: "https://openrouter.ai/api/v1".to_string(),
            upstream_api_key: None,
            upstream_model: Some("xiaomi/mimo-v2.5-pro".to_string()),
            system_prompt_prefix: None,
            upstream_request_log_path: None,
            upstream_chat_kwargs: JsonMap::new(),
            upstreams: Vec::new(),
            fallback_upstreams: Vec::new(),
            strict_routing: false,
            upstream_probe_interval_secs: 5,
            model_profile_templates: BTreeMap::new(),
            model_profiles: BTreeMap::from_iter([
                (
                    "xiaomi/mimo-v2.5-pro".to_string(),
                    PersistedModelProfile {
                        extends: Vec::new(),
                        upstream_model: None,
                        system_prompt_prefix: Some("Backend prefix.".to_string()),
                        upstream_chat_kwargs: JsonMap::from_iter([(
                            "reasoning".to_string(),
                            json!({
                                "enabled": true,
                                "effort": "medium"
                            }),
                        )]),
                        template_family: None,
                        ..Default::default()
                    },
                ),
                (
                    "client-default-model".to_string(),
                    PersistedModelProfile {
                        extends: Vec::new(),
                        upstream_model: None,
                        system_prompt_prefix: Some("Client prefix.".to_string()),
                        upstream_chat_kwargs: JsonMap::from_iter([(
                            "reasoning".to_string(),
                            json!({
                                "effort": "high"
                            }),
                        )]),
                        template_family: None,
                        ..Default::default()
                    },
                ),
            ]),
            brave_base_url: "https://api.search.brave.com/res/v1".to_string(),
            brave_api_key: None,
            brave_max_results: 5,
            request_timeout_secs: 60,
            connect_timeout_secs: 10,
            max_web_search_rounds: 5,
            flatten_content: true,
            debug_log_max_age_hours: None,
            min_completion_tokens: 4096,
            max_sse_frame_bytes: 8 * 1024 * 1024,
            max_request_body_bytes: 10 * 1024 * 1024,
            model_routes: OrderedModelRoutes::default(),
            template_family: None,
        })
        .expect("config");

        // FINAL backend model is the remap target: only ITS profile's kwargs
        // apply. The request-alias `client-default-model` profile (`effort:high`)
        // is NOT layered, so the leaf keeps `effort: medium`.
        assert_eq!(
            leaf_chat_kwargs(&config, "xiaomi/mimo-v2.5-pro"),
            JsonMap::from_iter([(
                "reasoning".to_string(),
                json!({
                    "enabled": true,
                    "effort": "medium"
                }),
            )])
        );
        // The request-alias profile contributes ZERO kwargs at the leaf when it
        // is not the final backend model.
        assert_eq!(
            leaf_chat_kwargs(&config, "client-default-model"),
            JsonMap::from_iter([(
                "reasoning".to_string(),
                json!({
                    "effort": "high"
                }),
            )])
        );
        // The system-prompt-prefix path is UNCHANGED (still engine-side,
        // multi-profile): the request-model profile prefix still applies.
        assert_eq!(
            config
                .resolve_system_prompt_prefix("client-default-model")
                .as_deref(),
            Some("Client prefix.")
        );
    }

    #[test]
    fn resolves_exact_model_profile_before_case_insensitive_fallback() {
        let config = Config::from_persisted(&PersistedConfig {
            native_apis: Vec::new(),
            discovery: Default::default(),
            bind_addr: "127.0.0.1:4010".to_string(),
            upstream_base_url: "http://127.0.0.1:8000/v1".to_string(),
            upstream_api_key: None,
            upstream_model: None,
            system_prompt_prefix: None,
            upstream_request_log_path: None,
            upstream_chat_kwargs: JsonMap::new(),
            upstreams: Vec::new(),
            fallback_upstreams: Vec::new(),
            strict_routing: false,
            upstream_probe_interval_secs: 5,
            model_profile_templates: BTreeMap::new(),
            model_profiles: BTreeMap::from_iter([
                (
                    "MiMo-V2.5".to_string(),
                    PersistedModelProfile {
                        extends: Vec::new(),
                        upstream_model: Some("upper-profile".to_string()),
                        system_prompt_prefix: Some("Upper prefix.".to_string()),
                        upstream_chat_kwargs: JsonMap::from_iter([(
                            "stream_reasoning".to_string(),
                            JsonValue::Bool(true),
                        )]),
                        template_family: None,
                        ..Default::default()
                    },
                ),
                (
                    "mimo-v2.5".to_string(),
                    PersistedModelProfile {
                        extends: Vec::new(),
                        upstream_model: Some("lower-profile".to_string()),
                        system_prompt_prefix: Some("Lower prefix.".to_string()),
                        upstream_chat_kwargs: JsonMap::from_iter([(
                            "stream_reasoning".to_string(),
                            JsonValue::Bool(false),
                        )]),
                        template_family: None,
                        ..Default::default()
                    },
                ),
            ]),
            brave_base_url: "https://api.search.brave.com/res/v1".to_string(),
            brave_api_key: None,
            brave_max_results: 5,
            request_timeout_secs: 60,
            connect_timeout_secs: 10,
            max_web_search_rounds: 5,
            flatten_content: true,
            debug_log_max_age_hours: None,
            min_completion_tokens: 4096,
            max_sse_frame_bytes: 8 * 1024 * 1024,
            max_request_body_bytes: 10 * 1024 * 1024,
            model_routes: OrderedModelRoutes::default(),
            template_family: None,
        })
        .expect("config");

        assert_eq!(config.resolve_upstream_model("mimo-v2.5"), "lower-profile");
        // The LEAF's `policy_for_model` prefers the EXACT-id profile over the
        // case-insensitive (canonical-key) sibling: for FINAL backend `mimo-v2.5`
        // the lowercase profile (`false`) wins over `MiMo-V2.5` (`true`), even
        // though both share a canonical key.
        assert_eq!(
            leaf_chat_kwargs(&config, "mimo-v2.5"),
            JsonMap::from_iter([("stream_reasoning".to_string(), JsonValue::Bool(false))])
        );
        assert_eq!(
            config.resolve_system_prompt_prefix("mimo-v2.5").as_deref(),
            Some("Lower prefix.")
        );
    }

    #[test]
    fn resolves_global_system_prompt_prefix_with_profile_prefix() {
        let config = Config::from_persisted(&PersistedConfig {
            system_prompt_prefix: Some("Global prefix.".to_string()),
            model_profiles: BTreeMap::from_iter([(
                "GLM-5.1".to_string(),
                PersistedModelProfile {
                    extends: Vec::new(),
                    upstream_model: None,
                    system_prompt_prefix: Some("Profile prefix.".to_string()),
                    upstream_chat_kwargs: JsonMap::new(),
                    template_family: None,
                    ..Default::default()
                },
            )]),
            ..PersistedConfig::default()
        })
        .expect("config");

        assert_eq!(
            config.resolve_system_prompt_prefix("GLM-5.1").as_deref(),
            Some("Global prefix.\n\nProfile prefix.")
        );
        assert_eq!(
            config
                .resolve_system_prompt_prefix("unprofiled-model")
                .as_deref(),
            Some("Global prefix.")
        );
    }

    #[test]
    fn model_profiles_extend_templates_in_order() {
        let config = Config::from_persisted(&PersistedConfig {
            model_profile_templates: BTreeMap::from_iter([
                (
                    "reasoning".to_string(),
                    PersistedModelProfile {
                        extends: Vec::new(),
                        upstream_model: None,
                        system_prompt_prefix: Some("Reasoning prefix.".to_string()),
                        upstream_chat_kwargs: JsonMap::from_iter([
                            (
                                "reasoning".to_string(),
                                json!({
                                    "enabled": true,
                                    "effort": "medium"
                                }),
                            ),
                            (
                                "chat_template_kwargs".to_string(),
                                json!({
                                    "nested": {
                                        "shared": "reasoning",
                                        "template_only": true
                                    }
                                }),
                            ),
                        ]),
                        template_family: None,
                        ..Default::default()
                    },
                ),
                (
                    "streaming".to_string(),
                    PersistedModelProfile {
                        extends: vec!["reasoning".to_string()],
                        upstream_model: None,
                        system_prompt_prefix: None,
                        upstream_chat_kwargs: JsonMap::from_iter([
                            ("stream_reasoning".to_string(), JsonValue::Bool(true)),
                            (
                                "reasoning".to_string(),
                                json!({
                                    "effort": "high"
                                }),
                            ),
                            (
                                "chat_template_kwargs".to_string(),
                                json!({
                                    "nested": {
                                        "shared": "streaming"
                                    }
                                }),
                            ),
                        ]),
                        template_family: None,
                        ..Default::default()
                    },
                ),
            ]),
            model_profiles: BTreeMap::from_iter([(
                "GLM-5.1".to_string(),
                PersistedModelProfile {
                    extends: vec!["streaming".to_string()],
                    upstream_model: None,
                    system_prompt_prefix: Some("Model prefix.".to_string()),
                    upstream_chat_kwargs: JsonMap::from_iter([
                        (
                            "reasoning".to_string(),
                            json!({
                                "max_tokens": 512
                            }),
                        ),
                        (
                            "chat_template_kwargs".to_string(),
                            json!({
                                "clear_thinking": false,
                                "nested": {
                                    "profile_only": true
                                }
                            }),
                        ),
                    ]),
                    template_family: None,
                    ..Default::default()
                },
            )]),
            ..PersistedConfig::default()
        })
        .expect("config");

        assert_eq!(
            config.resolve_system_prompt_prefix("GLM-5.1").as_deref(),
            Some("Reasoning prefix.\n\nModel prefix.")
        );
        // The per-model `upstream_chat_kwargs` are extends-merged at construction
        // (template order: reasoning -> streaming -> profile). The LEAF surfaces
        // that already-merged map for the FINAL backend model unchanged.
        assert_eq!(
            leaf_chat_kwargs(&config, "GLM-5.1"),
            JsonMap::from_iter([
                (
                    "reasoning".to_string(),
                    json!({
                        "enabled": true,
                        "effort": "high",
                        "max_tokens": 512
                    }),
                ),
                (
                    "chat_template_kwargs".to_string(),
                    json!({
                        "clear_thinking": false,
                        "nested": {
                            "shared": "streaming",
                            "template_only": true,
                            "profile_only": true
                        }
                    }),
                ),
                ("stream_reasoning".to_string(), JsonValue::Bool(true)),
            ])
        );
    }

    #[test]
    fn model_profile_shorthand_kwargs_merge_with_explicit_wrapper() {
        let persisted: PersistedConfig = serde_yaml::from_str(
            r#"
model_profile_templates:
  reasoning:
    separate_reasoning: true
    chat_template_kwargs:
      thinking: true

model_profiles:
  Reasoner-D4:
    extends:
      - reasoning
    stream_reasoning: true
    chat_template_kwargs:
      separate_reasoning: true
      thinking: false
    upstream_chat_kwargs:
      reasoning_effort: high
      chat_template_kwargs:
        thinking: true
"#,
        )
        .expect("yaml");
        let config = Config::from_persisted(&persisted).expect("config");

        // The profile-root shorthand keys and the explicit `upstream_chat_kwargs`
        // wrapper are extends-merged into ONE per-model map at construction. The
        // LEAF surfaces that map for the FINAL backend model unchanged.
        assert_eq!(
            leaf_chat_kwargs(&config, "Reasoner-D4"),
            JsonMap::from_iter([
                ("separate_reasoning".to_string(), JsonValue::Bool(true)),
                ("stream_reasoning".to_string(), JsonValue::Bool(true)),
                ("reasoning_effort".to_string(), json!("high")),
                (
                    "chat_template_kwargs".to_string(),
                    json!({
                        "thinking": true,
                        "separate_reasoning": true
                    }),
                ),
            ])
        );
    }

    #[test]
    fn model_profiles_reject_unknown_template() {
        let error = Config::from_persisted(&PersistedConfig {
            model_profiles: BTreeMap::from_iter([(
                "GLM-5.1".to_string(),
                PersistedModelProfile {
                    extends: vec!["missing".to_string()],
                    upstream_model: None,
                    system_prompt_prefix: None,
                    upstream_chat_kwargs: JsonMap::new(),
                    template_family: None,
                    ..Default::default()
                },
            )]),
            ..PersistedConfig::default()
        })
        .expect_err("unknown template should fail");

        assert!(error.contains("model_profiles[GLM-5.1]: unknown template \"missing\""));
    }

    #[test]
    fn model_profiles_reject_template_cycles() {
        let error = Config::from_persisted(&PersistedConfig {
            model_profile_templates: BTreeMap::from_iter([
                (
                    "a".to_string(),
                    PersistedModelProfile {
                        extends: vec!["b".to_string()],
                        upstream_model: None,
                        system_prompt_prefix: None,
                        upstream_chat_kwargs: JsonMap::new(),
                        template_family: None,
                        ..Default::default()
                    },
                ),
                (
                    "b".to_string(),
                    PersistedModelProfile {
                        extends: vec!["a".to_string()],
                        upstream_model: None,
                        system_prompt_prefix: None,
                        upstream_chat_kwargs: JsonMap::new(),
                        template_family: None,
                        ..Default::default()
                    },
                ),
            ]),
            model_profiles: BTreeMap::from_iter([(
                "GLM-5.1".to_string(),
                PersistedModelProfile {
                    extends: vec!["a".to_string()],
                    upstream_model: None,
                    system_prompt_prefix: None,
                    upstream_chat_kwargs: JsonMap::new(),
                    template_family: None,
                    ..Default::default()
                },
            )]),
            ..PersistedConfig::default()
        })
        .expect_err("template cycle should fail");

        assert!(error.contains("model_profiles[GLM-5.1]: template cycle: a -> b -> a"));
    }

    #[test]
    fn merges_nested_profile_chat_kwargs() {
        let mut destination = JsonMap::from_iter([
            (
                "chat_template_kwargs".to_string(),
                json!({
                    "enable_thinking": true,
                    "clear_thinking": false
                }),
            ),
            ("stream_reasoning".to_string(), JsonValue::Bool(true)),
        ]);
        let source = JsonMap::from_iter([(
            "chat_template_kwargs".to_string(),
            json!({
                "thinking": true,
                "preserve_thinking": true
            }),
        )]);

        merge_json_maps(&mut destination, &source);

        assert_eq!(
            destination,
            JsonMap::from_iter([
                (
                    "chat_template_kwargs".to_string(),
                    json!({
                        "enable_thinking": true,
                        "clear_thinking": false,
                        "thinking": true,
                        "preserve_thinking": true
                    }),
                ),
                ("stream_reasoning".to_string(), JsonValue::Bool(true)),
            ])
        );
    }

    #[test]
    fn test_connect_timeout_default_is_10() {
        let persisted = PersistedConfig::default();
        assert_eq!(persisted.connect_timeout_secs, 10);
        let config = Config::from_persisted(&persisted).unwrap();
        assert_eq!(config.connect_timeout_secs, 10);
        assert_eq!(config.connect_timeout(), std::time::Duration::from_secs(10));
    }

    #[cfg(unix)]
    #[test]
    fn config_file_has_restricted_permissions() {
        use std::os::unix::fs::PermissionsExt;
        let path = std::env::temp_dir().join(format!(
            "llmconduit-perms-{}.yaml",
            uuid::Uuid::new_v4().simple()
        ));
        let config = PersistedConfig::default();
        write_persisted_config(&path, &config).expect("write config");
        let metadata = std::fs::metadata(&path).expect("metadata");
        let mode = metadata.permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "config file should have 0600 permissions");
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn passes_prefixed_model_name_unmodified_when_no_profile() {
        let config = Config::from_persisted(&PersistedConfig {
            native_apis: Vec::new(),
            discovery: Default::default(),
            bind_addr: "127.0.0.1:4010".to_string(),
            upstream_base_url: "http://127.0.0.1:8000/v1".to_string(),
            upstream_api_key: None,
            upstream_model: None,
            system_prompt_prefix: None,
            upstream_request_log_path: None,
            upstream_chat_kwargs: JsonMap::new(),
            upstreams: Vec::new(),
            fallback_upstreams: Vec::new(),
            strict_routing: false,
            upstream_probe_interval_secs: 5,
            model_profile_templates: BTreeMap::new(),
            model_profiles: BTreeMap::new(),
            brave_base_url: "https://api.search.brave.com/res/v1".to_string(),
            brave_api_key: None,
            brave_max_results: 5,
            request_timeout_secs: 60,
            connect_timeout_secs: 10,
            max_web_search_rounds: 5,
            flatten_content: true,
            debug_log_max_age_hours: None,
            min_completion_tokens: 4096,
            max_sse_frame_bytes: 8 * 1024 * 1024,
            max_request_body_bytes: 10 * 1024 * 1024,
            model_routes: OrderedModelRoutes::default(),
            template_family: None,
        })
        .expect("config");

        assert_eq!(
            config.resolve_upstream_model("anthropic/Kimi-K2.6"),
            "anthropic/Kimi-K2.6"
        );
        // With no profile and no global base, the LEAF resolves NO per-model
        // `upstream_chat_kwargs` for an unprofiled (non-family-sniffing) backend
        // model — the request passes through with an empty `extra_body`.
        assert_eq!(leaf_chat_kwargs(&config, "vendor/plain-v1"), JsonMap::new());
    }

    #[test]
    fn resolves_exact_prefix_model_profile_when_present() {
        let config = Config::from_persisted(&PersistedConfig {
            native_apis: Vec::new(),
            discovery: Default::default(),
            bind_addr: "127.0.0.1:4010".to_string(),
            upstream_base_url: "http://127.0.0.1:8000/v1".to_string(),
            upstream_api_key: None,
            upstream_model: None,
            system_prompt_prefix: None,
            upstream_request_log_path: None,
            upstream_chat_kwargs: JsonMap::new(),
            upstreams: Vec::new(),
            fallback_upstreams: Vec::new(),
            strict_routing: false,
            upstream_probe_interval_secs: 5,
            model_profile_templates: BTreeMap::new(),
            model_profiles: BTreeMap::from_iter([(
                "anthropic/Kimi-K2.6".to_string(),
                PersistedModelProfile {
                    extends: Vec::new(),
                    upstream_model: Some("anthropic-custom".to_string()),
                    upstream_chat_kwargs: JsonMap::new(),
                    system_prompt_prefix: None,
                    template_family: None,
                    ..Default::default()
                },
            )]),
            brave_base_url: "https://api.search.brave.com/res/v1".to_string(),
            brave_api_key: None,
            brave_max_results: 5,
            request_timeout_secs: 60,
            connect_timeout_secs: 10,
            max_web_search_rounds: 5,
            flatten_content: true,
            debug_log_max_age_hours: None,
            min_completion_tokens: 4096,
            max_sse_frame_bytes: 8 * 1024 * 1024,
            max_request_body_bytes: 10 * 1024 * 1024,
            model_routes: OrderedModelRoutes::default(),
            template_family: None,
        })
        .expect("config");

        assert_eq!(
            config.resolve_upstream_model("anthropic/Kimi-K2.6"),
            "anthropic-custom"
        );
    }

    #[test]
    fn debug_log_dirs_single_failover_mode_includes_top_level_and_global_fallbacks() {
        // No `upstreams` => single/failover mode, matching the `upstreams`
        // empty branch in `build_app_with_gateway_and_options`. The top-level
        // primary path and the global fallback paths are the active log paths.
        let config = Config::from_persisted(&PersistedConfig {
            upstream_request_log_path: Some("/tmp/llmconduit-top/primary.jsonl".to_string()),
            fallback_upstreams: vec![PersistedFallbackUpstream {
                upstream_base_url: "http://127.0.0.1:8001/v1".to_string(),
                upstream_request_log_path: Some("/tmp/llmconduit-global/backup.jsonl".to_string()),
                ..PersistedFallbackUpstream::default()
            }],
            ..PersistedConfig::default()
        })
        .expect("config");

        let dirs = config.debug_log_dirs();
        assert_eq!(
            dirs,
            vec![
                PathBuf::from("/tmp/llmconduit-top"),
                PathBuf::from("/tmp/llmconduit-global"),
            ],
            "single/failover mode must include the top-level and global fallback log dirs"
        );
    }

    #[test]
    fn debug_log_dirs_routing_mode_excludes_inactive_top_level_and_global_fallbacks() {
        // Non-empty `upstreams` => routing mode. The gateway uses only the
        // per-routing-upstream clients and their nested fallbacks; the
        // top-level `upstream_request_log_path` and global `fallback_upstreams`
        // are never written to, so they must NOT be collected for cleanup.
        let config = Config::from_persisted(&PersistedConfig {
            upstream_request_log_path: Some(
                "/tmp/llmconduit-inactive-top/primary.jsonl".to_string(),
            ),
            fallback_upstreams: vec![PersistedFallbackUpstream {
                upstream_base_url: "http://127.0.0.1:9001/v1".to_string(),
                upstream_request_log_path: Some(
                    "/tmp/llmconduit-inactive-global/backup.jsonl".to_string(),
                ),
                ..PersistedFallbackUpstream::default()
            }],
            upstreams: vec![PersistedUpstream {
                upstream_base_url: "http://127.0.0.1:8000/v1".to_string(),
                upstream_request_log_path: Some(
                    "/tmp/llmconduit-routing/primary.jsonl".to_string(),
                ),
                fallback_upstreams: vec![PersistedFallbackUpstream {
                    upstream_base_url: "https://openrouter.ai/api/v1".to_string(),
                    upstream_request_log_path: Some(
                        "/tmp/llmconduit-routing-fallback/backup.jsonl".to_string(),
                    ),
                    ..PersistedFallbackUpstream::default()
                }],
                ..PersistedUpstream::default()
            }],
            ..PersistedConfig::default()
        })
        .expect("config");

        let dirs = config.debug_log_dirs();
        assert_eq!(
            dirs,
            vec![
                PathBuf::from("/tmp/llmconduit-routing"),
                PathBuf::from("/tmp/llmconduit-routing-fallback"),
            ],
            "routing mode must collect only routing-upstream + nested-fallback log dirs"
        );
        assert!(
            !dirs.contains(&PathBuf::from("/tmp/llmconduit-inactive-top")),
            "routing mode must exclude the inactive top-level log dir"
        );
        assert!(
            !dirs.contains(&PathBuf::from("/tmp/llmconduit-inactive-global")),
            "routing mode must exclude the inactive global fallback log dir"
        );
    }

    #[test]
    fn discovery_is_off_by_default_and_parses_from_yaml_and_toml() {
        use super::DiscoveryConfig;
        use super::parse_persisted_config;
        use std::path::Path;

        let default = PersistedConfig::default();
        assert_eq!(
            Config::from_persisted(&default).unwrap().discovery,
            DiscoveryConfig::default()
        );
        assert!(!DiscoveryConfig::default().flare);
        assert!(
            !serde_yaml::to_string(&default)
                .unwrap()
                .contains("discovery")
        );

        let yaml = "discovery:\n  flare: true\n  api_key: ' discovery-key '\n  allow:\n    - 192.168.1.0/24\n    - fd00::/8\n";
        let persisted = parse_persisted_config(Path::new("config.yaml"), yaml).unwrap();
        let discovery = Config::from_persisted(&persisted).unwrap().discovery;
        assert_eq!(
            discovery,
            DiscoveryConfig {
                flare: true,
                api_key: Some("discovery-key".to_string()),
                allow: Some(vec![
                    "192.168.1.0/24".parse().unwrap(),
                    "fd00::/8".parse().unwrap(),
                ]),
                discovered: Default::default(),
            }
        );
        let written = serde_yaml::to_string(&persisted).unwrap();
        assert_eq!(
            serde_yaml::from_str::<PersistedConfig>(&written).unwrap(),
            persisted
        );

        let toml = "[discovery]\nflare = true\nallow = []\n";
        let persisted = parse_persisted_config(Path::new("config.toml"), toml).unwrap();
        let discovery = Config::from_persisted(&persisted).unwrap().discovery;
        assert!(discovery.flare);
        assert_eq!(discovery.api_key, None);
        assert_eq!(discovery.allow, Some(Vec::new()));
    }

    #[test]
    fn an_invalid_discovery_network_is_a_config_error() {
        for (allow, expected) in [
            (
                json!(["192.168.1.0/24", "192.168.1.0/40"]),
                "invalid discovery.allow[1]: \"192.168.1.0/40\" has an invalid prefix length; expected 0 to 32",
            ),
            (
                json!(["lan"]),
                "invalid discovery.allow[0]: \"lan\" is not an IP network in CIDR notation",
            ),
        ] {
            let persisted: PersistedConfig =
                serde_json::from_value(json!({"discovery": {"flare": true, "allow": allow}}))
                    .unwrap();
            assert_eq!(Config::from_persisted(&persisted).unwrap_err(), expected);
        }
    }

    /// The text of the error for the config file `name` holding `contents`.
    fn parse_error(name: &str, contents: &str) -> String {
        super::parse_persisted_config(std::path::Path::new(name), contents)
            .expect_err("config must be rejected")
            .to_string()
    }

    #[test]
    fn an_unknown_key_is_a_parse_error_naming_the_key_and_its_location() {
        for (yaml, key, location) in [
            (
                "bind_addr: 127.0.0.1:4000\nstrict_routing: true\nupstream_failure_cooldown_secs: 30\n",
                "upstream_failure_cooldown_secs",
                " at line 3 column 1",
            ),
            (
                "upstreams:\n  - name: a\n    upstream_base_url: http://a/v1\n    cooldown: 3\n",
                "cooldown",
                "upstreams[0]: ",
            ),
            (
                "upstreams:\n  - upstream_base_url: http://a/v1\n    fallback_upstreams:\n      - upstream_base_url: http://b/v1\n        weight: 3\n",
                "weight",
                "upstreams[0].fallback_upstreams[0]: ",
            ),
            (
                "fallback_upstreams:\n  - upstream_base_url: http://b/v1\n    weight: 3\n",
                "weight",
                "fallback_upstreams[0]: ",
            ),
            (
                "model_routes:\n  \"claude-*\":\n    url: http://b/v1\n    base_url: http://c/v1\n",
                "base_url",
                "model_routes.claude-*: ",
            ),
            (
                "discovery:\n  flare: true\n  interval: 3\n",
                "interval",
                "discovery: ",
            ),
        ] {
            let error = parse_error("config.yaml", yaml);
            assert!(
                error.contains(&format!("unknown field `{key}`")),
                "{yaml}: {error}"
            );
            assert!(error.contains(location), "{yaml}: {error}");
        }

        for (toml, key, line) in [
            (
                "bind_addr = \"127.0.0.1:4000\"\nupstream_failure_cooldown_secs = 30\n",
                "upstream_failure_cooldown_secs",
                2,
            ),
            (
                "[[upstreams]]\nname = \"a\"\nupstream_base_url = \"http://a/v1\"\ncooldown = 3\n",
                "cooldown",
                4,
            ),
            (
                "[[upstreams]]\nupstream_base_url = \"http://a/v1\"\n[[upstreams.fallback_upstreams]]\nupstream_base_url = \"http://b/v1\"\nweight = 3\n",
                "weight",
                5,
            ),
            (
                "[[fallback_upstreams]]\nupstream_base_url = \"http://b/v1\"\nweight = 3\n",
                "weight",
                3,
            ),
            (
                "[model_routes.\"claude-*\"]\nurl = \"http://b/v1\"\nbase_url = \"http://c/v1\"\n",
                "base_url",
                3,
            ),
            ("[discovery]\nflare = true\ninterval = 3\n", "interval", 3),
        ] {
            let error = parse_error("config.toml", toml);
            assert!(
                error.contains(&format!("unknown field `{key}`")),
                "{toml}: {error}"
            );
            assert!(
                error.contains(&format!("TOML parse error at line {line}, column 1\n")),
                "{toml}: {error}"
            );
        }
    }

    #[test]
    fn a_removed_key_fails_the_load_of_an_otherwise_valid_file() {
        let leading = "strict_routing: true\nbind_addr: 127.0.0.1:4000\n";
        let rest = "upstreams:\n  - name: local\n    upstream_base_url: http://127.0.0.1:8000/v1\nupstream_chat_kwargs:\n  stream_reasoning: true\nmodel_profiles:\n  GLM-5.2:\n    chat_template_kwargs:\n      clear_thinking: false\nbrave_base_url: https://api.search.brave.com/res/v1\nbrave_api_key: brave-key\nbrave_max_results: 5\nrequest_timeout_secs: 600\n";
        let dir = std::env::temp_dir().join(format!(
            "llmconduit-config-keys-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir(&dir).expect("temp dir");
        let path = dir.join("config.yaml");

        std::fs::write(&path, format!("{leading}{rest}")).expect("write config");
        let loaded = load_persisted_config(&path).expect("current keys load");
        assert_eq!(loaded.upstreams.len(), 1);
        assert_eq!(loaded.request_timeout_secs, 600);
        Config::from_persisted(&loaded).expect("config");

        std::fs::write(
            &path,
            format!("{leading}upstream_failure_cooldown_secs: 30\n{rest}"),
        )
        .expect("write config");
        let error = load_persisted_config(&path).expect_err("removed key must be rejected");
        assert!(
            error.starts_with(&format!(
                "failed to parse {}: unknown field `upstream_failure_cooldown_secs`, expected one of `bind_addr`",
                path.display()
            )),
            "{error}"
        );
        assert!(error.ends_with(" at line 3 column 1"), "{error}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_route_table_accepts_its_keys_and_aliases_in_yaml_and_toml() {
        use super::parse_persisted_config;
        use std::path::Path;

        let yaml = "model_routes:\n  bare: http://a/v1\n  aliased:\n    url: http://b/v1\n    model: served\n    api_key: ' route-key '\n    native_apis: [chat]\n  full:\n    upstream_base_url: http://c/v1\n    upstream_model: other\n";
        let toml = "[model_routes]\nbare = \"http://a/v1\"\n[model_routes.aliased]\nurl = \"http://b/v1\"\nmodel = \"served\"\napi_key = \" route-key \"\nnative_apis = [\"chat\"]\n[model_routes.full]\nupstream_base_url = \"http://c/v1\"\nupstream_model = \"other\"\n";
        for (name, contents) in [("config.yaml", yaml), ("config.toml", toml)] {
            let persisted = parse_persisted_config(Path::new(name), contents).expect(name);
            let routes = Config::from_persisted(&persisted).expect(name).model_routes;
            let summary: Vec<_> = routes
                .iter()
                .map(|route| {
                    (
                        route.name.as_str(),
                        route.upstream_base_url.as_str(),
                        route.upstream_model.as_deref(),
                        route.api_key.as_deref(),
                        route.native_apis.len(),
                    )
                })
                .collect();
            assert_eq!(
                summary,
                [
                    ("bare", "http://a/v1", None, None, 0),
                    (
                        "aliased",
                        "http://b/v1",
                        Some("served"),
                        Some("route-key"),
                        1
                    ),
                    ("full", "http://c/v1", Some("other"), None, 0),
                ],
                "{name}"
            );
        }
        assert!(
            parse_error("config.yaml", "model_routes:\n  bad: 5\n")
                .contains("expected a URL string or a model-route table")
        );
    }

    #[test]
    fn a_profile_key_that_misspells_a_typed_field_is_rejected_naming_the_field() {
        for (key, field) in [
            ("upstream_modle", "upstream_model"),
            ("system_prompt_prefx", "system_prompt_prefix"),
            ("template_famly", "template_family"),
            ("template-family", "template_family"),
            ("role", "roles"),
            ("Roles", "roles"),
            ("reasoning_efort", "reasoning_effort"),
            ("extend", "extends"),
            ("capabilites", "capabilities"),
        ] {
            for table in ["model_profiles", "model_profile_templates"] {
                let yaml = format!("{table}:\n  first:\n    top_k: 1\n  GLM-5.2:\n    {key}: x\n");
                let error = parse_error("config.yaml", &yaml);
                assert!(
                    error.starts_with(&format!(
                        "{table}: profile `GLM-5.2`: unknown key `{key}`: did you mean `{field}`?"
                    )),
                    "{error}"
                );
                let toml =
                    format!("[{table}.first]\ntop_k = 1\n[{table}.\"GLM-5.2\"]\n{key} = \"x\"\n");
                let error = parse_error("config.toml", &toml);
                assert!(
                    error.contains(&format!(
                        "profile `GLM-5.2`: unknown key `{key}`: did you mean `{field}`?"
                    )),
                    "{error}"
                );
            }
        }

        let error = serde_json::from_value::<PersistedModelProfile>(json!({"extend": ["base"]}))
            .expect_err("misspelled field")
            .to_string();
        assert!(
            error.starts_with("model profile: unknown key `extend`: did you mean `extends`?"),
            "{error}"
        );
    }

    #[test]
    fn profile_keys_far_from_every_typed_field_remain_chat_kwargs() {
        let kwargs = json!({
            "temperature": 0.2,
            "top_p": 0.9,
            "top_k": 20,
            "min_p": 0.1,
            "n": 1,
            "seed": 7,
            "stop": ["</s>"],
            "user": "u",
            "store": false,
            "model": "m",
            "tools": [],
            "max_tokens": 64,
            "reasoning": {"effort": "high"},
            "reasoning_format": "auto",
            "separate_reasoning": true,
            "stream_reasoning": true,
            "parallel_tool_calls": true,
            "chat_template_kwargs": {"enable_thinking": true},
            "provider": {"order": ["z-ai"]},
            "extra_body": {}
        });
        let profile: PersistedModelProfile =
            serde_json::from_value(kwargs.clone()).expect("shorthand kwargs");
        assert_eq!(JsonValue::Object(profile.upstream_chat_kwargs), kwargs);

        // The explicit wrapper holds any name, including a near-miss.
        let wrapped: PersistedModelProfile = serde_json::from_value(json!({
            "roles": {"user": {}},
            "upstream_chat_kwargs": {"role": "kept", "extend": 1}
        }))
        .expect("wrapped kwargs");
        assert!(wrapped.roles.is_some());
        assert_eq!(
            JsonValue::Object(wrapped.upstream_chat_kwargs),
            json!({"role": "kept", "extend": 1})
        );
    }

    #[test]
    fn the_glm52_reference_profile_loads() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("profiles/glm52.yaml");
        let persisted = load_persisted_config(&path).expect("profiles/glm52.yaml parses");
        let config = Config::from_persisted(&persisted).expect("profiles/glm52.yaml resolves");
        let profile = &config.model_profiles["GLM-5.2"];
        assert!(profile.roles.is_some());
        assert!(profile.capabilities.is_some());
        assert!(profile.reasoning_effort.is_some());
        assert_eq!(
            JsonValue::Object(profile.upstream_chat_kwargs.clone()),
            json!({
                "chat_template_kwargs": {"enable_thinking": true, "clear_thinking": false},
                "parallel_tool_calls": true
            })
        );
    }

    /// `PersistedConfig::default()` with the overrides of the given environment.
    fn overridden(environment: &[(&str, &str)]) -> Result<PersistedConfig, String> {
        let mut config = PersistedConfig::default();
        super::apply_overrides(&mut config, &|name| {
            environment
                .iter()
                .find(|(variable, _)| *variable == name)
                .map(|(_, value)| value.to_string())
        })?;
        Ok(config)
    }

    #[test]
    fn a_malformed_override_is_an_error_naming_the_variable() {
        for (name, value, expected) in [
            (
                "LLMCONDUIT_UPSTREAM_PROBE_INTERVAL_SECS",
                "soon",
                "a non-negative integer",
            ),
            (
                "LLMCONDUIT_BRAVE_MAX_RESULTS",
                "-1",
                "a non-negative integer",
            ),
            (
                "LLMCONDUIT_REQUEST_TIMEOUT_SECS",
                "60s",
                "a non-negative integer",
            ),
            (
                "LLMCONDUIT_CONNECT_TIMEOUT_SECS",
                "1.5",
                "a non-negative integer",
            ),
            (
                "LLMCONDUIT_MAX_WEB_SEARCH_ROUNDS",
                "many",
                "a non-negative integer",
            ),
            ("LLMCONDUIT_FLATTEN_CONTENT", "yes", "true or false"),
            (
                "LLMCONDUIT_DEBUG_LOG_MAX_AGE_HOURS",
                "1d",
                "a non-negative integer",
            ),
            (
                "LLMCONDUIT_MIN_COMPLETION_TOKENS",
                "0",
                "an integer of at least 1",
            ),
            (
                "LLMCONDUIT_MAX_SSE_FRAME_BYTES",
                "8MiB",
                "an integer of at least 1",
            ),
            (
                "LLMCONDUIT_MAX_REQUEST_BODY_BYTES",
                "0",
                "an integer of at least 1",
            ),
        ] {
            assert_eq!(
                overridden(&[(name, value)]).expect_err(name),
                format!("invalid {name}: expected {expected}, got {value:?}")
            );
        }
        assert_eq!(
            overridden(&[(
                "LLMCONDUIT_UPSTREAM_CHAT_KWARGS_JSON",
                "\"kwargs-sentinel\""
            )])
            .expect_err("kwargs must be an object"),
            "invalid LLMCONDUIT_UPSTREAM_CHAT_KWARGS_JSON: expected a JSON object"
        );
    }

    #[test]
    fn well_formed_overrides_apply_and_blank_ones_leave_the_setting() {
        let config = overridden(&[
            ("LLMCONDUIT_BRAVE_MAX_RESULTS", " 9 "),
            ("LLMCONDUIT_FLATTEN_CONTENT", "false"),
            ("LLMCONDUIT_DEBUG_LOG_MAX_AGE_HOURS", "48"),
            ("LLMCONDUIT_MIN_COMPLETION_TOKENS", "256"),
            ("LLMCONDUIT_UPSTREAM_CHAT_KWARGS_JSON", "{\"top_k\": 3}"),
            ("LLMCONDUIT_REQUEST_TIMEOUT_SECS", ""),
            ("LLMCONDUIT_MAX_SSE_FRAME_BYTES", "  "),
            ("LLMCONDUIT_UPSTREAM_MODEL", " "),
        ])
        .expect("overrides");
        let default = PersistedConfig::default();
        assert_eq!(
            config,
            PersistedConfig {
                brave_max_results: 9,
                flatten_content: false,
                debug_log_max_age_hours: Some(48),
                min_completion_tokens: 256,
                upstream_chat_kwargs: JsonMap::from_iter([("top_k".to_string(), json!(3))]),
                ..default
            }
        );
    }
}
