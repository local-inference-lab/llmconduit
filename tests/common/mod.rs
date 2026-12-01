//! Fixtures shared by the integration tests: upstream and search doubles,
//! chunk builders, gateway and request constructors, and stream collectors.
//!
//! Every file under `tests/` is compiled as its own crate and uses a subset of
//! these helpers, so unused items are expected here.
#![allow(dead_code, unused_imports)]

mod chunks;
mod http;
mod sse;
mod upstream;
mod ws;

pub use chunks::*;
pub use http::*;
pub use sse::*;
pub use upstream::*;
pub use ws::*;

use llmconduit::config::Config;
use llmconduit::config::FallbackUpstreamConfig;
use llmconduit::config::PersistedConfig;
use llmconduit::config::UpstreamConfig;
use llmconduit::engine::Gateway;
use llmconduit::models::responses::ContentItem;
use llmconduit::models::responses::ReasoningRequest;
use llmconduit::models::responses::ResponseItem;
use llmconduit::models::responses::ResponsesRequest;
use llmconduit::models::responses::ToolSpec;
use llmconduit::monitor::DebugRequestStatus;
use llmconduit::monitor::DebugWsMessage;
use llmconduit::monitor::MonitorHub;
use llmconduit::raw::RawOutput;
use llmconduit::search::SearchClient;
use llmconduit::upstream::BackendFinalizationPolicies;
use llmconduit::upstream::UpstreamClient;
use serde_json::Map as JsonMap;
use serde_json::json;
use std::collections::BTreeMap;
use std::io;
use std::sync::Arc;
use url::Url;

pub const TEST_IMAGE_DATA_URL: &str =
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAAAAAA=";

/// A single-upstream configuration with a search backend configured.
pub fn test_config() -> Config {
    Config {
        native_apis: Vec::new(),
        discovery: Default::default(),
        bind_addr: "127.0.0.1:0".parse().expect("socket addr"),
        upstream_base_url: "http://127.0.0.1:8000/v1".parse().expect("url"),
        upstream_api_key: None,
        upstream_model: None,
        system_prompt_prefix: None,
        upstream_request_log_path: None,
        upstream_chat_kwargs: JsonMap::new(),
        upstreams: Vec::new(),
        fallback_upstreams: Vec::new(),
        strict_routing: false,
        upstream_probe_interval_secs: 5,
        model_profiles: BTreeMap::new(),
        model_routes: Vec::new(),
        template_family: None,
        brave_base_url: "https://example.com/".parse().expect("url"),
        brave_api_key: Some("test-key".to_string()),
        brave_max_results: 5,
        request_timeout: std::time::Duration::from_secs(30),
        connect_timeout_secs: 10,
        max_web_search_rounds: 5,
        flatten_content: true,
        debug_log_max_age_hours: None,
        min_completion_tokens: 4096,
        max_sse_frame_bytes: 8 * 1024 * 1024,
        max_request_body_bytes: 10 * 1024 * 1024,
    }
}

/// Resolve a `Config` from inline YAML the way a config file is resolved.
pub fn config_from_yaml(yaml: &str) -> Config {
    let persisted: PersistedConfig = serde_yaml::from_str(yaml).expect("yaml config");
    Config::from_persisted(&persisted).expect("resolve config")
}

/// The `/v1/` base URL of the server at `server_uri`.
pub fn v1_url(server_uri: &str) -> Url {
    format!("{server_uri}/v1/").parse().expect("url")
}

/// An `upstreams` entry with no model override, kwargs or fallbacks.
pub fn upstream_config(name: &str, upstream_base_url: Url) -> UpstreamConfig {
    UpstreamConfig {
        name: name.to_string(),
        load_balance_group: None,
        upstream_base_url,
        upstream_api_key: None,
        upstream_model: None,
        upstream_chat_kwargs: JsonMap::new(),
        upstream_request_log_path: None,
        native_apis: Vec::new(),
        fallback_upstreams: Vec::new(),
    }
}

/// A `fallback_upstreams` entry with no model override, alias or kwargs.
pub fn fallback_upstream_config(name: &str, upstream_base_url: Url) -> FallbackUpstreamConfig {
    FallbackUpstreamConfig {
        name: name.to_string(),
        upstream_base_url,
        upstream_api_key: None,
        upstream_model: None,
        exposed_model: None,
        upstream_chat_kwargs: JsonMap::new(),
        upstream_request_log_path: None,
        native_apis: Vec::new(),
    }
}

/// Builds a [`Gateway`] over test doubles. Unset parts default to
/// [`test_config`], a fresh [`MockSearch`], a recording debug hub and no raw
/// output.
pub struct GatewayBuilder {
    config: Config,
    search: Arc<dyn SearchClient>,
    monitor: MonitorHub,
    raw_output: Option<RawOutput>,
}

/// Start building a gateway.
pub fn gateway() -> GatewayBuilder {
    GatewayBuilder {
        config: test_config(),
        search: Arc::new(MockSearch::default()),
        monitor: MonitorHub::new(128),
        raw_output: None,
    }
}

impl GatewayBuilder {
    pub fn config(mut self, config: Config) -> Self {
        self.config = config;
        self
    }

    pub fn search(mut self, search: impl SearchClient + 'static) -> Self {
        self.search = Arc::new(search);
        self
    }

    /// Replace the debug hub, for example with `MonitorHub::disabled()`.
    pub fn monitor(mut self, monitor: MonitorHub) -> Self {
        self.monitor = monitor;
        self
    }

    /// Mirror every streamed delta to `raw_output`.
    pub fn raw_output(mut self, raw_output: RawOutput) -> Self {
        self.raw_output = Some(raw_output);
        self
    }

    /// A gateway over `upstream`, which records requests as finalized for
    /// this builder's configuration.
    pub fn build(self, upstream: MockUpstream) -> Arc<Gateway> {
        upstream.set_finalization_policies(BackendFinalizationPolicies::from_config(&self.config));
        self.build_with_client(Arc::new(upstream))
    }

    /// A gateway over any upstream client.
    pub fn build_with_client(self, upstream: Arc<dyn UpstreamClient>) -> Arc<Gateway> {
        Arc::new(Gateway::new(
            self.config,
            upstream,
            self.search,
            self.monitor,
            self.raw_output,
        ))
    }
}

/// A gateway over `upstream` and `search` with the default test configuration.
pub fn test_gateway(upstream: MockUpstream, search: MockSearch) -> Arc<Gateway> {
    gateway().search(search).build(upstream)
}

/// A gateway over `upstream` and `search` with `config`.
pub fn test_gateway_with_config(
    upstream: MockUpstream,
    search: MockSearch,
    config: Config,
) -> Arc<Gateway> {
    gateway().config(config).search(search).build(upstream)
}

/// A streaming Responses request for `glm-5.1` with medium reasoning effort
/// and no tools.
pub fn base_request(input: Vec<ResponseItem>) -> ResponsesRequest {
    ResponsesRequest {
        model: "glm-5.1".to_string(),
        instructions: String::new(),
        input,
        tools: Vec::new(),
        tool_choice: json!("auto"),
        parallel_tool_calls: Some(true),
        reasoning: Some(ReasoningRequest {
            effort: Some("medium".to_string()),
            summary: None,
        }),
        thinking: None,
        store: false,
        stream: true,
        include: Vec::new(),
        service_tier: None,
        prompt_cache_key: None,
        text: None,
        client_metadata: None,
        previous_response_id: None,
        temperature: None,
        top_p: None,
        max_output_tokens: None,
        frequency_penalty: None,
        presence_penalty: None,
        truncation: None,
        metadata: None,
        stop: None,
        extra_body: Default::default(),
    }
}

pub fn user_message(text: &str) -> ResponseItem {
    ResponseItem::Message {
        id: None,
        role: "user".to_string(),
        content: vec![ContentItem::InputText {
            text: text.to_string(),
        }],
        phase: None,
    }
}

/// The hosted `web_search` tool of a Responses request.
pub fn hosted_web_search_tool() -> ToolSpec {
    ToolSpec::WebSearch {
        external_web_access: Some(true),
        filters: None,
        user_location: None,
        search_context_size: None,
        search_content_types: None,
    }
}

/// A user message with one text part and one `input_image` part.
pub fn user_message_with_image(text: &str, data_url: &str) -> ResponseItem {
    ResponseItem::Message {
        id: None,
        role: "user".to_string(),
        content: vec![
            ContentItem::InputText {
                text: text.to_string(),
            },
            ContentItem::InputImage {
                image_url: Some(data_url.to_string()),
                file_id: None,
                detail: None,
            },
        ],
        phase: None,
    }
}

/// A writer that appends to a shared buffer, for capturing `RawOutput`.
pub struct SharedBuffer(pub Arc<std::sync::Mutex<Vec<u8>>>);

impl io::Write for SharedBuffer {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0
            .lock()
            .map_err(|_| io::Error::other("buffer lock poisoned"))?
            .extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// The latest usage the debug hub holds, as
/// `(prompt, completion, total, cached, reasoning)`.
pub fn debug_usage(gateway: &Gateway) -> Option<(i64, i64, i64, i64, i64)> {
    gateway
        .debug_snapshot()
        .messages
        .into_iter()
        .filter_map(|message| match message {
            DebugWsMessage::Usage {
                prompt,
                completion,
                total,
                cached,
                reasoning,
                ..
            } => Some((prompt, completion, total, cached, reasoning)),
            _ => None,
        })
        .next_back()
}

/// Wait until the debug hub's request has left `Running` and return its
/// terminal status and error. The turn reports its end from a spawned task, so
/// the status is polled. Panics when no terminal status appears.
pub async fn debug_terminal(gateway: &Gateway) -> (DebugRequestStatus, Option<String>) {
    for _ in 0..1000 {
        let terminal = gateway
            .debug_snapshot()
            .messages
            .into_iter()
            .find_map(|message| match message {
                DebugWsMessage::RequestStatus { status, error, .. }
                    if status != DebugRequestStatus::Running =>
                {
                    Some((status, error))
                }
                _ => None,
            });
        if let Some(terminal) = terminal {
            return terminal;
        }
        tokio::task::yield_now().await;
    }
    panic!("the debug hub never recorded a terminal status");
}
