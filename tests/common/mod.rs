//! Fixtures shared by the integration tests: upstream and search doubles,
//! chunk builders, gateway and request constructors, and stream collectors.
//!
//! Every file under `tests/` is compiled as its own crate and uses a subset of
//! these helpers, so unused items are expected here.
#![allow(dead_code, unused_imports)]

mod chunks;
mod sse;
mod upstream;

pub use chunks::*;
pub use sse::*;
pub use upstream::*;

use llmconduit::config::Config;
use llmconduit::config::PersistedConfig;
use llmconduit::engine::Gateway;
use llmconduit::models::responses::ContentItem;
use llmconduit::models::responses::ReasoningRequest;
use llmconduit::models::responses::ResponseItem;
use llmconduit::models::responses::ResponsesRequest;
use llmconduit::monitor::DebugRequestStatus;
use llmconduit::monitor::DebugWsMessage;
use llmconduit::monitor::MonitorHub;
use llmconduit::raw::RawOutput;
use llmconduit::upstream::BackendFinalizationPolicies;
use llmconduit::upstream::UpstreamClient;
use serde_json::Map as JsonMap;
use serde_json::json;
use std::collections::BTreeMap;
use std::io;
use std::sync::Arc;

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

pub fn test_gateway(upstream: MockUpstream, search: MockSearch) -> Arc<Gateway> {
    test_gateway_with_config(upstream, search, test_config())
}

pub fn test_gateway_with_raw_output(
    upstream: MockUpstream,
    search: MockSearch,
    raw_output: RawOutput,
) -> Arc<Gateway> {
    test_gateway_with_config_and_raw_output(upstream, search, test_config(), Some(raw_output))
}

pub fn test_gateway_with_config(
    upstream: MockUpstream,
    search: MockSearch,
    config: Config,
) -> Arc<Gateway> {
    test_gateway_with_config_and_raw_output(upstream, search, config, None)
}

pub fn test_gateway_with_config_and_raw_output(
    upstream: MockUpstream,
    search: MockSearch,
    config: Config,
    raw_output: Option<RawOutput>,
) -> Arc<Gateway> {
    upstream.set_finalization_policies(BackendFinalizationPolicies::from_config(&config));
    Arc::new(Gateway::new(
        config,
        Arc::new(upstream),
        Arc::new(search),
        MonitorHub::new(128),
        raw_output,
    ))
}

/// A gateway over any upstream client, with the default test configuration.
pub fn test_gateway_with_upstream_client(upstream: Arc<dyn UpstreamClient>) -> Arc<Gateway> {
    Arc::new(Gateway::new(
        test_config(),
        upstream,
        Arc::new(MockSearch::default()),
        MonitorHub::new(128),
        None,
    ))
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
