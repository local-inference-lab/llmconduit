pub mod adapters;
pub mod cli;
pub mod config;
pub mod debug_ui;
pub mod discovery;
pub mod engine;
pub mod error;
pub mod http;
pub mod log_rotation;
pub mod models;
pub mod monitor;
pub mod native;
pub(crate) mod proxy_headers;
pub mod raw;
pub(crate) mod redaction;
pub mod reload;
pub mod request_log;
pub mod search;
pub(crate) mod sse_guard;
/// Crate-internal, test-only peak-allocation probe (the crate's single
/// `#[global_allocator]`), used by the `sse_guard` reject-path heap-bound tests.
#[cfg(test)]
pub(crate) mod test_alloc_probe;
pub(crate) mod tool_delta_gate;
pub mod upstream;

/// Build provenance, embedded at compile time by `build.rs`: git short commit,
/// working-tree dirty flag, and UTC build timestamp. Surfaced in `--version`
/// (see [`VERSION`]) and the startup log so a running process is traceable to
/// the exact source commit it was built from.
pub const GIT_HASH: &str = env!("LLMCONDUIT_GIT_HASH");
/// `"true"` if the working tree had uncommitted changes at build time.
pub const GIT_DIRTY: &str = env!("LLMCONDUIT_GIT_DIRTY");
/// UTC build timestamp (`YYYY-MM-DDTHH:MM:SSZ`), or `unknown`.
pub const BUILD_TIME: &str = env!("LLMCONDUIT_BUILD_TIME");
/// `--version` string: `"<semver> (<short-hash>, <build-time>)"`.
pub const VERSION: &str = concat!(
    env!("CARGO_PKG_VERSION"),
    " (",
    env!("LLMCONDUIT_GIT_HASH"),
    ", ",
    env!("LLMCONDUIT_BUILD_TIME"),
    ")"
);

use crate::config::Config;
use crate::engine::Gateway;
use crate::http::RouterOptions;
use crate::http::build_router;
use crate::monitor::MonitorHub;
use crate::raw::RawOutput;
use crate::search::BraveSearchClient;
use crate::upstream::FailoverUpstreamClient;
use crate::upstream::FailoverUpstreamProvider;
use crate::upstream::HealthRegistry;
use crate::upstream::ModelRouteSpec;
use crate::upstream::ReqwestUpstreamClient;
use crate::upstream::RouteUpstreamProvider;
use crate::upstream::RoutingUpstreamClient;
use crate::upstream::RoutingUpstreamProvider;
use std::sync::Arc;
use std::time::Duration;

pub async fn build_app(config: Config) -> axum::Router {
    build_app_with_gateway(config).await.0
}

pub async fn build_app_with_options(config: Config, options: AppOptions) -> axum::Router {
    build_app_with_gateway_and_options(config, None, options)
        .await
        .0
}

pub async fn build_app_with_gateway(config: Config) -> (axum::Router, Arc<Gateway>) {
    build_app_with_gateway_and_raw_output(config, None).await
}

pub async fn build_app_with_gateway_and_raw_output(
    config: Config,
    raw_output: Option<RawOutput>,
) -> (axum::Router, Arc<Gateway>) {
    build_app_with_gateway_and_options(config, raw_output, AppOptions::default()).await
}

/// Build the router and gateway for `config` and probe every upstream endpoint
/// once, so the model catalog and endpoint reachability are known when this
/// returns. No periodic probing is started: the health state then changes only
/// through requests and [`Gateway::probe_upstreams`]. [`reload::ReloadableApp`]
/// is the entry point that keeps probing in the background.
pub async fn build_app_with_gateway_and_options(
    config: Config,
    raw_output: Option<RawOutput>,
    options: AppOptions,
) -> (axum::Router, Arc<Gateway>) {
    let (app, gateway) = build_app_generation(config, raw_output, options, None);
    gateway.probe_upstreams().await;
    (app, gateway)
}

/// Build one configuration generation without any network IO. Endpoints that
/// `previous` also dispatches to keep their health state; all others start
/// unprobed.
pub(crate) fn build_app_generation(
    config: Config,
    raw_output: Option<RawOutput>,
    options: AppOptions,
    previous: Option<&Gateway>,
) -> (axum::Router, Arc<Gateway>) {
    let http_client = reqwest::Client::builder()
        .tcp_nodelay(true)
        .connect_timeout(Duration::from_secs(config.connect_timeout_secs))
        .build()
        .expect("reqwest client");
    let monitor = if let Some(previous) = previous {
        previous.monitor_hub()
    } else if options.with_debug_ui {
        MonitorHub::new(crate::monitor::RETAINED_REQUEST_LIMIT)
    } else {
        MonitorHub::disabled()
    };
    // Routing mode is engaged by explicit `upstreams` or ad-hoc `model_routes`;
    // routes alone are enough to switch the gateway into the routing
    // client so route-name/glob matching applies. Without `upstreams` the
    // top-level upstream is the routing client's one catalog provider.
    let routing_mode = !config.upstreams.is_empty() || !config.model_routes.is_empty();
    // Per-backend-model finalization policies (effort map, `template_family`
    // override, `upstream_chat_kwargs`), shared (cheap clone) across all leaf
    // clients so each resolves against the final provider model. Built once
    // from config; the leaf (`finalize_request_for_backend`) looks up the policy
    // for the model it actually POSTs to. Copy the scalar config knobs out so
    // the builder closure doesn't borrow `config` (moved into the Gateway below).
    let finalization_policies = crate::upstream::BackendFinalizationPolicies::from_config(&config);
    let flatten_content = config.flatten_content;
    let min_completion_tokens = config.min_completion_tokens;
    let max_sse_frame_bytes = config.max_sse_frame_bytes;
    let upstream_health = Arc::new(HealthRegistry::default());
    let previous_health = previous.map(Gateway::upstream_health);
    let probe_timeout = Duration::from_secs(config.connect_timeout_secs)
        + crate::upstream::PROBE_RESPONSE_ALLOWANCE;
    let make_upstream_client =
        |base_url: url::Url, api_key: Option<String>, log_path: Option<std::path::PathBuf>| {
            let endpoint_health =
                upstream_health.endpoint(previous_health, &base_url, api_key.as_deref());
            ReqwestUpstreamClient::with_options(
                http_client.clone(),
                base_url,
                api_key,
                log_path,
                flatten_content,
                min_completion_tokens,
                max_sse_frame_bytes,
            )
            .with_finalization_policies(finalization_policies.clone())
            // Every leaf reports the requests it sends to the debug-UI hub, which
            // is disabled when the debug UI is off.
            .with_monitor(monitor.clone())
            .with_endpoint_health(endpoint_health, probe_timeout)
        };
    let make_fallback_provider = |fallback: &crate::config::FallbackUpstreamConfig| {
        FailoverUpstreamProvider::new(
            fallback.name.clone(),
            make_upstream_client(
                fallback.upstream_base_url.clone(),
                fallback.upstream_api_key.clone(),
                fallback.upstream_request_log_path.clone(),
            )
            .with_native_apis(fallback.native_apis.clone()),
            fallback.upstream_model.clone(),
            fallback.exposed_model.clone(),
            fallback.upstream_chat_kwargs.clone(),
        )
    };
    let make_top_level_client = || {
        make_upstream_client(
            config.upstream_base_url.clone(),
            config.upstream_api_key.clone(),
            config.upstream_request_log_path.clone(),
        )
        .with_native_apis(config.native_apis.clone())
    };
    let upstream: Arc<dyn crate::upstream::UpstreamClient> = if routing_mode {
        let mut providers: Vec<RoutingUpstreamProvider> = config
            .upstreams
            .iter()
            .map(|provider| {
                let primary_client = make_upstream_client(
                    provider.upstream_base_url.clone(),
                    provider.upstream_api_key.clone(),
                    provider.upstream_request_log_path.clone(),
                )
                .with_native_apis(provider.native_apis.clone());
                let fallback_providers = provider
                    .fallback_upstreams
                    .iter()
                    .filter(|_| !config.strict_routing)
                    .map(&make_fallback_provider)
                    .collect();
                RoutingUpstreamProvider::new(
                    provider.name.clone(),
                    primary_client,
                    provider.upstream_model.clone(),
                    provider.upstream_chat_kwargs.clone(),
                    fallback_providers,
                )
                .with_load_balance_group(provider.load_balance_group.clone())
                // A discovered server's advertisement can outlive the server,
                // so its upstream leaves the catalog while it stays unreachable.
                .with_unreachable_catalog_limit(
                    config
                        .discovery
                        .discovered
                        .contains(&provider.name)
                        .then_some(crate::discovery::UNREACHABLE_CATALOG_LIMIT),
                )
            })
            .collect();
        if config.serves_top_level_upstream() {
            // Model routes alone engaged routing mode. The top-level upstream
            // serves every model no route matches, with the global fallbacks
            // behind it, under the provider name it has outside routing mode.
            providers.push(RoutingUpstreamProvider::new(
                "primary",
                make_top_level_client(),
                None,
                serde_json::Map::new(),
                config
                    .fallback_upstreams
                    .iter()
                    .filter(|_| !config.strict_routing)
                    .map(&make_fallback_provider)
                    .collect(),
            ));
        }
        // Build a synthetic provider + spec per ad-hoc route. Each route is
        // a single-upstream client keyed by request-model name/glob; the glob
        // matcher was compiled at config time. A route's upstream is sent the
        // route's own key and never the top-level `upstream_api_key`.
        let mut route_providers = Vec::with_capacity(config.model_routes.len());
        let mut route_specs = Vec::with_capacity(config.model_routes.len());
        for (index, route) in config.model_routes.iter().enumerate() {
            let client = make_upstream_client(
                route.upstream_base_url.clone(),
                route.api_key.clone(),
                config.upstream_request_log_path.clone(),
            )
            .with_native_apis(route.native_apis.clone());
            route_providers.push(RouteUpstreamProvider::new(
                format!("route-{}", route.name),
                client,
            ));
            route_specs.push(ModelRouteSpec::new(
                route.name.clone(),
                route.glob.clone(),
                index,
                route.upstream_model.clone(),
            ));
        }
        Arc::new(
            RoutingUpstreamClient::with_routes(providers, route_providers, route_specs)
                .with_strict_routing(config.strict_routing)
                .with_monitor(monitor.clone()),
        )
    } else {
        let primary_upstream = make_top_level_client();
        if config.strict_routing || config.fallback_upstreams.is_empty() {
            // The bare leaf is the engine's upstream directly, with no routing or
            // failover layer to name the serving provider, so mark this leaf to
            // record the provider label `"primary"`.
            Arc::new(primary_upstream.into_bare_primary())
        } else {
            let mut providers = vec![FailoverUpstreamProvider::new(
                "primary",
                primary_upstream,
                None,
                None,
                serde_json::Map::new(),
            )];
            providers.extend(
                config
                    .fallback_upstreams
                    .iter()
                    .map(&make_fallback_provider),
            );
            Arc::new(FailoverUpstreamClient::new(providers))
        }
    };
    let search = Arc::new(BraveSearchClient::new(http_client, config.clone()));

    let gateway = Gateway::new(config, upstream, search, monitor, raw_output)
        .with_upstream_health(Arc::clone(&upstream_health));
    let gateway = Arc::new(match previous {
        Some(previous) => gateway.with_runtime_state_from(previous),
        None => gateway,
    });
    let app = build_router(Arc::clone(&gateway), options.into());
    (app, gateway)
}

pub fn build_app_from_gateway(gateway: Arc<Gateway>) -> axum::Router {
    build_app_from_gateway_with_options(gateway, AppOptions::default())
}

pub fn build_app_from_gateway_with_options(
    gateway: Arc<Gateway>,
    options: AppOptions,
) -> axum::Router {
    build_router(gateway, options.into())
}

#[derive(Debug, Clone, Copy, Default)]
pub struct AppOptions {
    pub with_debug_ui: bool,
}

impl From<AppOptions> for RouterOptions {
    fn from(options: AppOptions) -> Self {
        Self {
            with_debug_ui: options.with_debug_ui,
        }
    }
}
