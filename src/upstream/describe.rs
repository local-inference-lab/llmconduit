//! Descriptions of the configured upstreams for `GET /debug/upstreams`: what
//! each one is, how it relates to the others, and its current health and
//! model list. Everything is read from in-memory state; no API key is
//! included.

use super::FailoverUpstreamClient;
use super::ReqwestUpstreamClient;
use super::RoutingUpstreamClient;
use super::extract_supported_model_catalog;
use crate::config::NativeApi;
use serde::Serialize;
use std::time::Duration;

/// The part an upstream plays in dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum UpstreamRole {
    /// Selected by model resolution: the top-level upstream or an `upstreams`
    /// entry.
    Primary,
    /// Tried after the primary of its chain fails before the first chunk.
    Fallback,
    /// The target of a `model_routes` entry.
    Route,
}

/// One model an upstream lists.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct UpstreamModel {
    pub id: String,
    /// Context window in tokens, when the upstream reports one.
    pub context_limit: Option<i64>,
}

/// One upstream endpoint as dispatch sees it.
#[derive(Debug, Clone, Serialize)]
pub struct UpstreamDescription {
    pub name: String,
    /// Base URL without credentials.
    pub base_url: String,
    pub role: UpstreamRole,
    /// Found by mDNS discovery instead of being listed in the configuration.
    pub discovered: bool,
    /// For a fallback, the primary of its chain.
    pub fallback_of: Option<String>,
    /// For a primary, the fallbacks of its chain in attempt order.
    pub fallbacks: Vec<String>,
    pub load_balance_group: Option<String>,
    /// For a route target, the request-model names or globs routed to it.
    pub routes: Vec<String>,
    /// Model id every request to this upstream is sent with, when pinned.
    pub upstream_model: Option<String>,
    /// Client protocols the upstream serves itself.
    pub native_apis: Vec<&'static str>,
    pub reachable: bool,
    /// How long the endpoint has been unreachable without interruption.
    pub unreachable_for_ms: Option<u64>,
    /// Time since the most recent probe finished. `None` before the first.
    pub last_probe_age_ms: Option<u64>,
    /// Why the most recent probe or dial failed.
    pub last_error: Option<String>,
    /// Tried last in its chain or group after consecutive failures.
    pub backing_off: bool,
    /// Requests reserved on this upstream by its load-balance group. `None`
    /// outside a group, where nothing is counted.
    pub outstanding: Option<usize>,
    /// The upstream's model list is part of the routing catalog.
    pub in_catalog: bool,
    /// The last good model list.
    pub models: Vec<UpstreamModel>,
}

fn millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

fn native_api_name(api: NativeApi) -> &'static str {
    match api {
        NativeApi::Chat => "chat",
        NativeApi::Responses => "responses",
        NativeApi::Messages => "messages",
    }
}

impl ReqwestUpstreamClient {
    /// This endpoint in `role`, with the fields only a chain or the routing
    /// layer knows left empty.
    pub(super) fn describe(&self, role: UpstreamRole) -> UpstreamDescription {
        let snapshot = self.health.snapshot();
        UpstreamDescription {
            name: self.name.clone(),
            base_url: self.health.label().to_string(),
            role,
            discovered: false,
            fallback_of: None,
            fallbacks: Vec::new(),
            load_balance_group: None,
            routes: Vec::new(),
            upstream_model: None,
            native_apis: self
                .native_apis
                .iter()
                .copied()
                .map(native_api_name)
                .collect(),
            reachable: snapshot.reachable,
            unreachable_for_ms: self.health.unreachable_for().map(millis),
            last_probe_age_ms: snapshot.last_probe.map(|at| millis(at.elapsed())),
            last_error: snapshot.last_error,
            backing_off: false,
            outstanding: None,
            in_catalog: true,
            models: snapshot
                .models
                .map(|models| {
                    extract_supported_model_catalog(&models.body)
                        .into_iter()
                        .map(|entry| UpstreamModel {
                            id: entry.id,
                            context_limit: entry.context_limit,
                        })
                        .collect()
                })
                .unwrap_or_default(),
        }
    }
}

impl FailoverUpstreamClient {
    /// The chain's providers in configured order: the first in `first_role`,
    /// the rest as its fallbacks.
    pub(super) fn describe_chain(&self, first_role: UpstreamRole) -> Vec<UpstreamDescription> {
        let primary_name = self.providers.first().map(|provider| provider.name.clone());
        self.providers
            .iter()
            .enumerate()
            .map(|(index, provider)| {
                let role = if index == 0 {
                    first_role
                } else {
                    UpstreamRole::Fallback
                };
                let mut description = provider.client.describe(role);
                description.name = provider.name.clone();
                description.upstream_model = provider.upstream_model.clone();
                description.backing_off = self.members[index].is_backing_off();
                if index == 0 {
                    description.fallbacks = self.providers[1..]
                        .iter()
                        .map(|fallback| fallback.name.clone())
                        .collect();
                } else {
                    description.fallback_of = primary_name.clone();
                }
                description
            })
            .collect()
    }
}

impl RoutingUpstreamClient {
    /// Every catalog provider with its fallback chain, then every route
    /// target.
    pub(super) fn describe_routing(&self) -> Vec<UpstreamDescription> {
        let mut descriptions = Vec::new();
        for (index, provider) in self.providers.iter().enumerate() {
            let in_catalog = provider.catalog_models().is_some();
            for (position, mut description) in provider
                .client
                .describe_chain(UpstreamRole::Primary)
                .into_iter()
                .enumerate()
            {
                if position == 0 {
                    description
                        .load_balance_group
                        .clone_from(&provider.load_balance_group);
                    description.outstanding = provider
                        .load_balance_group
                        .is_some()
                        .then(|| self.balance.outstanding(index));
                    description.in_catalog = in_catalog;
                } else {
                    // Only a primary's model list enters the catalog.
                    description.in_catalog = false;
                }
                descriptions.push(description);
            }
        }
        for (index, provider) in self.route_providers.iter().enumerate() {
            let routes: Vec<&super::ModelRouteSpec> = self
                .routes
                .iter()
                .filter(|route| route.route_provider_index == index)
                .collect();
            for mut description in provider.client.describe_chain(UpstreamRole::Route) {
                description.routes = routes.iter().map(|route| route.name.clone()).collect();
                description.upstream_model =
                    routes.iter().find_map(|route| route.upstream_model.clone());
                description.in_catalog = false;
                descriptions.push(description);
            }
        }
        descriptions
    }
}
