use crate::config::NativeApi;
use crate::config::merge_json_maps;
use crate::error::AppError;
use crate::error::AppResult;
use crate::error::UpstreamFailure;
use crate::models::chat::ChatCompletionChunk;
use crate::models::chat::ChatCompletionRequest;
use crate::monitor::DebugUpstream;
use crate::monitor::MonitorEventKind;
use crate::monitor::MonitorHub;
use crate::monitor::UpstreamOutcome;
use crate::native::NativeRequest;
use crate::native::Shaping;
use crate::native::sse::SseEventReader;
use crate::native::sse::first_event_failure;
use crate::native::sse::is_plain_event_stream;
use crate::proxy_headers::header_name_eq;
use crate::proxy_headers::is_hop_by_hop_header;
use crate::sse_guard::bounded_sse_byte_stream;
use crate::sse_guard::default_max_sse_frame_bytes;
use async_trait::async_trait;
use axum::body::Bytes;
use eventsource_stream::Eventsource;
use futures::Stream;
use futures::StreamExt;
use http::HeaderMap;
use http::HeaderName;
use regex::Regex;
use reqwest::RequestBuilder;
use reqwest::StatusCode;
use serde_json::Map as JsonMap;
use serde_json::Value;
use std::collections::HashMap;
use std::collections::HashSet;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::LazyLock;
use std::sync::Mutex;
use std::time::Duration;
use url::Url;

mod balance;
mod describe;
mod health;
use balance::{LoadBalancer, Reservation};
pub use describe::UpstreamDescription;
pub use describe::UpstreamModel;
pub use describe::UpstreamRole;
pub use health::EndpointHealth;
pub use health::EndpointProber;
pub use health::EndpointSnapshot;
pub(crate) use health::HealthRegistry;
use health::MemberHealth;
pub use health::ModelList;
pub(crate) use health::PROBE_RESPONSE_ALLOWANCE;
#[cfg(test)]
pub(crate) use health::ProbeOutcome;
pub(crate) use health::ProberTasks;
pub(crate) use health::probe_unprobed;
pub(crate) use health::spawn_probers;

pub type UpstreamStream =
    Pin<Box<dyn Stream<Item = Result<ChatCompletionChunk, AppError>> + Send + 'static>>;

/// One entry of the upstream `/v1/models` catalog: the model id plus its
/// context-window length (`None` when the upstream reports no positive context
/// length for it). Ids and context limits are derived from a single
/// `/v1/models` snapshot so they always describe the same provider and state:
/// a separate context-limit fetch could pair one provider's ids with another's
/// limits under failover.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpstreamModelEntry {
    pub id: String,
    pub context_limit: Option<i64>,
}

/// One pre-first-chunk serving backend: the context-window length the upstream
/// reports for the model it would serve, for pre-flight budgeting.
/// `context_limit: None` ⇒ the upstream did not report a window for this model
/// (budgeting no-ops for it).
#[derive(Debug, Clone)]
pub struct BackendCandidate {
    pub context_limit: Option<i64>,
}

/// Typed backend-candidate plan: the routing/failover layer's answer to "which
/// backends could serve this request pre-first-chunk, and what context window
/// does each report?" Pre-flight budgeting consumes the candidate context
/// limits (the conservative minimum — the strictest window across the failover
/// chain — so a failover to a smaller model cannot overflow; unknown ⇒ no-op)
/// instead of budgeting against the pre-routing `resolved_model`.
///
/// Empty `candidates` means the candidate set is unknown; context budgeting
/// then no-ops.
#[derive(Debug, Clone)]
pub struct BackendCandidatePlan {
    pub candidates: Vec<BackendCandidate>,
}

/// A request path the gateway can forward to an upstream without converting
/// the body.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProxySurface {
    /// `/v1/completions`.
    Completions,
    /// `/v1/chat/completions`.
    Chat,
    /// `/v1/messages`.
    Messages,
    /// `/v1/messages/count_tokens`.
    MessagesCountTokens,
    /// `/v1/responses`.
    Responses,
}

impl ProxySurface {
    /// The surface's path below an upstream base URL.
    fn path(self) -> &'static str {
        match self {
            Self::Completions => "completions",
            Self::Chat => "chat/completions",
            Self::Messages => "messages",
            Self::MessagesCountTokens => "messages/count_tokens",
            Self::Responses => "responses",
        }
    }

    /// The `native_apis` entry an upstream lists when it serves this surface.
    /// The legacy completions route has none: it is forwarded to whichever
    /// upstream the model resolves to.
    pub fn native_api(self) -> Option<NativeApi> {
        match self {
            Self::Completions => None,
            Self::Chat => Some(NativeApi::Chat),
            Self::Messages | Self::MessagesCountTokens => Some(NativeApi::Messages),
            Self::Responses => Some(NativeApi::Responses),
        }
    }
}

/// The body of a forwarded request.
#[derive(Debug, Clone)]
pub enum ProxyPayload {
    /// Sent as received. Only `model` is rewritten, and only when the provider
    /// is addressed by a different model id than the body names.
    Raw(Bytes),
    /// A parsed body that the provider's leaf client patches for the model it
    /// sends the request with.
    Native(Arc<NativeRequest>),
}

/// What the layers above a leaf client would do with a failed attempt. It only
/// labels the outcome the leaf reports to the debug-UI hub; dispatch never
/// reads it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RetryHint {
    /// A later provider of the fallback chain would be tried.
    chain: bool,
    /// Another member of the load-balance group would be tried after a
    /// failure a sibling may not share.
    sibling: bool,
}

impl RetryHint {
    /// Whether another upstream is tried after an attempt fails with `error`.
    fn applies_to(self, error: &AppError) -> bool {
        match error.upstream_failure_kind() {
            Some(UpstreamFailure::ContextOverflow) => false,
            Some(failure) => self.chain || (self.sibling && failure.retries_group_sibling()),
            None => self.chain,
        }
    }
}

/// One request to forward to the same surface of an upstream.
#[derive(Debug, Clone)]
pub struct ProxyRequest {
    pub surface: ProxySurface,
    /// The client's request headers. Hop-by-hop headers and client credentials
    /// are not forwarded.
    pub headers: HeaderMap,
    pub payload: ProxyPayload,
    /// The model the upstream is selected for. The routing and failover layers
    /// replace it with the id the selected provider is addressed by.
    pub model: String,
    /// The client asked for a streamed response, so response headers are
    /// expected promptly and their wait is bounded by `request_timeout`.
    pub stream: bool,
    /// Bounds the wait for the headers of a streamed response, the wait for
    /// the first event of a held stream, and each gap between chunks.
    pub request_timeout: Duration,
    /// Keys the debug-UI events for the forwarded body and its outcome. Without
    /// one no event is emitted.
    pub response_id: Option<String>,
    /// Another upstream would be tried if this attempt's event stream opened
    /// with an error. Only then is the stream held until its first event has
    /// arrived, so that an error event can still fail the attempt over. The
    /// caller of [`UpstreamClient::proxy`] passes `false`; the failover and
    /// routing layers set it for each attempt. With `false`, as for a
    /// standalone upstream and for the last candidate of a chain, the response
    /// is returned as soon as the upstream sends its headers and every body
    /// byte, comment lines included, is relayed as it arrives.
    pub further_candidate: bool,
    /// Set by the failover and routing layers for each attempt. The caller of
    /// [`UpstreamClient::proxy`] passes the default.
    pub retry: RetryHint,
}

/// Body bytes of a forwarded response in arrival order. An error item ends the
/// stream.
pub type ProxyBody = Pin<Box<dyn Stream<Item = Result<Bytes, AppError>> + Send + 'static>>;

/// An upstream's response to a forwarded request, relayed to the client as it
/// is: status, headers and body bytes.
pub struct ProxyResponse {
    pub status: StatusCode,
    pub headers: HeaderMap,
    pub body: ProxyBody,
    /// How the attempt failed when this response is not the upstream serving
    /// the request: a non-2xx status, or a stream that opens with an error
    /// event. Such a response reaches the client only when no other candidate
    /// upstream is left to try.
    failure: Option<UpstreamFailure>,
    /// The body is an event stream whose first event has not been read: it was
    /// not held, so whether it opens with an error is only known while it is
    /// relayed.
    first_event_unread: bool,
}

impl std::fmt::Debug for ProxyResponse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProxyResponse")
            .field("status", &self.status)
            .field("failure", &self.failure)
            .finish_non_exhaustive()
    }
}

impl ProxyResponse {
    /// The error recorded against the provider for a response that is a failed
    /// attempt.
    fn failure_error(&self, surface: ProxySurface) -> Option<AppError> {
        let failure = self.failure?;
        let message = match failure {
            UpstreamFailure::Status(status) => {
                format!("upstream {} failed with {status}", surface.path())
            }
            _ => format!("upstream {} stream opened with an error", surface.path()),
        };
        Some(AppError::upstream_failure(message, failure))
    }
}

#[async_trait]
pub trait UpstreamClient: Send + Sync {
    async fn stream_chat_completion(
        &self,
        request: &BackendChatRequest,
    ) -> AppResult<UpstreamStream>;
    async fn stream_chat_completion_with_timeout(
        &self,
        request: &BackendChatRequest,
        request_timeout: Duration,
    ) -> AppResult<UpstreamStream> {
        let stream = self.stream_chat_completion(request).await?;
        Ok(timeout_upstream_stream(stream, request_timeout))
    }
    /// The model list this client serves. The network-backed clients answer
    /// from their endpoints' last probed `/v1/models` lists without network IO.
    async fn list_models(&self) -> AppResult<reqwest::Response>;
    /// Forward `request` to the same surface of the upstream its model
    /// resolves to and return that upstream's response. Model resolution,
    /// load-balance reservation, fallback chains and health rules are those of
    /// chat dispatch. An `Err` means no upstream produced a response to relay.
    async fn proxy(&self, _request: ProxyRequest) -> AppResult<ProxyResponse> {
        Err(AppError::internal("upstream proxy is not implemented"))
    }
    /// Whether every upstream that may receive a request for `model` lists
    /// `surface` in its `native_apis`: the selected upstream with its fallback
    /// chain, every member of its load-balance group, or the route target.
    fn serves_natively(&self, _model: &str, _surface: ProxySurface) -> bool {
        false
    }
    /// Count the tokens for a fully lowered backend request. Routing and
    /// failover implementations rewrite the model through the same candidate
    /// path as generation before the leaf calls the optional `/tokenize` API.
    ///
    /// `Ok(None)` means the upstream has no `/tokenize` API: it answered the
    /// call with 404 or 405, now or on an earlier request to the same endpoint.
    /// Any other failure of the call is an `Err` for this request only.
    async fn count_tokens(&self, _request: &BackendChatRequest) -> AppResult<Option<u64>> {
        Ok(None)
    }
    /// The upstream model catalog (ids + per-model context length) from a single
    /// `/v1/models` snapshot. The default impl reads `list_models()` once and
    /// parses both the id list and the context-window length per entry, so model
    /// routing/normalization and pre-flight context budgeting always read a
    /// consistent provider state. Clients whose `list_models()` is unavailable
    /// surface the error; entries without a positive context length carry
    /// `context_limit: None` (budgeting no-ops for them).
    async fn supported_model_catalog(&self) -> AppResult<Vec<UpstreamModelEntry>> {
        let response = self.list_models().await?;
        collect_supported_model_catalog(response).await
    }

    /// Typed backend-candidate plan for `requested_model` — the routing/failover
    /// layer's candidate set (per-candidate context limit) for pre-flight
    /// budgeting.
    ///
    /// Default impl: a single-provider passthrough has exactly one candidate
    /// with no known context limit (budgeting no-ops). Routing/failover clients
    /// override to fold in the failover chain + per-provider context limits.
    async fn backend_candidate_plan(&self, _requested_model: &str) -> BackendCandidatePlan {
        BackendCandidatePlan {
            candidates: vec![BackendCandidate {
                context_limit: None,
            }],
        }
    }

    /// One prober per leaf client this client dispatches through. Clients with
    /// no network endpoint of their own return none.
    fn endpoint_probers(&self) -> Vec<EndpointProber> {
        Vec::new()
    }

    /// Every network upstream this client dispatches to, with its current
    /// health and model list, for `GET /debug/upstreams`. Reads in-memory
    /// state only.
    fn describe_upstreams(&self) -> Vec<UpstreamDescription> {
        Vec::new()
    }

    /// Probe every distinct endpoint once and wait for the results, so the
    /// model lists and reachability this client reads describe the endpoints as
    /// they are when the call returns.
    async fn probe_endpoints(&self) {
        health::probe_all(self.endpoint_probers()).await;
    }
}

/// The 502 for a request that is not attempted because the endpoint of the
/// only upstream that could serve it is unreachable.
fn unreachable_error(provider: &str) -> AppError {
    AppError::upstream_failure(
        format!("upstream {provider:?} is unreachable"),
        UpstreamFailure::Unreachable,
    )
}

#[derive(Debug, Clone)]
pub struct ReqwestUpstreamClient {
    client: reqwest::Client,
    /// The configured name of the upstream this client dispatches to, used in
    /// client-visible error messages in place of the endpoint URL.
    name: String,
    base_url: Url,
    api_key: Option<String>,
    request_logger: Option<UpstreamRequestLogger>,
    flatten_content: bool,
    /// Floor for the shrink-and-retry completion budget on a context-window
    /// overflow. A retry never reduces `max_completion_tokens` below this.
    min_completion_tokens: i64,
    /// Per-frame byte ceiling for the upstream SSE read path (a DoS guard).
    /// Bounds bytes accumulated between event boundaries so a hostile/buggy
    /// upstream cannot grow the parser buffer without bound; an oversized or
    /// unterminated frame is rejected as an `AppError`.
    max_sse_frame_bytes: usize,
    /// Per-backend-model finalization policies (effort map, `template_family`
    /// override, `upstream_chat_kwargs`), keyed by resolved model id. Applied at
    /// this leaf because it is the single point that sees the final provider
    /// model after routing/failover/exposed-alias remap. Shared (cheap clone)
    /// across all providers; empty when no profile defines any.
    finalization_policies: BackendFinalizationPolicies,
    /// `true` only when this leaf is the engine's upstream directly, with no
    /// routing or failover wrapper to name the serving provider. The leaf then
    /// records the provider label `"primary"` on the request's
    /// [`ServingProvider`]. A leaf nested inside a failover or routing client
    /// leaves this `false`: it dispatches before the wrapper knows which
    /// provider served, and the first label recorded wins.
    tag_primary_provider: bool,
    /// Debug-UI hub that receives one `UpstreamRequest` event per request this
    /// client puts on the wire, followed by an `UpstreamOutcome` for it.
    monitor: MonitorHub,
    /// Reachability and last good model list of this client's endpoint, shared
    /// with every other leaf that dispatches to the same endpoint.
    health: Arc<EndpointHealth>,
    /// Bound on one `/v1/models` probe of this endpoint.
    probe_timeout: Duration,
    /// Client protocols this endpoint serves itself.
    native_apis: Vec<NativeApi>,
}

#[derive(Debug, Clone)]
pub struct FailoverUpstreamProvider {
    name: String,
    client: ReqwestUpstreamClient,
    upstream_model: Option<String>,
    exposed_model: Option<String>,
    upstream_chat_kwargs: JsonMap<String, Value>,
}

impl FailoverUpstreamProvider {
    pub fn new(
        name: impl Into<String>,
        client: ReqwestUpstreamClient,
        upstream_model: Option<String>,
        exposed_model: Option<String>,
        upstream_chat_kwargs: JsonMap<String, Value>,
    ) -> Self {
        let name = name.into();
        Self {
            client: client.named(&name),
            name,
            upstream_model,
            exposed_model,
            upstream_chat_kwargs,
        }
    }
}

/// An ordered fallback chain: the first provider is the primary and the rest
/// are tried in order when an attempt fails before the first chunk.
///
/// A chain with exactly one provider that is not a load-balance-group member is
/// a standalone upstream. Nothing is recorded against a standalone upstream
/// for the responses it gives; while its endpoint is unreachable its requests
/// fail without a dial attempt. Providers of a longer chain, and the primary
/// of a load-balanced chain, are members: an unreachable member is skipped and
/// one that keeps failing is tried last, unless every candidate is marked, in
/// which case all are tried in configured order.
#[derive(Debug, Clone)]
pub struct FailoverUpstreamClient {
    providers: Vec<FailoverUpstreamProvider>,
    /// Consecutive-failure backoff per provider, parallel to `providers`.
    members: Vec<Arc<MemberHealth>>,
    /// The primary is one member of a load-balance group.
    load_balanced: bool,
}

/// What one provider's primary endpoint contributes to the routing catalog:
/// its model-list revision and its last good model list.
type ProviderModels = (u64, Option<Arc<ModelList>>);

#[derive(Debug, Clone)]
pub struct RoutingUpstreamProvider {
    name: String,
    load_balance_group: Option<String>,
    primary_client: ReqwestUpstreamClient,
    primary_upstream_model: Option<String>,
    fallback_exposed_models: Vec<RoutingFallbackExposedModel>,
    client: FailoverUpstreamClient,
    /// How long the primary endpoint may stay unreachable before this provider
    /// is left out of the model catalog. `None` keeps the last good model list
    /// in the catalog for as long as the endpoint is unreachable.
    unreachable_catalog_limit: Option<Duration>,
}

impl RoutingUpstreamProvider {
    pub fn new(
        name: impl Into<String>,
        primary_client: ReqwestUpstreamClient,
        primary_upstream_model: Option<String>,
        primary_upstream_chat_kwargs: JsonMap<String, Value>,
        fallback_providers: Vec<FailoverUpstreamProvider>,
    ) -> Self {
        let name = name.into();
        let primary_client = primary_client.named(&name);
        let mut providers = vec![FailoverUpstreamProvider::new(
            name.clone(),
            primary_client.clone(),
            primary_upstream_model.clone(),
            None,
            primary_upstream_chat_kwargs,
        )];
        let fallback_exposed_models = fallback_providers
            .iter()
            .enumerate()
            .filter_map(|(index, provider)| {
                provider
                    .exposed_model
                    .clone()
                    .map(|model_id| RoutingFallbackExposedModel {
                        model_id,
                        failover_provider_index: index + 1,
                    })
            })
            .collect();
        providers.extend(fallback_providers);
        Self {
            name,
            primary_client,
            primary_upstream_model,
            fallback_exposed_models,
            client: FailoverUpstreamClient::new(providers),
            load_balance_group: None,
            unreachable_catalog_limit: None,
        }
    }

    pub fn with_load_balance_group(mut self, group: Option<String>) -> Self {
        self.client.load_balanced = group.is_some();
        self.load_balance_group = group;
        self
    }

    /// Leave this provider out of the model catalog, and so out of routing,
    /// once its primary endpoint has been unreachable for `limit`. The provider
    /// returns with the first HTTP response from the endpoint.
    pub fn with_unreachable_catalog_limit(mut self, limit: Option<Duration>) -> Self {
        self.unreachable_catalog_limit = limit;
        self
    }

    /// The model-list revision and last good model list this provider
    /// contributes to the catalog, or `None` while the provider is left out.
    fn catalog_models(&self) -> Option<ProviderModels> {
        let health = &self.primary_client.health;
        let left_out = self.unreachable_catalog_limit.is_some_and(|limit| {
            health
                .unreachable_for()
                .is_some_and(|unreachable| unreachable >= limit)
        });
        (!left_out).then(|| health.models_with_revision())
    }
}

/// A synthetic upstream backing one or more ad-hoc model routes. Unlike a
/// catalog provider, a route provider is matched by request-model *name* (in
/// `ModelRouteSpec`), never enumerated into the `/v1/models` union, so routes
/// stay invisible to the model listing.
#[derive(Debug, Clone)]
pub struct RouteUpstreamProvider {
    name: String,
    client: FailoverUpstreamClient,
}

impl RouteUpstreamProvider {
    pub fn new(name: impl Into<String>, client: ReqwestUpstreamClient) -> Self {
        let name = name.into();
        Self {
            name: name.clone(),
            client: FailoverUpstreamClient::new(vec![FailoverUpstreamProvider::new(
                name,
                client,
                None,
                None,
                JsonMap::new(),
            )]),
        }
    }
}

/// A compiled ad-hoc model route: a request-model name/glob that maps to a
/// `RouteUpstreamProvider` and an optional upstream-model rewrite.
#[derive(Debug, Clone)]
pub struct ModelRouteSpec {
    /// Request-model name this route matches (literal or glob source).
    name: String,
    /// Compiled glob matcher (case-insensitive). `None` for a literal name,
    /// which is compared with `eq_ignore_ascii_case`.
    glob: Option<Regex>,
    /// Index into `RoutingUpstreamClient::route_providers`.
    route_provider_index: usize,
    /// Upstream model to send. `None` passes the request model through.
    upstream_model: Option<String>,
}

impl ModelRouteSpec {
    /// Build a route spec. `glob` is the pre-compiled matcher (from
    /// `config::ModelRoute`); `route_provider_index` indexes the matching
    /// `RouteUpstreamProvider`.
    pub fn new(
        name: impl Into<String>,
        glob: Option<Regex>,
        route_provider_index: usize,
        upstream_model: Option<String>,
    ) -> Self {
        Self {
            name: name.into(),
            glob,
            route_provider_index,
            upstream_model,
        }
    }
}

#[derive(Debug, Clone)]
pub struct RoutingUpstreamClient {
    providers: Vec<RoutingUpstreamProvider>,
    balance: LoadBalancer,
    strict_routing: bool,
    /// Synthetic providers backing ad-hoc model routes, indexed by
    /// `ModelRouteSpec::route_provider_index`. Kept separate from catalog
    /// `providers` so routes never enter the `/v1/models` union.
    route_providers: Vec<RouteUpstreamProvider>,
    routes: Vec<ModelRouteSpec>,
    /// The catalog assembled from the providers' last good model lists, reused
    /// until one of those lists changes.
    catalog: Arc<Mutex<Option<CachedRoutingModelCatalog>>>,
    /// Debug-UI hub. When it is enabled, each attempt is told whether a group
    /// sibling is left to try, so the leaf can report it.
    monitor: MonitorHub,
}

#[derive(Debug, Clone)]
struct CachedRoutingModelCatalog {
    /// Model-list revision of each provider's primary endpoint the catalog was
    /// assembled from, parallel to `RoutingUpstreamClient::providers`. `None`
    /// for a provider that was left out.
    revisions: Vec<Option<u64>>,
    catalog: Arc<RoutingModelCatalog>,
}

#[derive(Debug, Clone, Default)]
struct RoutingModelCatalog {
    strict_routing: bool,
    provider_catalogs: Vec<RoutingProviderModelCatalog>,
    union_entries: Vec<Value>,
    union_ids: Vec<String>,
    /// Context-window length keyed by union model id, parsed from the same
    /// first-seen `/v1/models` entry that populated `union_entries`/`union_ids`.
    /// `supported_model_catalog` reads it directly so the union catalog is parsed
    /// once at assembly rather than reparsed from `union_entries` per call.
    union_context_limit_by_id: HashMap<String, i64>,
    ids_by_key: HashMap<String, Vec<RoutingModelCandidate>>,
    /// Ad-hoc routes, cloned from the client on each assembly. Matched
    /// purely by request-model name, independent of the catalog, so routes still
    /// resolve when no upstream model list is available.
    routes: Vec<ModelRouteSpec>,
}

#[derive(Debug, Clone, Default)]
struct RoutingProviderModelCatalog {
    candidates: Vec<RoutingModelCandidate>,
    /// Per-model context-window length for this provider's catalog, keyed by
    /// model id (parsed from the same `/v1/models` snapshot as `candidates`).
    /// Pre-flight budgeting reads this via `backend_candidate_plan` so it
    /// budgets against the per-provider window, not the pre-routing union
    /// default.
    context_limit_by_id: HashMap<String, i64>,
}

#[derive(Debug, Clone)]
struct RoutingModelCandidate {
    provider_index: usize,
    model_id: String,
    target: RoutingModelTarget,
}

/// Outcome of resolving a request model: either a catalog candidate (served by a
/// `RoutingUpstreamProvider`) or an ad-hoc route candidate (served by a
/// `RouteUpstreamProvider`). Routes slot strictly between an exact catalog id
/// and the canonical-key/default fallbacks, so an exact model id always beats
/// a glob route.
#[derive(Debug, Clone)]
enum RoutingResolution {
    Catalog(RoutingModelCandidate),
    Route {
        route_provider_index: usize,
        model_id: String,
    },
}

#[derive(Debug, Clone)]
enum RoutingModelTarget {
    Primary,
    Fallback { failover_provider_index: usize },
}

/// Which `RoutingModelCatalog::resolve` rule matched a request model. Carried
/// out to the dispatch site purely for diagnostics: a `Default` match means the
/// requested model was not served by any upstream and we fell back to the first
/// catalog model — worth a WARN so an operator notices a model-name mismatch
/// (e.g. the loaded vLLM model differs from what clients request). The rest are
/// expected and log at INFO or below.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MatchKind {
    /// Rule 1: exact catalog model id.
    ExactId,
    /// Rules 2-3: ad-hoc route name or glob.
    Route,
    /// Rule 4: unique canonical-key catalog match (case/punctuation normalized).
    CanonicalKey,
    /// Rule 5: no match; fell back to the first catalog model.
    Default,
}

#[derive(Debug, Clone)]
struct RoutingFallbackExposedModel {
    model_id: String,
    failover_provider_index: usize,
}

/// Cheap case-insensitive scan for a potential image-URI marker (`data:` /
/// `http`) in serialized request bytes, so the log fast-path only pays the
/// redaction round-trip when an image URL might be present.
fn bytes_contain_image_uri(bytes: &[u8]) -> bool {
    bytes.windows(5).any(|w| w.eq_ignore_ascii_case(b"data:"))
        || bytes.windows(4).any(|w| w.eq_ignore_ascii_case(b"http"))
}

#[derive(Debug, Clone)]
struct UpstreamRequestLogger {
    path: PathBuf,
    write_lock: Arc<Mutex<()>>,
}

impl UpstreamRequestLogger {
    fn new(path: PathBuf) -> Self {
        Self {
            path,
            write_lock: Arc::new(Mutex::new(())),
        }
    }

    async fn log<T: serde::Serialize>(&self, request: &T) -> std::io::Result<()> {
        // The JSONL request log is written to disk and would otherwise
        // serialize raw `data:` image bytes / signed `image_url`s for image
        // requests, which are forwarded to the upstream as sent. The common
        // no-image request serializes directly; only when the serialized bytes
        // contain an image-URI marker is a cloned JSON value redacted through
        // the shared redactor, so the on-disk log never carries request image
        // content.
        let mut payload = serde_json::to_vec(request).map_err(std::io::Error::other)?;
        if bytes_contain_image_uri(&payload) {
            let mut value = serde_json::to_value(request).map_err(std::io::Error::other)?;
            crate::redaction::redact_image_uris_in_value(&mut value);
            payload = serde_json::to_vec(&value).map_err(std::io::Error::other)?;
        }
        payload.push(b'\n');
        let path = self.path.clone();
        let write_lock = self.write_lock.clone();
        tokio::task::spawn_blocking(move || {
            let _guard = write_lock.lock().map_err(|err| {
                std::io::Error::other(format!("request log lock poisoned: {err}"))
            })?;
            let mut file = OpenOptions::new().create(true).append(true).open(&path)?;
            file.write_all(&payload)
        })
        .await
        .map_err(|err| std::io::Error::other(format!("spawn_blocking failed: {err}")))?
    }
}

impl ReqwestUpstreamClient {
    pub fn new(
        client: reqwest::Client,
        base_url: Url,
        api_key: Option<String>,
        request_log_path: Option<PathBuf>,
        flatten_content: bool,
        min_completion_tokens: i64,
    ) -> Self {
        Self::with_options(
            client,
            base_url,
            api_key,
            request_log_path,
            flatten_content,
            min_completion_tokens,
            default_max_sse_frame_bytes(),
        )
    }

    /// Construct with an explicit upstream SSE per-frame cap. The simpler
    /// `new` delegates here with the default ceiling; callers that need to
    /// thread a configured/lowered cap (e.g. the DI root or a test) use this.
    #[allow(clippy::too_many_arguments)]
    pub fn with_options(
        client: reqwest::Client,
        base_url: Url,
        api_key: Option<String>,
        request_log_path: Option<PathBuf>,
        flatten_content: bool,
        min_completion_tokens: i64,
        max_sse_frame_bytes: usize,
    ) -> Self {
        let health = Arc::new(EndpointHealth::new(&base_url));
        Self {
            client,
            name: "primary".to_string(),
            base_url,
            api_key,
            request_logger: request_log_path.map(UpstreamRequestLogger::new),
            flatten_content,
            min_completion_tokens: min_completion_tokens.max(1),
            max_sse_frame_bytes: max_sse_frame_bytes.max(1024),
            finalization_policies: BackendFinalizationPolicies::default(),
            tag_primary_provider: false,
            monitor: MonitorHub::disabled(),
            health,
            probe_timeout: health::DEFAULT_PROBE_TIMEOUT,
            native_apis: Vec::new(),
        }
    }

    /// Set the configured upstream name used in client-visible error messages.
    /// A client built without one is named `primary`.
    fn named(mut self, name: &str) -> Self {
        self.name = name.to_string();
        self
    }

    /// Declare the client protocols this endpoint serves itself. Requests on a
    /// listed protocol may be forwarded to it without conversion.
    pub fn with_native_apis(mut self, native_apis: Vec<NativeApi>) -> Self {
        self.native_apis = native_apis;
        self
    }

    /// Share `health` as this client's endpoint state and bound each probe of
    /// the endpoint by `probe_timeout`. Without this call the client owns
    /// private state for its endpoint.
    pub(crate) fn with_endpoint_health(
        mut self,
        health: Arc<EndpointHealth>,
        probe_timeout: Duration,
    ) -> Self {
        self.health = health;
        self.probe_timeout = probe_timeout;
        self
    }

    /// Current health of this client's endpoint.
    pub fn endpoint_snapshot(&self) -> EndpointSnapshot {
        self.health.snapshot()
    }

    fn prober(&self) -> AppResult<EndpointProber> {
        Ok(EndpointProber::new(
            self.client.clone(),
            self.endpoint_url("models")?,
            self.api_key.clone(),
            self.probe_timeout,
            Arc::clone(&self.health),
        ))
    }

    /// The error for a request this client refuses to dial. Only the engine's
    /// direct upstream refuses: a leaf inside a chain is ordered by the chain.
    fn refuse_unreachable(&self) -> AppResult<()> {
        if self.tag_primary_provider && !self.health.is_reachable() {
            return Err(unreachable_error("primary"));
        }
        Ok(())
    }

    /// Classify a request that got no HTTP response. A failed dial marks the
    /// endpoint unreachable. The logged message carries the transport error
    /// with the endpoint URL; the client message names the upstream instead.
    fn send_failure(&self, what: &str, err: reqwest::Error) -> AppError {
        let message = format!("upstream {what} request failed: {err}");
        let name = &self.name;
        let (cause, failure) = if err.is_connect() {
            self.health.mark_unreachable(&message);
            (
                format!("could not connect to upstream {name:?}"),
                UpstreamFailure::Unreachable,
            )
        } else if err.is_timeout() {
            (
                format!("upstream {name:?} timed out"),
                UpstreamFailure::Transport,
            )
        } else {
            (
                format!("connection to upstream {name:?} failed"),
                UpstreamFailure::Transport,
            )
        };
        AppError::upstream_failure(message, failure)
            .with_client_message(format!("upstream {what} request failed: {cause}"))
    }

    /// The last probed model list, or the reason none is available.
    fn model_list(&self) -> AppResult<Arc<ModelList>> {
        self.health.models().ok_or_else(|| {
            self.refuse_unreachable()
                .err()
                .unwrap_or_else(|| AppError::upstream("upstream model catalog is unavailable"))
        })
    }

    /// Attach the per-backend-model finalization policies (effort map,
    /// `template_family` override, `upstream_chat_kwargs`; built once from
    /// config).
    pub(crate) fn with_finalization_policies(
        mut self,
        policies: BackendFinalizationPolicies,
    ) -> Self {
        self.finalization_policies = policies;
        self
    }

    /// Attach the debug-UI hub. Every chat POST and every forwarded request
    /// this client sends that carries a response id is reported to it as an
    /// `UpstreamRequest` event followed by an `UpstreamOutcome`. The default
    /// hub is disabled.
    pub(crate) fn with_monitor(mut self, monitor: MonitorHub) -> Self {
        self.monitor = monitor;
        self
    }

    /// Mark this leaf as the engine's direct upstream, with no routing or
    /// failover wrapper to name the serving provider. The leaf then records the
    /// provider label `"primary"` for each request it dispatches.
    pub(crate) fn into_bare_primary(mut self) -> Self {
        self.tag_primary_provider = true;
        self
    }

    /// This endpoint as the target of a request sent with `model`.
    fn debug_target(&self, model: &str) -> DebugUpstream {
        DebugUpstream {
            name: self.name.clone(),
            base_url: self.health.label().to_string(),
            model: model.to_string(),
        }
    }

    /// The start time of an attempt whose outcome is reported to the debug-UI
    /// hub. `None` when the hub is disabled.
    fn attempt_clock(&self) -> Option<std::time::Instant> {
        self.monitor.is_enabled().then(std::time::Instant::now)
    }

    /// Report that an on-wire request was answered with `status` after
    /// `elapsed`. Nothing is reported without a response id or a clock.
    fn report_answer(
        &self,
        response_id: Option<&str>,
        elapsed: Option<Duration>,
        status: StatusCode,
    ) {
        let (Some(response_id), Some(elapsed)) = (response_id, elapsed) else {
            return;
        };
        self.monitor.emit_with(response_id, || {
            MonitorEventKind::UpstreamOutcome(UpstreamOutcome {
                upstream: self.name.clone(),
                status: Some(status.as_u16()),
                elapsed_ms: duration_ms(elapsed),
                failure: None,
                message: None,
                will_retry: false,
            })
        });
    }

    /// Report that an on-wire request failed with `error` after `elapsed`.
    /// `status` is the status of the response when one arrived; a status
    /// failure carries its own. Nothing is reported without a response id or
    /// a clock.
    fn report_failure(
        &self,
        response_id: Option<&str>,
        elapsed: Option<Duration>,
        status: Option<StatusCode>,
        error: &AppError,
        will_retry: bool,
    ) {
        let (Some(response_id), Some(elapsed)) = (response_id, elapsed) else {
            return;
        };
        self.monitor.emit_with(response_id, || {
            let failure = error.upstream_failure_kind();
            let status = match failure {
                Some(UpstreamFailure::Status(status)) => Some(status),
                _ => status,
            };
            MonitorEventKind::UpstreamOutcome(UpstreamOutcome {
                upstream: self.name.clone(),
                status: status.map(|status| status.as_u16()),
                elapsed_ms: duration_ms(elapsed),
                failure: Some(failure.map_or("error", UpstreamFailure::label)),
                message: Some(error.to_string()),
                will_retry,
            })
        });
    }

    fn with_auth(&self, request: RequestBuilder) -> RequestBuilder {
        match &self.api_key {
            Some(api_key) => request.bearer_auth(api_key),
            None => request,
        }
    }

    fn endpoint_url(&self, path: &str) -> AppResult<Url> {
        let mut url = self.base_url.clone();
        if !url.path().ends_with('/') {
            let new_path = format!("{}/", url.path());
            url.set_path(&new_path);
        }
        url.join(path)
            .map_err(|err| AppError::internal(format!("invalid upstream URL: {err}")))
    }

    /// vLLM/SGLang expose `/tokenize` at the server root rather than below
    /// their OpenAI-compatible `/v1` prefix.
    fn tokenize_url(&self) -> Url {
        let mut segments: Vec<String> = self
            .base_url
            .path_segments()
            .map(|parts| {
                parts
                    .filter(|segment| !segment.is_empty())
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        if segments.last().map(String::as_str) == Some("v1") {
            segments.pop();
        }
        segments.push("tokenize".to_string());
        let mut url = self.base_url.clone();
        url.set_path(&format!("/{}", segments.join("/")));
        url
    }

    /// POST one chat request. `header_timeout` bounds the wait for response
    /// headers. Any HTTP response marks the endpoint reachable.
    async fn send_chat_request(
        &self,
        url: &Url,
        request: &ChatCompletionRequest,
        header_timeout: Option<Duration>,
    ) -> AppResult<reqwest::Response> {
        let send = self
            .with_auth(self.client.post(url.clone()))
            .json(request)
            .send();
        let result = match header_timeout {
            Some(header_timeout) => {
                tokio::time::timeout(header_timeout, send)
                    .await
                    .map_err(|_| {
                        AppError::upstream_failure(
                            "upstream chat request timed out waiting for response headers",
                            UpstreamFailure::HeaderTimeout,
                        )
                    })?
            }
            None => send.await,
        };
        match result {
            Ok(response) => {
                self.health.mark_reachable();
                Ok(response)
            }
            Err(err) => Err(self.send_failure("chat", err)),
        }
    }

    /// Append `request` to the JSONL request log (when configured), report it to
    /// the debug-UI hub, then POST it. Every upstream chat POST goes through
    /// here, so the log and the debug UI both record the original request and
    /// the context-overflow shrink-and-retry. A log-write failure is logged and
    /// the POST proceeds (logging is observability, not a hard dependency of
    /// serving the request).
    ///
    /// `request` is the body `send_chat_request` serializes onto the wire:
    /// finalized for the backend, sanitized, and shrunk on the retry call.
    /// `response_id` keys the debug-UI event; without one no event is emitted.
    async fn logged_send_chat_request(
        &self,
        url: &Url,
        request: &ChatCompletionRequest,
        response_id: Option<&str>,
        header_timeout: Option<Duration>,
    ) -> AppResult<reqwest::Response> {
        if let Some(ref logger) = self.request_logger
            && let Err(err) = logger.log(request).await
        {
            tracing::warn!(
                path = %logger.path.display(),
                error = %err,
                "failed to append upstream request log"
            );
        }
        if let Some(response_id) = response_id {
            self.monitor.emit_with(response_id, || {
                crate::monitor::upstream_request_event(request, self.debug_target(&request.model))
            });
        }
        self.send_chat_request(url, request, header_timeout).await
    }

    /// The leaf's chat-completions dispatch: POST the finalized + sanitized
    /// `request`, with the context-overflow shrink-and-retry. `response_id` keys
    /// the debug-UI events: the request emitted by `logged_send_chat_request`
    /// and the outcome of each POST, which `retry` labels. `header_timeout`
    /// bounds the wait for response headers of each POST.
    async fn dispatch_chat_stream(
        &self,
        url: &Url,
        request: ChatCompletionRequest,
        response_id: Option<&str>,
        header_timeout: Option<Duration>,
        retry: RetryHint,
    ) -> AppResult<UpstreamStream> {
        // First attempt. On a non-2xx whose body indicates a context/completion
        // token-limit overflow, shrink `max_completion_tokens` and retry once.
        // This happens before any SSE chunk is parsed/yielded downstream, so it
        // can never duplicate already-streamed tokens, and it stays inside the
        // leaf client so the failover/routing layers never see a context-limit
        // error as a provider failure (it is a same-provider shrink-and-retry).
        let started = self.attempt_clock();
        let elapsed = || started.map(|started| started.elapsed());
        let response = match self
            .logged_send_chat_request(url, &request, response_id, header_timeout)
            .await
        {
            Ok(response) => response,
            Err(err) => {
                self.report_failure(response_id, elapsed(), None, &err, retry.applies_to(&err));
                return Err(err);
            }
        };
        let status = response.status();
        if status.is_success() {
            self.report_answer(response_id, elapsed(), status);
            return stream_success_response(response, self.max_sse_frame_bytes).await;
        }
        let headers_elapsed = elapsed();

        let body = response.text().await.unwrap_or_default();
        let status_failure = |status: StatusCode, body: &str| {
            AppError::upstream_failure(
                format!(
                    "upstream chat failed with {status}: {}",
                    redact_and_truncate_error_body(body, 500)
                ),
                UpstreamFailure::Status(status),
            )
        };
        if let Some(retry_plan) = classify_context_overflow(
            &body,
            self.min_completion_tokens,
            Some(estimate_leaf_input_tokens(&request)),
        ) {
            if headers_elapsed.is_some() {
                // The same upstream is asked again with a reduced budget.
                self.report_failure(
                    response_id,
                    headers_elapsed,
                    None,
                    &status_failure(status, &body),
                    true,
                );
            }
            let mut retried = request.clone();
            retried.max_output_tokens = Some(retry_plan.max_completion_tokens);
            // The reduced budget lives on the typed `max_output_tokens` field
            // (serialized as `max_tokens`). Any max-token alias that flowed into
            // `extra_body` (`max_tokens`, `max_completion_tokens`,
            // `max_output_tokens`) would serialize alongside and let the upstream
            // honor the stale oversized value, defeating the retry. Mirror the
            // engine's "explicit field removes conflicting default keys" rule and
            // strip them so only the reduced typed field applies.
            remove_max_token_aliases(&mut retried.extra_body);
            tracing::warn!(
                reason = retry_plan.reason,
                ctx_limit = retry_plan.ctx_limit,
                input_tokens = retry_plan.input_tokens.unwrap_or(0),
                input_is_lower_bound = retry_plan.input_tokens_is_lower_bound,
                new_max_completion_tokens = retry_plan.max_completion_tokens,
                "upstream context-window overflow; retrying once with reduced completion budget"
            );
            // The retry is the body that goes on the wire on the shrink path, so
            // the debug-UI event carries the shrunk request.
            let started = self.attempt_clock();
            let elapsed = || started.map(|started| started.elapsed());
            let retry_response = match self
                .logged_send_chat_request(url, &retried, response_id, header_timeout)
                .await
            {
                Ok(response) => response,
                Err(err) => {
                    self.report_failure(response_id, elapsed(), None, &err, retry.applies_to(&err));
                    return Err(err);
                }
            };
            let retry_status = retry_response.status();
            if retry_status.is_success() {
                self.report_answer(response_id, elapsed(), retry_status);
                return stream_success_response(retry_response, self.max_sse_frame_bytes).await;
            }
            let headers_elapsed = elapsed();
            // The retry also failed. A second context overflow is a sizing
            // problem of this request, not a provider failure, and another
            // provider would overflow the same way: the `ContextOverflow` kind
            // stops the failover and routing layers from trying one. Only one
            // shrink-and-retry is made. Any other status is an ordinary status
            // failure.
            let retry_body = retry_response.text().await.unwrap_or_default();
            let err = if classify_context_overflow(
                &retry_body,
                self.min_completion_tokens,
                Some(estimate_leaf_input_tokens(&retried)),
            )
            .is_some()
            {
                AppError::upstream_failure(
                    format!(
                        "upstream context-window overflow persisted after shrink-and-retry; \
                         failed with {retry_status}: {}",
                        redact_and_truncate_error_body(&retry_body, 500)
                    ),
                    UpstreamFailure::ContextOverflow,
                )
            } else {
                status_failure(retry_status, &retry_body)
            };
            self.report_failure(
                response_id,
                headers_elapsed,
                Some(retry_status),
                &err,
                retry.applies_to(&err),
            );
            return Err(err);
        }

        // The status travels with the error. A request-shaped status
        // (400/413/415/422, e.g. an image reaching a text-only upstream) may
        // still be tried on the next provider of a fallback chain, but is never
        // counted against the provider that returned it.
        let err = status_failure(status, &body);
        self.report_failure(
            response_id,
            headers_elapsed,
            None,
            &err,
            retry.applies_to(&err),
        );
        Err(err)
    }

    /// Forward one request to this endpoint. A native payload is patched for
    /// `request.model`, appended to the JSONL request log and reported to the
    /// debug-UI hub like a chat POST.
    ///
    /// Any HTTP response is returned for relaying. A non-2xx status is marked
    /// as a failed attempt. A 2xx event stream is subject to the SSE frame cap
    /// and to `request_timeout` between chunks; a violation ends the body with
    /// an error. With `request.further_candidate` the stream is first held
    /// until its first event arrives: when that event reports an error the
    /// response is marked as a failed attempt, with every byte read so far
    /// still in its body. Without it the response is returned as soon as its
    /// headers arrive and nothing is held. The request does not get the chat
    /// path's context-overflow shrink-and-retry.
    async fn proxy_attempt(
        &self,
        request: &ProxyRequest,
        provider_kwargs: &JsonMap<String, Value>,
    ) -> AppResult<ProxyResponse> {
        let surface = request.surface;
        let url = self.endpoint_url(surface.path())?;
        let response_id = request.response_id.as_deref();
        let body = match &request.payload {
            ProxyPayload::Raw(body) => {
                let body = if proxy_body_model(body).unwrap_or_default() == request.model {
                    body.clone()
                } else {
                    proxy_body_with_model(body.clone(), &request.model)
                };
                if let Some(response_id) = response_id {
                    self.monitor.emit_with(response_id, || {
                        crate::monitor::forwarded_bytes_event(
                            &body,
                            self.debug_target(&request.model),
                        )
                    });
                }
                body
            }
            ProxyPayload::Native(native) => {
                let body = Value::Object(native.patched_body(
                    surface,
                    &request.model,
                    &Shaping {
                        policies: &self.finalization_policies,
                        provider_kwargs,
                        flatten_content: self.flatten_content,
                    },
                ));
                if let Some(ref logger) = self.request_logger
                    && let Err(err) = logger.log(&body).await
                {
                    tracing::warn!(
                        path = %logger.path.display(),
                        error = %err,
                        "failed to append upstream request log"
                    );
                }
                if let Some(response_id) = response_id {
                    self.monitor.emit_with(response_id, || {
                        crate::monitor::forwarded_request_event(
                            &body,
                            self.debug_target(&request.model),
                        )
                    });
                }
                Bytes::from(serde_json::to_vec(&body).map_err(|err| {
                    AppError::internal(format!("failed to serialize forwarded request: {err}"))
                })?)
            }
        };
        let started = self.attempt_clock();
        let elapsed = || started.map(|started| started.elapsed());
        let send = self
            .with_auth(copy_proxy_request_headers(
                self.client.post(url),
                &request.headers,
            ))
            .body(body)
            .send();
        // A non-streamed response sends its headers only when generation is
        // complete, so only a streamed request bounds the wait for them.
        let result = if request.stream {
            match tokio::time::timeout(request.request_timeout, send).await {
                Ok(result) => result,
                Err(_) => {
                    let err = AppError::upstream_failure(
                        format!(
                            "upstream {} request timed out waiting for response headers",
                            surface.path()
                        ),
                        UpstreamFailure::HeaderTimeout,
                    );
                    self.report_failure(
                        response_id,
                        elapsed(),
                        None,
                        &err,
                        request.retry.applies_to(&err),
                    );
                    return Err(err);
                }
            }
        } else {
            send.await
        };
        let response = match result {
            Ok(response) => {
                self.health.mark_reachable();
                response
            }
            Err(err) => {
                let err = self.send_failure(surface.path(), err);
                self.report_failure(
                    response_id,
                    elapsed(),
                    None,
                    &err,
                    request.retry.applies_to(&err),
                );
                return Err(err);
            }
        };
        let status = response.status();
        let headers = response.headers().clone();
        let headers_elapsed = elapsed();
        if !status.is_success() && headers_elapsed.is_some() {
            let err = AppError::upstream_failure(
                format!("upstream {} failed with {status}", surface.path()),
                UpstreamFailure::Status(status),
            );
            self.report_failure(
                response_id,
                headers_elapsed,
                None,
                &err,
                request.retry.applies_to(&err),
            );
        }
        if !status.is_success() || !is_plain_event_stream(&headers) {
            if status.is_success() {
                self.report_answer(response_id, headers_elapsed, status);
            }
            let body = response.bytes_stream().map(|chunk| {
                chunk.map_err(|err| {
                    AppError::upstream_failure(
                        format!("failed to read upstream response body: {err}"),
                        UpstreamFailure::StreamError,
                    )
                })
            });
            return Ok(ProxyResponse {
                status,
                headers,
                body: Box::pin(body),
                failure: (!status.is_success()).then_some(UpstreamFailure::Status(status)),
                first_event_unread: false,
            });
        }
        let mut body: ProxyBody = Box::pin(
            bounded_sse_byte_stream(response.bytes_stream(), self.max_sse_frame_bytes).map(
                |chunk| {
                    chunk.map_err(|err| {
                        AppError::upstream_failure(
                            format!("failed to read upstream SSE: {err}"),
                            UpstreamFailure::StreamError,
                        )
                    })
                },
            ),
        );
        if !request.further_candidate {
            self.report_answer(response_id, headers_elapsed, status);
            return Ok(ProxyResponse {
                status,
                headers,
                body: timeout_proxy_body(body, request.request_timeout),
                failure: None,
                first_event_unread: true,
            });
        }
        let peeked = peek_first_event(&mut body, surface, request.request_timeout).await;
        let (buffered, failure) = match peeked {
            Ok(peeked) => peeked,
            Err(err) => {
                self.report_failure(
                    response_id,
                    headers_elapsed,
                    Some(status),
                    &err,
                    request.retry.applies_to(&err),
                );
                return Err(err);
            }
        };
        match failure {
            Some(failure) if headers_elapsed.is_some() => {
                let err = AppError::upstream_failure(
                    format!("upstream {} stream opened with an error", surface.path()),
                    failure,
                );
                self.report_failure(
                    response_id,
                    headers_elapsed,
                    Some(status),
                    &err,
                    request.retry.applies_to(&err),
                );
            }
            Some(_) => {}
            None => self.report_answer(response_id, headers_elapsed, status),
        }
        Ok(ProxyResponse {
            status,
            headers,
            body: timeout_proxy_body(
                futures::stream::iter(buffered.into_iter().map(Ok)).chain(body),
                request.request_timeout,
            ),
            failure,
            first_event_unread: false,
        })
    }

    /// Finalize and sanitize `backend` for this endpoint and open the chat
    /// stream.
    async fn open_chat_stream(
        &self,
        backend: &BackendChatRequest,
        header_timeout: Option<Duration>,
    ) -> AppResult<UpstreamStream> {
        self.refuse_unreachable()?;
        let url = self.endpoint_url("chat/completions")?;
        // Finalize at this leaf: the single point that sees the final provider
        // model after routing/failover/exposed-alias remap, with provider kwargs
        // already merged by `request_for_provider`. Resolves the per-model
        // `upstream_chat_kwargs` (global base + per-model) + `template_family`
        // override from policies keyed by `request.model`, maps/clamps reasoning
        // effort, and injects family `chat_template_kwargs` (precedence: config <
        // family < effort-map < client; the wrapper's `client_chat_template_kwargs`
        // is re-asserted last so an explicit client value still wins).
        let mut backend = backend.clone();
        finalize_request_for_backend(&mut backend, &self.finalization_policies);
        // Taken before `backend.request` is moved into `sanitize_chat_request`.
        let response_id = backend.response_id.clone();
        // With no routing or failover wrapper, nothing else names the serving
        // provider, so this leaf records `"primary"`.
        if self.tag_primary_provider
            && let Some(serving) = &backend.serving
        {
            serving.set("primary");
        }
        let retry = backend.retry;
        let request = sanitize_chat_request(backend.request, self.flatten_content);

        self.dispatch_chat_stream(&url, request, response_id.as_deref(), header_timeout, retry)
            .await
    }
}

#[async_trait]
impl UpstreamClient for ReqwestUpstreamClient {
    async fn stream_chat_completion(
        &self,
        backend: &BackendChatRequest,
    ) -> AppResult<UpstreamStream> {
        self.open_chat_stream(backend, None).await
    }

    /// `request_timeout` bounds the wait for response headers and then each gap
    /// between chunks.
    async fn stream_chat_completion_with_timeout(
        &self,
        backend: &BackendChatRequest,
        request_timeout: Duration,
    ) -> AppResult<UpstreamStream> {
        let stream = self
            .open_chat_stream(backend, Some(request_timeout))
            .await?;
        Ok(timeout_upstream_stream(stream, request_timeout))
    }

    async fn count_tokens(&self, backend: &BackendChatRequest) -> AppResult<Option<u64>> {
        self.refuse_unreachable()?;
        if self.health.tokenize_unsupported() {
            return Ok(None);
        }
        let mut backend = backend.clone();
        finalize_request_for_backend(&mut backend, &self.finalization_policies);
        let request = sanitize_chat_request(backend.request, self.flatten_content);

        let mut body = JsonMap::new();
        body.insert("model".to_string(), Value::String(request.model));
        body.insert(
            "messages".to_string(),
            serde_json::to_value(request.messages).map_err(|err| {
                AppError::internal(format!("failed to serialize tokenize messages: {err}"))
            })?,
        );
        if let Some(tools) = request.tools {
            body.insert(
                "tools".to_string(),
                serde_json::to_value(tools).map_err(|err| {
                    AppError::internal(format!("failed to serialize tokenize tools: {err}"))
                })?,
            );
        }
        if let Some(chat_template_kwargs) = request.extra_body.get("chat_template_kwargs") {
            body.insert(
                "chat_template_kwargs".to_string(),
                chat_template_kwargs.clone(),
            );
        }

        let response = match self
            .with_auth(self.client.post(self.tokenize_url()))
            .json(&Value::Object(body))
            .send()
            .await
        {
            Ok(response) => {
                self.health.mark_reachable();
                response
            }
            Err(err) => return Err(self.send_failure("tokenize", err)),
        };
        let status = response.status();
        // Only a missing route says the endpoint has no tokenize API. Every
        // other failure is specific to this request.
        if matches!(
            status,
            StatusCode::NOT_FOUND | StatusCode::METHOD_NOT_ALLOWED
        ) {
            tracing::debug!(status = %status, "upstream has no /tokenize API");
            self.health.mark_tokenize_unsupported();
            return Ok(None);
        }
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(AppError::upstream_failure(
                format!(
                    "upstream tokenize failed with {status}: {}",
                    redact_and_truncate_error_body(&body, 500)
                ),
                UpstreamFailure::Status(status),
            ));
        }
        let value: Value = response.json().await.map_err(|err| {
            AppError::upstream(format!(
                "upstream tokenize response was not JSON: {}",
                err.without_url()
            ))
        })?;
        value
            .get("count")
            .and_then(Value::as_u64)
            .map(Some)
            .ok_or_else(|| AppError::upstream("upstream tokenize response carried no token count"))
    }

    async fn list_models(&self) -> AppResult<reqwest::Response> {
        let models = self.model_list()?;
        models_response(&models.body, models.etag.as_deref())
    }

    async fn supported_model_catalog(&self) -> AppResult<Vec<UpstreamModelEntry>> {
        Ok(extract_supported_model_catalog(&self.model_list()?.body))
    }

    async fn proxy(&self, request: ProxyRequest) -> AppResult<ProxyResponse> {
        self.refuse_unreachable()?;
        self.proxy_attempt(&request, &JsonMap::new()).await
    }

    fn serves_natively(&self, _model: &str, surface: ProxySurface) -> bool {
        surface
            .native_api()
            .is_some_and(|api| self.native_apis.contains(&api))
    }

    fn endpoint_probers(&self) -> Vec<EndpointProber> {
        self.prober().into_iter().collect()
    }

    fn describe_upstreams(&self) -> Vec<UpstreamDescription> {
        vec![self.describe(UpstreamRole::Primary)]
    }
}

impl FailoverUpstreamClient {
    pub fn new(providers: Vec<FailoverUpstreamProvider>) -> Self {
        let members = providers.iter().map(|_| Arc::default()).collect();
        Self {
            providers,
            members,
            load_balanced: false,
        }
    }

    fn is_standalone(&self) -> bool {
        self.providers.len() == 1 && !self.load_balanced
    }

    fn is_reachable(&self, provider_index: usize) -> bool {
        self.providers[provider_index].client.health.is_reachable()
    }

    /// A member is marked while its endpoint is unreachable or it is backing
    /// off after consecutive failures.
    fn member_is_marked(&self, provider_index: usize) -> bool {
        !self.is_reachable(provider_index) || self.members[provider_index].is_backing_off()
    }

    /// The providers to attempt, in order: reachable providers in configured
    /// order, those backing off last, unreachable ones left out. When every
    /// provider is marked, all of them in configured order, so health state
    /// alone never leaves a request without an attempt.
    fn provider_order(&self) -> Vec<usize> {
        let mut order = Vec::with_capacity(self.providers.len());
        let mut backing_off = Vec::new();
        for provider_index in 0..self.providers.len() {
            if !self.is_reachable(provider_index) {
                continue;
            }
            if self.members[provider_index].is_backing_off() {
                backing_off.push(provider_index);
            } else {
                order.push(provider_index);
            }
        }
        if order.is_empty() {
            return (0..self.providers.len()).collect();
        }
        order.extend(backing_off);
        order
    }

    /// Fail without dialing when this chain is a standalone upstream whose
    /// endpoint is unreachable. The next successful probe lifts the refusal.
    fn refuse_unreachable_standalone(&self) -> AppResult<()> {
        if self.is_standalone() && !self.is_reachable(0) {
            return Err(unreachable_error(&self.providers[0].name));
        }
        Ok(())
    }

    /// Count a failed attempt against a chain or group member. Nothing is
    /// recorded against a standalone upstream.
    fn record_failure(&self, provider_index: usize, error: &AppError) {
        if self.is_standalone() {
            return;
        }
        let Some(failure) = error.upstream_failure_kind() else {
            return;
        };
        if !failure.counts_against_member() {
            return;
        }
        let provider = &self.providers[provider_index].name;
        tracing::warn!(provider = %provider, error = %error, "upstream provider attempt failed");
        self.members[provider_index].record_failure(provider, failure);
    }

    /// The model list of the first provider in attempt order that has one,
    /// with the model that provider is pinned to, if any.
    fn model_list(&self) -> AppResult<(Arc<ModelList>, Option<&str>)> {
        self.provider_order()
            .into_iter()
            .find_map(|provider_index| {
                let provider = &self.providers[provider_index];
                let models = provider.client.health.models()?;
                Some((models, provider.upstream_model.as_deref()))
            })
            .ok_or_else(|| {
                self.refuse_unreachable_standalone()
                    .err()
                    .unwrap_or_else(|| AppError::upstream("upstream model catalog is unavailable"))
            })
    }

    fn request_for_provider(
        provider: &FailoverUpstreamProvider,
        backend: &BackendChatRequest,
    ) -> BackendChatRequest {
        let mut request = backend.request.clone();
        if let Some(model) = &provider.upstream_model {
            request.model = model.clone();
        }
        merge_chat_kwargs_gap_fill(&mut request, &provider.upstream_chat_kwargs);
        BackendChatRequest {
            request,
            client_chat_template_kwargs: backend.client_chat_template_kwargs.clone(),
            thinking_override: backend.thinking_override,
            // Carry the response id and the shared serving-provider slot forward.
            response_id: backend.response_id.clone(),
            serving: backend.serving.clone(),
            retry: backend.retry,
        }
    }

    async fn prefetch_first_chunk(
        mut stream: UpstreamStream,
        request_timeout: Duration,
    ) -> AppResult<(ChatCompletionChunk, UpstreamStream)> {
        match tokio::time::timeout(request_timeout, stream.next()).await {
            Ok(Some(Ok(chunk))) => Ok((chunk, stream)),
            Ok(Some(Err(err))) => Err(err),
            Ok(None) => Err(AppError::upstream_failure(
                "upstream stream ended before the first chunk",
                UpstreamFailure::StreamError,
            )),
            Err(_) => Err(stream_timeout_error()),
        }
    }

    /// Continue a stream whose first chunk has been delivered. A later error or
    /// chunk timeout ends the stream with that error and is never retried; it
    /// counts against a chain or group member and leaves nothing on a
    /// standalone upstream. A stream that runs to its end is the member's
    /// success and clears its failure count.
    fn stream_after_prefetch(
        &self,
        provider_index: usize,
        first_chunk: ChatCompletionChunk,
        mut stream: UpstreamStream,
        request_timeout: Duration,
    ) -> UpstreamStream {
        let member = (!self.is_standalone()).then(|| Arc::clone(&self.members[provider_index]));
        let provider_name = self.providers[provider_index].name.clone();
        Box::pin(async_stream::stream! {
            yield Ok(first_chunk);
            loop {
                let err = match tokio::time::timeout(request_timeout, stream.next()).await {
                    Ok(Some(Ok(chunk))) => {
                        yield Ok(chunk);
                        continue;
                    }
                    Ok(Some(Err(err))) => err,
                    Ok(None) => {
                        if let Some(member) = &member {
                            member.record_success();
                        }
                        break;
                    }
                    Err(_) => stream_timeout_error(),
                };
                if let Some(member) = &member
                    && let Some(failure) = err.upstream_failure_kind()
                {
                    member.record_failure(&provider_name, failure);
                }
                yield Err(err);
                break;
            }
        })
    }

    async fn stream_chat_completion_with_timeout_from_provider(
        &self,
        provider_index: usize,
        backend: &BackendChatRequest,
        request_timeout: Duration,
    ) -> AppResult<UpstreamStream> {
        if provider_index >= self.providers.len() {
            return Err(AppError::internal(
                "resolved fallback provider index was out of range",
            ));
        }
        self.stream_chat_completion_with_provider_indices(
            vec![provider_index],
            backend,
            request_timeout,
        )
        .await
    }

    async fn stream_chat_completion_with_provider_indices(
        &self,
        provider_indices: Vec<usize>,
        backend: &BackendChatRequest,
        request_timeout: Duration,
    ) -> AppResult<UpstreamStream> {
        self.refuse_unreachable_standalone()?;
        let mut last_error = None;
        let last_position = provider_indices.len().saturating_sub(1);
        for (position, provider_index) in provider_indices.into_iter().enumerate() {
            let provider = &self.providers[provider_index];
            let mut provider_request = Self::request_for_provider(provider, backend);
            provider_request.retry.chain = position < last_position;
            let started = provider.client.attempt_clock();
            let stream = match provider
                .client
                .open_chat_stream(&provider_request, Some(request_timeout))
                .await
            {
                Ok(stream) => stream,
                Err(err)
                    if err.upstream_failure_kind() == Some(UpstreamFailure::ContextOverflow) =>
                {
                    // The next provider would overflow the same way, and this
                    // provider is not at fault.
                    return Err(err);
                }
                Err(err) => {
                    self.record_failure(provider_index, &err);
                    last_error = Some(err);
                    continue;
                }
            };
            match Self::prefetch_first_chunk(stream, request_timeout).await {
                Ok((first_chunk, stream)) => {
                    // This provider produced the first chunk, so it is the one
                    // serving the response.
                    if let Some(serving) = &backend.serving {
                        serving.set(provider.name.clone());
                    }
                    if provider_index > 0 {
                        tracing::info!(
                            provider = %provider.name,
                            "using fallback upstream provider"
                        );
                    }
                    return Ok(self.stream_after_prefetch(
                        provider_index,
                        first_chunk,
                        stream,
                        request_timeout,
                    ));
                }
                Err(err) => {
                    // The stream opened and then failed before its first
                    // chunk, which the leaf could not see.
                    provider.client.report_failure(
                        backend.response_id.as_deref(),
                        started.map(|started| started.elapsed()),
                        None,
                        &err,
                        provider_request.retry.applies_to(&err),
                    );
                    self.record_failure(provider_index, &err);
                    last_error = Some(err);
                }
            }
        }
        Err(last_error.unwrap_or_else(|| {
            AppError::upstream("all upstream providers failed before producing a response")
        }))
    }

    async fn count_tokens_from_provider(
        &self,
        provider_index: usize,
        backend: &BackendChatRequest,
    ) -> AppResult<Option<u64>> {
        if provider_index >= self.providers.len() {
            return Err(AppError::internal(
                "resolved fallback provider index was out of range",
            ));
        }
        self.count_tokens_with_provider_indices(vec![provider_index], backend)
            .await
    }

    async fn count_tokens_with_provider_indices(
        &self,
        provider_indices: Vec<usize>,
        backend: &BackendChatRequest,
    ) -> AppResult<Option<u64>> {
        let mut last_error = None;
        for provider_index in provider_indices {
            let provider = &self.providers[provider_index];
            let provider_request = Self::request_for_provider(provider, backend);
            match provider.client.count_tokens(&provider_request).await {
                Ok(Some(count)) => return Ok(Some(count)),
                Ok(None) => {}
                Err(err) => {
                    tracing::debug!(
                        provider = %provider.name,
                        error = %err,
                        "provider token counting failed"
                    );
                    last_error = Some(err);
                }
            }
        }
        // No provider counted. The chain lacks the tokenize API only when every
        // provider does; a provider that failed may count on a later request.
        match last_error {
            Some(err) => Err(err),
            None => Ok(None),
        }
    }

    async fn proxy_from_provider(
        &self,
        provider_index: usize,
        request: &ProxyRequest,
    ) -> AppResult<ProxyResponse> {
        if provider_index >= self.providers.len() {
            return Err(AppError::internal(
                "resolved fallback provider index was out of range",
            ));
        }
        self.proxy_with_provider_indices(vec![provider_index], request)
            .await
    }

    /// Forward a request through the providers in order, under the rules of
    /// chat dispatch: an attempt that yields no response, a non-2xx status, or
    /// a stream that opens with an error event moves on to the next provider.
    /// When every provider fails, the outcome of the last attempt is returned,
    /// so the client receives that upstream's own response when there is one.
    ///
    /// Only an attempt with a later provider in line holds its event stream
    /// for the first event. The last provider's stream is relayed as it
    /// arrives, and an error event it opens with reaches the client.
    async fn proxy_with_provider_indices(
        &self,
        provider_indices: Vec<usize>,
        request: &ProxyRequest,
    ) -> AppResult<ProxyResponse> {
        self.refuse_unreachable_standalone()?;
        let mut last_outcome = None;
        let last_position = provider_indices.len().saturating_sub(1);
        for (position, provider_index) in provider_indices.into_iter().enumerate() {
            let provider = &self.providers[provider_index];
            let mut provider_request = request.clone();
            if let Some(model) = &provider.upstream_model {
                provider_request.model = model.clone();
            }
            provider_request.further_candidate =
                request.further_candidate || position < last_position;
            provider_request.retry.chain = position < last_position;
            let outcome = provider
                .client
                .proxy_attempt(&provider_request, &provider.upstream_chat_kwargs)
                .await;
            let error = match &outcome {
                Ok(response) => response.failure_error(request.surface),
                Err(_) => None,
            };
            match (outcome, error) {
                (Ok(response), None) => {
                    if provider_index > 0 {
                        tracing::info!(
                            provider = %provider.name,
                            "using fallback upstream provider"
                        );
                    }
                    return Ok(self.proxy_response_for_member(
                        provider_index,
                        request.surface,
                        response,
                    ));
                }
                (Ok(response), Some(error)) => {
                    self.record_failure(provider_index, &error);
                    last_outcome = Some(Ok(response));
                }
                (Err(error), _) => {
                    self.record_failure(provider_index, &error);
                    last_outcome = Some(Err(error));
                }
            }
        }
        last_outcome.unwrap_or_else(|| {
            Err(AppError::upstream(
                "all upstream providers failed before producing a response",
            ))
        })
    }

    /// Follow the body of a response a member serves: reaching its end is the
    /// member's success, and an error that ends it counts against the member.
    /// When the stream was not held for its first event, that event is read
    /// from the bytes as they pass: an error event, or a stream that ends
    /// without any event, counts against the member like the same outcome of a
    /// held stream. No byte is withheld or changed. A standalone upstream's
    /// response is returned as it is.
    fn proxy_response_for_member(
        &self,
        provider_index: usize,
        surface: ProxySurface,
        response: ProxyResponse,
    ) -> ProxyResponse {
        if self.is_standalone() {
            return response;
        }
        let member = Arc::clone(&self.members[provider_index]);
        let provider_name = self.providers[provider_index].name.clone();
        let ProxyResponse {
            status,
            headers,
            mut body,
            failure,
            first_event_unread,
        } = response;
        ProxyResponse {
            status,
            headers,
            failure,
            first_event_unread,
            body: Box::pin(async_stream::stream! {
                let mut first_event_reader = first_event_unread.then(SseEventReader::default);
                let mut opened_with_error = false;
                loop {
                    match body.next().await {
                        Some(Ok(chunk)) => {
                            if let Some(reader) = &mut first_event_reader {
                                let mut first = None;
                                reader.push(&chunk, |event| {
                                    first.get_or_insert(event);
                                });
                                if let Some(event) = first {
                                    first_event_reader = None;
                                    if let Some(failure) = first_event_failure(surface, &event) {
                                        member.record_failure(&provider_name, failure);
                                        opened_with_error = true;
                                    }
                                }
                            }
                            yield Ok(chunk);
                        }
                        Some(Err(err)) => {
                            if let Some(failure) = err.upstream_failure_kind() {
                                member.record_failure(&provider_name, failure);
                            }
                            yield Err(err);
                            break;
                        }
                        None => {
                            if first_event_reader.is_some() {
                                member.record_failure(&provider_name, UpstreamFailure::StreamError);
                            } else if !opened_with_error {
                                member.record_success();
                            }
                            break;
                        }
                    }
                }
            }),
        }
    }
}

impl RoutingUpstreamClient {
    pub fn new(providers: Vec<RoutingUpstreamProvider>) -> Self {
        Self::with_routes(providers, Vec::new(), Vec::new())
    }

    /// Construct with ad-hoc model routes. `route_providers` are the
    /// synthetic upstreams; `routes` map request-model names/globs to them and
    /// must reference valid `route_provider_index` values.
    pub fn with_routes(
        providers: Vec<RoutingUpstreamProvider>,
        route_providers: Vec<RouteUpstreamProvider>,
        routes: Vec<ModelRouteSpec>,
    ) -> Self {
        Self {
            balance: LoadBalancer::new(providers.len()),
            providers,
            route_providers,
            routes,
            strict_routing: false,
            catalog: Arc::new(Mutex::new(None)),
            monitor: MonitorHub::disabled(),
        }
    }

    pub fn with_strict_routing(mut self, strict_routing: bool) -> Self {
        self.strict_routing = strict_routing;
        self
    }

    /// Attach the debug-UI hub. The default hub is disabled.
    pub(crate) fn with_monitor(mut self, monitor: MonitorHub) -> Self {
        self.monitor = monitor;
        self
    }

    /// Whether another member of the reserved member's load-balance group is
    /// left to try. Computed only for the debug-UI hub.
    fn sibling_remains(
        &self,
        catalog: &RoutingModelCatalog,
        resolution: &RoutingModelCandidate,
        reservation: &Option<Reservation>,
        provider_index: usize,
        tried: &[usize],
    ) -> bool {
        self.monitor.is_enabled()
            && reservation.is_some()
            && self
                .balanced_candidates(catalog, resolution)
                .iter()
                .any(|member| {
                    member.provider_index != provider_index
                        && !tried.contains(&member.provider_index)
                })
    }

    fn balanced_candidates(
        &self,
        catalog: &RoutingModelCatalog,
        candidate: &RoutingModelCandidate,
    ) -> Vec<RoutingModelCandidate> {
        let group = self.providers[candidate.provider_index]
            .load_balance_group
            .as_deref();
        if !matches!(candidate.target, RoutingModelTarget::Primary) || group.is_none() {
            return vec![candidate.clone()];
        }
        catalog
            .provider_catalogs
            .iter()
            .enumerate()
            .filter(|(index, _)| self.providers[*index].load_balance_group.as_deref() == group)
            .flat_map(|(_, provider)| &provider.candidates)
            .filter(|other| {
                matches!(other.target, RoutingModelTarget::Primary)
                    && other.model_id == candidate.model_id
            })
            .cloned()
            .collect()
    }

    /// Pick the provider to attempt for `candidate`, leaving out the providers
    /// in `tried`. `None` when no provider is left.
    ///
    /// Outside a load-balance group the candidate itself is the only choice and
    /// no reservation is taken. Inside a group the least-loaded member whose
    /// primary is not marked is reserved; when every remaining member is
    /// marked, all of them stay eligible.
    fn reserve_provider(
        &self,
        catalog: &RoutingModelCatalog,
        candidate: &RoutingModelCandidate,
        tried: &[usize],
    ) -> Option<(RoutingModelCandidate, Option<Reservation>)> {
        if !matches!(candidate.target, RoutingModelTarget::Primary)
            || self.providers[candidate.provider_index]
                .load_balance_group
                .is_none()
        {
            return tried.is_empty().then(|| (candidate.clone(), None));
        }
        let members: Vec<usize> = self
            .balanced_candidates(catalog, candidate)
            .iter()
            .map(|member| member.provider_index)
            .filter(|provider_index| !tried.contains(provider_index))
            .collect();
        let unmarked: Vec<usize> = members
            .iter()
            .copied()
            .filter(|provider_index| !self.providers[*provider_index].client.member_is_marked(0))
            .collect();
        let reservation = self.balance.reserve(if unmarked.is_empty() {
            &members
        } else {
            &unmarked
        })?;
        let mut candidate = candidate.clone();
        candidate.provider_index = reservation.provider;
        Some((candidate, Some(reservation)))
    }

    /// Whether a failed attempt on a reserved group member may be retried on
    /// another member.
    fn retries_group_sibling(reservation: &Option<Reservation>, error: &AppError) -> bool {
        reservation.is_some()
            && error
                .upstream_failure_kind()
                .is_some_and(UpstreamFailure::retries_group_sibling)
    }

    /// Look up a synthetic route provider by index, mapping an out-of-range
    /// index (a wiring bug) to an internal error rather than a panic.
    fn route_provider(&self, index: usize) -> AppResult<&RouteUpstreamProvider> {
        self.route_providers
            .get(index)
            .ok_or_else(|| AppError::internal("resolved route provider index was out of range"))
    }

    /// Clone the request and apply the resolved upstream-model rewrite, logging
    /// once when the model actually changes. Shared by catalog and route
    /// dispatch so both honor the same rewrite + log behavior. The wrapper's
    /// `client_chat_template_kwargs` is preserved across the rewrite.
    fn routed_request(
        &self,
        backend: &BackendChatRequest,
        model_id: &str,
        provider_name: &str,
        kind: MatchKind,
    ) -> BackendChatRequest {
        let mut routed_request = backend.request.clone();
        if routed_request.model != model_id {
            log_model_resolution(&routed_request.model, model_id, provider_name, kind);
            routed_request.model = model_id.to_string();
        }
        BackendChatRequest {
            request: routed_request,
            client_chat_template_kwargs: backend.client_chat_template_kwargs.clone(),
            thinking_override: backend.thinking_override,
            // Carry the response id and the shared serving-provider slot forward.
            response_id: backend.response_id.clone(),
            serving: backend.serving.clone(),
            retry: backend.retry,
        }
    }

    /// The routing catalog, assembled from the last good model list of each
    /// provider's primary endpoint. Reads only in-memory state and reuses the
    /// assembled catalog until one of those lists changes. An endpoint that is
    /// unreachable keeps contributing its last good list, except that a provider
    /// with an unreachable-catalog limit is left out once the limit has passed.
    fn catalog(&self) -> AppResult<Arc<RoutingModelCatalog>> {
        let lists: Vec<Option<ProviderModels>> = self
            .providers
            .iter()
            .map(RoutingUpstreamProvider::catalog_models)
            .collect();
        let revisions: Vec<Option<u64>> = lists
            .iter()
            .map(|list| list.as_ref().map(|(revision, _)| *revision))
            .collect();
        let catalog = {
            let mut cache = self
                .catalog
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            match cache.as_ref() {
                Some(cached) if cached.revisions == revisions => Arc::clone(&cached.catalog),
                _ => {
                    let catalog = Arc::new(self.assemble_catalog(&lists));
                    *cache = Some(CachedRoutingModelCatalog {
                        revisions,
                        catalog: Arc::clone(&catalog),
                    });
                    catalog
                }
            }
        };
        // With ad-hoc routes, an empty union is still a usable catalog:
        // routes resolve by name without a model list. Only error when there
        // are neither catalog models nor routes to dispatch to.
        if catalog.union_ids.is_empty() && self.routes.is_empty() {
            return Err(self.no_models_error());
        }
        Ok(catalog)
    }

    fn no_models_error(&self) -> AppError {
        let unreachable: Vec<String> = self
            .providers
            .iter()
            .filter(|provider| !provider.primary_client.health.is_reachable())
            .map(|provider| format!("{:?}", provider.name))
            .collect();
        if unreachable.is_empty() {
            AppError::upstream("no models are currently available from configured upstreams")
        } else {
            AppError::upstream(format!(
                "no models are currently available from configured upstreams; unreachable: {}",
                unreachable.join(", ")
            ))
        }
    }

    /// Assemble the catalog from one entry of `lists` per provider. A provider
    /// whose entry is `None` contributes no models.
    fn assemble_catalog(&self, lists: &[Option<ProviderModels>]) -> RoutingModelCatalog {
        let mut provider_catalogs = Vec::with_capacity(self.providers.len());
        let mut union_entries = Vec::new();
        let mut union_ids = Vec::new();
        let mut union_context_limit_by_id: HashMap<String, i64> = HashMap::new();
        let mut ids_by_key: HashMap<String, Vec<RoutingModelCandidate>> = HashMap::new();
        let mut seen_union_ids = HashSet::new();

        for (provider_index, (provider, list)) in self.providers.iter().zip(lists).enumerate() {
            let Some((_, models)) = list else {
                provider_catalogs.push(RoutingProviderModelCatalog::default());
                continue;
            };
            let entries = primary_provider_model_entries(provider, models.as_deref());

            let mut provider_candidates = Vec::new();
            let mut provider_context_limits: HashMap<String, i64> = HashMap::new();
            for entry in entries {
                let Some((model_id, entry)) = normalized_model_entry(entry) else {
                    continue;
                };
                register_routing_model(
                    provider_index,
                    model_id,
                    entry,
                    RoutingModelTarget::Primary,
                    &mut provider_candidates,
                    &mut provider_context_limits,
                    &mut union_entries,
                    &mut union_ids,
                    &mut union_context_limit_by_id,
                    &mut ids_by_key,
                    &mut seen_union_ids,
                );
            }
            for model in &provider.fallback_exposed_models {
                register_routing_model(
                    provider_index,
                    model.model_id.clone(),
                    single_model_entry(&model.model_id),
                    RoutingModelTarget::Fallback {
                        failover_provider_index: model.failover_provider_index,
                    },
                    &mut provider_candidates,
                    &mut provider_context_limits,
                    &mut union_entries,
                    &mut union_ids,
                    &mut union_context_limit_by_id,
                    &mut ids_by_key,
                    &mut seen_union_ids,
                );
            }
            provider_catalogs.push(RoutingProviderModelCatalog {
                candidates: provider_candidates,
                context_limit_by_id: provider_context_limits,
            });
        }

        RoutingModelCatalog {
            strict_routing: self.strict_routing,
            provider_catalogs,
            union_entries,
            union_ids,
            union_context_limit_by_id,
            ids_by_key,
            routes: self.routes.clone(),
        }
    }
}

impl RoutingModelCatalog {
    /// Resolve a request model to a dispatch target. Precedence:
    /// 1. exact catalog model id (an exact id always wins),
    /// 2. exact ad-hoc route name,
    /// 3. glob ad-hoc route name (first match wins on overlap),
    /// 4. unique canonical-key catalog match,
    /// 5. default (first model of the first non-empty provider catalog).
    ///
    /// Routes therefore slot strictly between an exact id and the
    /// canonical/default fallbacks; a glob never overrides an exact match.
    fn resolve(&self, requested_model: &str) -> Option<(RoutingResolution, MatchKind)> {
        let trimmed = requested_model.trim();
        if !trimmed.is_empty() {
            // 1. Exact catalog model id.
            for (provider_index, provider) in self.provider_catalogs.iter().enumerate() {
                if let Some(candidate) = provider
                    .candidates
                    .iter()
                    .find(|candidate| candidate.model_id == trimmed)
                {
                    debug_assert_eq!(candidate.provider_index, provider_index);
                    return Some((
                        RoutingResolution::Catalog(candidate.clone()),
                        MatchKind::ExactId,
                    ));
                }
            }

            // 2. Exact ad-hoc route name (case-insensitive), then 3. glob route.
            if let Some(route) = self.match_route(trimmed) {
                return Some((
                    RoutingResolution::Route {
                        route_provider_index: route.route_provider_index,
                        model_id: route
                            .upstream_model
                            .clone()
                            .unwrap_or_else(|| trimmed.to_string()),
                    },
                    MatchKind::Route,
                ));
            }

            if self.strict_routing {
                return None;
            }

            // 4. Unique canonical-key catalog match.
            let key = canonical_model_key(trimmed);
            if let Some(candidates) = self.ids_by_key.get(&key)
                && let Some(model_id) = unique_candidate_model_id(candidates)
            {
                return candidates
                    .iter()
                    .find(|candidate| candidate.model_id == model_id)
                    .cloned()
                    .map(|candidate| {
                        (
                            RoutingResolution::Catalog(candidate),
                            MatchKind::CanonicalKey,
                        )
                    });
            }
        }

        // 5. Default catalog candidate.
        self.default_candidate()
            .map(|candidate| (RoutingResolution::Catalog(candidate), MatchKind::Default))
    }

    /// Match a request model against ad-hoc routes: an exact name (case
    /// insensitive) beats any glob; among globs the first declared wins.
    fn match_route(&self, requested_model: &str) -> Option<&ModelRouteSpec> {
        if let Some(route) = self
            .routes
            .iter()
            .find(|route| route.glob.is_none() && route.name.eq_ignore_ascii_case(requested_model))
        {
            return Some(route);
        }
        self.routes.iter().find(|route| {
            route
                .glob
                .as_ref()
                .is_some_and(|glob| glob.is_match(requested_model))
        })
    }

    fn default_candidate(&self) -> Option<RoutingModelCandidate> {
        self.provider_catalogs
            .iter()
            .enumerate()
            .find_map(|(provider_index, provider)| {
                provider.candidates.first().map(|candidate| {
                    debug_assert_eq!(candidate.provider_index, provider_index);
                    candidate.clone()
                })
            })
    }

    fn resolution_error(&self, requested_model: &str) -> AppError {
        if self.strict_routing && !requested_model.trim().is_empty() {
            AppError::bad_request(format!(
                "model {requested_model:?} is not available with strict_routing enabled; use an exact model ID from /v1/models or a configured model route"
            ))
        } else {
            AppError::upstream("no models are currently available from configured upstreams")
        }
    }

    fn union_body(&self) -> Value {
        serde_json::json!({
            "object": "list",
            "data": self.union_entries,
        })
    }
}

/// Log a request-model rewrite at a level reflecting why it happened. A
/// `Default` match means the requested model was not served by any upstream —
/// the operator likely loaded a different model than clients ask for, so it goes
/// to WARN. Expected normalizations (canonical-key) and ad-hoc routes stay at
/// INFO. Callers invoke this only when the model actually changed.
fn log_model_resolution(requested: &str, resolved: &str, provider: &str, kind: MatchKind) {
    if requested == resolved {
        return;
    }
    if kind == MatchKind::Default {
        tracing::warn!(
            requested_model = %requested,
            routed_model = %resolved,
            provider = %provider,
            "requested model is not served by any configured upstream; falling back to the default catalog model"
        );
    } else {
        tracing::info!(
            requested_model = %requested,
            routed_model = %resolved,
            provider = %provider,
            "routed request model to upstream catalog model"
        );
    }
}

fn unique_candidate_model_id(candidates: &[RoutingModelCandidate]) -> Option<String> {
    let mut unique = candidates
        .iter()
        .map(|candidate| candidate.model_id.as_str())
        .collect::<HashSet<_>>();
    if unique.len() == 1 {
        unique.drain().next().map(ToString::to_string)
    } else {
        None
    }
}

/// The catalog entries a provider's primary contributes. A provider pinned to
/// an upstream model contributes exactly that model: its entry from the model
/// list when present, else an entry without metadata, so the model resolves
/// even before any model list has been fetched.
fn primary_provider_model_entries(
    provider: &RoutingUpstreamProvider,
    models: Option<&ModelList>,
) -> Vec<Value> {
    let entries = models.map(|models| model_entries_from_body(&models.body));
    match (provider.primary_upstream_model.as_deref(), entries) {
        (None, entries) => entries.unwrap_or_default(),
        (Some(model), Some(entries)) => filter_model_entries(&entries, model),
        (Some(model), None) => vec![single_model_entry(model)],
    }
}

fn normalized_model_entry(entry: Value) -> Option<(String, Value)> {
    match entry {
        Value::String(id) => Some((id.clone(), single_model_entry(&id))),
        Value::Object(map) => {
            let id = map.get("id").and_then(Value::as_str)?.to_string();
            Some((id, Value::Object(map)))
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn register_routing_model(
    provider_index: usize,
    model_id: String,
    entry: Value,
    target: RoutingModelTarget,
    provider_candidates: &mut Vec<RoutingModelCandidate>,
    context_limit_by_id: &mut HashMap<String, i64>,
    union_entries: &mut Vec<Value>,
    union_ids: &mut Vec<String>,
    union_context_limit_by_id: &mut HashMap<String, i64>,
    ids_by_key: &mut HashMap<String, Vec<RoutingModelCandidate>>,
    seen_union_ids: &mut HashSet<String>,
) {
    let key = canonical_model_key(&model_id);
    if key.is_empty() {
        return;
    }
    let candidate = RoutingModelCandidate {
        provider_index,
        model_id: model_id.clone(),
        target,
    };
    if !provider_candidates
        .iter()
        .any(|candidate| candidate.model_id == model_id)
    {
        provider_candidates.push(candidate.clone());
    }
    // Preserve the per-provider context limit for pre-flight budgeting.
    // Synthetic bare-string entries (no object body) carry no limit ⇒ None.
    if let Value::Object(map) = &entry
        && let Some(limit) = entry_context_limit(map)
    {
        context_limit_by_id.insert(model_id.clone(), limit);
    }
    ids_by_key.entry(key).or_default().push(candidate);
    if seen_union_ids.insert(model_id.clone()) {
        // Capture the first-seen entry's context limit alongside the union id,
        // so the union catalog is parsed once here instead of being reparsed
        // from `union_entries` in `supported_model_catalog`.
        if let Value::Object(map) = &entry
            && let Some(limit) = entry_context_limit(map)
        {
            union_context_limit_by_id.insert(model_id.clone(), limit);
        }
        union_ids.push(model_id);
        union_entries.push(entry);
    }
}

#[async_trait]
impl UpstreamClient for FailoverUpstreamClient {
    async fn stream_chat_completion(
        &self,
        backend: &BackendChatRequest,
    ) -> AppResult<UpstreamStream> {
        self.stream_chat_completion_with_timeout(backend, Duration::from_secs(60))
            .await
    }

    async fn stream_chat_completion_with_timeout(
        &self,
        backend: &BackendChatRequest,
        request_timeout: Duration,
    ) -> AppResult<UpstreamStream> {
        self.stream_chat_completion_with_provider_indices(
            self.provider_order(),
            backend,
            request_timeout,
        )
        .await
    }

    async fn count_tokens(&self, backend: &BackendChatRequest) -> AppResult<Option<u64>> {
        self.refuse_unreachable_standalone()?;
        self.count_tokens_with_provider_indices(self.provider_order(), backend)
            .await
    }

    async fn list_models(&self) -> AppResult<reqwest::Response> {
        match self.model_list()? {
            (models, Some(model)) => {
                models_response(&filter_models_body(models.body.clone(), model), None)
            }
            (models, None) => models_response(&models.body, models.etag.as_deref()),
        }
    }

    async fn supported_model_catalog(&self) -> AppResult<Vec<UpstreamModelEntry>> {
        Ok(match self.model_list()? {
            (models, Some(model)) => {
                extract_supported_model_catalog(&filter_models_body(models.body.clone(), model))
            }
            (models, None) => extract_supported_model_catalog(&models.body),
        })
    }

    async fn proxy(&self, request: ProxyRequest) -> AppResult<ProxyResponse> {
        self.proxy_with_provider_indices(self.provider_order(), &request)
            .await
    }

    fn serves_natively(&self, model: &str, surface: ProxySurface) -> bool {
        self.providers
            .iter()
            .all(|provider| provider.client.serves_natively(model, surface))
    }

    fn endpoint_probers(&self) -> Vec<EndpointProber> {
        self.providers
            .iter()
            .filter_map(|provider| provider.client.prober().ok())
            .collect()
    }

    fn describe_upstreams(&self) -> Vec<UpstreamDescription> {
        self.describe_chain(UpstreamRole::Primary)
    }

    /// Typed plan: a failover chain has one candidate per provider. All
    /// providers are enumerated, whatever their current health: any of them may
    /// serve the request. Context limits are `None` (a failover chain does not
    /// track per-provider context windows, so budgeting no-ops).
    async fn backend_candidate_plan(&self, _requested_model: &str) -> BackendCandidatePlan {
        let candidates = self
            .providers
            .iter()
            .map(|_| BackendCandidate {
                context_limit: None,
            })
            .collect();
        BackendCandidatePlan { candidates }
    }
}

#[async_trait]
impl UpstreamClient for RoutingUpstreamClient {
    async fn stream_chat_completion(
        &self,
        backend: &BackendChatRequest,
    ) -> AppResult<UpstreamStream> {
        self.stream_chat_completion_with_timeout(backend, Duration::from_secs(60))
            .await
    }

    /// Include every backend eligible for the resolved model, across its load
    /// balancing group and nested fallback chains. Only a primary's own catalog
    /// establishes its context limit; fallback and ad-hoc route limits are unknown.
    async fn backend_candidate_plan(&self, requested_model: &str) -> BackendCandidatePlan {
        let Ok(catalog) = self.catalog() else {
            return BackendCandidatePlan {
                candidates: Vec::new(),
            };
        };
        let Some((resolution, _kind)) = catalog.resolve(requested_model) else {
            return BackendCandidatePlan {
                candidates: Vec::new(),
            };
        };
        let candidates = match resolution {
            RoutingResolution::Route { .. } => vec![BackendCandidate {
                context_limit: None,
            }],
            RoutingResolution::Catalog(candidate) => {
                let mut candidates = Vec::new();
                for candidate in self.balanced_candidates(&catalog, &candidate) {
                    let provider = &self.providers[candidate.provider_index];
                    let primary_limit = catalog.provider_catalogs[candidate.provider_index]
                        .context_limit_by_id
                        .get(&candidate.model_id)
                        .copied();
                    match candidate.target {
                        RoutingModelTarget::Primary => {
                            candidates.extend(
                                provider
                                    .client
                                    .backend_candidate_plan(&candidate.model_id)
                                    .await
                                    .candidates
                                    .into_iter()
                                    .enumerate()
                                    .map(|(index, _)| BackendCandidate {
                                        // Only the primary's own catalog establishes its context limit.
                                        context_limit: (index == 0)
                                            .then_some(primary_limit)
                                            .flatten(),
                                    }),
                            );
                        }
                        RoutingModelTarget::Fallback { .. } => {
                            candidates.push(BackendCandidate {
                                context_limit: None,
                            });
                        }
                    }
                }
                candidates
            }
        };
        BackendCandidatePlan { candidates }
    }

    async fn stream_chat_completion_with_timeout(
        &self,
        backend: &BackendChatRequest,
        request_timeout: Duration,
    ) -> AppResult<UpstreamStream> {
        let catalog = self.catalog()?;
        let (resolution, match_kind) = catalog
            .resolve(&backend.request.model)
            .ok_or_else(|| catalog.resolution_error(&backend.request.model))?;
        if let RoutingResolution::Route {
            route_provider_index,
            model_id,
        } = &resolution
        {
            let provider = self.route_provider(*route_provider_index)?;
            let routed_request = self.routed_request(backend, model_id, &provider.name, match_kind);
            return provider
                .client
                .stream_chat_completion_with_timeout(&routed_request, request_timeout)
                .await;
        }
        let RoutingResolution::Catalog(resolution) = resolution else {
            unreachable!("route resolution handled above");
        };
        // One pass per attempted provider. Only a load-balance group has more
        // than one: a member that fails before the first chunk in a way another
        // member may not is released and a sibling serving the same model is
        // reserved, each member at most once.
        let mut tried = Vec::new();
        let mut last_error = None;
        while let Some((candidate, reservation)) =
            self.reserve_provider(&catalog, &resolution, &tried)
        {
            let provider = self
                .providers
                .get(candidate.provider_index)
                .ok_or_else(|| {
                    AppError::internal("resolved upstream provider index was out of range")
                })?;
            let mut routed_request =
                self.routed_request(backend, &candidate.model_id, &provider.name, match_kind);
            routed_request.retry.sibling = self.sibling_remains(
                &catalog,
                &resolution,
                &reservation,
                candidate.provider_index,
                &tried,
            );
            let result = match candidate.target {
                RoutingModelTarget::Primary => {
                    provider
                        .client
                        .stream_chat_completion_with_timeout(&routed_request, request_timeout)
                        .await
                }
                RoutingModelTarget::Fallback {
                    failover_provider_index,
                } => {
                    provider
                        .client
                        .stream_chat_completion_with_timeout_from_provider(
                            failover_provider_index,
                            &routed_request,
                            request_timeout,
                        )
                        .await
                }
            };
            match result {
                Ok(stream) => {
                    return Ok(match reservation {
                        Some(reservation) => reservation.stream(stream),
                        None => stream,
                    });
                }
                Err(err) if Self::retries_group_sibling(&reservation, &err) => {
                    tracing::warn!(
                        provider = %provider.name,
                        error = %err,
                        "load-balanced upstream failed before the first chunk; trying another group member"
                    );
                    tried.push(candidate.provider_index);
                    last_error = Some(err);
                }
                Err(err) => return Err(err),
            }
        }
        Err(last_error.unwrap_or_else(|| {
            AppError::internal("no upstream provider was selected for dispatch")
        }))
    }

    async fn count_tokens(&self, backend: &BackendChatRequest) -> AppResult<Option<u64>> {
        let catalog = self.catalog()?;
        let (resolution, match_kind) = catalog
            .resolve(&backend.request.model)
            .ok_or_else(|| catalog.resolution_error(&backend.request.model))?;
        if let RoutingResolution::Route {
            route_provider_index,
            model_id,
        } = &resolution
        {
            let provider = self.route_provider(*route_provider_index)?;
            let routed = self.routed_request(backend, model_id, &provider.name, match_kind);
            return provider.client.count_tokens(&routed).await;
        }
        let RoutingResolution::Catalog(resolution) = resolution else {
            unreachable!("route resolution handled above");
        };
        let Some((resolution, _reservation)) = self.reserve_provider(&catalog, &resolution, &[])
        else {
            return Err(AppError::internal(
                "no upstream provider was selected for dispatch",
            ));
        };
        let provider = self
            .providers
            .get(resolution.provider_index)
            .ok_or_else(|| {
                AppError::internal("resolved upstream provider index was out of range")
            })?;
        let routed = self.routed_request(backend, &resolution.model_id, &provider.name, match_kind);
        match resolution.target {
            RoutingModelTarget::Primary => provider.client.count_tokens(&routed).await,
            RoutingModelTarget::Fallback {
                failover_provider_index,
            } => {
                provider
                    .client
                    .count_tokens_from_provider(failover_provider_index, &routed)
                    .await
            }
        }
    }

    async fn list_models(&self) -> AppResult<reqwest::Response> {
        models_response(&self.catalog()?.union_body(), None)
    }

    async fn proxy(&self, mut request: ProxyRequest) -> AppResult<ProxyResponse> {
        let catalog = self.catalog()?;
        let requested_model = std::mem::take(&mut request.model);
        let (resolution, match_kind) = catalog
            .resolve(&requested_model)
            .ok_or_else(|| catalog.resolution_error(&requested_model))?;
        if let RoutingResolution::Route {
            route_provider_index,
            model_id,
        } = &resolution
        {
            let provider = self.route_provider(*route_provider_index)?;
            log_model_resolution(&requested_model, model_id, &provider.name, match_kind);
            request.model = model_id.clone();
            return provider.client.proxy(request).await;
        }
        let RoutingResolution::Catalog(resolution) = resolution else {
            unreachable!("route resolution handled above");
        };
        // Same sibling retry as chat dispatch: no byte of the response has
        // reached the client when an attempt fails. A failed response is kept
        // so the last one can be relayed when every member fails.
        let mut tried = Vec::new();
        let mut last_outcome = None;
        while let Some((candidate, reservation)) =
            self.reserve_provider(&catalog, &resolution, &tried)
        {
            let provider = self
                .providers
                .get(candidate.provider_index)
                .ok_or_else(|| {
                    AppError::internal("resolved upstream provider index was out of range")
                })?;
            log_model_resolution(
                &requested_model,
                &candidate.model_id,
                &provider.name,
                match_kind,
            );
            request.model = candidate.model_id.clone();
            // A stream is held for its first event only when another group
            // member would take over a stream that opens with an error. The
            // sibling-retry rule decides that, as it decides the retry below.
            request.further_candidate = reservation.is_some()
                && UpstreamFailure::StreamError.retries_group_sibling()
                && self
                    .balanced_candidates(&catalog, &resolution)
                    .iter()
                    .any(|member| {
                        member.provider_index != candidate.provider_index
                            && !tried.contains(&member.provider_index)
                    });
            request.retry.sibling = self.sibling_remains(
                &catalog,
                &resolution,
                &reservation,
                candidate.provider_index,
                &tried,
            );
            let outcome = match candidate.target {
                RoutingModelTarget::Primary => provider.client.proxy(request.clone()).await,
                RoutingModelTarget::Fallback {
                    failover_provider_index,
                } => {
                    provider
                        .client
                        .proxy_from_provider(failover_provider_index, &request)
                        .await
                }
            };
            let failure = match &outcome {
                Ok(response) => response.failure,
                Err(error) => error.upstream_failure_kind(),
            };
            let outcome = match outcome {
                Ok(response) if failure.is_none() => {
                    return Ok(match reservation {
                        Some(reservation) => ProxyResponse {
                            body: reservation.stream(response.body),
                            ..response
                        },
                        None => response,
                    });
                }
                outcome => outcome,
            };
            let retries_sibling = reservation.is_some()
                && failure.is_some_and(UpstreamFailure::retries_group_sibling);
            if !retries_sibling {
                return outcome;
            }
            tracing::warn!(
                provider = %provider.name,
                failure = ?failure,
                "load-balanced upstream failed a forwarded request; trying another group member"
            );
            tried.push(candidate.provider_index);
            last_outcome = Some(outcome);
        }
        last_outcome.unwrap_or_else(|| {
            Err(AppError::internal(
                "no upstream provider was selected for dispatch",
            ))
        })
    }

    fn serves_natively(&self, model: &str, surface: ProxySurface) -> bool {
        let Ok(catalog) = self.catalog() else {
            return false;
        };
        match catalog.resolve(model) {
            Some((
                RoutingResolution::Route {
                    route_provider_index,
                    ..
                },
                _,
            )) => self
                .route_providers
                .get(route_provider_index)
                .is_some_and(|provider| provider.client.serves_natively(model, surface)),
            Some((RoutingResolution::Catalog(candidate), _)) => {
                self.balanced_candidates(&catalog, &candidate)
                    .iter()
                    .all(|candidate| {
                        let chain = &self.providers[candidate.provider_index].client;
                        match candidate.target {
                            RoutingModelTarget::Primary => chain.serves_natively(model, surface),
                            RoutingModelTarget::Fallback {
                                failover_provider_index,
                            } => chain.providers.get(failover_provider_index).is_some_and(
                                |provider| provider.client.serves_natively(model, surface),
                            ),
                        }
                    })
            }
            None => false,
        }
    }

    async fn supported_model_catalog(&self) -> AppResult<Vec<UpstreamModelEntry>> {
        // Built from the assembled union catalog directly rather than
        // re-serializing `union_body()` through `list_models()`: the union ids
        // are authoritative, and any context length is read from
        // `union_context_limit_by_id`, parsed once at assembly from the same
        // first-seen entries.
        let catalog = self.catalog()?;
        Ok(catalog
            .union_ids
            .iter()
            .map(|id| UpstreamModelEntry {
                id: id.clone(),
                context_limit: catalog.union_context_limit_by_id.get(id).copied(),
            })
            .collect())
    }

    fn endpoint_probers(&self) -> Vec<EndpointProber> {
        self.providers
            .iter()
            .map(|provider| &provider.client)
            .chain(self.route_providers.iter().map(|provider| &provider.client))
            .flat_map(UpstreamClient::endpoint_probers)
            .collect()
    }

    fn describe_upstreams(&self) -> Vec<UpstreamDescription> {
        self.describe_routing()
    }
}

/// Whole milliseconds of `duration`.
fn duration_ms(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

fn stream_timeout_error() -> AppError {
    AppError::upstream_failure("upstream stream timed out", UpstreamFailure::StreamTimeout)
}

fn timeout_upstream_stream(
    mut stream: UpstreamStream,
    request_timeout: Duration,
) -> UpstreamStream {
    Box::pin(async_stream::stream! {
        loop {
            match tokio::time::timeout(request_timeout, stream.next()).await {
                Ok(Some(chunk)) => yield chunk,
                Ok(None) => break,
                Err(_) => {
                    yield Err(stream_timeout_error());
                    break;
                }
            }
        }
    })
}

/// Hold a forwarded event stream until its first event has arrived. Returns
/// the chunks read so far and, when that event reports an error or the stream
/// ended without one, how the attempt failed. The wait is bounded by
/// `request_timeout`, like the wait for the first chunk of a chat stream.
///
/// Holding withholds the response headers and every byte before the first
/// event, keep-alive comments included, from the client. It is done only for
/// an attempt with `ProxyRequest::further_candidate`, where an error event can
/// still move the request to another upstream.
async fn peek_first_event(
    body: &mut ProxyBody,
    surface: ProxySurface,
    request_timeout: Duration,
) -> AppResult<(Vec<Bytes>, Option<UpstreamFailure>)> {
    let deadline = tokio::time::Instant::now() + request_timeout;
    let mut reader = SseEventReader::default();
    let mut buffered = Vec::new();
    loop {
        match tokio::time::timeout_at(deadline, body.next()).await {
            Err(_) => return Err(stream_timeout_error()),
            Ok(None) => return Ok((buffered, Some(UpstreamFailure::StreamError))),
            Ok(Some(Err(err))) => return Err(err),
            Ok(Some(Ok(chunk))) => {
                let mut first = None;
                reader.push(&chunk, |event| {
                    first.get_or_insert(event);
                });
                buffered.push(chunk);
                if let Some(event) = first {
                    return Ok((buffered, first_event_failure(surface, &event)));
                }
            }
        }
    }
}

/// End a forwarded event stream with a timeout error when no chunk arrives
/// within `request_timeout`. Chunks pass through unchanged.
fn timeout_proxy_body(
    stream: impl Stream<Item = Result<Bytes, AppError>> + Send + 'static,
    request_timeout: Duration,
) -> ProxyBody {
    Box::pin(async_stream::stream! {
        let mut stream = std::pin::pin!(stream);
        loop {
            match tokio::time::timeout(request_timeout, stream.next()).await {
                Ok(Some(Ok(chunk))) => yield Ok(chunk),
                Ok(Some(Err(err))) => {
                    yield Err(err);
                    break;
                }
                Ok(None) => break,
                Err(_) => {
                    yield Err(stream_timeout_error());
                    break;
                }
            }
        }
    })
}

/// Resolved per-model finalization policies, built once from config and shared
/// (cheap `Arc` clone) across all leaf clients. Each map is keyed by profile
/// name; the leaf looks up the policy for the model it actually POSTs to (after
/// routing/failover/exposed-alias remap), so a routed/failover target gets its
/// own model's family/kwargs/effort vocabulary rather than the request alias's.
///
/// The policies are resolved at the leaf rather than in the engine because the
/// leaf is the single point that knows the final `request.model`. The wire DTO
/// `ChatCompletionRequest` carries none of them.
#[derive(Clone, Default, Debug)]
pub struct BackendFinalizationPolicies {
    /// Names of the configured model profiles other than the `"*"` wildcard.
    /// Each policy map below is keyed by the subset of these names (and `"*"`)
    /// whose profile sets that attribute.
    pub profile_names: Arc<std::collections::BTreeSet<String>>,
    /// Per-model reasoning-effort policy (`reasoning_effort_map` + default).
    pub effort: Arc<std::collections::BTreeMap<String, crate::config::ReasoningEffortPolicy>>,
    /// Per-model `template_family` override (normalized `kimi`/`deepseek`).
    pub template_family: Arc<std::collections::BTreeMap<String, String>>,
    /// Global `template_family` fallback (normalized), applied when no per-model
    /// policy matches the final model.
    pub global_template_family: Option<String>,
    /// Per-model extends-merged `upstream_chat_kwargs`.
    pub upstream_chat_kwargs: Arc<std::collections::BTreeMap<String, JsonMap<String, Value>>>,
    /// Global `upstream_chat_kwargs` (base layer), merged under the per-model
    /// policy at the leaf.
    pub global_upstream_chat_kwargs: Arc<JsonMap<String, Value>>,
}

impl BackendFinalizationPolicies {
    /// Build the leaf finalization policies from config: effort map,
    /// `template_family` override, and `upstream_chat_kwargs` (global base +
    /// per-model). Built once at startup and shared (cheap `Arc` clone) across
    /// all leaf clients. `pub` so the test harness builds the same policies the
    /// production leaf receives.
    pub fn from_config(config: &crate::config::Config) -> Self {
        Self {
            profile_names: Arc::new(
                config
                    .model_profiles
                    .keys()
                    .filter(|name| name.as_str() != "*")
                    .cloned()
                    .collect(),
            ),
            effort: Arc::new(config.reasoning_effort_policies()),
            template_family: Arc::new(config.template_family_policies()),
            global_template_family: config.global_template_family(),
            upstream_chat_kwargs: Arc::new(config.upstream_chat_kwargs_policies()),
            global_upstream_chat_kwargs: Arc::new(config.global_upstream_chat_kwargs().clone()),
        }
    }

    /// The reasoning-effort policy of the profile that applies to the final
    /// provider `model` (see [`policy_for_model`]).
    pub(crate) fn effort_policy(
        &self,
        model: &str,
    ) -> Option<&crate::config::ReasoningEffortPolicy> {
        policy_for_model(&self.profile_names, &self.effort, model)
    }

    /// Resolve the `template_family` override for the final provider `model`:
    /// the value of the profile that applies to it (see [`policy_for_model`]),
    /// else the global fallback. `None` means sniff the model id instead.
    pub(crate) fn resolve_family_override(&self, model: &str) -> Option<String> {
        policy_for_model(&self.profile_names, &self.template_family, model)
            .cloned()
            .or_else(|| self.global_template_family.clone())
    }

    /// The extends-merged `upstream_chat_kwargs` for the final provider `model`:
    /// the kwargs of the profile that applies to it (see [`policy_for_model`])
    /// layered over the global base (the profile wins on conflict). Empty when
    /// neither applies.
    pub(crate) fn resolve_chat_kwargs(&self, model: &str) -> JsonMap<String, Value> {
        let mut merged = (*self.global_upstream_chat_kwargs).clone();
        if let Some(per_model) =
            policy_for_model(&self.profile_names, &self.upstream_chat_kwargs, model)
        {
            merge_json_maps(&mut merged, per_model);
        }
        merged
    }
}

/// The attribute `map` holds for the profile that applies to the final provider
/// `model`. The profile is chosen among all named profiles (`profile_names`),
/// not only those that set the attribute: the one whose name is `model` exactly
/// (case-sensitive), else the one sharing its canonical key
/// (case/punctuation-insensitive) when exactly one does — two would make the
/// pick order-dependent — else the `"*"` profile. A named profile that applies
/// but does not set the attribute yields `None`, so the caller uses the global
/// value and not the wildcard's.
pub(crate) fn policy_for_model<'a, V>(
    profile_names: &std::collections::BTreeSet<String>,
    map: &'a std::collections::BTreeMap<String, V>,
    model: &str,
) -> Option<&'a V> {
    let named = if profile_names.contains(model) {
        Some(model)
    } else {
        let key = canonical_model_key(model);
        let mut matches = profile_names
            .iter()
            .filter(|name| canonical_model_key(name) == key);
        match (matches.next(), matches.next()) {
            (Some(name), None) => Some(name.as_str()),
            _ => None,
        }
    };
    map.get(named.unwrap_or("*"))
}

/// Names the upstream provider that served a response. The engine allocates one
/// per response and shares it, through [`BackendChatRequest::serving`], with
/// every upstream request of that response. A bare leaf records `"primary"`; a
/// failover chain records the provider that produced the first chunk. The first
/// name recorded wins, so a later round cannot relabel the response.
#[derive(Debug, Default)]
pub struct ServingProvider {
    name: std::sync::OnceLock<String>,
}

impl ServingProvider {
    pub fn set(&self, provider: impl Into<String>) {
        let _ = self.name.set(provider.into());
    }

    pub fn get(&self) -> Option<&str> {
        self.name.get().map(String::as_str)
    }
}

/// Wrapper carrying finalization metadata that does not belong on the wire DTO
/// `ChatCompletionRequest`. Built by the engine before dispatch and finalized
/// at the leaf from per-model policies keyed by the final `request.model` after
/// routing/failover rewrite. Never crosses a serde boundary (no serde derives;
/// it is not serialized to the wire).
///
/// `pub` only because the `pub UpstreamClient` trait's `stream_chat_completion`
/// takes it (and `Gateway::upstream_client()` returns `Arc<dyn UpstreamClient>`
/// publicly, so the trait is `pub`). The crate is a binary gateway with no
/// external consumer; the wrapper is an internal seam, not a public API surface.
///
/// `client_chat_template_kwargs` is the client's explicit `chat_template_kwargs`
/// (from the inbound request `extra_body`), captured before any merge. It is not
/// re-derivable at the leaf: by the time the family default is applied,
/// `request.extra_body["chat_template_kwargs"]` already contains the global,
/// profile and provider merges, and re-asserting that blend over the forced
/// family default would defeat leak prevention (a provider/global
/// `thinking:false` would clobber Kimi's forced `thinking:true`). Threading the
/// pure client value lets the leaf re-overlay only the client's keys so an
/// explicit client value still wins over the family default (precedence:
/// config < family < effort-map < client).
///
/// `response_id` is the response's `resp_{uuid}` id and `serving` the shared
/// [`ServingProvider`] slot. Production sets them only at the engine's
/// `BackendChatRequest::new`; the failover/routing rebuilds carry them forward
/// so the same slot threads through the whole dispatch.
#[derive(Debug, Clone)]
pub struct BackendChatRequest {
    pub request: ChatCompletionRequest,
    pub client_chat_template_kwargs: Option<JsonMap<String, Value>>,
    /// Explicit Anthropic thinking state. `None` for native Chat/Responses
    /// requests; `Some` lets the final provider leaf select family-correct
    /// template kwargs after routing and failover model rewrites.
    pub thinking_override: Option<bool>,
    /// The response's `resp_{uuid}` id, used to key the leaf's debug-UI
    /// `UpstreamRequest` event. `None` outside the engine path (tests).
    pub response_id: Option<String>,
    /// Shared slot naming the provider that serves this response. Allocated per
    /// response by the engine; the bare leaf or the failover layer fills it.
    pub serving: Option<Arc<ServingProvider>>,
    /// Set by the failover and routing layers for each attempt.
    pub retry: RetryHint,
}

impl BackendChatRequest {
    /// Wrap a wire request with the client's explicit `chat_template_kwargs`
    /// (captured pre-merge by the engine), the response id, and the shared
    /// serving-provider slot. The leaf resolves family/kwargs from policies keyed
    /// by `request.model` inside `finalize_request_for_backend`. The engine is the
    /// only production caller that sets `response_id` and `serving`; test helpers
    /// pass `None` for both.
    pub fn new(
        request: ChatCompletionRequest,
        client_chat_template_kwargs: Option<JsonMap<String, Value>>,
        response_id: Option<String>,
        serving: Option<Arc<ServingProvider>>,
    ) -> Self {
        Self {
            request,
            client_chat_template_kwargs,
            thinking_override: None,
            response_id,
            serving,
            retry: RetryHint::default(),
        }
    }

    pub fn with_thinking_override(mut self, thinking: Option<bool>) -> Self {
        self.thinking_override = thinking;
        self
    }
}

/// Backend chat-template contract a model speaks. vLLM/SGLang expose
/// reasoning through different `chat_template_kwargs` per model family, so we
/// inject the right knobs.
///
/// Detection + injection live in the upstream client rather than in the
/// engine: routing/failover/exposed-alias paths rewrite the actual provider
/// model after the engine resolves its model (`request_for_provider` /
/// `RoutingUpstreamClient::stream_chat_completion_with_timeout`). Sniffing the
/// family from the engine's model would send e.g. Kimi kwargs to a DeepSeek
/// fallback (or none to a Kimi fallback). The leaf is the single point that
/// always sees the final `request.model` with provider `upstream_chat_kwargs`
/// already merged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ModelFamily {
    Kimi,
    DeepSeek,
}

/// Resolve the backend family for the final provider model. An explicit
/// `template_family` override (already normalized to `kimi`/`deepseek`) wins;
/// otherwise sniff the model id case-insensitively. The concrete provider model
/// is authoritative — a stale configured `upstream_model`, an exposed alias, or
/// a failover remap must not push real DeepSeek traffic through Kimi mutation.
///
/// Returns `None` for anything unrecognized: the gateway serves arbitrary
/// OpenAI-compatible upstreams (glm, qwen, gpt, ...), which must not receive
/// DeepSeek's `enable_thinking`.
pub(crate) fn detect_model_family(
    resolved_model: &str,
    family_override: Option<&str>,
) -> Option<ModelFamily> {
    match family_override {
        Some("kimi") => return Some(ModelFamily::Kimi),
        Some("deepseek") => return Some(ModelFamily::DeepSeek),
        _ => {}
    }
    let name = resolved_model.to_ascii_lowercase();
    if name.contains("kimi") {
        Some(ModelFamily::Kimi)
    } else if name.contains("deepseek") {
        Some(ModelFamily::DeepSeek)
    } else {
        None
    }
}

/// Finalize the chat request the backend will receive, at the leaf — the single
/// point that knows the final provider `model` after routing/failover/exposed-
/// alias remap. Resolves and applies that model's `upstream_chat_kwargs` (global
/// base + per-model policy, request-wins), its `template_family` override (per-
/// model policy else global), its reasoning-effort policy, then injects family
/// `chat_template_kwargs`. `request.reasoning_effort` arrives raw (lowering does
/// not clamp); here it is either mapped or clamped.
///
/// Mapped: the per-model `reasoning_effort_map` produces a fragment, so the
/// top-level field is cleared (the fragment relays effort via
/// chat_template_kwargs; a leftover top-level value would be ignored by GLM or
/// seed a contradictory DeepSeek setdefault), then the fragment is applied after
/// family so it overrides family defaults.
///
/// Unmapped: clamped to the OpenAI-compatible `none`/`low`/`high` vocabulary.
///
/// The engine's pre-flight input-token estimate omits `reasoning_effort`
/// entirely, so neither clearing nor clamping here perturbs its lower bound.
///
/// `pub` so the integration-test mock upstreams mirror the production leaf.
pub fn finalize_request_for_backend(
    backend: &mut BackendChatRequest,
    policies: &BackendFinalizationPolicies,
) {
    let request = &mut backend.request;
    // 1. Per-model `upstream_chat_kwargs` (global base + per-model policy),
    //    gap-filling into `extra_body` (request-wins: keys already set by the
    //    engine's request-extra merge or by `request_for_provider`'s provider
    //    kwargs are preserved). The kwargs are resolved against the final
    //    model, so a routed/failover cross-family target gets its own kwargs,
    //    not the alias's.
    merge_chat_kwargs_gap_fill(request, &policies.resolve_chat_kwargs(&request.model));
    // 2. Reasoning effort: map (→ fragment, top-level cleared) or clamp.
    let effort_policy = policies.effort_policy(&request.model);
    let fragment = reasoning_effort_fragment(
        policies,
        &request.model,
        request.reasoning_effort.as_deref(),
    );
    let effective_thinking = backend.thinking_override.map(|enabled| {
        enabled
            && !request
                .reasoning_effort
                .as_deref()
                .is_some_and(|effort| effort.trim().eq_ignore_ascii_case("none"))
            && !fragment.as_ref().is_some_and(fragment_disables_thinking)
    });
    request.reasoning_effort = if fragment.is_some() {
        None
    } else if effort_policy.is_some_and(|policy| policy.upstream_reasoning.is_some()) {
        request
            .reasoning_effort
            .as_deref()
            .map(str::trim)
            .filter(|effort| !effort.is_empty())
            .map(str::to_string)
    } else {
        clamp_reasoning_effort(request.reasoning_effort.as_deref())
    };
    backend.thinking_override = effective_thinking;
    // 3. Family kwargs from the final model + resolved override.
    apply_family_chat_template_kwargs(backend, policies);
    // 4. Effort fragment after family (effort-map > family default).
    if let Some(fragment) = fragment {
        apply_reasoning_effort_fragment(backend, &fragment);
    }
    // 5. Anthropic thinking intent is dynamic. A typed profile can select a
    // custom template parameter/value; otherwise use the upstream default on
    // generic and DeepSeek backends. Kimi deliberately keeps its parser-side
    // thinking enabled to prevent raw chain-of-thought leakage, with response
    // suppression handling a client-side off request.
    apply_profile_thinking_kwarg(backend, policies);
}

fn fragment_disables_thinking(fragment: &Value) -> bool {
    fragment
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .is_some_and(|effort| effort.eq_ignore_ascii_case("none"))
        || fragment
            .get("chat_template_kwargs")
            .and_then(Value::as_object)
            .is_some_and(|kwargs| {
                kwargs.get("enable_thinking") == Some(&Value::Bool(false))
                    || kwargs.get("thinking") == Some(&Value::Bool(false))
            })
}

fn apply_profile_thinking_kwarg(
    backend: &mut BackendChatRequest,
    policies: &BackendFinalizationPolicies,
) {
    let Some(enabled) = backend.thinking_override else {
        return;
    };
    let reasoning_config = policies
        .effort_policy(&backend.request.model)
        .and_then(|policy| policy.upstream_reasoning.as_ref());
    let family_override = policies.resolve_family_override(&backend.request.model);
    let family = detect_model_family(&backend.request.model, family_override.as_deref());
    let (name, value) = if let Some(config) = reasoning_config {
        (
            config.thinking_param_name.clone(),
            config.thinking_param_value(enabled).clone(),
        )
    } else {
        if family == Some(ModelFamily::Kimi) {
            return;
        }
        ("enable_thinking".to_string(), Value::Bool(enabled))
    };
    let entry = backend
        .request
        .extra_body
        .entry("chat_template_kwargs".to_string())
        .or_insert_with(|| Value::Object(JsonMap::new()));
    if !entry.is_object() {
        *entry = Value::Object(JsonMap::new());
    }
    if let Value::Object(kwargs) = entry {
        // The Anthropic request explicitly states thinking on/off, so it wins
        // over static profile and client passthrough defaults.
        kwargs.insert(name, value);
    }
}

/// Merge `upstream_chat_kwargs` `defaults` into the request `extra_body` with
/// request-wins semantics. The single gap-fill helper shared by both the
/// leaf-finalize path (`finalize_request_for_backend`, per-model kwargs) and the
/// provider-fallback path (`request_for_provider`, provider kwargs): a key
/// already explicitly set on the request (typed field or `extra_body`) is
/// preserved; a configured default fills the gap. Deep-merge nested objects so a
/// configured object composes with a request object rather than clobbering
/// sibling keys. The max-token-alias skip is always applied (no-op when the
/// client expressed no alias), so the alias-collision guard protects both paths.
fn merge_chat_kwargs_gap_fill(
    request: &mut ChatCompletionRequest,
    defaults: &JsonMap<String, Value>,
) {
    // Max-token aliases (`max_tokens`/`max_output_tokens`/`max_completion_tokens`)
    // are one logical knob. If the client expressed any of them (typed
    // `max_output_tokens` or an alias in `request.extra_body`), skip all of them
    // from the configured defaults so a stale config alias cannot land alongside
    // the explicit request value and shadow it (mirrors the engine's
    // `remove_defaults_shadowed_by_request_extra`).
    let max_token_requested = request.max_output_tokens.is_some()
        || MAX_TOKEN_ALIAS_KEYS
            .iter()
            .any(|alias| request.extra_body.contains_key(*alias));
    for (key, value) in defaults {
        if max_token_requested && MAX_TOKEN_ALIAS_KEYS.contains(&key.as_str()) {
            continue;
        }
        if key == "parallel_tool_calls" {
            if request.parallel_tool_calls.is_none() {
                request.parallel_tool_calls = value.as_bool();
            }
            continue;
        }
        if chat_request_field_is_set(request, key) {
            continue;
        }
        match request.extra_body.get_mut(key) {
            Some(existing) => merge_json_value_preserve_destination(existing, value),
            None => {
                request.extra_body.insert(key.clone(), value.clone());
            }
        }
    }
}

/// Clamp a raw reasoning-effort level to the OpenAI-compatible vocabulary a
/// mapless backend understands: `none`/`low` pass through, everything else
/// (`medium`/`high`/`xhigh`/`max`/unknown) collapses to `high`. This is the
/// model-agnostic default for backends without a `reasoning_effort_map`.
fn clamp_reasoning_effort(effort: Option<&str>) -> Option<String> {
    let level = effort.map(str::trim).filter(|level| !level.is_empty())?;
    let clamped = match level.to_ascii_lowercase().as_str() {
        "none" => "none",
        "low" => "low",
        _ => "high",
    };
    Some(clamped.to_string())
}

/// Resolve the reasoning-effort fragment for the final provider `model` and the
/// raw client effort level, or `None` when the model has no policy or the level
/// (after defaulting) is not mapped. The policy is the one
/// [`BackendFinalizationPolicies::effort_policy`] selects for the model.
pub(crate) fn reasoning_effort_fragment(
    policies: &BackendFinalizationPolicies,
    model: &str,
    raw_effort: Option<&str>,
) -> Option<Value> {
    let policy = policies.effort_policy(model)?;
    let level = raw_effort
        .map(str::trim)
        .filter(|level| !level.is_empty())
        .map(str::to_ascii_lowercase)
        .or_else(|| policy.default.clone())?;
    policy
        .map
        .get(&level)
        .or_else(|| policy.map.get("*"))
        .cloned()
}

/// Apply a resolved reasoning-effort `fragment` to the request at the leaf, with
/// precedence config < family < effort-map < client. The fragment is deep-merged
/// prefer-source into `extra_body` (so it overrides configured/family defaults
/// already present in `chat_template_kwargs`; a static configured default must
/// not block a per-request mapping), then the client's own explicit
/// `chat_template_kwargs` are re-asserted so an inbound client value still
/// wins. Call after `apply_family_chat_template_kwargs`.
pub fn apply_reasoning_effort_fragment(backend: &mut BackendChatRequest, fragment: &Value) {
    let Value::Object(fragment) = fragment else {
        return;
    };
    let request = &mut backend.request;
    for (key, value) in fragment {
        match request.extra_body.get_mut(key) {
            Some(existing) => merge_json_value_prefer_source(existing, value),
            None => {
                request.extra_body.insert(key.clone(), value.clone());
            }
        }
    }
    // Re-assert the client's explicit chat_template_kwargs over the effort-map
    // fragment (precedence: client > effort-map).
    if let Some(client_kwargs) = &backend.client_chat_template_kwargs
        && let Some(Value::Object(kwargs)) = request.extra_body.get_mut("chat_template_kwargs")
    {
        for (key, value) in client_kwargs {
            match kwargs.get_mut(key) {
                Some(existing) => merge_json_value_prefer_source(existing, value),
                None => {
                    kwargs.insert(key.clone(), value.clone());
                }
            }
        }
    }
}

/// Inject family-specific `chat_template_kwargs` into the request `extra_body`
/// from the final provider model + resolved `template_family` override. Composes
/// with (does not clobber) the already-merged configured/provider
/// `upstream_chat_kwargs`, and re-overlays the client's explicit
/// `chat_template_kwargs` last so an explicit request value still wins over a
/// forced family default. A no-op when the family is unrecognized.
///
/// Public so the integration test harness's mock upstream can mirror the
/// production leaf and record the request the backend would actually receive.
pub fn apply_family_chat_template_kwargs(
    backend: &mut BackendChatRequest,
    policies: &BackendFinalizationPolicies,
) {
    let family_override = policies.resolve_family_override(&backend.request.model);
    let Some(family) = detect_model_family(&backend.request.model, family_override.as_deref())
    else {
        return;
    };
    let thinking_override = backend.thinking_override;
    let request = &mut backend.request;
    let reasoning_effort = request.reasoning_effort.clone();
    let entry = request
        .extra_body
        .entry("chat_template_kwargs".to_string())
        .or_insert_with(|| Value::Object(JsonMap::new()));
    let kwargs = match entry {
        Value::Object(kwargs) => kwargs,
        // A non-object configured `chat_template_kwargs` is malformed; replace
        // it with a fresh object rather than silently no-op'ing.
        other => {
            *other = Value::Object(JsonMap::new());
            other.as_object_mut().expect("just set to object")
        }
    };
    write_family_kwargs(kwargs, family, &reasoning_effort, thinking_override);
    // Request-supplied keys win over the forced family default (request
    // `extra_body` beats configured/injected defaults). Deep-merge so a
    // nested client object overlays the already-merged family/provider object
    // leaf-by-leaf (client wins on conflicts) instead of clobbering sibling keys
    // that came from the deep-merge of configured/provider defaults.
    if let Some(client_kwargs) = &backend.client_chat_template_kwargs {
        for (key, value) in client_kwargs {
            match kwargs.get_mut(key) {
                Some(existing) => merge_json_value_prefer_source(existing, value),
                None => {
                    kwargs.insert(key.clone(), value.clone());
                }
            }
        }
    }
}

/// Recursively overlay `source` onto `destination`, with `source` (the
/// client/request value) winning on conflicting leaves while sibling keys
/// present only in `destination` are preserved. Mirror of
/// `merge_json_value_preserve_destination` with the precedence flipped.
pub(crate) fn merge_json_value_prefer_source(destination: &mut Value, source: &Value) {
    if let Value::Object(destination_object) = destination
        && let Value::Object(source_object) = source
    {
        for (key, source_value) in source_object {
            match destination_object.get_mut(key) {
                Some(destination_value) => {
                    merge_json_value_prefer_source(destination_value, source_value);
                }
                None => {
                    destination_object.insert(key.clone(), source_value.clone());
                }
            }
        }
        return;
    }
    *destination = source.clone();
}

pub(crate) fn write_family_kwargs(
    kwargs: &mut JsonMap<String, Value>,
    family: ModelFamily,
    reasoning_effort: &Option<String>,
    thinking_override: Option<bool>,
) {
    match family {
        ModelFamily::Kimi => {
            // Kimi K2 templates read `thinking`/`preserve_thinking` (bools),
            // not the DeepSeek vars. Strip the DeepSeek-only keys so a stale
            // configured default for the wrong family can't leak through.
            for key in ["enable_thinking", "clear_thinking", "reasoning_effort"] {
                kwargs.remove(key);
            }
            // Force thinking on unconditionally — even when the client did not
            // request reasoning. With `thinking=false` the vLLM kimi parser
            // falls through to the identity parser and leaks the raw chain of
            // thought (plus a stray `</think>`) into `content`. `thinking=true`
            // routes it to `delta.reasoning`, which response adapters forward in
            // their protocol-native reasoning shape. This intentionally
            // overrides a configured default; an explicit request
            // `chat_template_kwargs.thinking` still wins (re-overlaid after).
            kwargs.insert("thinking".to_string(), Value::Bool(true));
            kwargs.insert("preserve_thinking".to_string(), Value::Bool(true));
        }
        ModelFamily::DeepSeek => {
            // DeepSeek reads `enable_thinking` (+ `reasoning_effort`). Use
            // setdefault semantics: respect any configured default, and don't
            // fight the separately-handled top-level `reasoning_effort`.
            if let Some(thinking) = thinking_override {
                kwargs.insert("enable_thinking".to_string(), Value::Bool(thinking));
            } else {
                kwargs.entry("enable_thinking").or_insert(Value::Bool(true));
            }
            if let Some(effort) = reasoning_effort
                .as_deref()
                .map(str::trim)
                .filter(|effort| !effort.is_empty())
            {
                kwargs
                    .entry("reasoning_effort")
                    .or_insert_with(|| Value::String(effort.to_string()));
            }
        }
    }
}

fn chat_request_field_is_set(request: &ChatCompletionRequest, key: &str) -> bool {
    match key {
        "model" | "messages" | "stream" => true,
        "parallel_tool_calls" => request.parallel_tool_calls.is_some(),
        "tools" => request.tools.is_some(),
        "tool_choice" => request.tool_choice.is_some(),
        "reasoning_effort" => request.reasoning_effort.is_some(),
        "response_format" => request.response_format.is_some(),
        "stream_options" => request.stream_options.is_some(),
        "temperature" => request.temperature.is_some(),
        "top_p" => request.top_p.is_some(),
        "max_tokens" | "max_output_tokens" | "max_completion_tokens" => {
            request.max_output_tokens.is_some()
        }
        "frequency_penalty" => request.frequency_penalty.is_some(),
        "presence_penalty" => request.presence_penalty.is_some(),
        "stop" => request.stop.is_some(),
        _ => false,
    }
}

/// Max-token alias keys that can coexist with the typed `max_output_tokens`
/// field inside the flattened `extra_body`. The engine treats these as one
/// logical knob when it drops shadowed defaults; the leaf shrink-and-retry
/// must strip all of them so a stale oversized alias cannot override the
/// reduced typed `max_tokens` on the retried request.
pub(crate) const MAX_TOKEN_ALIAS_KEYS: [&str; 3] =
    ["max_tokens", "max_output_tokens", "max_completion_tokens"];

/// Remove every max-token alias from `extra_body` so only the typed,
/// reduced `max_output_tokens` (serialized as `max_tokens`) applies on retry.
fn remove_max_token_aliases(extra_body: &mut std::collections::BTreeMap<String, Value>) {
    for key in MAX_TOKEN_ALIAS_KEYS {
        extra_body.remove(key);
    }
}

pub(crate) fn merge_json_value_preserve_destination(destination: &mut Value, source: &Value) {
    if let Value::Object(destination_object) = destination
        && let Value::Object(source_object) = source
    {
        for (key, source_value) in source_object {
            match destination_object.get_mut(key) {
                Some(destination_value) => {
                    merge_json_value_preserve_destination(destination_value, source_value);
                }
                None => {
                    destination_object.insert(key.clone(), source_value.clone());
                }
            }
        }
    }
}

fn proxy_body_model(body: &Bytes) -> Option<String> {
    serde_json::from_slice::<Value>(body)
        .ok()
        .and_then(|value| {
            value
                .get("model")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|model| !model.is_empty())
                .map(ToString::to_string)
        })
}

fn proxy_body_with_model(body: Bytes, model: &str) -> Bytes {
    let Ok(mut value) = serde_json::from_slice::<Value>(&body) else {
        return body;
    };
    let Some(object) = value.as_object_mut() else {
        return body;
    };
    object.insert("model".to_string(), Value::String(model.to_string()));
    serde_json::to_vec(&value).map(Bytes::from).unwrap_or(body)
}

pub(crate) fn canonical_model_key(model: &str) -> String {
    model
        .trim()
        .chars()
        .filter(|ch| ch.is_ascii_alphanumeric())
        .map(|ch| ch.to_ascii_lowercase())
        .collect()
}

fn copy_proxy_request_headers(mut request: RequestBuilder, headers: &HeaderMap) -> RequestBuilder {
    for (name, value) in headers {
        if should_proxy_request_header(name) {
            request = request.header(name.clone(), value.clone());
        }
    }
    request
}

/// Whether a client request header is forwarded to an upstream. Hop-by-hop
/// headers, the headers the HTTP client sets itself, and everything that
/// carries a client credential stay behind: the upstream is addressed with its
/// own configured key.
fn should_proxy_request_header(name: &HeaderName) -> bool {
    !is_hop_by_hop_header(name)
        && ![
            "authorization",
            "x-api-key",
            "api-key",
            "cookie",
            "host",
            "content-length",
        ]
        .iter()
        .any(|blocked| header_name_eq(name, blocked))
}

/// Small fixed reserve subtracted from the context window when recomputing the
/// completion budget for an exact-token overflow error.
const CONTEXT_RETRY_MARGIN: i64 = 100;
/// Larger reserve used when the reported input-token count is only a lower
/// bound (vLLM's "prompt contains at least N input tokens"). The real prompt is
/// at least that large, so a wider margin avoids chasing a one-token-over
/// boundary across retries.
const CONTEXT_LOWER_BOUND_RETRY_MARGIN: i64 = 1024;

/// A structured decision to retry an upstream request after a context/
/// completion token-limit overflow, carrying the recomputed completion budget.
///
/// `max_completion_tokens` is already clamped to the configured minimum floor;
/// callers reduce the request's `max_completion_tokens` to this value and retry
/// exactly once.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContextOverflowRetry {
    /// Recomputed `max_completion_tokens` for the retry (>= the min floor).
    pub max_completion_tokens: i64,
    /// The model's context window as reported by the error body.
    pub ctx_limit: i64,
    /// Input/prompt tokens parsed from the error body, when available.
    pub input_tokens: Option<i64>,
    /// Which overflow shape matched: `"completion_limit"` or `"context_limit"`.
    pub reason: &'static str,
    /// True when `input_tokens` is a lower bound ("prompt contains at least N").
    pub input_tokens_is_lower_bound: bool,
}

fn context_retry_completion_budget(
    ctx_limit: i64,
    input_tokens: Option<i64>,
    min_completion_tokens: i64,
    input_tokens_is_lower_bound: bool,
) -> i64 {
    let margin = if input_tokens_is_lower_bound {
        CONTEXT_LOWER_BOUND_RETRY_MARGIN
    } else {
        CONTEXT_RETRY_MARGIN
    };
    let available = ctx_limit - margin - input_tokens.unwrap_or(0);
    available.max(min_completion_tokens)
}

/// vLLM/SGLang output-only limit:
/// `max_completion_tokens=X cannot be greater than max_model_len=Y`.
///
/// The literal `cannot be greater than` comparison is pinned between the two
/// anchored fields. A bare `.*?` there would also match an unrelated validation
/// body that merely names both fields with numbers (e.g.
/// "max_completion_tokens=N is not allowed together with max_model_len=N");
/// requiring the actual overflow comparison — the exact wording this shape
/// always carries — rejects that false positive while still matching every
/// genuine overflow. Group 1 = requested completion tokens (presence enforces
/// the shape), group 2 = `max_model_len` (the ctx limit).
static COMPLETION_LIMIT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?is)max_completion_tokens\s*=\s*([\d,]+).*?cannot be greater than.*?max_model_len\D*([\d,]+)",
    )
    .expect("completion-limit overflow regex is valid")
});

/// vLLM combined input+output limit:
/// `maximum context length is X. However, you requested Y output tokens and
/// your prompt contains [at least] Z input tokens`.
///
/// The tight `requested\s*([\d,]+)\s*output tokens` adjacency (only whitespace
/// between `requested`, the number and `output tokens`) is what rejects bodies
/// that merely contain the bare words out of shape. Group 1 = ctx limit,
/// group 2 = requested output tokens, group 3 (named `lower_bound`) = the
/// optional ` at least` qualifier, group 4 = input tokens.
static VLLM_COMBINED_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?is)maximum context length is\s*([\d,]+).*?requested\s*([\d,]+)\s*output tokens.*?prompt contains(?P<lower_bound>\s+at least)?\s*([\d,]+)\s*input tokens",
    )
    .expect("vLLM combined overflow regex is valid")
});

/// OpenAI-compatible/SGLang shape:
/// `maximum context length is X tokens. However, you requested Y tokens
/// (Z in the messages, W in the completion)`.
/// The canonical OpenAI wording uses `in the prompt` rather than `in the
/// messages`.
///
/// The literal `\(` before the input count and the tight
/// `requested\s*([\d,]+)\s*tokens` adjacency, plus the required
/// `... in the completion` half, reject bodies that only echo the input-side
/// phrase or carry the clauses out of order. Group 1 = ctx limit, group 3 =
/// input tokens.
static OPENAI_COMPATIBLE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?is)maximum context length is\s*([\d,]+).*?requested\s*([\d,]+)\s*tokens.*?\(([\d,]+)\s*in (?:the )?(?:messages|prompt).*?([\d,]+)\s*in (?:the )?(?:completion|output)",
    )
    .expect("OpenAI-compatible overflow regex is valid")
});

/// vLLM/SGLang newer shape:
/// `Requested token count exceeds the model's maximum context length of X
/// tokens. You requested a total of Y tokens: Z tokens from the input messages
/// and W tokens for the completion`.
///
/// The pattern opens with this shape's distinctive leading literal
/// `requested token count exceeds`. That phrase is the unique opening sentence
/// this overflow always carries; an unrelated 4xx that merely echoes the
/// generic `maximum context length of …` + `requested a total of N tokens`
/// anchors (e.g. a validation/diagnostics body rejecting some other field)
/// does not contain it. Requiring it before the anchors rejects that false
/// positive while still matching every genuine overflow. Group 1 = ctx limit,
/// group 3 = input tokens.
static REQUESTED_TOTAL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?is)requested token count exceeds.*?maximum context length of\s*([\d,]+)\s*tokens.*?requested a total of\s*([\d,]+)\s*tokens.*?([\d,]+)\s*tokens from (?:the )?(?:input messages|messages|prompt).*?([\d,]+)\s*tokens for (?:the )?(?:completion|output)",
    )
    .expect("requested-total overflow regex is valid")
});

/// Coarse, deterministic, conservative lower-bound estimate of the input tokens
/// the leaf POSTs for `request`, mirroring `engine::estimate_input_tokens`.
/// Used only by the shrink-and-retry's `COMPLETION_LIMIT_RE` shape (an
/// output-only `max_model_len` error that reports the context window but not
/// the prompt size); without it the retry budget would be `ctx_limit - margin`,
/// ignoring the prompt and re-overflowing. `ceil(serialized_bytes / 4)` is the
/// same ~4-bytes-per-token heuristic the engine uses — not a tokenizer. It
/// runs on the sanitized, post-`finalize_request_for_backend` request, so it
/// accounts for any family/effort kwargs merged at the leaf. The other overflow
/// shapes extract the real input count from the error body and ignore this.
fn estimate_leaf_input_tokens(request: &ChatCompletionRequest) -> i64 {
    let bytes = serde_json::to_vec(request).map(|v| v.len()).unwrap_or(0);
    bytes.div_ceil(4) as i64
}

/// Parse a non-streaming upstream error body for a context/completion
/// token-limit overflow and compute the reduced completion budget for a retry.
///
/// Returns `None` for any error text that is not a recognizable token-limit
/// overflow, so the original error is surfaced unchanged (no retry).
///
/// `estimated_input_tokens` supplies the prompt size for the completion-only
/// (`max_model_len`) shape, which does not itself report the input size; the
/// leaf upstream path passes a local estimate from the sanitized request (see
/// [`estimate_leaf_input_tokens`]).
///
/// Each shape is matched by a precompiled anchored [`Regex`], and token counts
/// are extracted from the capture groups (commas stripped before parsing).
pub fn classify_context_overflow(
    error_body: &str,
    min_completion_tokens: i64,
    estimated_input_tokens: Option<i64>,
) -> Option<ContextOverflowRetry> {
    // vLLM/SGLang output-only limit (group 2 = max_model_len = ctx limit).
    if let Some(captures) = COMPLETION_LIMIT_RE.captures(error_body) {
        let ctx_limit = parse_token_count(&captures[2]);
        return Some(ContextOverflowRetry {
            max_completion_tokens: context_retry_completion_budget(
                ctx_limit,
                estimated_input_tokens,
                min_completion_tokens,
                false,
            ),
            ctx_limit,
            input_tokens: estimated_input_tokens,
            reason: "completion_limit",
            input_tokens_is_lower_bound: false,
        });
    }

    // vLLM combined input+output limit. Groups: 1 = ctx limit, 2 = requested
    // output tokens, 3 (named `lower_bound`) = the optional " at least"
    // qualifier, 4 = input tokens. The `lower_bound` group is a numbered slot in
    // its own right (Rust `regex` counts named captures positionally), so the
    // input count is group 4, not 3.
    if let Some(captures) = VLLM_COMBINED_RE.captures(error_body) {
        let ctx_limit = parse_token_count(&captures[1]);
        let input_tokens = parse_token_count(&captures[4]);
        let is_lower_bound = captures.name("lower_bound").is_some();
        return Some(ContextOverflowRetry {
            max_completion_tokens: context_retry_completion_budget(
                ctx_limit,
                Some(input_tokens),
                min_completion_tokens,
                is_lower_bound,
            ),
            ctx_limit,
            input_tokens: Some(input_tokens),
            reason: "context_limit",
            input_tokens_is_lower_bound: is_lower_bound,
        });
    }

    // OpenAI-compatible/SGLang and the newer "requested a total of" shape both
    // report ctx limit in group 1 and input tokens in group 3.
    if let Some(captures) = OPENAI_COMPATIBLE_RE
        .captures(error_body)
        .or_else(|| REQUESTED_TOTAL_RE.captures(error_body))
    {
        let ctx_limit = parse_token_count(&captures[1]);
        let input_tokens = parse_token_count(&captures[3]);
        return Some(ContextOverflowRetry {
            max_completion_tokens: context_retry_completion_budget(
                ctx_limit,
                Some(input_tokens),
                min_completion_tokens,
                false,
            ),
            ctx_limit,
            input_tokens: Some(input_tokens),
            reason: "context_limit",
            input_tokens_is_lower_bound: false,
        });
    }

    None
}

/// Parse a comma-grouped integer token count from a regex capture (e.g.
/// "202,752" -> 202752).
fn parse_token_count(group: &str) -> i64 {
    group
        .chars()
        .filter(|ch| ch.is_ascii_digit())
        .collect::<String>()
        .parse()
        .unwrap_or(0)
}

/// Convert an already-confirmed-success upstream response into the parsed SSE
/// chunk stream. The first chunk is only produced lazily by the returned
/// stream, so the context-overflow retry (which happens before this is called)
/// remains strictly pre-first-chunk.
async fn stream_success_response(
    response: reqwest::Response,
    max_sse_frame_bytes: usize,
) -> AppResult<UpstreamStream> {
    // Bound the upstream SSE read before `eventsource()` parses it. The
    // `eventsource-stream` parser accumulates bytes into an internal
    // `String`/`Vec` buffer and only flushes on an event boundary (a blank
    // line); a hostile/buggy upstream streaming an oversized or never-terminated
    // frame would grow that buffer without bound (OOM). `bounded_sse_byte_stream`
    // caps the bytes accumulated since the last boundary and surfaces a clean
    // `AppError` before the parser can over-accumulate. The configured request-body
    // cap in `http.rs` is inbound-only and does not cover this response path.
    let bounded = bounded_sse_byte_stream(response.bytes_stream(), max_sse_frame_bytes);
    let stream = bounded.eventsource().filter_map(|result| async move {
        match result {
            Ok(event) if event.data == "[DONE]" => None,
            Ok(event) => Some(parse_chat_sse_data(&event.data)),
            // The bounded adapter surfaces the frame-cap rejection through the
            // transport-error channel as an already-formed `AppError` (its
            // `Display` carries the cap message); other transport errors are
            // wrapped here. Either way the model output is never silently
            // truncated — the stream ends in an error item.
            Err(err) => Some(Err(AppError::upstream_failure(
                format!("failed to read upstream SSE: {err}"),
                UpstreamFailure::StreamError,
            ))),
        }
    });
    Ok(Box::pin(stream))
}

fn parse_chat_sse_data(data: &str) -> AppResult<ChatCompletionChunk> {
    parse_chat_completion_chunk(data).map_err(|err| {
        if let Ok(mut value) = serde_json::from_str::<Value>(data)
            && let Some(error) = value.get("error").filter(|error| !error.is_null())
        {
            // An `invalid_request_error` frame rejects the request itself; any
            // other error frame is a failure of the stream.
            let failure =
                if error.get("type").and_then(Value::as_str) == Some("invalid_request_error") {
                    UpstreamFailure::StreamRequestRejected
                } else {
                    UpstreamFailure::StreamError
                };
            crate::redaction::redact_payload_secrets_in_value(&mut value);
            return AppError::upstream_failure(
                format!(
                    "upstream chat stream error: {}",
                    redact_and_truncate_error_body(&value.to_string(), 500)
                ),
                failure,
            );
        }
        AppError::upstream_failure(
            format!(
                "failed to parse upstream chat chunk: {err}; payload={}",
                redact_and_truncate_error_body(data, 500)
            ),
            UpstreamFailure::StreamError,
        )
    })
}

fn parse_chat_completion_chunk(data: &str) -> Result<ChatCompletionChunk, serde_json::Error> {
    let first_error = match serde_json::from_str::<ChatCompletionChunk>(data) {
        Ok(chunk) => return Ok(chunk),
        Err(err) => err,
    };
    let Ok(mut value) = serde_json::from_str::<Value>(data) else {
        return Err(first_error);
    };
    if !normalize_sparse_tool_call_types(&mut value) {
        return Err(first_error);
    }
    serde_json::from_value(value)
}

fn normalize_sparse_tool_call_types(value: &mut Value) -> bool {
    let Some(choices) = value.get_mut("choices").and_then(Value::as_array_mut) else {
        return false;
    };
    let mut changed = false;
    for choice in choices {
        let Some(tool_calls) = choice
            .get_mut("delta")
            .and_then(|delta| delta.get_mut("tool_calls"))
            .and_then(Value::as_array_mut)
        else {
            continue;
        };
        for tool_call in tool_calls {
            let Some(object) = tool_call.as_object_mut() else {
                continue;
            };
            if !object.contains_key("type") {
                object.insert("type".to_string(), Value::String("function".to_string()));
                changed = true;
            }
        }
    }
    changed
}

pub async fn collect_models_response(
    response: reqwest::Response,
) -> AppResult<(StatusCode, Value, Option<String>)> {
    let status = response.status();
    let etag = response
        .headers()
        .get(http::header::ETAG)
        .and_then(|value| value.to_str().ok())
        .map(ToString::to_string);
    let body = response
        .json::<Value>()
        .await
        .map_err(|err| AppError::upstream(format!("invalid upstream /models JSON: {err}")))?;
    Ok((status, body, etag))
}

pub async fn collect_supported_model_catalog(
    response: reqwest::Response,
) -> AppResult<Vec<UpstreamModelEntry>> {
    let (_, body, _) = collect_models_response(response).await?;
    Ok(extract_supported_model_catalog(&body))
}

/// A 200 JSON response carrying a model list, with the `ETag` it was fetched
/// under when the body is that upstream response unchanged.
fn models_response(body: &Value, etag: Option<&str>) -> AppResult<reqwest::Response> {
    let body = serde_json::to_string(body).map_err(|err| {
        AppError::internal(format!("failed to serialize /models response: {err}"))
    })?;
    let mut response = http::Response::builder()
        .status(StatusCode::OK)
        .header(http::header::CONTENT_TYPE, "application/json");
    if let Some(etag) = etag {
        response = response.header(http::header::ETAG, etag);
    }
    let response = response
        .body(body)
        .map_err(|err| AppError::internal(format!("failed to build /models response: {err}")))?;
    Ok(reqwest::Response::from(response))
}

fn filter_models_body(body: Value, model: &str) -> Value {
    match body {
        Value::Object(mut map) => {
            if let Some(entries) = map.get("data").and_then(Value::as_array) {
                map.insert(
                    "data".to_string(),
                    Value::Array(filter_model_entries(entries, model)),
                );
                Value::Object(map)
            } else if let Some(entries) = map.get("models").and_then(Value::as_array) {
                map.insert(
                    "models".to_string(),
                    Value::Array(filter_model_entries(entries, model)),
                );
                Value::Object(map)
            } else {
                single_model_list_body(model)
            }
        }
        Value::Array(entries) => Value::Array(filter_model_entries(&entries, model)),
        _ => single_model_list_body(model),
    }
}

fn filter_model_entries(entries: &[Value], model: &str) -> Vec<Value> {
    match entries
        .iter()
        .find(|entry| model_entry_id(entry).is_some_and(|id| id == model))
    {
        Some(entry) => vec![entry.clone()],
        None => vec![single_model_entry(model)],
    }
}

fn model_entry_id(entry: &Value) -> Option<&str> {
    match entry {
        Value::String(id) => Some(id.as_str()),
        Value::Object(map) => map.get("id").and_then(Value::as_str),
        _ => None,
    }
}

fn single_model_list_body(model: &str) -> Value {
    serde_json::json!({
        "object": "list",
        "data": [single_model_entry(model)]
    })
}

fn single_model_entry(model: &str) -> Value {
    serde_json::json!({
        "id": model,
        "object": "model",
    })
}

/// Parse the upstream model catalog (id + optional context length) from a
/// `/v1/models` body in a single pass: bare string entries are ids with no
/// context length; object entries take their `id` and, if present, the first
/// positive context-length field. Entries without an `id` are skipped.
pub(crate) fn extract_supported_model_catalog(body: &Value) -> Vec<UpstreamModelEntry> {
    model_entries_from_body(body)
        .iter()
        .filter_map(|entry| match entry {
            Value::String(id) => Some(UpstreamModelEntry {
                id: id.clone(),
                context_limit: None,
            }),
            Value::Object(map) => {
                let id = map.get("id").and_then(Value::as_str)?;
                Some(UpstreamModelEntry {
                    id: id.to_string(),
                    context_limit: entry_context_limit(map),
                })
            }
            _ => None,
        })
        .collect()
}

/// First positive integer among the context-length keys the Anthropic
/// `/v1/models` reshape uses (`http.rs`): `max_input_tokens`, `context_length`,
/// `context_window`, `max_context_length`, `max_model_len`. Single source for
/// pre-flight context budgeting and the routing union parse.
fn entry_context_limit(map: &serde_json::Map<String, Value>) -> Option<i64> {
    [
        "max_input_tokens",
        "context_length",
        "context_window",
        "max_context_length",
        "max_model_len",
    ]
    .iter()
    .find_map(|key| map.get(*key).and_then(Value::as_i64).filter(|n| *n > 0))
}

fn model_entries_from_body(body: &Value) -> Vec<Value> {
    match body {
        Value::Array(entries) => entries.clone(),
        Value::Object(map) => map
            .get("data")
            .or_else(|| map.get("models"))
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default(),
        _ => Vec::new(),
    }
}

/// The last transform a chat request gets before it is serialized for the
/// upstream: a no-op `tool_choice` is dropped, message content is normalized,
/// and tool-call arguments are stringified. `pub` so the integration tests can
/// normalize a recorded request through the same transform the engine's
/// input-token estimator uses, without calling the estimator itself.
pub fn sanitize_chat_request(
    mut request: ChatCompletionRequest,
    flatten_content: bool,
) -> ChatCompletionRequest {
    if request.tools.as_ref().is_none_or(Vec::is_empty)
        && request.tool_choice.as_ref().is_none_or(|v| v == "auto")
    {
        request.tool_choice = None;
    }
    for message in &mut request.messages {
        if let Some(content) = message.content.take() {
            message.content = sanitize_message_content(content, flatten_content);
        }
        if let Some(tool_calls) = message.tool_calls.as_mut() {
            for tool_call in tool_calls {
                if let Some(arguments) = tool_call.function.arguments.take() {
                    tool_call.function.arguments = Some(stringify_json_value(arguments));
                }
            }
        }
    }
    request
}

fn sanitize_message_content(content: Value, flatten_content: bool) -> Option<Value> {
    match content {
        Value::Null => None,
        Value::String(text) => Some(Value::String(text)),
        Value::Array(parts) => {
            if flatten_content && content_parts_are_text_only(&parts) {
                Some(Value::String(flatten_content_parts(&parts)))
            } else {
                Some(Value::Array(parts))
            }
        }
        other => Some(stringify_json_value(other)),
    }
}

pub(crate) fn content_parts_are_text_only(parts: &[Value]) -> bool {
    parts.iter().all(|part| {
        let has_text = part.get("text").and_then(Value::as_str).is_some();
        let text_kind = matches!(
            part.get("type").and_then(Value::as_str),
            None | Some("text") | Some("input_text") | Some("output_text")
        );
        has_text && text_kind
    })
}

pub(crate) fn flatten_content_parts(parts: &[Value]) -> String {
    let mut text_parts = Vec::new();
    for part in parts {
        if let Some(text) = part.get("text").and_then(Value::as_str) {
            text_parts.push(text.to_string());
        } else {
            text_parts.push(serde_json::to_string(part).unwrap_or_else(|_| "null".to_string()));
        }
    }
    text_parts.join("\n")
}

fn truncate_for_error(s: &str, max: usize) -> String {
    if s.len() <= max {
        return s.to_string();
    }
    match s.char_indices().nth(max) {
        Some((byte_idx, _)) => format!("{}...[truncated]", &s[..byte_idx]),
        None => s.to_string(),
    }
}

/// Redact image `data:`/signed URLs from an upstream response error body, then
/// truncate it for an `AppError`/log message. A provider that echoes an image
/// request can mirror the submitted `data:` bytes or a signed image URL back in
/// its 4xx/5xx body; without this they would leak through `response.failed`
/// and failover logs. Redaction runs before truncation so a split image URI
/// cannot survive at the truncation boundary.
fn redact_and_truncate_error_body(body: &str, max: usize) -> String {
    truncate_for_error(&crate::redaction::redact_image_uris(body), max)
}

fn stringify_json_value(value: Value) -> Value {
    Value::String(serde_json::to_string(&value).unwrap_or_else(|_| "null".to_string()))
}

#[cfg(test)]
mod tests {
    use super::ProxyPayload;
    use super::ProxyRequest;
    use super::ProxySurface;
    use super::ReqwestUpstreamClient;
    use super::RetryHint;
    use super::UpstreamModelEntry;
    use super::UpstreamRequestLogger;
    use super::extract_supported_model_catalog;
    use super::sanitize_chat_request;
    use super::should_proxy_request_header;
    use crate::error::AppError;
    use crate::error::UpstreamFailure;
    use crate::models::chat::ChatCompletionRequest;
    use crate::models::chat::ChatMessage;
    use axum::body::Bytes;
    use http::HeaderMap;
    use http::HeaderName;
    use reqwest::StatusCode;
    use serde_json::Value;
    use std::collections::BTreeMap;

    /// The full RFC 7230 §6.1 hop-by-hop set; must match the canonical list and
    /// the response-direction parity test in `http.rs`.
    const HOP_BY_HOP: [&str; 8] = [
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    ];

    #[test]
    fn request_direction_strips_full_hop_by_hop_set() {
        for header in HOP_BY_HOP {
            let name = HeaderName::from_bytes(header.as_bytes()).unwrap();
            assert!(
                !should_proxy_request_header(&name),
                "request proxy must strip hop-by-hop header {header}",
            );
        }
    }

    #[test]
    fn request_direction_strips_client_credentials_host_and_content_length() {
        for header in [
            "authorization",
            "x-api-key",
            "api-key",
            "cookie",
            "host",
            "content-length",
        ] {
            let name = HeaderName::from_bytes(header.as_bytes()).unwrap();
            assert!(
                !should_proxy_request_header(&name),
                "request proxy must strip {header}",
            );
        }
    }

    #[test]
    fn request_direction_passes_representative_passthrough_header() {
        for header in ["anthropic-version", "anthropic-beta", "openai-beta"] {
            let name = HeaderName::from_static(header);
            assert!(should_proxy_request_header(&name), "{header}");
        }
        let name = HeaderName::from_static("content-type");
        assert!(should_proxy_request_header(&name));
    }

    #[test]
    fn endpoint_url_preserves_v1_without_trailing_slash() {
        let client = ReqwestUpstreamClient::new(
            reqwest::Client::new(),
            url::Url::parse("https://api.x.ai/v1").expect("url"),
            None,
            None,
            true,
            4096,
        );

        assert_eq!(
            client
                .endpoint_url("chat/completions")
                .expect("endpoint")
                .as_str(),
            "https://api.x.ai/v1/chat/completions"
        );
    }

    #[test]
    fn endpoint_url_preserves_v1_with_trailing_slash() {
        let client = ReqwestUpstreamClient::new(
            reqwest::Client::new(),
            url::Url::parse("https://api.x.ai/v1/").expect("url"),
            None,
            None,
            true,
            4096,
        );

        assert_eq!(
            client.endpoint_url("models").expect("endpoint").as_str(),
            "https://api.x.ai/v1/models"
        );
    }

    // --- Family detection + chat_template_kwargs injection at the leaf ---

    use super::BackendChatRequest;
    use super::BackendFinalizationPolicies;
    use super::FailoverUpstreamClient;
    use super::FailoverUpstreamProvider;
    use super::ModelFamily;
    use super::UpstreamClient as _;
    use super::apply_family_chat_template_kwargs;
    use super::detect_model_family;
    use super::merge_chat_kwargs_gap_fill;
    use super::write_family_kwargs;
    use serde_json::Map as JsonMap;
    use serde_json::json;
    use std::sync::Arc;

    /// Minimal request for family-injection tests. `model` is the final provider
    /// model the leaf sees (after any routing/failover/alias rewrite).
    fn family_request(model: &str) -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: model.to_string(),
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
            extra_body: BTreeMap::new(),
        }
    }

    fn kwargs_of(request: &ChatCompletionRequest) -> &serde_json::Map<String, Value> {
        request.extra_body["chat_template_kwargs"]
            .as_object()
            .expect("chat_template_kwargs object")
    }

    fn glm_effort_policies()
    -> std::collections::BTreeMap<String, crate::config::ReasoningEffortPolicy> {
        std::collections::BTreeMap::from([(
            "GLM-5.2-NVFP4-MTP".to_string(),
            crate::config::ReasoningEffortPolicy {
                default: Some("max".to_string()),
                upstream_reasoning: None,
                map: std::collections::BTreeMap::from([
                    (
                        "high".to_string(),
                        json!({"chat_template_kwargs": {"reasoning_effort": "high"}}),
                    ),
                    (
                        "max".to_string(),
                        json!({"chat_template_kwargs": {"reasoning_effort": "max"}}),
                    ),
                    (
                        "none".to_string(),
                        json!({"chat_template_kwargs": {"enable_thinking": false}}),
                    ),
                ]),
            },
        )])
    }

    /// Wrap a family-request with optional client kwargs into the leaf wrapper.
    /// Passes `None` for both `response_id` and `serving`; only the engine sets
    /// them.
    fn family_backend(
        model: &str,
        client_kwargs: Option<JsonMap<String, Value>>,
    ) -> BackendChatRequest {
        BackendChatRequest::new(family_request(model), client_kwargs, None, None)
    }

    /// Empty finalization policies (no effort map, no family override, no
    /// per-model kwargs). The leaf's unmapped/clamp path.
    fn empty_policies() -> BackendFinalizationPolicies {
        BackendFinalizationPolicies::default()
    }

    /// Finalization policies whose only profiles are those of `effort`.
    fn effort_backend_policies(
        effort: std::collections::BTreeMap<String, crate::config::ReasoningEffortPolicy>,
    ) -> BackendFinalizationPolicies {
        BackendFinalizationPolicies {
            profile_names: Arc::new(effort.keys().cloned().collect()),
            effort: Arc::new(effort),
            ..Default::default()
        }
    }

    /// GLM effort-map finalization policies (no family override, no kwargs).
    fn glm_backend_policies() -> BackendFinalizationPolicies {
        effort_backend_policies(glm_effort_policies())
    }

    /// Finalization policies carrying a per-model `template_family` override.
    fn family_policies(per_model: &[(&str, &str)]) -> BackendFinalizationPolicies {
        BackendFinalizationPolicies {
            profile_names: Arc::new(per_model.iter().map(|(m, _)| m.to_string()).collect()),
            template_family: Arc::new(
                per_model
                    .iter()
                    .map(|(m, f)| (m.to_string(), f.to_string()))
                    .collect(),
            ),
            ..Default::default()
        }
    }

    /// Finalization policies carrying a global `upstream_chat_kwargs` base.
    fn global_kwargs_policies(kwargs: JsonMap<String, Value>) -> BackendFinalizationPolicies {
        BackendFinalizationPolicies {
            global_upstream_chat_kwargs: Arc::new(kwargs),
            ..Default::default()
        }
    }

    #[test]
    fn reasoning_effort_fragment_resolves_level_default_and_canonical() {
        use super::reasoning_effort_fragment;
        let p = glm_backend_policies();
        let ctk_effort = |frag: Value| frag["chat_template_kwargs"]["reasoning_effort"].clone();
        // Exact id + explicit level.
        assert_eq!(
            ctk_effort(reasoning_effort_fragment(&p, "GLM-5.2-NVFP4-MTP", Some("high")).unwrap()),
            json!("high")
        );
        // Canonical-key match (case/punctuation differences).
        assert_eq!(
            ctk_effort(reasoning_effort_fragment(&p, "glm 5.2 nvfp4 mtp", Some("max")).unwrap()),
            json!("max")
        );
        // Raw absent -> policy default ("max").
        assert_eq!(
            ctk_effort(reasoning_effort_fragment(&p, "GLM-5.2-NVFP4-MTP", None).unwrap()),
            json!("max")
        );
        // Off.
        assert_eq!(
            reasoning_effort_fragment(&p, "GLM-5.2-NVFP4-MTP", Some("none")).unwrap()["chat_template_kwargs"]
                ["enable_thinking"],
            json!(false)
        );
        // Level not in the map -> None (the leaf keeps the top-level effort).
        assert!(reasoning_effort_fragment(&p, "GLM-5.2-NVFP4-MTP", Some("medium")).is_none());
        // Unknown model -> None.
        assert!(reasoning_effort_fragment(&p, "other-model", Some("high")).is_none());

        // Ambiguous canonical match (two profiles, same canonical key, neither an
        // exact id match) -> no policy, deterministically.
        let mut ambiguous = glm_effort_policies();
        let dup = ambiguous["GLM-5.2-NVFP4-MTP"].clone();
        ambiguous.insert("glm5.2nvfp4mtp".to_string(), dup);
        let ambiguous = effort_backend_policies(ambiguous);
        assert!(reasoning_effort_fragment(&ambiguous, "GLM!5.2!NVFP4!MTP", Some("high")).is_none());
    }

    #[test]
    fn effort_fragment_overrides_config_default_but_client_wins() {
        use super::apply_reasoning_effort_fragment;
        let fragment = json!({"chat_template_kwargs": {"reasoning_effort": "high"}});

        // A configured chat_template_kwargs default is overridden by the map
        // (prefer-source).
        let mut backend = family_backend("GLM-5.2-NVFP4-MTP", None);
        backend.request.extra_body.insert(
            "chat_template_kwargs".to_string(),
            json!({"reasoning_effort": "max", "sibling": 1}),
        );
        apply_reasoning_effort_fragment(&mut backend, &fragment);
        assert_eq!(
            kwargs_of(&backend.request)["reasoning_effort"],
            json!("high")
        );
        assert_eq!(kwargs_of(&backend.request)["sibling"], json!(1));

        // An explicit client value wins over the map (client > effort-map).
        let mut backend = family_backend(
            "GLM-5.2-NVFP4-MTP",
            Some(JsonMap::from_iter([(
                "reasoning_effort".to_string(),
                json!("max"),
            )])),
        );
        apply_reasoning_effort_fragment(&mut backend, &fragment);
        assert_eq!(
            kwargs_of(&backend.request)["reasoning_effort"],
            json!("max")
        );
    }

    #[test]
    fn effort_fragment_survives_kimi_family_injection() {
        use super::apply_reasoning_effort_fragment;
        // Kimi injection wipes enable_thinking/reasoning_effort and forces
        // thinking=true; applying the fragment after family re-asserts the map's
        // enable_thinking:false.
        let mut backend = family_backend("kimi-k2-instruct", None);
        apply_family_chat_template_kwargs(&mut backend, &empty_policies());
        assert_eq!(kwargs_of(&backend.request)["thinking"], json!(true));
        apply_reasoning_effort_fragment(
            &mut backend,
            &json!({"chat_template_kwargs": {"enable_thinking": false}}),
        );
        assert_eq!(kwargs_of(&backend.request)["enable_thinking"], json!(false));
    }

    #[test]
    fn clamp_reasoning_effort_collapses_to_openai_vocabulary() {
        use super::clamp_reasoning_effort;
        assert_eq!(clamp_reasoning_effort(None), None);
        assert_eq!(clamp_reasoning_effort(Some("")), None);
        assert_eq!(
            clamp_reasoning_effort(Some("none")).as_deref(),
            Some("none")
        );
        assert_eq!(clamp_reasoning_effort(Some("low")).as_deref(), Some("low"));
        for raw in ["medium", "high", "xhigh", "max", "unknown"] {
            assert_eq!(
                clamp_reasoning_effort(Some(raw)).as_deref(),
                Some("high"),
                "{raw} collapses to high"
            );
        }
        assert_eq!(
            clamp_reasoning_effort(Some("  XHigh ")).as_deref(),
            Some("high")
        );
    }

    #[test]
    fn finalize_unmapped_model_clamps_top_level_effort() {
        use super::finalize_request_for_backend;
        let mut backend = family_backend("some-plain-model", None);
        backend.request.reasoning_effort = Some("xhigh".to_string());
        finalize_request_for_backend(&mut backend, &empty_policies());
        // No policy -> clamp; no family -> no chat_template_kwargs injected.
        assert_eq!(backend.request.reasoning_effort.as_deref(), Some("high"));
        assert!(
            !backend
                .request
                .extra_body
                .contains_key("chat_template_kwargs")
        );
    }

    #[test]
    fn finalize_mapped_model_clears_top_level_and_maps_to_chat_template_kwargs() {
        use super::finalize_request_for_backend;
        let mut backend = family_backend("GLM-5.2-NVFP4-MTP", None);
        backend.request.reasoning_effort = Some("max".to_string());
        finalize_request_for_backend(&mut backend, &glm_backend_policies());
        assert_eq!(backend.request.reasoning_effort, None);
        assert_eq!(
            kwargs_of(&backend.request)["reasoning_effort"],
            json!("max")
        );
    }

    #[test]
    fn detect_family_sniffs_resolved_model_case_insensitively() {
        assert_eq!(
            detect_model_family("kimi-k2-instruct", None),
            Some(ModelFamily::Kimi)
        );
        assert_eq!(
            detect_model_family("Moonshot-KIMI-K2", None),
            Some(ModelFamily::Kimi)
        );
        assert_eq!(
            detect_model_family("DeepSeek-V3", None),
            Some(ModelFamily::DeepSeek)
        );
        assert_eq!(detect_model_family("glm-5.1", None), None);
        assert_eq!(detect_model_family("gpt-4o", None), None);
    }

    #[test]
    fn detect_family_override_beats_model_name() {
        assert_eq!(
            detect_model_family("glm-5.1", Some("kimi")),
            Some(ModelFamily::Kimi)
        );
        assert_eq!(
            detect_model_family("kimi-k2", Some("deepseek")),
            Some(ModelFamily::DeepSeek)
        );
        // An unrecognized override falls through to name sniffing.
        assert_eq!(
            detect_model_family("kimi-k2", Some("bogus")),
            Some(ModelFamily::Kimi)
        );
    }

    #[test]
    fn write_kimi_kwargs_forces_thinking_and_strips_deepseek_keys() {
        let mut kwargs = JsonMap::new();
        kwargs.insert("enable_thinking".to_string(), json!(true));
        kwargs.insert("clear_thinking".to_string(), json!(true));
        kwargs.insert("reasoning_effort".to_string(), json!("low"));
        kwargs.insert("keep_me".to_string(), json!(1));
        write_family_kwargs(
            &mut kwargs,
            ModelFamily::Kimi,
            &Some("high".to_string()),
            None,
        );
        assert_eq!(kwargs["thinking"], json!(true));
        assert_eq!(kwargs["preserve_thinking"], json!(true));
        assert!(!kwargs.contains_key("enable_thinking"));
        assert!(!kwargs.contains_key("clear_thinking"));
        assert!(!kwargs.contains_key("reasoning_effort"));
        assert_eq!(kwargs["keep_me"], json!(1));
    }

    #[test]
    fn write_deepseek_kwargs_setdefaults_enable_thinking_and_effort() {
        let mut kwargs = JsonMap::new();
        write_family_kwargs(
            &mut kwargs,
            ModelFamily::DeepSeek,
            &Some("high".to_string()),
            None,
        );
        assert_eq!(kwargs["enable_thinking"], json!(true));
        assert_eq!(kwargs["reasoning_effort"], json!("high"));

        let mut kwargs = JsonMap::new();
        kwargs.insert("enable_thinking".to_string(), json!(false));
        kwargs.insert("reasoning_effort".to_string(), json!("low"));
        write_family_kwargs(
            &mut kwargs,
            ModelFamily::DeepSeek,
            &Some("high".to_string()),
            None,
        );
        assert_eq!(kwargs["enable_thinking"], json!(false));
        assert_eq!(kwargs["reasoning_effort"], json!("low"));

        let mut kwargs = JsonMap::new();
        write_family_kwargs(&mut kwargs, ModelFamily::DeepSeek, &None, None);
        assert_eq!(kwargs["enable_thinking"], json!(true));
        assert!(!kwargs.contains_key("reasoning_effort"));
    }

    /// The final provider model drives the family. A request that a
    /// failover/exposed-alias path rewrote to a Kimi model gets Kimi kwargs for
    /// that provider, even though the engine never saw "kimi".
    #[test]
    fn kimi_final_provider_model_gets_kimi_kwargs() {
        let mut backend = family_backend("kimi-k2-instruct", None);
        apply_family_chat_template_kwargs(&mut backend, &empty_policies());
        let kwargs = kwargs_of(&backend.request);
        assert_eq!(kwargs["thinking"], json!(true));
        assert_eq!(kwargs["preserve_thinking"], json!(true));
    }

    /// A DeepSeek final provider model does not get the Kimi `thinking` knob —
    /// the wrong-family kwargs cannot leak across.
    #[test]
    fn deepseek_final_provider_model_does_not_get_kimi_kwargs() {
        let mut backend = family_backend("deepseek-v3", None);
        backend.request.reasoning_effort = Some("high".to_string());
        apply_family_chat_template_kwargs(&mut backend, &empty_policies());
        let kwargs = kwargs_of(&backend.request);
        assert_eq!(kwargs["enable_thinking"], json!(true));
        assert_eq!(kwargs["reasoning_effort"], json!("high"));
        assert!(
            kwargs.get("thinking").is_none(),
            "DeepSeek must not carry the Kimi `thinking` key"
        );
    }

    /// End-to-end through `request_for_provider`: a failover provider that
    /// remaps the model to Kimi and carries its own `upstream_chat_kwargs`
    /// produces a request that, once the leaf injects, has both the merged
    /// provider kwarg and the Kimi family knobs (deep-merge, not clobber).
    #[test]
    fn request_for_provider_kimi_remap_then_inject_deep_merges() {
        let mut provider_kwargs = JsonMap::new();
        provider_kwargs.insert(
            "chat_template_kwargs".to_string(),
            json!({ "configured_only": true }),
        );
        let provider = FailoverUpstreamProvider::new(
            "kimi-fallback",
            ReqwestUpstreamClient::new(
                reqwest::Client::new(),
                url::Url::parse("https://example.invalid/v1").expect("url"),
                None,
                None,
                true,
                4096,
            ),
            Some("kimi-k2-instruct".to_string()),
            None,
            provider_kwargs,
        );
        // Engine-level request still names a non-Kimi model; the provider remaps.
        let base = family_backend("glm-5.1", None);
        let mut provider_request = FailoverUpstreamClient::request_for_provider(&provider, &base);
        assert_eq!(provider_request.request.model, "kimi-k2-instruct");
        // Leaf injects family from the final (remapped) model.
        apply_family_chat_template_kwargs(&mut provider_request, &empty_policies());
        let kwargs = kwargs_of(&provider_request.request);
        assert_eq!(kwargs["thinking"], json!(true));
        assert_eq!(kwargs["preserve_thinking"], json!(true));
        assert_eq!(kwargs["configured_only"], json!(true));
    }

    /// Provider-fallback path: a typed client `stop` must beat a provider
    /// `upstream_chat_kwargs.stop`, with no `extra_body["stop"]`, driven through
    /// the real `request_for_provider` call site (the shared gap-fill helper).
    #[test]
    fn request_for_provider_typed_stop_beats_provider_stop() {
        let mut provider_kwargs = JsonMap::new();
        provider_kwargs.insert("stop".to_string(), json!(["CONFIGURED"]));
        let provider = FailoverUpstreamProvider::new(
            "fallback",
            ReqwestUpstreamClient::new(
                reqwest::Client::new(),
                url::Url::parse("https://example.invalid/v1").expect("url"),
                None,
                None,
                true,
                4096,
            ),
            None,
            None,
            provider_kwargs,
        );
        let mut base = family_backend("m", None);
        base.request.stop = Some(vec!["CLIENT".to_string()]);

        let provider_request = FailoverUpstreamClient::request_for_provider(&provider, &base);

        assert_eq!(
            provider_request.request.stop,
            Some(vec!["CLIENT".to_string()])
        );
        assert!(
            !provider_request.request.extra_body.contains_key("stop"),
            "provider stop must not land in extra_body on the fallback path"
        );
    }

    /// Provider-fallback alias collision: the shared gap-fill helper applies the
    /// max-token-alias skip on the fallback path too, so a provider
    /// `max_tokens` cannot land alongside a surviving client `max_completion_tokens`
    /// (the `/v1/responses` shape). Driven through `request_for_provider`.
    #[test]
    fn request_for_provider_skips_provider_max_tokens_when_client_alias_present() {
        let mut provider_kwargs = JsonMap::new();
        provider_kwargs.insert("max_tokens".to_string(), json!(4096));
        let provider = FailoverUpstreamProvider::new(
            "fallback",
            ReqwestUpstreamClient::new(
                reqwest::Client::new(),
                url::Url::parse("https://example.invalid/v1").expect("url"),
                None,
                None,
                true,
                4096,
            ),
            None,
            None,
            provider_kwargs,
        );
        let mut base = family_backend("m", None);
        base.request
            .extra_body
            .insert("max_completion_tokens".to_string(), json!(256));

        let provider_request = FailoverUpstreamClient::request_for_provider(&provider, &base);

        assert!(
            !provider_request
                .request
                .extra_body
                .contains_key("max_tokens"),
            "provider max_tokens alias must not land alongside the client alias"
        );
        assert_eq!(
            provider_request
                .request
                .extra_body
                .get("max_completion_tokens"),
            Some(&json!(256))
        );
    }

    /// An explicit client `chat_template_kwargs` value still wins over the
    /// forced family default, while non-conflicting forced keys remain.
    #[test]
    fn client_chat_template_kwargs_win_over_forced_family_default() {
        let mut backend = family_backend(
            "kimi-k2",
            Some(
                json!({ "thinking": false, "custom": 1 })
                    .as_object()
                    .unwrap()
                    .clone(),
            ),
        );
        // The engine bakes the client value into extra_body; mirror that.
        backend.request.extra_body.insert(
            "chat_template_kwargs".to_string(),
            json!({ "thinking": false, "custom": 1 }),
        );
        apply_family_chat_template_kwargs(&mut backend, &empty_policies());
        let kwargs = kwargs_of(&backend.request);
        assert_eq!(kwargs["thinking"], json!(false), "client value wins");
        assert_eq!(kwargs["custom"], json!(1));
        assert_eq!(kwargs["preserve_thinking"], json!(true));
    }

    /// The client `chat_template_kwargs` re-overlay must deep-merge over the
    /// already-deep-merged family/provider object. A nested client object wins
    /// only on its conflicting leaf; sibling keys placed there by the
    /// configured/provider deep-merge survive (a shallow `insert` would clobber
    /// the whole nested object and drop those siblings).
    #[test]
    fn client_kwargs_deep_merge_preserves_sibling_keys() {
        let mut backend = family_backend(
            "kimi-k2-instruct",
            Some(
                json!({ "mm_processor_kwargs": { "shared": "client", "from_client": 1 } })
                    .as_object()
                    .unwrap()
                    .clone(),
            ),
        );
        // Configured/provider deep-merge already produced a nested object with
        // two siblings under `mm_processor_kwargs`.
        backend.request.extra_body.insert(
            "chat_template_kwargs".to_string(),
            json!({ "mm_processor_kwargs": { "from_config": true, "shared": "config" } }),
        );
        apply_family_chat_template_kwargs(&mut backend, &empty_policies());
        let nested = kwargs_of(&backend.request)["mm_processor_kwargs"]
            .as_object()
            .expect("nested object survives deep-merge");
        assert_eq!(
            nested["shared"],
            json!("client"),
            "client wins the conflict"
        );
        assert_eq!(
            nested["from_config"],
            json!(true),
            "sibling key from the config deep-merge must survive"
        );
        assert_eq!(
            nested["from_client"],
            json!(1),
            "client adds new nested key"
        );
        // Forced family knobs still applied alongside the nested object.
        assert_eq!(kwargs_of(&backend.request)["thinking"], json!(true));
    }

    /// Unrecognized family => no injection at all.
    #[test]
    fn unrecognized_final_model_injects_nothing() {
        let mut backend = family_backend("glm-5.1", None);
        apply_family_chat_template_kwargs(&mut backend, &empty_policies());
        assert!(
            !backend
                .request
                .extra_body
                .contains_key("chat_template_kwargs")
        );
    }

    /// The leaf resolves the `template_family` override from the final
    /// provider model's policy (per-model, else global). A per-model policy
    /// forces a family the model name does not sniff, so the right family kwargs
    /// apply to the model the provider actually receives — not the alias's.
    #[test]
    fn leaf_resolves_family_from_per_model_policy_on_final_model() {
        // An opaque-named model with a per-model `deepseek` policy gets DeepSeek
        // kwargs even though the name sniffs nothing.
        let policies = family_policies(&[("opaque-target", "deepseek")]);
        let mut backend = family_backend("opaque-target", None);
        apply_family_chat_template_kwargs(&mut backend, &policies);
        let kwargs = kwargs_of(&backend.request);
        assert_eq!(kwargs["enable_thinking"], json!(true));
        assert!(
            kwargs.get("thinking").is_none(),
            "no Kimi knob for deepseek"
        );

        // An alias's policy does not bleed onto a different final model: the
        // final model has its own policy, which wins.
        let policies = family_policies(&[("glm-alias", "kimi"), ("opaque-target", "deepseek")]);
        let mut backend = family_backend("opaque-target", None);
        apply_family_chat_template_kwargs(&mut backend, &policies);
        let kwargs = kwargs_of(&backend.request);
        assert_eq!(kwargs["enable_thinking"], json!(true));
        assert!(
            kwargs.get("thinking").is_none(),
            "alias's kimi override must not bleed onto the deepseek target"
        );
    }

    /// Per-model family policy lookup is case-insensitive (exact then
    /// canonical-key), mirroring `Config::model_profile`. A profile keyed
    /// `Opaque-Target` matches a final model `opaque-target`.
    #[test]
    fn leaf_family_policy_lookup_is_case_insensitive() {
        let policies = family_policies(&[("Opaque-Target", "deepseek")]);
        let mut backend = family_backend("opaque-target", None);
        apply_family_chat_template_kwargs(&mut backend, &policies);
        let kwargs = kwargs_of(&backend.request);
        assert_eq!(
            kwargs["enable_thinking"],
            json!(true),
            "mixed-case profile key must match lowercase final model"
        );
    }

    /// The global `template_family` fallback applies when no per-model policy
    /// matches the final model.
    #[test]
    fn leaf_global_family_fallback_when_no_per_model_policy() {
        let policies = BackendFinalizationPolicies {
            global_template_family: Some("kimi".to_string()),
            ..Default::default()
        };
        let mut backend = family_backend("opaque-no-profile", None);
        apply_family_chat_template_kwargs(&mut backend, &policies);
        let kwargs = kwargs_of(&backend.request);
        assert_eq!(kwargs["thinking"], json!(true));
        assert_eq!(kwargs["preserve_thinking"], json!(true));
    }

    /// Max-token aliases are one logical knob. If the client sent
    /// `max_completion_tokens` via `extra_body`, the leaf must not insert a
    /// configured `max_tokens` default alongside it (it would shadow the
    /// explicit request value). Mirrors the engine's
    /// `remove_defaults_shadowed_by_request_extra`.
    #[test]
    fn leaf_kwargs_skip_max_token_aliases_when_request_has_one() {
        use super::finalize_request_for_backend;
        let mut defaults = JsonMap::new();
        defaults.insert("max_tokens".to_string(), json!(8192));
        let policies = global_kwargs_policies(defaults);

        // Client expressed `max_completion_tokens` via extra_body (typed field
        // absent). The configured `max_tokens` default must not be inserted.
        let mut backend = family_backend("plain-model", None);
        backend
            .request
            .extra_body
            .insert("max_completion_tokens".to_string(), json!(2048));
        finalize_request_for_backend(&mut backend, &policies);
        assert!(
            !backend.request.extra_body.contains_key("max_tokens"),
            "configured max_tokens must be shadowed by the request's max_completion_tokens alias: {:?}",
            backend.request.extra_body
        );
        assert_eq!(
            backend.request.extra_body["max_completion_tokens"],
            json!(2048),
            "request alias preserved"
        );
    }

    #[test]
    fn normalize_sparse_tool_call_types_fills_chat_function_type() {
        let mut value = serde_json::json!({
            "id": "gen-1778509925-7119UkUjPTix9sGQ4vZf",
            "object": "chat.completion.chunk",
            "created": 1778509925,
            "model": "xiaomi/mimo-v2.5-pro-20260422",
            "provider": "Xiaomi",
            "choices": [{
                "index": 0,
                "delta": {
                    "content": null,
                    "role": "assistant",
                    "tool_calls": [{
                        "index": 0,
                        "function": {
                            "arguments": "{\"file_path\": \"/home/luke/.claude/projects/-home-luke-projects-demo/memory/smb_clone.md\"}"
                        }
                    }]
                },
                "finish_reason": null,
                "native_finish_reason": null
            }]
        });

        assert!(super::normalize_sparse_tool_call_types(&mut value));
        assert_eq!(
            value["choices"][0]["delta"]["tool_calls"][0]["type"],
            Value::String("function".to_string())
        );
    }

    #[test]
    fn chat_sse_errors_preserve_upstream_detail_and_classification() {
        for (kind, failure) in [
            ("server_error", UpstreamFailure::StreamError),
            (
                "invalid_request_error",
                UpstreamFailure::StreamRequestRejected,
            ),
        ] {
            let error = super::parse_chat_sse_data(
                &json!({
                    "error": {
                        "type": kind,
                        "message": "required tool choice was not satisfied",
                        "api_key": "private-test-key"
                    }
                })
                .to_string(),
            )
            .unwrap_err();
            assert!(error.message.starts_with("upstream chat stream error:"));
            assert!(
                error
                    .message
                    .contains("required tool choice was not satisfied")
            );
            assert!(!error.message.contains("missing field"));
            assert!(!error.message.contains("private-test-key"));
            assert_eq!(error.upstream_failure_kind(), Some(failure));
        }
        let error = super::parse_chat_sse_data(r#"{"unexpected":true}"#).unwrap_err();
        assert!(
            error
                .message
                .starts_with("failed to parse upstream chat chunk:")
        );
        assert_eq!(
            error.upstream_failure_kind(),
            Some(UpstreamFailure::StreamError)
        );
    }

    #[tokio::test]
    async fn chat_sse_error_frames_surface_before_or_after_content() {
        for prefix in [
            "",
            "data: {\"id\":\"chat-1\",\"model\":\"test\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello\"}}]}\n\n",
        ] {
            let server = MockServer::start().await;
            Mock::given(wm_method("GET"))
                .respond_with(ResponseTemplate::new(200).set_body_raw(
                    format!("{prefix}data: {{\"error\":{{\"type\":\"server_error\",\"message\":\"tool generation failed\"}}}}\n\ndata: [DONE]\n\n"),
                    "text/event-stream",
                ))
                .mount(&server)
                .await;
            let response = reqwest::get(server.uri()).await.unwrap();
            let mut stream = super::stream_success_response(response, 4096)
                .await
                .unwrap();
            if !prefix.is_empty() {
                let chunk = stream.next().await.unwrap().unwrap();
                assert_eq!(chunk.choices[0].delta.content.as_deref(), Some("hello"));
            }
            let error = stream.next().await.unwrap().unwrap_err();
            assert!(error.message.starts_with("upstream chat stream error:"));
            assert!(error.message.contains("tool generation failed"));
            assert!(stream.next().await.is_none());
        }
    }

    #[test]
    fn parse_chat_completion_chunk_accepts_openrouter_sparse_tool_call() {
        let payload = serde_json::json!({
            "id": "gen-1778509925-7119UkUjPTix9sGQ4vZf",
            "object": "chat.completion.chunk",
            "created": 1778509925,
            "model": "xiaomi/mimo-v2.5-pro-20260422",
            "provider": "Xiaomi",
            "choices": [{
                "index": 0,
                "delta": {
                    "content": null,
                    "role": "assistant",
                    "tool_calls": [{
                        "index": 0,
                        "function": {
                            "arguments": "{\"file_path\": \"/home/luke/.claude/projects/-home-luke-projects-demo/memory/smb_clone.md\"}"
                        }
                    }]
                },
                "finish_reason": null,
                "native_finish_reason": null
            }]
        })
        .to_string();

        let chunk = super::parse_chat_completion_chunk(&payload).expect("parse chunk");
        let tool_call = &chunk.choices[0].delta.tool_calls.as_ref().unwrap()[0];
        assert_eq!(tool_call.kind, "function");
        assert_eq!(tool_call.index, Some(0));
        assert_eq!(
            tool_call
                .function
                .arguments
                .as_ref()
                .and_then(Value::as_str),
            Some(
                "{\"file_path\": \"/home/luke/.claude/projects/-home-luke-projects-demo/memory/smb_clone.md\"}"
            )
        );
    }

    #[test]
    fn sanitize_chat_request_clears_auto_tool_choice_and_preserves_reasoning() {
        let request = ChatCompletionRequest {
            model: "grok-4".to_string(),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: Some(Value::String("hello".to_string())),
                tool_call_id: None,
                name: None,
                reasoning_content: None,
                thinking: None,
                tool_calls: None,
            }],
            stream: true,
            tools: None,
            tool_choice: Some(Value::String("auto".to_string())),
            parallel_tool_calls: Some(false),
            reasoning_effort: Some("high".to_string()),
            response_format: None,
            stream_options: None,
            temperature: None,
            top_p: None,
            max_output_tokens: None,
            frequency_penalty: None,
            presence_penalty: None,
            stop: None,
            extra_body: BTreeMap::new(),
        };

        let sanitized = sanitize_chat_request(request, true);

        assert_eq!(sanitized.reasoning_effort, Some("high".to_string()));
        assert_eq!(sanitized.tool_choice, None);
    }

    #[test]
    fn test_sanitize_clears_auto_when_no_tools() {
        let request = ChatCompletionRequest {
            model: "grok-4".to_string(),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: Some(Value::String("hi".to_string())),
                tool_call_id: None,
                name: None,
                reasoning_content: None,
                thinking: None,
                tool_calls: None,
            }],
            stream: true,
            tools: Some(Vec::new()),
            tool_choice: Some(Value::String("auto".to_string())),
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
            extra_body: BTreeMap::new(),
        };

        let sanitized = sanitize_chat_request(request, true);
        assert_eq!(sanitized.tool_choice, None);
    }

    #[test]
    fn test_sanitize_preserves_none_and_required_without_tools() {
        let make = |tc: &str| ChatCompletionRequest {
            model: "grok-4".to_string(),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: Some(Value::String("hi".to_string())),
                tool_call_id: None,
                name: None,
                reasoning_content: None,
                thinking: None,
                tool_calls: None,
            }],
            stream: true,
            tools: None,
            tool_choice: Some(Value::String(tc.to_string())),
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
            extra_body: BTreeMap::new(),
        };

        let sanitized_none = sanitize_chat_request(make("none"), true);
        assert_eq!(
            sanitized_none.tool_choice,
            Some(Value::String("none".to_string()))
        );

        let sanitized_required = sanitize_chat_request(make("required"), true);
        assert_eq!(
            sanitized_required.tool_choice,
            Some(Value::String("required".to_string()))
        );
    }

    #[test]
    fn test_sanitize_preserves_reasoning_effort() {
        let request = ChatCompletionRequest {
            model: "grok-4".to_string(),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: Some(Value::String("hi".to_string())),
                tool_call_id: None,
                name: None,
                reasoning_content: None,
                thinking: None,
                tool_calls: None,
            }],
            stream: true,
            tools: None,
            tool_choice: None,
            parallel_tool_calls: Some(false),
            reasoning_effort: Some("high".to_string()),
            response_format: None,
            stream_options: None,
            temperature: None,
            top_p: None,
            max_output_tokens: None,
            frequency_penalty: None,
            presence_penalty: None,
            stop: None,
            extra_body: BTreeMap::new(),
        };

        let sanitized = sanitize_chat_request(request, true);
        assert_eq!(sanitized.reasoning_effort, Some("high".to_string()));
    }

    #[test]
    fn sanitize_chat_request_stringifies_structured_message_content_and_tool_args() {
        let request = ChatCompletionRequest {
            model: "grok-4".to_string(),
            messages: vec![ChatMessage {
                role: "assistant".to_string(),
                content: Some(serde_json::json!([
                    { "type": "text", "text": "hello" },
                    { "type": "text", "text": "world" }
                ])),
                tool_call_id: None,
                name: None,
                reasoning_content: None,
                thinking: None,
                tool_calls: Some(vec![crate::models::chat::ChatToolCall {
                    id: Some("call_1".to_string()),
                    index: Some(0),
                    kind: "function".to_string(),
                    function: crate::models::chat::ChatFunctionCall {
                        name: Some("echo".to_string()),
                        arguments: Some(serde_json::json!({ "value": "hi" })),
                    },
                }]),
            }],
            stream: true,
            tools: Some(Vec::new()),
            tool_choice: Some(Value::String("auto".to_string())),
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
            extra_body: BTreeMap::new(),
        };

        let sanitized = sanitize_chat_request(request, true);

        assert_eq!(
            sanitized.messages[0].content,
            Some(Value::String("hello\nworld".to_string()))
        );
        assert_eq!(
            sanitized.messages[0]
                .tool_calls
                .as_ref()
                .expect("tool calls")[0]
                .function
                .arguments,
            Some(Value::String("{\"value\":\"hi\"}".to_string()))
        );
    }

    #[test]
    fn sanitize_null_content() {
        assert_eq!(super::sanitize_message_content(Value::Null, true), None);
    }

    #[test]
    fn sanitize_non_string_content() {
        let result = super::sanitize_message_content(Value::Bool(true), true);
        assert_eq!(result, Some(Value::String("true".to_string())));
    }

    #[test]
    fn flatten_content_parts_non_text() {
        let parts = vec![serde_json::json!({"image": "data"})];
        let result = super::flatten_content_parts(&parts);
        assert!(result.contains("image"));
        assert!(result.contains("data"));
    }

    #[test]
    fn endpoint_url_bare_domain() {
        let client = ReqwestUpstreamClient::new(
            reqwest::Client::new(),
            url::Url::parse("https://api.example.com").expect("url"),
            None,
            None,
            true,
            4096,
        );
        let url = client.endpoint_url("chat/completions").expect("endpoint");
        assert_eq!(url.as_str(), "https://api.example.com/chat/completions");
    }

    #[tokio::test]
    async fn upstream_request_logger_writes_jsonl() {
        let path = std::env::temp_dir().join(format!(
            "llmconduit-upstream-log-{}.jsonl",
            uuid::Uuid::new_v4().simple()
        ));
        let logger = UpstreamRequestLogger::new(path.clone());
        let request = sanitize_chat_request(
            ChatCompletionRequest {
                model: "grok-4".to_string(),
                messages: vec![ChatMessage {
                    role: "user".to_string(),
                    content: Some(serde_json::json!([
                        { "type": "text", "text": "hello" },
                        { "type": "text", "text": "world" }
                    ])),
                    tool_call_id: None,
                    name: None,
                    reasoning_content: None,
                    thinking: None,
                    tool_calls: None,
                }],
                stream: true,
                tools: None,
                tool_choice: Some(Value::String("auto".to_string())),
                parallel_tool_calls: Some(false),
                reasoning_effort: Some("high".to_string()),
                response_format: None,
                stream_options: None,
                temperature: None,
                top_p: None,
                max_output_tokens: None,
                frequency_penalty: None,
                presence_penalty: None,
                stop: None,
                extra_body: BTreeMap::new(),
            },
            true,
        );

        logger.log(&request).await.expect("write request log");

        let contents = std::fs::read_to_string(&path).expect("read request log");
        assert_eq!(
            contents,
            format!(
                "{}\n",
                serde_json::to_string(&request).expect("serialize request")
            )
        );

        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn test_truncate_short_body_unchanged() {
        assert_eq!(super::truncate_for_error("hello", 500), "hello");
    }

    #[test]
    fn test_truncate_long_body() {
        let long = "x".repeat(1000);
        let result = super::truncate_for_error(&long, 500);
        assert!(result.ends_with("...[truncated]"));
        assert_eq!(result.len(), 500 + "...[truncated]".len());
    }

    #[test]
    fn test_truncate_unicode_safe() {
        let base = "héllo wörld ";
        let repeated: String = base.repeat(100);
        let result = super::truncate_for_error(&repeated, 50);
        assert!(result.ends_with("...[truncated]"));
        // A cut inside a multi-byte char would have panicked in `truncate_for_error`.
        assert_eq!(result, result.to_string());
        let prefix = result.trim_end_matches("...[truncated]");
        assert_eq!(prefix.chars().count(), 50);
    }

    #[test]
    fn test_truncate_exact_boundary() {
        let exact = "a".repeat(500);
        assert_eq!(super::truncate_for_error(&exact, 500), exact);
    }

    #[test]
    fn test_sanitize_preserves_array_when_flatten_disabled() {
        let array = serde_json::json!([
            { "type": "text", "text": "hello" },
            { "type": "image_url", "image_url": { "url": "data:image/png;base64,abc" } }
        ]);
        let result = super::sanitize_message_content(array.clone(), false);
        assert_eq!(result, Some(array));
    }

    #[test]
    fn test_sanitize_flattens_array_when_flatten_enabled() {
        let array = serde_json::json!([
            { "type": "text", "text": "hello" },
            { "type": "text", "text": "world" }
        ]);
        let result = super::sanitize_message_content(array, true);
        assert_eq!(result, Some(Value::String("hello\nworld".to_string())));
    }

    #[test]
    fn test_sanitize_preserves_multimodal_array_when_flatten_enabled() {
        let array = serde_json::json!([
            { "type": "text", "text": "look" },
            { "type": "image_url", "image_url": { "url": "data:image/png;base64,abc" } }
        ]);
        let result = super::sanitize_message_content(array.clone(), true);
        assert_eq!(result, Some(array));
    }

    #[test]
    fn test_sanitize_non_array_unchanged_regardless() {
        let text = Value::String("hello".to_string());
        assert_eq!(
            super::sanitize_message_content(text.clone(), true),
            Some(text.clone())
        );
        assert_eq!(
            super::sanitize_message_content(text.clone(), false),
            Some(text)
        );
    }

    fn catalog_ids(entries: &[UpstreamModelEntry]) -> Vec<&str> {
        entries.iter().map(|entry| entry.id.as_str()).collect()
    }

    #[test]
    fn extract_supported_model_catalog_reads_standard_models_list() {
        let body = serde_json::json!({
            "object": "list",
            "data": [
                {"id": "glm-5.1"},
                {"id": "Qwen3.5"},
                "grok-4"
            ]
        });

        // Ids preserved, including the bare-string entry (context_limit None).
        assert_eq!(
            catalog_ids(&extract_supported_model_catalog(&body)),
            vec!["glm-5.1", "Qwen3.5", "grok-4"]
        );
        assert!(
            extract_supported_model_catalog(&body)
                .iter()
                .all(|entry| entry.context_limit.is_none())
        );
    }

    #[test]
    fn extract_supported_model_catalog_reads_models_array() {
        let body = serde_json::json!({"models": ["glm-5.1"]});
        assert_eq!(
            extract_supported_model_catalog(&body),
            vec![UpstreamModelEntry {
                id: "glm-5.1".to_string(),
                context_limit: None,
            }]
        );
    }

    #[test]
    fn extract_supported_model_catalog_reads_ids_and_context_limits_in_one_pass() {
        // Same snapshot yields ids and limits. Each of the five alias keys gets
        // its own isolated entry where it is the only positive limit, so deleting
        // any single alias from `entry_context_limit` flips that entry's limit to
        // `None` and fails this test. A separate precedence entry locks the
        // search order (`max_input_tokens` > `context_length` > `context_window`
        // > `max_context_length` > `max_model_len`). An entry with no positive
        // context length (zero, missing, or a bare string) keeps its id with a
        // `None` limit (budgeting no-ops for it, but it still resolves).
        let body = serde_json::json!({
            // Isolated positive coverage: one entry per alias key.
            "data": [
                {"id": "k_max_input_tokens", "max_input_tokens": 1000},
                {"id": "k_context_length", "context_length": 8192},
                {"id": "k_context_window", "context_window": 2048},
                {"id": "k_max_context_length", "max_context_length": 32768},
                {"id": "k_max_model_len", "max_model_len": 4096},
                // Precedence: every key positive but different, so the winner
                // pins the ordering (a lower-priority key winning would change
                // this value). `max_input_tokens` must win.
                {
                    "id": "precedence",
                    "max_input_tokens": 11,
                    "context_length": 22,
                    "context_window": 33,
                    "max_context_length": 44,
                    "max_model_len": 55,
                },
                // No positive limit -> None (still resolves as an id).
                {"id": "zero", "context_length": 0},
                {"id": "missing"},
                "bare",
            ]
        });

        assert_eq!(
            extract_supported_model_catalog(&body),
            vec![
                UpstreamModelEntry {
                    id: "k_max_input_tokens".to_string(),
                    context_limit: Some(1000)
                },
                UpstreamModelEntry {
                    id: "k_context_length".to_string(),
                    context_limit: Some(8192)
                },
                UpstreamModelEntry {
                    id: "k_context_window".to_string(),
                    context_limit: Some(2048)
                },
                UpstreamModelEntry {
                    id: "k_max_context_length".to_string(),
                    context_limit: Some(32768)
                },
                UpstreamModelEntry {
                    id: "k_max_model_len".to_string(),
                    context_limit: Some(4096)
                },
                UpstreamModelEntry {
                    id: "precedence".to_string(),
                    context_limit: Some(11)
                },
                UpstreamModelEntry {
                    id: "zero".to_string(),
                    context_limit: None
                },
                UpstreamModelEntry {
                    id: "missing".to_string(),
                    context_limit: None
                },
                UpstreamModelEntry {
                    id: "bare".to_string(),
                    context_limit: None
                },
            ]
        );
    }

    #[test]
    fn extract_supported_model_catalog_handles_empty_body() {
        assert!(extract_supported_model_catalog(&serde_json::json!({})).is_empty());
    }

    /// A typed `stop` on the request counts as request-set, so a configured
    /// `stop` default must not gap-fill into `extra_body["stop"]`. Otherwise the
    /// wire would carry both a typed `stop` and an `extra_body["stop"]` key
    /// (duplicate/conflicting), breaking request-wins. Covers the Anthropic path
    /// (stop_sequences → typed stop) sharing this merge with configured kwargs.
    #[test]
    fn merge_chat_kwargs_gap_fill_does_not_shadow_typed_stop() {
        let mut request = family_request("m");
        request.stop = Some(vec!["STOP".to_string()]);
        let defaults = JsonMap::from_iter([("stop".to_string(), json!(["CONFIGURED"]))]);

        merge_chat_kwargs_gap_fill(&mut request, &defaults);

        assert_eq!(request.stop, Some(vec!["STOP".to_string()]));
        assert!(!request.extra_body.contains_key("stop"));
    }

    /// The gap-fill helper always applies the max-token-alias skip, so a
    /// configured/provider `max_tokens` default cannot land alongside a client
    /// max-token alias surviving in `extra_body` (e.g. a `/v1/responses`
    /// `max_completion_tokens`). The leaf path and the fallback path share this
    /// guard.
    #[test]
    fn merge_chat_kwargs_gap_fill_skips_max_token_alias_when_client_alias_present() {
        let mut request = family_request("m");
        request
            .extra_body
            .insert("max_completion_tokens".to_string(), json!(256));
        let defaults = JsonMap::from_iter([("max_tokens".to_string(), json!(4096))]);

        merge_chat_kwargs_gap_fill(&mut request, &defaults);

        // The provider/config alias must not land alongside the client alias.
        assert!(!request.extra_body.contains_key("max_tokens"));
        assert_eq!(
            request.extra_body.get("max_completion_tokens"),
            Some(&json!(256))
        );
    }

    // -------------------------------------------------------------------
    // BackendChatRequest identity (response id + serving provider): the
    // failover and routing rebuilds preserve both, and each response has its
    // own slot.
    // -------------------------------------------------------------------

    /// A throwaway leaf client (the URL/auth are irrelevant — these tests exercise
    /// the pure request-rebuild helpers, no network).
    fn offline_leaf() -> ReqwestUpstreamClient {
        ReqwestUpstreamClient::new(
            reqwest::Client::new(),
            url::Url::parse("https://upstream.test/v1").expect("url"),
            None,
            None,
            true,
            4096,
        )
    }

    /// A `BackendChatRequest` carrying a fresh serving-provider slot and a
    /// response id, as the engine builds it for each response.
    fn backend_with_identity(model: &str, response_id: &str) -> BackendChatRequest {
        BackendChatRequest::new(
            family_request(model),
            None,
            Some(response_id.to_string()),
            Some(Arc::new(super::ServingProvider::default())),
        )
    }

    #[test]
    fn failover_rebuild_preserves_response_id_and_shares_serving_arc() {
        // `request_for_provider` is the failover layer's rebuild. It must carry
        // `response_id` forward and clone the same `Arc<ServingProvider>` (so a name
        // recorded through the rebuilt request is visible on the original).
        let backend = backend_with_identity("glm-x", "resp_failover");
        let provider = FailoverUpstreamProvider::new(
            "p0",
            offline_leaf(),
            Some("upstream-model".to_string()),
            None,
            JsonMap::new(),
        );
        let rebuilt = FailoverUpstreamClient::request_for_provider(&provider, &backend);
        assert_eq!(rebuilt.response_id.as_deref(), Some("resp_failover"));
        let orig = backend.serving.as_ref().expect("original slot");
        let reb = rebuilt.serving.as_ref().expect("rebuilt slot");
        assert!(
            Arc::ptr_eq(orig, reb),
            "the rebuild must clone (share) the Arc, not allocate a new slot"
        );
        // Proof they share: a name recorded through the rebuilt request is
        // observable on the original.
        reb.set("p0");
        assert_eq!(orig.get(), Some("p0"));
    }

    #[test]
    fn routing_rebuild_preserves_response_id_and_shares_serving_arc() {
        // `routed_request` is the routing layer's rebuild. Same contract.
        let routing = super::RoutingUpstreamClient::new(Vec::new());
        let backend = backend_with_identity("requested", "resp_routing");
        let rebuilt = routing.routed_request(
            &backend,
            "served-model",
            "prov-a",
            super::MatchKind::ExactId,
        );
        assert_eq!(rebuilt.response_id.as_deref(), Some("resp_routing"));
        assert_eq!(rebuilt.request.model, "served-model");
        let orig = backend.serving.as_ref().expect("original slot");
        let reb = rebuilt.serving.as_ref().expect("rebuilt slot");
        assert!(
            Arc::ptr_eq(orig, reb),
            "routing rebuild must share the serving Arc"
        );
    }

    #[test]
    fn serving_provider_is_first_writer_wins() {
        let serving = super::ServingProvider::default();
        assert_eq!(serving.get(), None);
        serving.set("prov-1");
        serving.set("prov-2"); // Ignored.
        assert_eq!(serving.get(), Some("prov-1"));
    }

    #[test]
    fn concurrent_responses_have_independent_serving_providers() {
        // A client-wide slot would let response B's provider overwrite response
        // A's. A fresh slot per response (what the engine allocates) keeps each
        // response's provider distinct even under concurrent writes. Two responses,
        // each with its own slot threaded through a failover rebuild.
        let provider_a =
            FailoverUpstreamProvider::new("vllm-a", offline_leaf(), None, None, JsonMap::new());
        let provider_b =
            FailoverUpstreamProvider::new("sglang-b", offline_leaf(), None, None, JsonMap::new());
        let backend_a = backend_with_identity("m", "resp_a");
        let backend_b = backend_with_identity("m", "resp_b");
        let serving_a = Arc::clone(backend_a.serving.as_ref().unwrap());
        let serving_b = Arc::clone(backend_b.serving.as_ref().unwrap());

        // Distinct slots up front (each response has its own).
        assert!(!Arc::ptr_eq(&serving_a, &serving_b));

        let handles: Vec<_> = [
            (backend_a, provider_a, "vllm-a"),
            (backend_b, provider_b, "sglang-b"),
        ]
        .into_iter()
        .map(|(backend, provider, provider_name)| {
            std::thread::spawn(move || {
                // The failover layer records the provider on first-chunk success,
                // through the rebuilt request's slot.
                let rebuilt = FailoverUpstreamClient::request_for_provider(&provider, &backend);
                rebuilt.serving.as_ref().unwrap().set(provider_name);
            })
        })
        .collect();
        for handle in handles {
            handle.join().expect("thread");
        }

        // No cross-response overwrite: each slot holds only its own provider.
        assert_eq!(serving_a.get(), Some("vllm-a"));
        assert_eq!(serving_b.get(), Some("sglang-b"));
    }

    // ---- Leaf dispatch (real ReqwestUpstreamClient ↔ wiremock) ----

    use futures::StreamExt as _;
    use wiremock::Mock;
    use wiremock::MockServer;
    use wiremock::ResponseTemplate;
    use wiremock::matchers::method as wm_method;
    use wiremock::matchers::path as wm_path;

    #[tokio::test]
    async fn count_tokens_posts_finalized_payload_to_server_root_tokenize() {
        use super::UpstreamClient as _;

        let server = MockServer::start().await;
        Mock::given(wm_method("POST"))
            .and(wm_path("/tokenize"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"count": 42})))
            .expect(1)
            .mount(&server)
            .await;

        let client = ReqwestUpstreamClient::new(
            reqwest::Client::new(),
            format!("{}/v1", server.uri()).parse().expect("url"),
            None,
            None,
            true,
            4096,
        );
        let mut request = family_request("served-model");
        request.messages.push(ChatMessage {
            role: "user".to_string(),
            content: Some(json!([
                {"type": "text", "text": "hello"},
                {"type": "text", "text": "world"}
            ])),
            tool_call_id: None,
            name: None,
            reasoning_content: None,
            thinking: None,
            tool_calls: None,
        });
        let backend = BackendChatRequest::new(request, None, None, None);

        assert_eq!(
            client.count_tokens(&backend).await.expect("count"),
            Some(42)
        );
        let received = server.received_requests().await.expect("requests");
        let body: Value = serde_json::from_slice(&received[0].body).expect("json body");
        assert_eq!(body["model"], json!("served-model"));
        assert_eq!(body["messages"][0]["content"], json!("hello\nworld"));
        assert!(body.get("stream").is_none());
    }

    /// A minimal valid upstream SSE success body (`bounded_sse_byte_stream` parses
    /// it, so `stream_chat_completion` returns Ok and the capture is observable).
    fn sse_ok_body() -> String {
        "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"m\",\
         \"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n\
         data: [DONE]\n\n"
            .to_string()
    }

    /// A real leaf client pointed at `server_uri`.
    fn wiremock_leaf_client(server_uri: &str) -> ReqwestUpstreamClient {
        ReqwestUpstreamClient::with_options(
            reqwest::Client::new(),
            format!("{server_uri}/v1/").parse().expect("url"),
            None,
            None,
            true,
            4096,
            1024 * 1024,
        )
    }

    /// The `upstream_request` timeline events `hub` retains for `response_id`,
    /// oldest first.
    fn upstream_request_events(
        hub: &crate::monitor::MonitorHub,
        response_id: &str,
    ) -> Vec<crate::monitor::DebugTimelineEvent> {
        hub.snapshot()
            .messages
            .into_iter()
            .filter_map(|message| match message {
                crate::monitor::DebugWsMessage::EventAppend {
                    response_id: id,
                    event,
                } if id == response_id && event.kind == "upstream_request" => Some(event),
                _ => None,
            })
            .collect()
    }

    #[tokio::test]
    async fn leaf_reports_each_on_wire_request_to_the_monitor() {
        // One dispatch that sends twice: the upstream rejects the first POST as a
        // context overflow, and the leaf retries with a reduced completion budget.
        let server = MockServer::start().await;
        let overflow = "This model's maximum context length is 202752 tokens. \
            However, you requested 64000 output tokens and your prompt contains 139000 input tokens.";
        Mock::given(wm_method("POST"))
            .and(wm_path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(400).set_body_string(overflow))
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(wm_method("POST"))
            .and(wm_path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_raw(sse_ok_body(), "text/event-stream"),
            )
            .mount(&server)
            .await;

        // Only the leaf's finalization merges the configured `chat_template_kwargs`
        // into the request, and only its sanitization drops a `tool_choice` sent
        // without tools. Both showing up in the event prove it carries the
        // on-wire body, not the request handed to the leaf.
        let hub = crate::monitor::MonitorHub::new(8);
        let client = wiremock_leaf_client(&server.uri())
            .with_finalization_policies(global_kwargs_policies(JsonMap::from_iter([(
                "chat_template_kwargs".to_string(),
                json!({"enable_thinking": false}),
            )])))
            .with_monitor(hub.clone());
        let mut request = family_request("served-model");
        request.tool_choice = Some(json!("auto"));
        request.max_output_tokens = Some(64000);
        let backend = BackendChatRequest::new(request, None, Some("resp_leaf".to_string()), None);

        let mut stream = client
            .stream_chat_completion(&backend)
            .await
            .expect("retry stream opens");
        while stream.next().await.is_some() {}

        let events = upstream_request_events(&hub, "resp_leaf");
        let received = server
            .received_requests()
            .await
            .expect("wiremock recorded requests");
        assert_eq!(received.len(), 2, "first attempt + one shrink retry");
        assert_eq!(events.len(), 2, "one event per chat POST");
        for (index, (event, on_wire)) in events.iter().zip(&received).enumerate() {
            let preview: Value = serde_json::from_str(
                event
                    .payload_preview
                    .as_deref()
                    .expect("event carries a payload preview"),
            )
            .expect("preview is JSON");
            let on_wire: Value =
                serde_json::from_slice(&on_wire.body).expect("received body is JSON");
            assert_eq!(preview, on_wire, "event {index} carries the on-wire body");
            assert_eq!(
                preview["chat_template_kwargs"]["enable_thinking"],
                json!(false)
            );
            assert!(preview.get("tool_choice").is_none());
            assert!(
                event
                    .summary
                    .starts_with(&format!("round=1 attempt={} ", index + 1)),
                "the shrunk retry is the second attempt of the round: {}",
                event.summary
            );
            let attempt = event.attempt.as_ref().expect("the event names its attempt");
            assert_eq!(
                (attempt.round, attempt.attempt, attempt.upstream.as_str()),
                (1, index + 1, "primary")
            );
            assert_eq!(attempt.model, "served-model");
            assert_eq!(attempt.base_url, format!("{}/v1/", server.uri()));
        }
        // Each POST is followed by its outcome: the overflow that is retried on
        // the same upstream, then the response that serves the request.
        let outcomes: Vec<_> = hub
            .snapshot()
            .messages
            .into_iter()
            .filter_map(|message| match message {
                crate::monitor::DebugWsMessage::EventAppend { event, .. }
                    if event.kind == "upstream_response" =>
                {
                    event.attempt
                }
                _ => None,
            })
            .collect();
        assert_eq!(outcomes.len(), 2, "one outcome per chat POST");
        assert_eq!(
            (outcomes[0].round, outcomes[0].attempt, outcomes[0].status),
            (1, 1, Some(400))
        );
        assert_eq!(outcomes[0].failure.as_deref(), Some("status"));
        assert!(outcomes[0].will_retry, "the shrunk request follows");
        assert!(
            outcomes[0]
                .message
                .as_deref()
                .is_some_and(|message| message.contains("maximum context length")),
            "{:?}",
            outcomes[0].message
        );
        assert_eq!(
            (outcomes[1].round, outcomes[1].attempt, outcomes[1].status),
            (1, 2, Some(200))
        );
        assert_eq!(outcomes[1].failure, None);
        assert!(!outcomes[1].will_retry);
        assert!(outcomes.iter().all(|outcome| outcome.elapsed_ms.is_some()));
        let max_tokens = |event: &crate::monitor::DebugTimelineEvent| {
            serde_json::from_str::<Value>(event.payload_preview.as_deref().expect("preview"))
                .expect("preview is JSON")["max_tokens"]
                .clone()
        };
        assert_eq!(max_tokens(&events[0]), json!(64000));
        assert_eq!(
            max_tokens(&events[1]),
            json!(63652),
            "the second event carries the shrunk retry body (202752-100-139000)"
        );
    }

    /// A leaf pointed at `server` that returns the SSE 200 success body; `bare`
    /// marks it the direct engine upstream (`into_bare_primary`).
    async fn sse_ok_leaf(server: &MockServer, bare: bool) -> ReqwestUpstreamClient {
        Mock::given(wm_method("POST"))
            .and(wm_path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_raw(sse_ok_body(), "text/event-stream"),
            )
            .mount(server)
            .await;
        let leaf = ReqwestUpstreamClient::with_options(
            reqwest::Client::new(),
            format!("{}/v1/", server.uri()).parse().expect("url"),
            None,
            None,
            true,
            4096,
            1024 * 1024,
        );
        if bare { leaf.into_bare_primary() } else { leaf }
    }

    #[tokio::test]
    async fn bare_leaf_tags_provider_primary() {
        // When the leaf is the engine's upstream directly (marked `into_bare_primary`),
        // it records the provider `"primary"` so every response carries a provider.
        let server = MockServer::start().await;
        let client = sse_ok_leaf(&server, true).await;
        let serving = Arc::new(super::ServingProvider::default());
        let backend =
            BackendChatRequest::new(family_request("m"), None, None, Some(Arc::clone(&serving)));
        let mut stream = client
            .stream_chat_completion(&backend)
            .await
            .expect("stream opens");
        while stream.next().await.is_some() {}

        assert_eq!(
            serving.get(),
            Some("primary"),
            "bare leaf path tags a synthetic `primary` provider"
        );
    }

    #[tokio::test]
    async fn nested_failover_leaf_does_not_clobber_real_provider() {
        // A leaf nested in a failover client must not tag `"primary"` — otherwise
        // (first-writer-wins, and the leaf runs before the failover's first-chunk
        // success) it would win over the real provider name. Drive the failover
        // client end-to-end and assert the slot carries the provider's name.
        let server = MockServer::start().await;
        let leaf = sse_ok_leaf(&server, false).await; // Not bare: it is wrapped.
        let failover = FailoverUpstreamClient::new(vec![FailoverUpstreamProvider::new(
            "real-vllm",
            leaf,
            None,
            None,
            JsonMap::new(),
        )]);
        let serving = Arc::new(super::ServingProvider::default());
        let backend =
            BackendChatRequest::new(family_request("m"), None, None, Some(Arc::clone(&serving)));
        let mut stream = failover
            .stream_chat_completion(&backend)
            .await
            .expect("stream opens");
        while stream.next().await.is_some() {}

        assert_eq!(
            serving.get(),
            Some("real-vllm"),
            "the failover layer's real provider name wins; the nested leaf did NOT tag `primary`"
        );
    }

    /// The request-shaped status set has exactly the pinned members.
    #[test]
    fn request_shaped_statuses_are_exactly_400_413_415_422() {
        let request_shaped =
            |status: StatusCode| UpstreamFailure::Status(status).is_request_shaped();
        for status in [
            StatusCode::BAD_REQUEST,
            StatusCode::PAYLOAD_TOO_LARGE,
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            StatusCode::UNPROCESSABLE_ENTITY,
        ] {
            assert!(
                request_shaped(status),
                "{status} must be request-shaped (never counted against a provider)"
            );
        }
        // 401/403/404/408/429 and a representative 5xx must not be
        // request-shaped: they count against a chain or group member.
        for status in [
            StatusCode::UNAUTHORIZED,
            StatusCode::FORBIDDEN,
            StatusCode::NOT_FOUND,
            StatusCode::REQUEST_TIMEOUT,
            StatusCode::TOO_MANY_REQUESTS,
            StatusCode::INTERNAL_SERVER_ERROR,
            StatusCode::BAD_GATEWAY,
            StatusCode::SERVICE_UNAVAILABLE,
        ] {
            assert!(
                !request_shaped(status),
                "{status} must NOT be request-shaped"
            );
        }
    }

    fn chain_provider(name: &str, server_uri: &str) -> FailoverUpstreamProvider {
        FailoverUpstreamProvider::new(
            name,
            wiremock_leaf_client(server_uri),
            None,
            None,
            JsonMap::new(),
        )
    }

    async fn mount_chat(server: &MockServer, response: ResponseTemplate) {
        Mock::given(wm_method("POST"))
            .and(wm_path("/v1/chat/completions"))
            .respond_with(response)
            .mount(server)
            .await;
    }

    async fn chat_hits(server: &MockServer) -> usize {
        server
            .received_requests()
            .await
            .expect("recorded requests")
            .iter()
            .filter(|request| request.url.path() == "/v1/chat/completions")
            .count()
    }

    fn chat_backend() -> BackendChatRequest {
        BackendChatRequest::new(family_request("m"), None, None, None)
    }

    async fn drain_ok(mut stream: super::UpstreamStream) {
        while let Some(item) = stream.next().await {
            item.expect("chunk");
        }
    }

    /// A request-shaped 400 from a standalone upstream (for example an image
    /// reaching a text-only backend) surfaces as an error and leaves no
    /// state behind: the next, unrelated request is dialed and served.
    #[tokio::test]
    async fn request_shaped_400_leaves_no_state_and_the_next_request_is_served() {
        let server = MockServer::start().await;
        Mock::given(wm_method("POST"))
            .and(wm_path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(400).set_body_string(
                "{\"error\":{\"message\":\"DeepSeek-V4-Flash-DSpark is not a multimodal \
                 model\",\"type\":\"BadRequestError\",\"code\":400}}",
            ))
            .up_to_n_times(1)
            .mount(&server)
            .await;
        mount_chat(
            &server,
            ResponseTemplate::new(200).set_body_string(sse_ok_body()),
        )
        .await;

        let failover = FailoverUpstreamClient::new(vec![chain_provider("primary", &server.uri())]);

        let err = match failover.stream_chat_completion(&chat_backend()).await {
            Ok(_) => panic!("a request-shaped 400 must surface as an error, not a stream"),
            Err(err) => err,
        };
        assert_eq!(
            err.upstream_failure_kind(),
            Some(UpstreamFailure::Status(StatusCode::BAD_REQUEST))
        );
        assert!(
            err.to_string().contains("400"),
            "error must carry the upstream status: {err}"
        );
        assert!(!failover.member_is_marked(0));

        drain_ok(
            failover
                .stream_chat_completion(&chat_backend())
                .await
                .expect("the second, unrelated request must be served"),
        )
        .await;
        assert_eq!(chat_hits(&server).await, 2);
    }

    /// No status marks a standalone upstream: after any number of failing
    /// responses every further request is still dialed.
    #[tokio::test]
    async fn standalone_upstream_is_never_marked_for_its_responses() {
        for status in [500u16, 503, 429, 401, 404] {
            let server = MockServer::start().await;
            mount_chat(
                &server,
                ResponseTemplate::new(status).set_body_string("provider unavailable"),
            )
            .await;
            let failover = FailoverUpstreamClient::new(vec![chain_provider("only", &server.uri())]);
            for attempt in 1..=5 {
                let err = match failover.stream_chat_completion(&chat_backend()).await {
                    Ok(_) => panic!("status {status} must surface as an error"),
                    Err(err) => err,
                };
                assert_eq!(
                    err.upstream_failure_kind(),
                    Some(UpstreamFailure::Status(
                        StatusCode::from_u16(status).unwrap()
                    ))
                );
                assert_eq!(chat_hits(&server).await, attempt, "status {status}");
            }
            assert!(!failover.member_is_marked(0), "status {status}");
        }
    }

    /// A standalone upstream whose endpoint is unreachable fails without a
    /// dial; marking the endpoint reachable again restores dispatch.
    #[tokio::test]
    async fn standalone_upstream_refuses_without_dialing_while_unreachable() {
        let server = MockServer::start().await;
        mount_chat(
            &server,
            ResponseTemplate::new(200).set_body_string(sse_ok_body()),
        )
        .await;
        let failover =
            FailoverUpstreamClient::new(vec![chain_provider("solo-vllm", &server.uri())]);
        let health = Arc::clone(&failover.providers[0].client.health);

        health.mark_unreachable("connection refused by an earlier request");
        let err = match failover.stream_chat_completion(&chat_backend()).await {
            Ok(_) => panic!("an unreachable standalone upstream must not be dialed"),
            Err(err) => err,
        };
        assert_eq!(err.status, StatusCode::BAD_GATEWAY);
        assert_eq!(err.client_message, "upstream \"solo-vllm\" is unreachable");
        assert_eq!(
            err.upstream_failure_kind(),
            Some(UpstreamFailure::Unreachable)
        );
        let proxied = failover
            .proxy(ProxyRequest {
                surface: ProxySurface::Completions,
                headers: HeaderMap::new(),
                payload: ProxyPayload::Raw(Bytes::from_static(b"{}")),
                model: String::new(),
                stream: false,
                request_timeout: std::time::Duration::from_secs(5),
                response_id: None,
                further_candidate: false,
                retry: RetryHint::default(),
            })
            .await
            .expect_err("the completions proxy refuses the same way");
        assert_eq!(
            proxied.client_message,
            "upstream \"solo-vllm\" is unreachable"
        );
        assert!(server.received_requests().await.unwrap().is_empty());

        health.mark_reachable();
        drain_ok(
            failover
                .stream_chat_completion(&chat_backend())
                .await
                .expect("served once reachable"),
        )
        .await;
    }

    /// The last provider of a chain is not held for its first event, so an
    /// error event its stream opens with is read while the stream is relayed.
    /// It counts against the member like the error event of a held stream, and
    /// leaves no state on a standalone upstream.
    #[tokio::test]
    async fn an_unheld_stream_that_opens_with_an_error_counts_against_a_chain_member_only() {
        let error_stream = "data: {\"error\":{\"type\":\"server_error\",\"message\":\"full\"}}\n\n";
        let down = MockServer::start().await;
        let erroring = MockServer::start().await;
        for (server, response) in [
            (&down, ResponseTemplate::new(503)),
            (
                &erroring,
                ResponseTemplate::new(200).set_body_raw(error_stream, "text/event-stream"),
            ),
        ] {
            Mock::given(wm_method("POST"))
                .and(wm_path("/v1/completions"))
                .respond_with(response)
                .mount(server)
                .await;
        }
        async fn relay(client: &FailoverUpstreamClient) -> String {
            let response = client
                .proxy(ProxyRequest {
                    surface: ProxySurface::Completions,
                    headers: HeaderMap::new(),
                    payload: ProxyPayload::Raw(Bytes::from_static(b"{}")),
                    model: String::new(),
                    stream: true,
                    request_timeout: std::time::Duration::from_secs(5),
                    response_id: None,
                    further_candidate: false,
                    retry: RetryHint::default(),
                })
                .await
                .expect("the last provider's response is relayed");
            assert_eq!(response.status, StatusCode::OK);
            let mut body = response.body;
            let mut bytes = Vec::new();
            while let Some(chunk) = body.next().await {
                bytes.extend_from_slice(&chunk.expect("chunk"));
            }
            String::from_utf8(bytes).expect("utf-8")
        }

        let chain = FailoverUpstreamClient::new(vec![
            chain_provider("down", &down.uri()),
            chain_provider("erroring", &erroring.uri()),
        ]);
        for _ in 0..3 {
            assert_eq!(relay(&chain).await, error_stream);
        }
        assert!(chain.members[1].is_backing_off());

        let standalone = FailoverUpstreamClient::new(vec![chain_provider("solo", &erroring.uri())]);
        for _ in 0..3 {
            assert_eq!(relay(&standalone).await, error_stream);
        }
        assert!(!standalone.members[0].is_backing_off());
    }

    /// Statuses that are not request-shaped fail over to the next chain member.
    /// One failure leaves the primary first in line; three in a row order it
    /// last, so the backup takes requests without the primary being dialed.
    #[tokio::test]
    async fn non_request_shaped_statuses_fail_over_and_three_in_a_row_deprioritise_the_primary() {
        for status in [500u16, 502, 503, 408, 429, 401, 403, 404] {
            let down = MockServer::start().await;
            mount_chat(
                &down,
                ResponseTemplate::new(status).set_body_string("provider unavailable"),
            )
            .await;
            let up = MockServer::start().await;
            mount_chat(
                &up,
                ResponseTemplate::new(200).set_body_string(sse_ok_body()),
            )
            .await;

            let failover = FailoverUpstreamClient::new(vec![
                chain_provider("primary", &down.uri()),
                chain_provider("backup", &up.uri()),
            ]);

            for attempt in 1..=3 {
                assert_eq!(failover.provider_order(), vec![0, 1], "status {status}");
                let serving = Arc::new(super::ServingProvider::default());
                let backend = BackendChatRequest::new(
                    family_request("m"),
                    None,
                    Some(format!("resp_{status}")),
                    Some(Arc::clone(&serving)),
                );
                drain_ok(
                    failover
                        .stream_chat_completion(&backend)
                        .await
                        .unwrap_or_else(|err| {
                            panic!("status {status} must fail over to backup: {err}")
                        }),
                )
                .await;
                assert_eq!(
                    serving.get(),
                    Some("backup"),
                    "status {status} must fail over onto a served backup"
                );
                assert_eq!(chat_hits(&down).await, attempt, "status {status}");
            }

            assert!(failover.member_is_marked(0), "status {status}");
            assert!(!failover.member_is_marked(1), "status {status}");
            assert_eq!(failover.provider_order(), vec![1, 0], "status {status}");
            drain_ok(
                failover
                    .stream_chat_completion(&chat_backend())
                    .await
                    .expect("backup serves"),
            )
            .await;
            assert_eq!(
                chat_hits(&down).await,
                3,
                "status {status}: a backing-off primary is not dialed while the backup serves"
            );
        }
    }

    /// A request-shaped status from a chain member still tries the next member,
    /// and is never counted against the member that returned it.
    #[tokio::test]
    async fn request_shaped_status_tries_the_next_member_without_counting() {
        let rejecting = MockServer::start().await;
        mount_chat(
            &rejecting,
            ResponseTemplate::new(422).set_body_string("unprocessable"),
        )
        .await;
        let up = MockServer::start().await;
        mount_chat(
            &up,
            ResponseTemplate::new(200).set_body_string(sse_ok_body()),
        )
        .await;
        let failover = FailoverUpstreamClient::new(vec![
            chain_provider("primary", &rejecting.uri()),
            chain_provider("backup", &up.uri()),
        ]);
        for attempt in 1..=5 {
            drain_ok(
                failover
                    .stream_chat_completion(&chat_backend())
                    .await
                    .expect("backup serves"),
            )
            .await;
            assert_eq!(chat_hits(&rejecting).await, attempt);
        }
        assert!(!failover.member_is_marked(0));
        assert_eq!(failover.provider_order(), vec![0, 1]);
    }

    /// Chain order from health state alone: unreachable members are left out,
    /// backing-off members go last, a success clears the backoff, and when
    /// every member is marked all are tried in configured order.
    #[tokio::test(start_paused = true)]
    async fn chain_order_follows_member_health() {
        let failover = FailoverUpstreamClient::new(vec![
            chain_provider("a", "http://127.0.0.1:9"),
            chain_provider("b", "http://127.0.0.1:10"),
            chain_provider("c", "http://127.0.0.1:11"),
        ]);
        let health = |index: usize| Arc::clone(&failover.providers[index].client.health);
        let fail = |index: usize| {
            failover.record_failure(
                index,
                &AppError::upstream_failure("boom", UpstreamFailure::StreamError),
            )
        };
        assert_eq!(failover.provider_order(), vec![0, 1, 2]);

        health(0).mark_unreachable("refused");
        assert_eq!(failover.provider_order(), vec![1, 2]);

        fail(1);
        fail(1);
        assert_eq!(failover.provider_order(), vec![1, 2]);
        fail(1);
        assert_eq!(failover.provider_order(), vec![2, 1]);

        // Request-shaped failures never count.
        for _ in 0..5 {
            failover.record_failure(
                2,
                &AppError::upstream_failure(
                    "rejected",
                    UpstreamFailure::Status(StatusCode::BAD_REQUEST),
                ),
            );
        }
        assert_eq!(failover.provider_order(), vec![2, 1]);

        // Every member marked: all are tried, in configured order.
        fail(2);
        fail(2);
        fail(2);
        assert_eq!(failover.provider_order(), vec![0, 1, 2]);

        failover.members[1].record_success();
        assert_eq!(failover.provider_order(), vec![1, 2]);

        health(0).mark_reachable();
        assert_eq!(failover.provider_order(), vec![0, 1, 2]);

        // The backoff ends on its own.
        tokio::time::advance(std::time::Duration::from_secs(16)).await;
        assert_eq!(failover.provider_order(), vec![0, 1, 2]);
        assert!(!failover.member_is_marked(2));
    }

    /// A refused connection is classified as a dial failure and marks the
    /// endpoint unreachable at once; the next probe that gets a response
    /// restores it and publishes the model list.
    #[tokio::test]
    async fn refused_connection_marks_the_endpoint_until_a_probe_succeeds() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let address = listener.local_addr().expect("address");
        drop(listener);
        let leaf = wiremock_leaf_client(&format!("http://{address}"));

        let err = match leaf.stream_chat_completion(&chat_backend()).await {
            Ok(_) => panic!("nothing listens on the endpoint"),
            Err(err) => err,
        };
        assert_eq!(
            err.upstream_failure_kind(),
            Some(UpstreamFailure::Unreachable)
        );
        assert!(!leaf.endpoint_snapshot().reachable);

        leaf.probe_endpoints().await;
        let down = leaf.endpoint_snapshot();
        assert!(!down.reachable);
        assert!(down.models.is_none());
        assert!(down.last_probe.is_some());

        let server = MockServer::builder()
            .listener(std::net::TcpListener::bind(address).expect("rebind"))
            .start()
            .await;
        Mock::given(wm_method("GET"))
            .and(wm_path("/v1/models"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("etag", "\"v1\"")
                    .set_body_json(json!({"object": "list", "data": [{"id": "model-a"}]})),
            )
            .mount(&server)
            .await;
        leaf.probe_endpoints().await;
        let up = leaf.endpoint_snapshot();
        assert!(up.reachable);
        assert_eq!(up.last_error, None);
        let models = up.models.expect("model list");
        assert_eq!(models.body["data"][0]["id"], "model-a");
        assert_eq!(models.etag.as_deref(), Some("\"v1\""));
    }

    /// A probe that gets an HTTP response without a model list keeps the
    /// endpoint reachable and keeps the last good list.
    #[tokio::test]
    async fn probe_without_a_model_list_keeps_the_endpoint_reachable() {
        let server = MockServer::start().await;
        Mock::given(wm_method("GET"))
            .and(wm_path("/v1/models"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!({"object": "list", "data": [{"id": "model-a"}]})),
            )
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(wm_method("GET"))
            .and(wm_path("/v1/models"))
            .respond_with(ResponseTemplate::new(503).set_body_string("loading"))
            .mount(&server)
            .await;
        let leaf = wiremock_leaf_client(&server.uri());
        leaf.probe_endpoints().await;
        leaf.probe_endpoints().await;
        let snapshot = leaf.endpoint_snapshot();
        assert!(snapshot.reachable);
        assert!(
            snapshot
                .last_error
                .as_deref()
                .is_some_and(|error| error.contains("503"))
        );
        assert_eq!(
            snapshot.models.expect("last good list").body["data"][0]["id"],
            "model-a"
        );
    }

    /// The wait for response headers is bounded by the request timeout and
    /// classified separately from a stream timeout.
    #[tokio::test]
    async fn header_wait_is_bounded_by_the_request_timeout() {
        let server = MockServer::start().await;
        mount_chat(
            &server,
            ResponseTemplate::new(200)
                .set_delay(std::time::Duration::from_secs(30))
                .set_body_string(sse_ok_body()),
        )
        .await;
        let leaf = wiremock_leaf_client(&server.uri());
        let started = std::time::Instant::now();
        let err = match leaf
            .stream_chat_completion_with_timeout(
                &chat_backend(),
                std::time::Duration::from_millis(200),
            )
            .await
        {
            Ok(_) => panic!("headers are delayed past the timeout"),
            Err(err) => err,
        };
        assert_eq!(
            err.upstream_failure_kind(),
            Some(UpstreamFailure::HeaderTimeout)
        );
        assert!(started.elapsed() < std::time::Duration::from_secs(10));
        // A response arrived late or not at all; the endpoint is not marked.
        assert!(leaf.endpoint_snapshot().reachable);
    }
}

#[cfg(test)]
mod resolve_match_kind_tests {
    use super::*;
    use std::collections::HashMap;

    /// Single-provider catalog serving exactly `model`, with the canonical-key
    /// index populated so rule-4 normalization is exercised too.
    fn catalog_serving(model: &str) -> RoutingModelCatalog {
        let candidate = RoutingModelCandidate {
            provider_index: 0,
            model_id: model.to_string(),
            target: RoutingModelTarget::Primary,
        };
        let mut ids_by_key = HashMap::new();
        ids_by_key.insert(canonical_model_key(model), vec![candidate.clone()]);
        RoutingModelCatalog {
            strict_routing: false,
            provider_catalogs: vec![RoutingProviderModelCatalog {
                candidates: vec![candidate],
                context_limit_by_id: HashMap::new(),
            }],
            union_entries: Vec::new(),
            union_ids: vec![model.to_string()],
            union_context_limit_by_id: HashMap::new(),
            ids_by_key,
            routes: Vec::new(),
        }
    }

    fn resolved_id(resolution: &RoutingResolution) -> &str {
        match resolution {
            RoutingResolution::Catalog(candidate) => &candidate.model_id,
            RoutingResolution::Route { model_id, .. } => model_id,
        }
    }

    #[test]
    fn exact_id_reports_exact_match() {
        let (resolution, kind) = catalog_serving("served-model")
            .resolve("served-model")
            .expect("resolves");
        assert_eq!(kind, MatchKind::ExactId);
        assert_eq!(resolved_id(&resolution), "served-model");
    }

    #[test]
    fn case_or_punctuation_variant_reports_canonical_key() {
        // Not an exact id (case differs), so it must normalize via the canonical
        // key rather than silently dropping to the default fallback.
        let (resolution, kind) = catalog_serving("served-model")
            .resolve("SERVED_MODEL")
            .expect("resolves");
        assert_eq!(kind, MatchKind::CanonicalKey);
        assert_eq!(resolved_id(&resolution), "served-model");
    }

    #[test]
    fn unknown_model_reports_default_fallback() {
        // An incoming `claude-opus-*` name that the backend does not serve falls
        // back to the first catalog model, tagged Default so the dispatch site
        // logs a WARN.
        let (resolution, kind) = catalog_serving("served-model")
            .resolve("claude-opus-4")
            .expect("falls back to default");
        assert_eq!(kind, MatchKind::Default);
        assert_eq!(resolved_id(&resolution), "served-model");
    }

    #[test]
    fn strict_routing_catalog_accepts_exact_and_blank_but_rejects_implicit_aliases() {
        let mut catalog = catalog_serving("served-model");
        catalog.strict_routing = true;
        for model in ["served-model", "", "  "] {
            let (resolution, _) = catalog.resolve(model).expect("valid selection");
            assert_eq!(resolved_id(&resolution), "served-model");
        }
        for model in ["SERVED_MODEL", "unknown"] {
            assert!(catalog.resolve(model).is_none());
            assert_eq!(catalog.resolution_error(model).status.as_u16(), 400);
        }
    }

    #[test]
    fn empty_catalog_resolves_to_none() {
        let empty = RoutingModelCatalog {
            strict_routing: false,
            provider_catalogs: Vec::new(),
            union_entries: Vec::new(),
            union_ids: Vec::new(),
            union_context_limit_by_id: HashMap::new(),
            ids_by_key: HashMap::new(),
            routes: Vec::new(),
        };
        assert!(empty.resolve("anything").is_none());
    }
}
