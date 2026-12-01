//! Upstream endpoint health: reachability, the last good `/v1/models` list,
//! the background probers that maintain both, and the consecutive-failure
//! backoff of fallback-chain and load-balance-group members.
//!
//! An endpoint is one base URL plus API key. Its state is shared by every leaf
//! client that dispatches to it and survives configuration reloads through
//! [`HealthRegistry`]. The request path only reads and flips this state under
//! short synchronous locks; all `/v1/models` network IO belongs to the probers.

use crate::error::UpstreamFailure;
use reqwest::Url;
use serde_json::Value;
use std::collections::HashMap;
use std::collections::HashSet;
use std::sync::Arc;
use std::sync::Mutex;
use std::time::Duration;
use tokio::time::Instant;
use tokio::time::MissedTickBehavior;
use tokio_util::task::AbortOnDropHandle;

/// Consecutive counted failures after which a chain or group member is tried
/// last.
const MEMBER_FAILURE_THRESHOLD: u32 = 3;

/// How long a member that reached [`MEMBER_FAILURE_THRESHOLD`] is tried last.
const MEMBER_BACKOFF: Duration = Duration::from_secs(15);

/// Probe timeout of a leaf client built without an explicit one.
pub(crate) const DEFAULT_PROBE_TIMEOUT: Duration = Duration::from_secs(13);

/// Time added to the configured connect timeout to bound one probe, covering
/// the response headers and body after the dial.
pub(crate) const PROBE_RESPONSE_ALLOWANCE: Duration = Duration::from_secs(3);

/// A `/v1/models` response body and the `ETag` it was served with.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelList {
    pub body: Value,
    pub etag: Option<String>,
}

/// Point-in-time view of one endpoint's health.
#[derive(Debug, Clone)]
pub struct EndpointSnapshot {
    /// `false` after a dial failure or a probe that got no HTTP response;
    /// `true` again after any HTTP response.
    pub reachable: bool,
    /// The most recent successfully fetched model list. Retained while the
    /// endpoint is unreachable or its `/v1/models` route fails.
    pub models: Option<Arc<ModelList>>,
    /// When the most recent probe finished. `None` before the first probe.
    pub last_probe: Option<Instant>,
    /// Why the most recent probe or dial failed. `None` after a probe that
    /// fetched a model list.
    pub last_error: Option<String>,
}

#[derive(Debug)]
struct EndpointState {
    reachable: bool,
    /// When the endpoint last went from reachable to unreachable. `None` while
    /// it is reachable.
    unreachable_since: Option<Instant>,
    models: Option<Arc<ModelList>>,
    /// Incremented whenever `models` changes, so catalogs assembled from it can
    /// be cached.
    revision: u64,
    /// The most recent probe got an HTTP response without a usable model list.
    catalog_failing: bool,
    last_probe: Option<Instant>,
    last_error: Option<String>,
    /// The endpoint answered a `/tokenize` call with 404 or 405. Cleared when
    /// the endpoint becomes unreachable, because the server that comes back
    /// may be a different one.
    tokenize_unsupported: bool,
}

/// Shared health state of one upstream endpoint.
#[derive(Debug)]
pub struct EndpointHealth {
    /// The base URL without credentials, for log lines.
    label: String,
    state: Mutex<EndpointState>,
}

/// Result of one `/v1/models` probe.
#[derive(Debug)]
pub(crate) enum ProbeOutcome {
    /// A 2xx response with a JSON body.
    Models(ModelList),
    /// An HTTP response that carries no usable model list.
    NoCatalog(String),
    /// No HTTP response: the dial failed, the connection broke, or the probe
    /// timed out.
    Unreachable(String),
}

impl EndpointHealth {
    /// State for an endpoint that has not been probed yet. It starts reachable
    /// so requests are attempted until a dial or probe says otherwise.
    pub(crate) fn new(base_url: &Url) -> Self {
        let mut label = base_url.clone();
        let _ = label.set_username("");
        let _ = label.set_password(None);
        Self {
            label: label.to_string(),
            state: Mutex::new(EndpointState {
                reachable: true,
                unreachable_since: None,
                models: None,
                revision: 0,
                catalog_failing: false,
                last_probe: None,
                last_error: None,
                tokenize_unsupported: false,
            }),
        }
    }

    fn state(&self) -> std::sync::MutexGuard<'_, EndpointState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn snapshot(&self) -> EndpointSnapshot {
        let state = self.state();
        EndpointSnapshot {
            reachable: state.reachable,
            models: state.models.clone(),
            last_probe: state.last_probe,
            last_error: state.last_error.clone(),
        }
    }

    pub(crate) fn is_reachable(&self) -> bool {
        self.state().reachable
    }

    /// The endpoint's base URL without credentials.
    pub(crate) fn label(&self) -> &str {
        &self.label
    }

    /// How long the endpoint has been unreachable without interruption. `None`
    /// while it is reachable.
    pub(crate) fn unreachable_for(&self) -> Option<Duration> {
        self.state().unreachable_since.map(|since| since.elapsed())
    }

    pub(crate) fn has_been_probed(&self) -> bool {
        self.state().last_probe.is_some()
    }

    /// The last good model list.
    pub(crate) fn models(&self) -> Option<Arc<ModelList>> {
        self.state().models.clone()
    }

    /// The last good model list with the revision it was stored under.
    pub(crate) fn models_with_revision(&self) -> (u64, Option<Arc<ModelList>>) {
        let state = self.state();
        (state.revision, state.models.clone())
    }

    /// Whether the endpoint has answered a `/tokenize` call with 404 or 405.
    pub(crate) fn tokenize_unsupported(&self) -> bool {
        self.state().tokenize_unsupported
    }

    /// Record that the endpoint answered a `/tokenize` call with 404 or 405.
    pub(crate) fn mark_tokenize_unsupported(&self) {
        self.state().tokenize_unsupported = true;
    }

    /// Record that the endpoint answered a request with an HTTP response.
    pub(crate) fn mark_reachable(&self) {
        let mut state = self.state();
        self.set_reachable(&mut state);
    }

    /// Record that a request could not connect to the endpoint.
    pub(crate) fn mark_unreachable(&self, error: &str) {
        let mut state = self.state();
        self.set_unreachable(&mut state, error);
    }

    pub(crate) fn record_probe(&self, outcome: ProbeOutcome) {
        let mut state = self.state();
        state.last_probe = Some(Instant::now());
        match outcome {
            ProbeOutcome::Models(models) => {
                self.set_reachable(&mut state);
                state.last_error = None;
                if std::mem::take(&mut state.catalog_failing) {
                    tracing::info!(endpoint = %self.label, "upstream model catalog available");
                }
                if state.models.as_deref() != Some(&models) {
                    state.models = Some(Arc::new(models));
                    state.revision += 1;
                }
            }
            ProbeOutcome::NoCatalog(error) => {
                self.set_reachable(&mut state);
                if !std::mem::replace(&mut state.catalog_failing, true) {
                    tracing::warn!(
                        endpoint = %self.label,
                        error = %error,
                        "upstream model catalog unavailable"
                    );
                }
                state.last_error = Some(error);
            }
            ProbeOutcome::Unreachable(error) => self.set_unreachable(&mut state, &error),
        }
    }

    fn set_reachable(&self, state: &mut EndpointState) {
        if !state.reachable {
            state.reachable = true;
            state.unreachable_since = None;
            tracing::info!(endpoint = %self.label, "upstream endpoint reachable");
        }
    }

    fn set_unreachable(&self, state: &mut EndpointState, error: &str) {
        if state.reachable {
            state.reachable = false;
            state.tokenize_unsupported = false;
            state.unreachable_since = Some(Instant::now());
            tracing::warn!(
                endpoint = %self.label,
                error = %error,
                "upstream endpoint unreachable"
            );
        }
        state.last_error = Some(error.to_string());
    }
}

/// Fetches `/v1/models` from one endpoint and records the result on its
/// [`EndpointHealth`].
#[derive(Debug, Clone)]
pub struct EndpointProber {
    client: reqwest::Client,
    models_url: Url,
    api_key: Option<String>,
    timeout: Duration,
    health: Arc<EndpointHealth>,
}

impl EndpointProber {
    pub(crate) fn new(
        client: reqwest::Client,
        models_url: Url,
        api_key: Option<String>,
        timeout: Duration,
        health: Arc<EndpointHealth>,
    ) -> Self {
        Self {
            client,
            models_url,
            api_key,
            timeout,
            health,
        }
    }

    /// Run one probe, bounded by the probe timeout, and record its outcome.
    pub(crate) async fn probe(&self) {
        let outcome = match tokio::time::timeout(self.timeout, self.fetch()).await {
            Ok(outcome) => outcome,
            Err(_) => ProbeOutcome::Unreachable(format!(
                "upstream /models did not respond within {}s",
                self.timeout.as_secs()
            )),
        };
        self.health.record_probe(outcome);
    }

    async fn fetch(&self) -> ProbeOutcome {
        let mut request = self.client.get(self.models_url.clone());
        if let Some(api_key) = &self.api_key {
            request = request.bearer_auth(api_key);
        }
        let response = match request.send().await {
            Ok(response) => response,
            Err(err) => {
                return ProbeOutcome::Unreachable(format!("upstream models request failed: {err}"));
            }
        };
        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            return ProbeOutcome::NoCatalog(format!(
                "upstream /models failed with {status}: {}",
                super::redact_and_truncate_error_body(&body, 500)
            ));
        }
        let etag = response
            .headers()
            .get(http::header::ETAG)
            .and_then(|value| value.to_str().ok())
            .map(ToString::to_string);
        match response.json::<Value>().await {
            Ok(body) => ProbeOutcome::Models(ModelList { body, etag }),
            Err(err) => ProbeOutcome::NoCatalog(format!("invalid upstream /models JSON: {err}")),
        }
    }

    async fn run(self, interval: Duration) {
        let mut tick = tokio::time::interval_at(Instant::now() + interval, interval);
        tick.set_missed_tick_behavior(MissedTickBehavior::Delay);
        loop {
            tick.tick().await;
            self.probe().await;
        }
    }
}

/// One prober per distinct endpoint. Leaf clients that share an endpoint share
/// its [`EndpointHealth`], so the first prober for each state is kept.
fn distinct_endpoints(probers: Vec<EndpointProber>) -> Vec<EndpointProber> {
    let mut seen = HashSet::new();
    probers
        .into_iter()
        .filter(|prober| seen.insert(Arc::as_ptr(&prober.health)))
        .collect()
}

/// Probe every distinct endpoint once, concurrently, and wait for all results.
pub(crate) async fn probe_all(probers: Vec<EndpointProber>) {
    let probers = distinct_endpoints(probers);
    futures::future::join_all(probers.iter().map(EndpointProber::probe)).await;
}

/// Probe the distinct endpoints that no probe has finished for yet.
pub(crate) async fn probe_unprobed(probers: Vec<EndpointProber>) {
    probe_all(
        probers
            .into_iter()
            .filter(|prober| !prober.health.has_been_probed())
            .collect(),
    )
    .await;
}

/// Running background probers. Dropping the value stops them.
#[derive(Debug)]
pub(crate) struct ProberTasks {
    _tasks: Vec<AbortOnDropHandle<()>>,
}

/// Start one task per distinct endpoint that probes it every `interval`. The
/// first probe of each task runs one interval after the call.
pub(crate) fn spawn_probers(probers: Vec<EndpointProber>, interval: Duration) -> ProberTasks {
    ProberTasks {
        _tasks: distinct_endpoints(probers)
            .into_iter()
            .map(|prober| AbortOnDropHandle::new(tokio::spawn(prober.run(interval))))
            .collect(),
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct EndpointKey {
    base_url: String,
    api_key: Option<String>,
}

/// The [`EndpointHealth`] of every endpoint one configuration generation
/// dispatches to, keyed by base URL and API key.
#[derive(Default)]
pub(crate) struct HealthRegistry {
    endpoints: Mutex<HashMap<EndpointKey, Arc<EndpointHealth>>>,
}

impl HealthRegistry {
    /// The shared state for an endpoint. An endpoint that `previous` already
    /// tracks keeps its state, so a configuration reload preserves reachability
    /// and the last good model list of every endpoint that stays configured.
    pub(crate) fn endpoint(
        &self,
        previous: Option<&HealthRegistry>,
        base_url: &Url,
        api_key: Option<&str>,
    ) -> Arc<EndpointHealth> {
        let key = EndpointKey {
            base_url: base_url.to_string(),
            api_key: api_key.map(ToString::to_string),
        };
        let mut endpoints = self
            .endpoints
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(health) = endpoints.get(&key) {
            return Arc::clone(health);
        }
        let health = previous
            .and_then(|previous| {
                previous
                    .endpoints
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .get(&key)
                    .cloned()
            })
            .unwrap_or_else(|| Arc::new(EndpointHealth::new(base_url)));
        endpoints.insert(key, Arc::clone(&health));
        health
    }
}

#[derive(Debug, Default)]
struct MemberState {
    consecutive_failures: u32,
    backoff_until: Option<Instant>,
}

/// Consecutive-failure backoff of one fallback-chain or load-balance-group
/// member. A standalone upstream has no such state recorded against it.
#[derive(Debug, Default)]
pub(crate) struct MemberHealth(Mutex<MemberState>);

impl MemberHealth {
    fn state(&self) -> std::sync::MutexGuard<'_, MemberState> {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Count a failed attempt. Request-shaped failures and context overflows
    /// are not counted. Reaching the threshold starts the backoff, and every
    /// further counted failure restarts it.
    pub(crate) fn record_failure(&self, provider: &str, failure: UpstreamFailure) {
        if !failure.counts_against_member() {
            return;
        }
        let mut state = self.state();
        state.consecutive_failures += 1;
        if state.consecutive_failures >= MEMBER_FAILURE_THRESHOLD {
            let now = Instant::now();
            if state.backoff_until.is_none_or(|until| until <= now) {
                tracing::warn!(
                    provider,
                    consecutive_failures = state.consecutive_failures,
                    backoff_secs = MEMBER_BACKOFF.as_secs(),
                    "upstream provider keeps failing; trying it last"
                );
            }
            state.backoff_until = Some(now + MEMBER_BACKOFF);
        }
    }

    /// Clear the failure count and any backoff.
    pub(crate) fn record_success(&self) {
        *self.state() = MemberState::default();
    }

    pub(crate) fn is_backing_off(&self) -> bool {
        self.state()
            .backoff_until
            .is_some_and(|until| until > Instant::now())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use http::StatusCode;
    use serde_json::json;

    fn endpoint() -> EndpointHealth {
        EndpointHealth::new(&Url::parse("http://user:secret@127.0.0.1:9/v1").unwrap())
    }

    fn models(id: &str) -> ModelList {
        ModelList {
            body: json!({"object": "list", "data": [{"id": id}]}),
            etag: None,
        }
    }

    #[test]
    fn label_omits_url_credentials() {
        assert_eq!(endpoint().label, "http://127.0.0.1:9/v1");
    }

    #[test]
    fn tokenize_latch_holds_until_the_endpoint_becomes_unreachable() {
        let health = endpoint();
        assert!(!health.tokenize_unsupported());
        health.mark_tokenize_unsupported();
        health.mark_reachable();
        assert!(health.tokenize_unsupported());
        health.mark_unreachable("connection refused");
        assert!(!health.tokenize_unsupported());
    }

    #[tokio::test(start_paused = true)]
    async fn dial_failure_marks_unreachable_and_probe_success_restores() {
        let health = endpoint();
        assert!(health.is_reachable());
        assert!(!health.has_been_probed());

        health.record_probe(ProbeOutcome::Models(models("model-a")));
        let probed_at = Instant::now();
        tokio::time::advance(Duration::from_secs(2)).await;
        health.mark_unreachable("connection refused");

        let down = health.snapshot();
        assert!(!down.reachable);
        assert_eq!(down.last_error.as_deref(), Some("connection refused"));
        assert_eq!(down.last_probe, Some(probed_at));
        assert_eq!(down.models.as_deref(), Some(&models("model-a")));

        tokio::time::advance(Duration::from_secs(3)).await;
        health.record_probe(ProbeOutcome::Models(models("model-a")));
        let up = health.snapshot();
        assert!(up.reachable);
        assert_eq!(up.last_error, None);
        assert_eq!(up.last_probe, Some(Instant::now()));
    }

    #[tokio::test(start_paused = true)]
    async fn failed_probe_marks_unreachable_and_keeps_the_last_good_models() {
        let health = endpoint();
        health.record_probe(ProbeOutcome::Models(models("model-a")));
        health.record_probe(ProbeOutcome::Unreachable("timed out".to_string()));
        let snapshot = health.snapshot();
        assert!(!snapshot.reachable);
        assert_eq!(snapshot.last_error.as_deref(), Some("timed out"));
        assert_eq!(snapshot.models.as_deref(), Some(&models("model-a")));
    }

    #[tokio::test(start_paused = true)]
    async fn any_http_response_restores_reachability() {
        let health = endpoint();
        health.mark_unreachable("connection refused");
        health.mark_reachable();
        assert!(health.is_reachable());

        health.mark_unreachable("connection refused");
        health.record_probe(ProbeOutcome::NoCatalog("404".to_string()));
        let snapshot = health.snapshot();
        assert!(snapshot.reachable);
        assert_eq!(snapshot.last_error.as_deref(), Some("404"));
        assert_eq!(snapshot.models, None);
    }

    #[tokio::test(start_paused = true)]
    async fn unreachable_duration_runs_from_the_first_failure_until_a_response() {
        let health = endpoint();
        assert_eq!(health.unreachable_for(), None);
        health.mark_unreachable("connection refused");
        tokio::time::advance(Duration::from_secs(10)).await;
        // A further failure does not restart the duration.
        health.record_probe(ProbeOutcome::Unreachable("timed out".to_string()));
        tokio::time::advance(Duration::from_secs(5)).await;
        assert_eq!(health.unreachable_for(), Some(Duration::from_secs(15)));

        health.record_probe(ProbeOutcome::NoCatalog("404".to_string()));
        assert_eq!(health.unreachable_for(), None);
        health.mark_unreachable("connection refused");
        assert_eq!(health.unreachable_for(), Some(Duration::ZERO));
    }

    #[tokio::test(start_paused = true)]
    async fn revision_changes_only_when_the_model_list_changes() {
        let health = endpoint();
        assert_eq!(health.models_with_revision().0, 0);
        health.record_probe(ProbeOutcome::Models(models("model-a")));
        health.record_probe(ProbeOutcome::Models(models("model-a")));
        health.record_probe(ProbeOutcome::Unreachable("down".to_string()));
        assert_eq!(health.models_with_revision().0, 1);
        health.record_probe(ProbeOutcome::Models(models("model-b")));
        let (revision, list) = health.models_with_revision();
        assert_eq!(revision, 2);
        assert_eq!(list.as_deref(), Some(&models("model-b")));
    }

    #[tokio::test(start_paused = true)]
    async fn three_consecutive_failures_back_a_member_off_until_the_backoff_ends() {
        let member = MemberHealth::default();
        member.record_failure("a", UpstreamFailure::Unreachable);
        member.record_failure("a", UpstreamFailure::Status(StatusCode::BAD_GATEWAY));
        assert!(!member.is_backing_off());
        member.record_failure("a", UpstreamFailure::StreamTimeout);
        assert!(member.is_backing_off());

        tokio::time::advance(MEMBER_BACKOFF - Duration::from_millis(1)).await;
        assert!(member.is_backing_off());
        tokio::time::advance(Duration::from_millis(1)).await;
        assert!(!member.is_backing_off());

        // The count persists past the backoff, so one more failure restarts it.
        member.record_failure("a", UpstreamFailure::HeaderTimeout);
        assert!(member.is_backing_off());
    }

    #[tokio::test(start_paused = true)]
    async fn a_success_resets_the_failure_count_and_the_backoff() {
        let member = MemberHealth::default();
        member.record_failure("a", UpstreamFailure::StreamError);
        member.record_failure("a", UpstreamFailure::StreamError);
        member.record_success();
        member.record_failure("a", UpstreamFailure::StreamError);
        member.record_failure("a", UpstreamFailure::StreamError);
        assert!(!member.is_backing_off());
        member.record_failure("a", UpstreamFailure::StreamError);
        assert!(member.is_backing_off());
        member.record_success();
        assert!(!member.is_backing_off());
    }

    #[tokio::test(start_paused = true)]
    async fn request_shaped_failures_never_count() {
        let member = MemberHealth::default();
        for _ in 0..10 {
            member.record_failure("a", UpstreamFailure::Status(StatusCode::BAD_REQUEST));
            member.record_failure("a", UpstreamFailure::Status(StatusCode::PAYLOAD_TOO_LARGE));
            member.record_failure(
                "a",
                UpstreamFailure::Status(StatusCode::UNSUPPORTED_MEDIA_TYPE),
            );
            member.record_failure(
                "a",
                UpstreamFailure::Status(StatusCode::UNPROCESSABLE_ENTITY),
            );
            member.record_failure("a", UpstreamFailure::StreamRequestRejected);
            member.record_failure("a", UpstreamFailure::ContextOverflow);
        }
        assert!(!member.is_backing_off());
        // Request-shaped failures do not reset a count either.
        member.record_failure("a", UpstreamFailure::StreamError);
        member.record_failure("a", UpstreamFailure::StreamError);
        member.record_failure("a", UpstreamFailure::Status(StatusCode::BAD_REQUEST));
        member.record_failure("a", UpstreamFailure::StreamError);
        assert!(member.is_backing_off());
    }

    #[test]
    fn registry_carries_state_for_endpoints_that_stay_configured() {
        let url = Url::parse("http://127.0.0.1:9/v1").unwrap();
        let other = Url::parse("http://127.0.0.1:10/v1").unwrap();
        let first = HealthRegistry::default();
        let health = first.endpoint(None, &url, Some("key"));
        assert!(Arc::ptr_eq(
            &health,
            &first.endpoint(None, &url, Some("key"))
        ));
        health.mark_unreachable("connection refused");

        let second = HealthRegistry::default();
        let carried = second.endpoint(Some(&first), &url, Some("key"));
        assert!(Arc::ptr_eq(&health, &carried));
        assert!(!carried.is_reachable());
        // A different key or URL is a different endpoint with fresh state.
        assert!(second.endpoint(Some(&first), &url, None).is_reachable());
        assert!(
            second
                .endpoint(Some(&first), &other, Some("key"))
                .is_reachable()
        );

        // The second generation dropped `other`, so a third one starts it fresh.
        let third = HealthRegistry::default();
        first.endpoint(None, &other, None).mark_unreachable("down");
        assert!(third.endpoint(Some(&second), &other, None).is_reachable());
    }
}
