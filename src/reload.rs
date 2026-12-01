//! Configuration reload with one immutable gateway per request.
//!
//! The effective configuration is the configuration file plus one upstream per
//! discovered server. A change of either rebuilds the gateway as a new
//! generation and swaps it in.

use std::ops::ControlFlow;
use std::path::PathBuf;
use std::sync::{Arc, RwLock, Weak};
use std::time::Duration;

use axum::Router;
use axum::extract::{Request, State};
use axum::response::Response;
use tokio_util::task::AbortOnDropHandle;
use tower::ServiceExt;

use crate::AppOptions;
use crate::build_app_generation;
use crate::config::{Config, PersistedConfig, parse_persisted_config};
use crate::discovery::{
    self, Browser, DiscoveredServer, DiscoveredUpstream, DiscoverySource, MdnsSource, Outcome,
    SystemHost,
};
use crate::engine::Gateway;
use crate::raw::RawOutput;
use crate::upstream::ProberTasks;

const POLL_INTERVAL: Duration = Duration::from_millis(500);

struct Generation {
    router: Router,
    gateway: Arc<Gateway>,
    /// Background probers of this generation's upstream endpoints. Replacing
    /// the generation stops them.
    _probers: ProberTasks,
}

impl Generation {
    /// Wrap a built generation and start probing its upstream endpoints in the
    /// background.
    fn start(router: Router, gateway: Arc<Gateway>) -> Self {
        let probers = gateway.spawn_upstream_probers();
        Self {
            router,
            gateway,
            _probers: probers,
        }
    }
}

/// Selects a complete router/config/client generation at the start of each request.
#[derive(Clone)]
pub struct ReloadableApp {
    current: Arc<RwLock<Generation>>,
    _watcher: Arc<AbortOnDropHandle<()>>,
}

/// Weak handle to the active generation, held by the config watcher.
struct GatewaySource(Weak<RwLock<Generation>>);

impl GatewaySource {
    fn gateway(&self) -> Option<Arc<Gateway>> {
        self.0.upgrade().map(|current| {
            current
                .read()
                .expect("config generation lock poisoned")
                .gateway
                .clone()
        })
    }
}

impl ReloadableApp {
    /// Load the file with environment and CLI overrides, then watch its contents.
    /// A missing file uses defaults at startup; a missing file during reload is
    /// rejected. Two identical reads debounce writes and support atomic renames.
    ///
    /// Every upstream endpoint is probed once before this returns, so the model
    /// catalog and endpoint reachability are known before the first request.
    ///
    /// While the file sets `discovery.enabled`, model servers found by mDNS are
    /// served as upstreams. The first generation is built from the file alone;
    /// discovered servers join as they resolve.
    pub async fn load(
        path: PathBuf,
        route_specs: Vec<String>,
        raw_output: Option<RawOutput>,
        options: AppOptions,
    ) -> Result<Self, String> {
        Self::load_with_discovery(path, route_specs, raw_output, options, Arc::new(MdnsSource))
            .await
    }

    /// [`ReloadableApp::load`] with `discovery` in place of the mDNS browser as
    /// the source of discovered servers.
    pub async fn load_with_discovery(
        path: PathBuf,
        route_specs: Vec<String>,
        raw_output: Option<RawOutput>,
        options: AppOptions,
        discovery: Arc<dyn DiscoverySource>,
    ) -> Result<Self, String> {
        let source_path = path.clone();
        let specs = route_specs.clone();
        let raw = raw_output.clone();
        let (file_config, (router, gateway), contents) = tokio::task::spawn_blocking(move || {
            let contents = match std::fs::read_to_string(&source_path) {
                Ok(contents) => Some(contents),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
                Err(error) => {
                    return Err(format!("failed to read {}: {error}", source_path.display()));
                }
            };
            let persisted = match &contents {
                Some(contents) => {
                    parse_persisted_config(&source_path, contents).map_err(|error| {
                        format!("failed to parse {}: {error}", source_path.display())
                    })?
                }
                None => PersistedConfig::default(),
            };
            let config = Config::from_persisted_and_overrides(persisted, &specs)?;
            let generation = build_app_generation(config.clone(), raw, options, None);
            Ok((config, generation, contents))
        })
        .await
        .map_err(|error| format!("config initialization failed: {error}"))??;
        gateway.probe_upstreams().await;
        let current = Arc::new(RwLock::new(Generation::start(router, gateway)));
        let watcher = Watcher {
            source: GatewaySource(Arc::downgrade(&current)),
            path,
            route_specs,
            raw_output,
            options,
            discovery,
            file_config,
            browser: None,
            browse_failed: false,
            discovered: Outcome::default(),
        };
        let watcher = tokio::spawn(watcher.run(contents));
        Ok(Self {
            current,
            _watcher: Arc::new(AbortOnDropHandle::new(watcher)),
        })
    }

    pub fn gateway(&self) -> Arc<Gateway> {
        self.current
            .read()
            .expect("config generation lock poisoned")
            .gateway
            .clone()
    }

    pub fn router(&self) -> Router {
        Router::new().fallback(dispatch).with_state(self.clone())
    }
}

async fn dispatch(State(app): State<ReloadableApp>, request: Request) -> Response {
    let router = app
        .current
        .read()
        .expect("config generation lock poisoned")
        .router
        .clone();
    // Release the generation lock before polling the body or awaiting upstream IO.
    router
        .oneshot(request)
        .await
        .unwrap_or_else(|never| match never {})
}

/// What makes the watcher look for a different effective configuration.
enum Trigger {
    /// The file poll interval elapsed.
    FilePoll,
    /// The browser published a different set of discovered servers.
    Discovery,
}

/// A configuration that is ready to replace the active one.
struct Candidate {
    /// The file configuration, without discovered upstreams.
    file_config: Config,
    /// What discovery contributes to the effective configuration.
    discovered: Outcome,
    /// The generation built from the effective configuration. `None` when the
    /// effective configuration equals the active one.
    generation: Option<(Router, Arc<Gateway>)>,
}

impl Candidate {
    /// Overlay `servers` on `file_config` and build the generation, without
    /// network IO to any upstream. With `active` given, no generation is built
    /// when the discovered upstreams equal it. Reads the local interfaces and
    /// may resolve host names, so it runs on the blocking pool.
    fn build(
        file_config: Config,
        servers: &[DiscoveredServer],
        active: Option<&[DiscoveredUpstream]>,
        raw_output: Option<RawOutput>,
        options: AppOptions,
        previous: &Gateway,
    ) -> Self {
        let overlay = discovery::overlay(file_config.clone(), servers, &SystemHost);
        let unchanged = active.is_some_and(|active| active == overlay.outcome.upstreams);
        Self {
            file_config,
            discovered: overlay.outcome,
            generation: (!unchanged)
                .then(|| build_app_generation(overlay.config, raw_output, options, Some(previous))),
        }
    }
}

/// Keeps the active generation equal to the configuration file plus the
/// discovered servers.
struct Watcher {
    source: GatewaySource,
    path: PathBuf,
    route_specs: Vec<String>,
    raw_output: Option<RawOutput>,
    options: AppOptions,
    discovery: Arc<dyn DiscoverySource>,
    /// The last accepted file configuration, without discovered upstreams. A
    /// discovery change rebuilds from it without reading the file.
    file_config: Config,
    /// The browser, running while `file_config` enables discovery.
    browser: Option<Browser>,
    /// The discovery source failed to start since discovery was last enabled.
    browse_failed: bool,
    /// What discovery contributes to the active generation.
    discovered: Outcome,
}

impl Watcher {
    async fn run(mut self, mut attempted: Option<String>) {
        self.sync_browser();
        let mut pending = None;
        let mut read_error = None;
        let mut tick = tokio::time::interval(POLL_INTERVAL);
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            let trigger = tokio::select! {
                _ = tick.tick() => Trigger::FilePoll,
                () = servers_changed(&mut self.browser) => Trigger::Discovery,
            };
            if self.source.0.strong_count() == 0 {
                return;
            }
            let applied = match trigger {
                Trigger::Discovery => self.apply_discovery().await,
                Trigger::FilePoll => {
                    let source_path = self.path.clone();
                    let contents =
                        tokio::task::spawn_blocking(move || std::fs::read_to_string(source_path))
                            .await
                            .map_err(|error| error.to_string())
                            .and_then(|result| result.map_err(|error| error.to_string()));
                    let contents = match contents {
                        Ok(contents) => {
                            read_error = None;
                            contents
                        }
                        Err(error) => {
                            if read_error.as_ref() != Some(&error) {
                                tracing::warn!(path = %self.path.display(), %error, "config reload rejected; keeping active configuration");
                                read_error = Some(error);
                            }
                            pending = None;
                            continue;
                        }
                    };
                    if attempted.as_ref() == Some(&contents) {
                        pending = None;
                        continue;
                    }
                    if pending.as_ref() != Some(&contents) {
                        pending = Some(contents);
                        continue;
                    }
                    pending = None;
                    attempted = Some(contents.clone());
                    self.apply_file(contents).await
                }
            };
            if applied.is_break() {
                return;
            }
        }
    }

    /// Start the browser when the file configuration enables discovery and
    /// stop it when it does not. A source that fails to start is not retried
    /// until discovery is disabled and enabled again.
    fn sync_browser(&mut self) {
        if !self.file_config.discovery.enabled {
            self.browser = None;
            self.browse_failed = false;
            return;
        }
        if self.browser.is_some() || self.browse_failed {
            return;
        }
        match self.discovery.browse() {
            Ok(events) => {
                tracing::info!(
                    service = discovery::SERVICE_TYPE,
                    "browsing for advertised servers"
                );
                self.browser = Some(discovery::spawn_browser(events));
            }
            Err(error) => {
                tracing::warn!(%error, "discovery did not start; no server will be discovered");
                self.browse_failed = true;
            }
        }
    }

    /// The discovered servers the browser last published.
    fn servers(&mut self) -> Arc<Vec<DiscoveredServer>> {
        self.browser
            .as_mut()
            .map(|browser| browser.servers.borrow_and_update().clone())
            .unwrap_or_default()
    }

    /// Parse changed file contents and swap in a generation built from them and
    /// the discovered servers. Rejected contents leave the active generation in
    /// place.
    async fn apply_file(&mut self, contents: String) -> ControlFlow<()> {
        let Some(previous) = self.source.gateway() else {
            return ControlFlow::Break(());
        };
        let servers = self.servers();
        let source_path = self.path.clone();
        let specs = self.route_specs.clone();
        let raw = self.raw_output.clone();
        let options = self.options;
        let bind_addr = self.file_config.bind_addr;
        let debug_log_max_age_hours = self.file_config.debug_log_max_age_hours;
        let candidate = tokio::task::spawn_blocking(move || {
            if contents.trim().is_empty() {
                return Err("config file is empty".to_string());
            }
            let persisted = parse_persisted_config(&source_path, &contents)
                .map_err(|error| error.reload_message(&contents))?;
            let config = Config::from_persisted_and_overrides(persisted, &specs)?;
            if config.bind_addr != bind_addr {
                return Err("bind_addr changes require a restart".to_string());
            }
            if config.debug_log_max_age_hours != debug_log_max_age_hours {
                return Err("debug_log_max_age_hours changes require a restart".to_string());
            }
            Ok(Candidate::build(
                config, &servers, None, raw, options, &previous,
            ))
        })
        .await
        .map_err(|error| error.to_string())
        .and_then(|result| result);
        match candidate {
            Ok(candidate) => {
                self.install(candidate).await?;
                tracing::info!(path = %self.path.display(), "configuration reloaded");
                self.sync_browser();
            }
            Err(error) => {
                tracing::warn!(path = %self.path.display(), %error, "config reload rejected; keeping active configuration");
            }
        }
        ControlFlow::Continue(())
    }

    /// Swap in a generation built from the last accepted file configuration
    /// and the discovered servers, unless the discovered upstreams are the
    /// active ones.
    async fn apply_discovery(&mut self) -> ControlFlow<()> {
        let Some(previous) = self.source.gateway() else {
            return ControlFlow::Break(());
        };
        let servers = self.servers();
        let file_config = self.file_config.clone();
        let active = self.discovered.upstreams.clone();
        let raw = self.raw_output.clone();
        let options = self.options;
        let candidate = tokio::task::spawn_blocking(move || {
            Candidate::build(
                file_config,
                &servers,
                Some(&active),
                raw,
                options,
                &previous,
            )
        })
        .await;
        match candidate {
            Ok(candidate) => self.install(candidate).await,
            Err(error) => {
                tracing::warn!(%error, "applying discovered servers failed; keeping active configuration");
                ControlFlow::Continue(())
            }
        }
    }

    /// Make `candidate` the active configuration.
    async fn install(&mut self, candidate: Candidate) -> ControlFlow<()> {
        if let Some((router, gateway)) = candidate.generation {
            // Endpoints the previous generation also used keep their health
            // state. The rest are probed before the swap so the catalog is
            // complete when the generation starts serving.
            gateway.probe_unprobed_upstreams().await;
            let Some(current) = self.source.0.upgrade() else {
                return ControlFlow::Break(());
            };
            let generation = Generation::start(router, gateway);
            *current.write().expect("config generation lock poisoned") = generation;
        }
        candidate.discovered.log_changes_since(&self.discovered);
        self.discovered = candidate.discovered;
        self.file_config = candidate.file_config;
        ControlFlow::Continue(())
    }
}

/// Completes when the browser publishes a different set of servers. Never
/// completes without a browser.
async fn servers_changed(browser: &mut Option<Browser>) {
    let changed = match browser {
        Some(browser) => browser.servers.changed().await.is_ok(),
        None => false,
    };
    if !changed {
        std::future::pending::<()>().await;
    }
}
