use axum::Router;
use clap::Parser;
use llmconduit::AppOptions;
use llmconduit::cli::Cli;
use llmconduit::cli::Commands;
use llmconduit::cli::resolve_config_path;
use llmconduit::cli::run_configure_flow;
use llmconduit::config::Config;
use llmconduit::log_rotation::spawn_cleanup;
use llmconduit::raw::RawOutput;
use llmconduit::reload::ReloadableApp;
use llmconduit::request_log::analyze_request_log;
use std::future::Future;
use std::future::IntoFuture;
use std::path::Path;
use std::time::Duration;
use tokio::net::TcpListener;
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    init_tracing(command_uses_dedicated_terminal(&cli.command));
    let app_options = AppOptions {
        with_debug_ui: cli.with_debug_ui,
    };

    match cli.command {
        Some(Commands::Configure { config }) => {
            let path = resolve_config_path(config)?;
            let _ = run_configure_flow(path.clone())?;
            println!("Wrote configuration to {}", path.display());
            Ok(())
        }
        Some(Commands::AnalyzeLog {
            config,
            path,
            pairs,
        }) => {
            let config_path = resolve_config_path(config)?;
            let config = Config::from_env_and_file(Some(&config_path))?;
            let log_path = path.or(config.upstream_request_log_path).ok_or_else(|| {
                format!(
                    "no request log path configured; pass --path or set upstream_request_log_path in {}",
                    config_path.display()
                )
            })?;
            let report = analyze_request_log(&log_path, pairs)?;
            println!("{report}");
            Ok(())
        }
        Some(Commands::Start {
            config,
            raw,
            model_route,
        }) => {
            let path = resolve_config_path(config)?;
            let app = ReloadableApp::load(
                path.clone(),
                model_route,
                raw.then(RawOutput::stdout),
                app_options,
            )
            .await?;
            serve(app, app_options, &path).await
        }
        None => {
            let path = resolve_config_path(None)?;
            let app = ReloadableApp::load(path.clone(), Vec::new(), None, app_options).await?;
            serve(app, app_options, &path).await
        }
    }
}

/// How long in-flight requests may run after a shutdown signal before the
/// process exits without them.
const SHUTDOWN_GRACE_PERIOD: Duration = Duration::from_secs(30);

/// Bind the configured address and serve `app` until SIGINT or SIGTERM, then
/// shut down gracefully.
async fn serve(
    app: ReloadableApp,
    app_options: AppOptions,
    config_path: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let gateway = app.gateway();
    let bind_addr = gateway.config().bind_addr;
    run_debug_log_cleanup(gateway.config());
    let listener = TcpListener::bind(bind_addr).await?;
    log_listening(bind_addr);
    log_debug_ui_status(app_options, bind_addr);
    tracing::info!("using config file {}", config_path.display());
    drop(gateway);
    serve_until_shutdown(
        listener,
        app.router(),
        shutdown_signal(),
        SHUTDOWN_GRACE_PERIOD,
    )
    .await?;
    // The config watcher and the upstream probers stop when the last handle to
    // the app is dropped. Connections still open after the grace period hold
    // one each until the runtime shuts down with the process.
    drop(app);
    Ok(())
}

/// Serve `router` on `listener` until `shutdown` completes. From then on no
/// connection is accepted, idle connections are closed, and requests already
/// in flight run to completion. Returns when the last one has finished, or
/// after `grace_period` with requests still in flight.
async fn serve_until_shutdown(
    listener: TcpListener,
    router: Router,
    shutdown: impl Future<Output = ()> + Send + 'static,
    grace_period: Duration,
) -> std::io::Result<()> {
    let (draining_tx, draining_rx) = tokio::sync::oneshot::channel::<()>();
    let server = axum::serve(listener, router)
        .with_graceful_shutdown(async move {
            shutdown.await;
            let _ = draining_tx.send(());
        })
        .into_future();
    let mut server = std::pin::pin!(server);
    tokio::select! {
        result = &mut server => return result,
        _ = draining_rx => {}
    }
    tracing::info!(
        grace_period_secs = grace_period.as_secs(),
        "shutdown signal received; waiting for in-flight requests"
    );
    match tokio::time::timeout(grace_period, server).await {
        Ok(result) => {
            tracing::info!("all requests finished; exiting");
            result
        }
        Err(_) => {
            tracing::warn!("grace period elapsed with requests still in flight; exiting");
            Ok(())
        }
    }
}

/// Completes on the first SIGINT (Ctrl-C) or, on Unix, SIGTERM. A signal
/// whose handler cannot be installed is never reported.
async fn shutdown_signal() {
    let interrupt = async {
        if let Err(error) = tokio::signal::ctrl_c().await {
            tracing::warn!(%error, "cannot listen for SIGINT");
            std::future::pending::<()>().await;
        }
    };
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut signal) => {
                signal.recv().await;
            }
            Err(error) => {
                tracing::warn!(%error, "cannot listen for SIGTERM");
                std::future::pending::<()>().await;
            }
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        () = interrupt => {}
        () = terminate => {}
    }
}

/// Log the startup banner with embedded build provenance (version, commit,
/// dirty flag, UTC build time) so a running process is traceable to its source.
fn log_listening(bind_addr: impl std::fmt::Display) {
    tracing::info!(
        "llmconduit {} commit={} dirty={} built={} listening on {bind_addr}",
        env!("CARGO_PKG_VERSION"),
        llmconduit::GIT_HASH,
        llmconduit::GIT_DIRTY,
        llmconduit::BUILD_TIME,
    );
}

/// Log where the debug UI is served when `--with-debug-ui` is set.
fn log_debug_ui_status(options: AppOptions, bind_addr: impl std::fmt::Display) {
    if options.with_debug_ui {
        tracing::info!("debug UI available at http://{bind_addr}/debug");
    }
}

/// Spawn opt-in age-based cleanup of debug/request-log dump files for each
/// configured log directory. No-op unless `debug_log_max_age_hours` is set.
/// Cleanup runs on the blocking pool, never blocking serve startup.
fn run_debug_log_cleanup(config: &Config) {
    let max_age_hours = config.debug_log_max_age_hours;
    if max_age_hours.is_none() {
        return;
    }
    spawn_cleanup(config.debug_log_dirs(), max_age_hours);
}

fn init_tracing(raw_active: bool) {
    let env_filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));

    if raw_active {
        tracing_subscriber::fmt()
            .with_env_filter(env_filter)
            .with_writer(std::io::sink)
            .init();
    } else {
        tracing_subscriber::fmt().with_env_filter(env_filter).init();
    }
}

fn command_uses_dedicated_terminal(command: &Option<Commands>) -> bool {
    matches!(command, Some(Commands::Start { raw: true, .. }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::Arc;

    #[test]
    fn detects_raw_start_command() {
        assert!(command_uses_dedicated_terminal(&Some(Commands::Start {
            config: None,
            raw: true,
            model_route: Vec::new(),
        })));
    }

    #[test]
    fn does_not_suppress_logs_for_non_raw_commands() {
        assert!(!command_uses_dedicated_terminal(&None));
        assert!(!command_uses_dedicated_terminal(&Some(Commands::Start {
            config: None,
            raw: false,
            model_route: Vec::new(),
        })));
        assert!(!command_uses_dedicated_terminal(&Some(
            Commands::AnalyzeLog {
                config: None,
                path: Some(PathBuf::from("/tmp/requests.jsonl")),
                pairs: 1,
            }
        )));
    }

    /// A router with one route that reports when its handler has started
    /// and answers once `release` is notified.
    fn held_request_router(
        started: Arc<tokio::sync::Notify>,
        release: Arc<tokio::sync::Notify>,
    ) -> Router {
        Router::new().route(
            "/held",
            axum::routing::get(move || {
                let started = Arc::clone(&started);
                let release = Arc::clone(&release);
                async move {
                    started.notify_one();
                    release.notified().await;
                    "finished"
                }
            }),
        )
    }

    /// Whether a new connection to `address` is refused, polled until it is.
    async fn refuses_connections(address: std::net::SocketAddr) -> bool {
        tokio::time::timeout(Duration::from_secs(5), async {
            while tokio::net::TcpStream::connect(address).await.is_ok() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .is_ok()
    }

    #[tokio::test]
    async fn shutdown_stops_accepting_and_lets_an_in_flight_request_finish() {
        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
        let server = tokio::spawn(serve_until_shutdown(
            listener,
            held_request_router(Arc::clone(&started), Arc::clone(&release)),
            async move {
                let _ = shutdown_rx.await;
            },
            Duration::from_secs(30),
        ));
        let request = tokio::spawn(reqwest::get(format!("http://{address}/held")));
        started.notified().await;

        shutdown_tx.send(()).unwrap();
        assert!(refuses_connections(address).await);
        assert!(!server.is_finished(), "the server waits for the request");

        release.notify_one();
        let response = request.await.unwrap().unwrap();
        assert_eq!(response.status(), 200);
        assert_eq!(response.text().await.unwrap(), "finished");
        tokio::time::timeout(Duration::from_secs(5), server)
            .await
            .expect("the server returns once the request has finished")
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn shutdown_returns_after_the_grace_period_with_a_request_in_flight() {
        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
        let grace_period = Duration::from_millis(200);
        let server = tokio::spawn(serve_until_shutdown(
            listener,
            held_request_router(Arc::clone(&started), Arc::clone(&release)),
            async move {
                let _ = shutdown_rx.await;
            },
            grace_period,
        ));
        let request = tokio::spawn(reqwest::get(format!("http://{address}/held")));
        started.notified().await;

        let signalled_at = std::time::Instant::now();
        shutdown_tx.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(5), server)
            .await
            .expect("the server returns when the grace period elapses")
            .unwrap()
            .unwrap();
        assert!(signalled_at.elapsed() >= grace_period);
        // The handler was never released: the request was still in flight.
        assert!(!request.is_finished());
        request.abort();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn sigterm_completes_the_shutdown_signal() {
        // A listener of the test's own keeps SIGTERM from ending the test
        // process, whenever the spawned future installs its listener.
        let _guard = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("install a SIGTERM listener");
        let signal = tokio::spawn(shutdown_signal());
        // The future listens from its first poll on. The signal is re-sent
        // until the future has seen one.
        let pid = std::process::id().to_string();
        tokio::time::timeout(Duration::from_secs(5), async {
            while !signal.is_finished() {
                tokio::time::sleep(Duration::from_millis(20)).await;
                if !signal.is_finished() {
                    let status = std::process::Command::new("kill")
                        .args(["-TERM", &pid])
                        .status()
                        .unwrap();
                    assert!(status.success());
                }
            }
        })
        .await
        .expect("SIGTERM completes the shutdown signal");
        signal.await.unwrap();
    }

    #[test]
    fn parses_debug_ui_flag_for_start() {
        let cli = Cli::parse_from(["llmconduit", "start", "--with-debug-ui"]);

        assert!(cli.with_debug_ui);
        assert!(matches!(cli.command, Some(Commands::Start { .. })));
    }
}
