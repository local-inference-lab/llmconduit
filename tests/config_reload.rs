use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use futures::StreamExt;
use serde_json::json;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

struct Server {
    child: Child,
    dir: PathBuf,
    config: PathBuf,
    url: String,
    client: reqwest::Client,
}

#[derive(Default)]
struct Launch<'a> {
    args: &'a [&'a str],
    env: &'a [(&'a str, &'a str)],
    toml: bool,
    default_command: bool,
}

impl Server {
    async fn start(contents: &str) -> Self {
        Self::start_with(contents, Launch::default()).await
    }

    async fn start_with(contents: &str, launch: Launch<'_>) -> Self {
        let dir = std::env::temp_dir().join(format!("llmconduit-reload-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&dir).unwrap();
        let config = if launch.default_command {
            std::fs::create_dir(dir.join("llmconduit")).unwrap();
            dir.join("llmconduit/config.yaml")
        } else {
            dir.join(if launch.toml {
                "config.toml"
            } else {
                "config.yaml"
            })
        };
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let contents = if launch.toml {
            format!("bind_addr = \"127.0.0.1:{port}\"\n{contents}")
        } else {
            format!("bind_addr: 127.0.0.1:{port}\n{contents}")
        };
        std::fs::write(&config, contents).unwrap();
        let log = std::fs::File::create(dir.join("server.log")).unwrap();
        let mut command = Command::new(env!("CARGO_BIN_EXE_llmconduit"));
        for (name, _) in std::env::vars_os() {
            if name.to_string_lossy().starts_with("LLMCONDUIT_")
                || name == "OPENAI_API_KEY"
                || name == "BRAVE_SEARCH_API_KEY"
            {
                command.env_remove(name);
            }
        }
        if launch.default_command {
            command.env("XDG_CONFIG_HOME", &dir);
        } else {
            command.args(["start", "--config"]).arg(&config);
        }
        let child = command
            .args(launch.args)
            .envs(launch.env.iter().copied())
            .env("RUST_LOG", "info,llmconduit::http=warn")
            .stdout(log.try_clone().unwrap())
            .stderr(Stdio::from(log))
            .spawn()
            .unwrap();
        let server = Self {
            child,
            dir,
            config,
            url: format!("http://127.0.0.1:{port}"),
            client: reqwest::Client::new(),
        };
        server
            .wait_for("startup", || async {
                reqwest::get(format!("{}/health", server.url))
                    .await
                    .is_ok_and(|response| response.status().is_success())
            })
            .await;
        server
    }

    async fn wait_for<F, Fut>(&self, description: &str, mut check: F)
    where
        F: FnMut() -> Fut,
        Fut: std::future::Future<Output = bool>,
    {
        let result = tokio::time::timeout(Duration::from_secs(8), async {
            loop {
                if check().await {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        })
        .await;
        assert!(
            result.is_ok(),
            "timed out waiting for {description}: {}",
            self.log()
        );
    }

    fn log(&self) -> String {
        std::fs::read_to_string(self.dir.join("server.log")).unwrap()
    }

    async fn model(&self) -> serde_json::Value {
        self.client
            .get(format!("{}/v1/models", self.url))
            .send()
            .await
            .unwrap()
            .json::<serde_json::Value>()
            .await
            .unwrap()["data"][0]["id"]
            .clone()
    }

    async fn post(&self, endpoint: &str, body: serde_json::Value) -> reqwest::Response {
        self.client
            .post(format!("{}{endpoint}", self.url))
            .json(&body)
            .send()
            .await
            .unwrap()
    }

    fn atomic_replace(&self, contents: &str) {
        let temporary = self.config.with_extension("tmp");
        std::fs::write(&temporary, contents).unwrap();
        std::fs::rename(temporary, &self.config).unwrap();
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

async fn upstream(model: &str) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "object": "list", "data": [{"id": model, "object": "model"}]
        })))
        .mount(&server)
        .await;
    let chunk = json!({
        "id": "chat-reload", "model": model,
        "choices": [{"index": 0, "delta": {"content": model}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}
    });
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(format!("data: {chunk}\n\ndata: [DONE]\n\n")),
        )
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"model": model})))
        .mount(&server)
        .await;
    server
}

/// Run `llmconduit start` on a config file holding `contents` with the extra
/// environment `env`, for a configuration that fails to load: the process must
/// exit unsuccessfully, and its output is returned.
fn failed_start(contents: &str, env: &[(&str, &str)]) -> String {
    let dir = std::env::temp_dir().join(format!("llmconduit-start-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir(&dir).unwrap();
    let config = dir.join("config.yaml");
    std::fs::write(&config, contents).unwrap();
    let mut command = Command::new(env!("CARGO_BIN_EXE_llmconduit"));
    for (name, _) in std::env::vars_os() {
        if name.to_string_lossy().starts_with("LLMCONDUIT_")
            || name == "OPENAI_API_KEY"
            || name == "BRAVE_SEARCH_API_KEY"
        {
            command.env_remove(name);
        }
    }
    let log_path = dir.join("start.log");
    let log = std::fs::File::create(&log_path).unwrap();
    let mut child = command
        .args(["start", "--config"])
        .arg(&config)
        .envs(env.iter().copied())
        .stdout(log.try_clone().unwrap())
        .stderr(Stdio::from(log))
        .spawn()
        .unwrap();
    // A configuration that loads would serve until killed.
    let deadline = std::time::Instant::now() + Duration::from_secs(8);
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break Some(status);
        }
        if std::time::Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    let output = std::fs::read_to_string(&log_path).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        status.is_some_and(|status| !status.success()),
        "start must exit with a failure, got {status:?}: {output}"
    );
    output
}

#[test]
fn start_fails_naming_an_unknown_config_key_or_a_malformed_override() {
    let unknown_key = failed_start(
        "bind_addr: 127.0.0.1:0\nstrict_routing: true\nupstream_failure_cooldown_secs: 30\n",
        &[],
    );
    assert!(
        unknown_key.contains("unknown field `upstream_failure_cooldown_secs`")
            && unknown_key.contains("at line 3 column 1"),
        "{unknown_key}"
    );

    let misspelled = failed_start(
        "bind_addr: 127.0.0.1:0\nmodel_profiles:\n  model-a:\n    extend: [base]\n",
        &[],
    );
    assert!(
        misspelled.contains("profile `model-a`: unknown key `extend`: did you mean `extends`?"),
        "{misspelled}"
    );

    let malformed_override = failed_start(
        "bind_addr: 127.0.0.1:0\n",
        &[("LLMCONDUIT_BRAVE_MAX_RESULTS", "several")],
    );
    assert!(
        malformed_override.contains(
            "invalid LLMCONDUIT_BRAVE_MAX_RESULTS: expected a non-negative integer, got \\\"several\\\""
        ) || malformed_override.contains(
            "invalid LLMCONDUIT_BRAVE_MAX_RESULTS: expected a non-negative integer, got \"several\""
        ),
        "{malformed_override}"
    );
}

#[tokio::test]
async fn cli_hot_reload_replaces_upstream_without_restart() {
    let first = upstream("model-a").await;
    let second = upstream("model-b").await;
    let server = Server::start(&format!("upstream_base_url: {}/v1\n", first.uri())).await;
    assert_eq!(server.model().await, "model-a");
    let contents = std::fs::read_to_string(&server.config).unwrap();
    std::fs::write(
        &server.config,
        contents.replace(&first.uri(), &second.uri()),
    )
    .unwrap();
    server
        .wait_for("model catalog reload", || async {
            server.model().await == "model-b"
        })
        .await;
}

#[tokio::test]
async fn cli_hot_reload_rejects_bad_files_and_recovers_after_atomic_replace() {
    let first = upstream("model-a").await;
    let second = upstream("model-b").await;
    let server = Server::start(&format!("upstream_base_url: {}/v1\n", first.uri())).await;
    let original = std::fs::read_to_string(&server.config).unwrap();
    let changed_bind = original.replace(server.url.trim_start_matches("http://"), "127.0.0.1:1");
    for bad in [
        "upstream_base_url: [",
        "upstream_base_url: invalid-url",
        "brave_max_results: private-secret-reload-sentinel",
        "",
        &changed_bind,
        &format!("{original}debug_log_max_age_hours: 1\n"),
        &format!("{original}upstream_failure_cooldown_secs: 30\n"),
        &format!("{original}model_profiles:\n  model-a:\n    template_famly: kimi\n"),
    ] {
        let rejected = server.log().matches("config reload rejected").count();
        std::fs::write(&server.config, bad).unwrap();
        server
            .wait_for("invalid config rejection", || async {
                server.log().matches("config reload rejected").count() > rejected
            })
            .await;
        assert_eq!(server.model().await, "model-a");
    }
    assert!(server.log().contains("bind_addr changes require a restart"));
    assert!(!server.log().contains("private-secret-reload-sentinel"));
    std::fs::remove_file(&server.config).unwrap();
    server
        .wait_for("missing config rejection", || async {
            server.log().contains("No such file or directory")
        })
        .await;
    assert_eq!(server.model().await, "model-a");
    server.atomic_replace(&original.replace(&first.uri(), &second.uri()));
    server
        .wait_for("recovery", || async { server.model().await == "model-b" })
        .await;
    let legacy = server
        .post(
            "/v1/completions",
            json!({"model":"model-b", "prompt":"hello"}),
        )
        .await;
    assert_eq!(
        legacy.json::<serde_json::Value>().await.unwrap()["model"],
        "model-b"
    );
}

#[tokio::test]
async fn cli_hot_reload_updates_profiles_and_both_body_limits() {
    let upstream = upstream("model-a").await;
    let server = Server::start(&format!(
        "upstream_base_url: {}/v1\nmax_request_body_bytes: 4096\nsystem_prompt_prefix: prefix-a\nmodel_profiles:\n  model-a:\n    temperature: 0.2\n",
        upstream.uri(),
    )).await;
    let large = json!({"model":"model-a", "input":"x".repeat(2048), "store": false});
    assert!(
        server
            .post("/v1/responses", large.clone())
            .await
            .status()
            .is_success()
    );
    let original = std::fs::read_to_string(&server.config).unwrap();
    std::fs::write(
        &server.config,
        original
            .replace("4096", "1024")
            .replace("prefix-a", "prefix-b")
            .replace("0.2", "0.8"),
    )
    .unwrap();
    server
        .wait_for("profile reload", || async {
            server.log().contains("configuration reloaded")
        })
        .await;
    for (endpoint, body) in [
        (
            "/v1/responses",
            json!({"model":"model-a", "input":"hello", "store": false}),
        ),
        (
            "/v1/chat/completions",
            json!({"model":"model-a", "messages":[{"role":"user", "content":"hello"}]}),
        ),
        (
            "/v1/messages",
            json!({"model":"model-a", "max_tokens":32, "messages":[{"role":"user", "content":"hello"}]}),
        ),
    ] {
        let response = server.post(endpoint, body).await;
        assert!(
            response.status().is_success(),
            "{}",
            response.text().await.unwrap()
        );
        let requests = upstream.received_requests().await.unwrap();
        let body: serde_json::Value = serde_json::from_slice(
            &requests
                .iter()
                .rev()
                .find(|r| r.method == "POST")
                .unwrap()
                .body,
        )
        .unwrap();
        assert_eq!(body["temperature"], 0.8);
        assert!(body["messages"].to_string().contains("prefix-b"));
    }
    let response = server
        .post(
            "/v1/responses",
            json!({"model":"model-a", "input":"explicit", "temperature":0.3, "store": false}),
        )
        .await;
    assert!(response.status().is_success());
    let requests = upstream.received_requests().await.unwrap();
    let body: serde_json::Value = serde_json::from_slice(
        &requests
            .iter()
            .rev()
            .find(|r| r.method == "POST")
            .unwrap()
            .body,
    )
    .unwrap();
    assert_eq!(body["temperature"], 0.3);
    assert_eq!(server.post("/v1/responses", large).await.status(), 413);
    let compressed = zstd::stream::encode_all(
        serde_json::to_vec(&json!({"input":"x".repeat(2048)}))
            .unwrap()
            .as_slice(),
        1,
    )
    .unwrap();
    assert_eq!(
        server
            .client
            .post(format!("{}/v1/responses", server.url))
            .header("content-type", "application/json")
            .header("content-encoding", "zstd")
            .body(compressed)
            .send()
            .await
            .unwrap()
            .status(),
        413
    );
    let mut expanded = std::fs::read_to_string(&server.config)
        .unwrap()
        .replace("1024", "8192");
    expanded.push_str("strict_routing: true\n");
    std::fs::write(&server.config, expanded).unwrap();
    server
        .wait_for("larger body limit", || async {
            server.log().matches("configuration reloaded").count() == 2
        })
        .await;
    assert!(
        server
            .post(
                "/v1/responses",
                json!({"model":"model-a", "input":"x".repeat(5000), "store":false})
            )
            .await
            .status()
            .is_success()
    );
    assert_eq!(
        server
            .post("/v1/responses", json!({"model":"unknown", "input":"hello"}))
            .await
            .status(),
        400
    );
}

#[tokio::test]
async fn cli_hot_reload_supports_default_invocation_and_toml() {
    for toml in [false, true] {
        let first = upstream("model-a").await;
        let second = upstream("model-b").await;
        let contents = if toml {
            format!("upstream_base_url = \"{}/v1\"\n", first.uri())
        } else {
            format!("upstream_base_url: {}/v1\n", first.uri())
        };
        let server = Server::start_with(
            &contents,
            Launch {
                toml,
                default_command: !toml,
                ..Launch::default()
            },
        )
        .await;
        assert_eq!(server.model().await, "model-a");
        let original = std::fs::read_to_string(&server.config).unwrap();
        if toml {
            std::fs::write(
                &server.config,
                "upstream_api_key = private-secret-reload-sentinel",
            )
            .unwrap();
            server
                .wait_for("invalid TOML rejection", || async {
                    server.log().contains("invalid TOML config at line")
                })
                .await;
            assert!(!server.log().contains("private-secret-reload-sentinel"));
            assert_eq!(server.model().await, "model-a");
        }
        server.atomic_replace(&original.replace(&first.uri(), &second.uri()));
        server
            .wait_for("catalog reload", || async {
                server.model().await == "model-b"
            })
            .await;
    }
}

#[tokio::test]
async fn cli_hot_reload_preserves_env_and_cli_route_precedence() {
    let file_upstream = upstream("file-model").await;
    let env_upstream = upstream("env-model").await;
    let cli_upstream = upstream("cli-model").await;
    let env_url = format!("{}/v1", env_upstream.uri());
    let route_spec = format!("routed={}/v1,cli-model", cli_upstream.uri());
    let env_server = Server::start_with(
        &format!(
            "upstream_base_url: {}/v1\nsystem_prompt_prefix: file-prefix\n",
            file_upstream.uri(),
        ),
        Launch {
            env: &[
                ("LLMCONDUIT_UPSTREAM_BASE_URL", &env_url),
                ("LLMCONDUIT_SYSTEM_PROMPT_PREFIX", "env-prefix"),
            ],
            ..Launch::default()
        },
    )
    .await;
    let route_server = Server::start_with(&format!(
        "upstream_base_url: {}/v1\nsystem_prompt_prefix: file-prefix\nmodel_routes:\n  routed:\n    upstream_base_url: {}/v1\n    upstream_model: file-model\n",
        file_upstream.uri(), file_upstream.uri(),
    ), Launch {
        args: &["--model-route", &route_spec],
        env: &[("LLMCONDUIT_UPSTREAM_BASE_URL", &env_url), ("LLMCONDUIT_SYSTEM_PROMPT_PREFIX", "env-prefix")],
        ..Launch::default()
    }).await;
    for (server, model) in [(&env_server, "env-model"), (&route_server, "routed")] {
        for reload in [false, true] {
            if reload {
                let contents = std::fs::read_to_string(&server.config).unwrap();
                server.atomic_replace(&contents.replace("file-prefix", "edited-file-prefix"));
                server
                    .wait_for("override reload", || async {
                        server.log().contains("configuration reloaded")
                    })
                    .await;
            }
            let response = server
                .post(
                    "/v1/responses",
                    json!({"model":model, "input":"hello", "store":false}),
                )
                .await;
            assert!(
                response.status().is_success(),
                "{}",
                response.text().await.unwrap()
            );
        }
    }
    for (provider, expected_model) in [(&env_upstream, "env-model"), (&cli_upstream, "cli-model")] {
        let requests = provider.received_requests().await.unwrap();
        let posts = requests
            .iter()
            .filter(|r| r.method == "POST")
            .collect::<Vec<_>>();
        assert_eq!(posts.len(), 2);
        for request in posts {
            let body: serde_json::Value = serde_json::from_slice(&request.body).unwrap();
            assert_eq!(body["model"], expected_model);
            assert!(body["messages"].to_string().contains("env-prefix"));
            assert!(!body["messages"].to_string().contains("file-prefix"));
        }
    }
    // Only requests under the API base count: other local processes may probe a
    // freshly bound loopback port.
    let gateway_requests: Vec<String> = file_upstream
        .received_requests()
        .await
        .unwrap()
        .iter()
        .map(|request| request.url.path().to_string())
        .filter(|path| path.starts_with("/v1/"))
        .collect();
    assert!(
        gateway_requests.is_empty(),
        "the file upstream must receive nothing from the gateway: {gateway_requests:?}"
    );
}

#[tokio::test]
async fn cli_hot_reload_keeps_in_flight_streams() {
    use axum::{
        Json, Router,
        body::Body,
        response::Response,
        routing::{get, post},
    };
    use std::sync::Arc;
    use tokio::sync::Notify;

    let finish = Arc::new(Notify::new());
    let release = finish.clone();
    let upstream_app = Router::new()
        .route("/v1/models", get(|| async { Json(json!({"data":[{"id":"model-a"}]})) }))
        .route("/v1/chat/completions", post(move || {
            let release = release.clone();
            async move {
                let stream = async_stream::stream! {
                    yield Ok::<_, std::convert::Infallible>(format!("data: {}\n\n", json!({
                        "id":"chat-a", "choices":[{"index":0,"delta":{"content":"from-a-"},"finish_reason":null}]
                    })));
                    release.notified().await;
                    yield Ok(format!("data: {}\n\ndata: [DONE]\n\n", json!({
                        "id":"chat-a", "choices":[{"index":0,"delta":{"content":"finished"},"finish_reason":"stop"}],
                        "usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}
                    })));
                };
                Response::builder().header("content-type","text/event-stream").body(Body::from_stream(stream)).unwrap()
            }
        }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let first_url = format!("http://{}", listener.local_addr().unwrap());
    let _upstream_task = tokio_util::task::AbortOnDropHandle::new(tokio::spawn(async move {
        axum::serve(listener, upstream_app).await.unwrap();
    }));
    let second = upstream("model-b").await;
    let server = Server::start_with(
        &format!("upstream_base_url: {first_url}/v1\n"),
        Launch {
            args: &["--with-debug-ui"],
            ..Launch::default()
        },
    )
    .await;
    let response = server
        .post(
            "/v1/responses",
            json!({"model":"model-a","input":"hello","stream":true,"store":false}),
        )
        .await;
    assert!(response.status().is_success());
    let mut stream = response.bytes_stream();
    let mut body = String::new();
    tokio::time::timeout(Duration::from_secs(5), async {
        while !body.contains("from-a-") {
            body.push_str(std::str::from_utf8(&stream.next().await.unwrap().unwrap()).unwrap());
        }
    })
    .await
    .expect("first upstream delta");
    let original = std::fs::read_to_string(&server.config).unwrap();
    server.atomic_replace(&original.replace(&first_url, &second.uri()));
    server
        .wait_for("reload during streaming", || async {
            server.model().await == "model-b"
        })
        .await;
    let response = server
        .post(
            "/v1/responses",
            json!({"model":"model-b", "input":"hello","store":false}),
        )
        .await;
    assert!(response.status().is_success());
    assert!(response.text().await.unwrap().contains("model-b"));
    finish.notify_one();
    tokio::time::timeout(Duration::from_secs(5), async {
        while let Some(chunk) = stream.next().await {
            body.push_str(std::str::from_utf8(&chunk.unwrap()).unwrap());
        }
    })
    .await
    .expect("original stream completes");
    assert!(body.contains("response.completed"), "{body}");
    assert!(body.contains("from-a-finished"), "{body}");
    assert!(!body.contains("model-b"));
}

async fn model_probes(server: &MockServer) -> usize {
    server
        .received_requests()
        .await
        .unwrap()
        .iter()
        .filter(|request| request.method == "GET" && request.url.path() == "/v1/models")
        .count()
}

const PROBE_EVERY_SECOND: Launch<'static> = Launch {
    args: &[],
    env: &[("LLMCONDUIT_UPSTREAM_PROBE_INTERVAL_SECS", "1")],
    toml: false,
    default_command: false,
};

/// A reload that keeps an upstream endpoint keeps what is known about it: an
/// endpoint that was unreachable before the reload is still refused without a
/// dial afterwards, its last good model list is still served, and no second
/// "unreachable" transition is logged. The background prober restores the
/// endpoint once it is back.
#[tokio::test]
async fn cli_hot_reload_carries_upstream_reachability_and_catalog() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let mount = |server: MockServer| async move {
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "object": "list", "data": [{"id": "model-a", "object": "model"}]
            })))
            .mount(&server)
            .await;
        let chunk = json!({
            "id": "chat-reload", "model": "model-a",
            "choices": [{"index": 0, "delta": {"content": "served"}, "finish_reason": "stop"}]
        });
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(format!("data: {chunk}\n\ndata: [DONE]\n\n")),
            )
            .mount(&server)
            .await;
        server
    };
    let upstream = mount(MockServer::builder().listener(listener).start().await).await;
    let server = Server::start_with(
        &format!("upstream_base_url: http://{address}/v1\n"),
        PROBE_EVERY_SECOND,
    )
    .await;
    assert_eq!(server.model().await, "model-a");
    let chat = || async {
        let response = server
            .post(
                "/v1/chat/completions",
                json!({"model":"model-a", "messages":[{"role":"user", "content":"hello"}]}),
            )
            .await;
        let status = response.status().as_u16();
        (status, response.json::<serde_json::Value>().await.unwrap())
    };
    assert_eq!(chat().await.0, 200);

    drop(upstream);
    let refused = json!("upstream \"primary\" is unreachable");
    server
        .wait_for("unreachable upstream", || async {
            let (status, body) = chat().await;
            status == 502 && body["error"]["message"] == refused
        })
        .await;
    assert_eq!(server.model().await, "model-a");

    let mut contents = std::fs::read_to_string(&server.config).unwrap();
    contents.push_str("system_prompt_prefix: reloaded\n");
    std::fs::write(&server.config, contents).unwrap();
    server
        .wait_for("reload", || async {
            server.log().contains("configuration reloaded")
        })
        .await;
    let (status, body) = chat().await;
    assert_eq!(status, 502, "{body}");
    assert_eq!(body["error"]["message"], refused);
    assert_eq!(server.model().await, "model-a");
    assert_eq!(
        server
            .log()
            .matches("upstream endpoint unreachable")
            .count(),
        1,
        "{}",
        server.log()
    );

    let _upstream = mount(
        MockServer::builder()
            .listener(std::net::TcpListener::bind(address).unwrap())
            .start()
            .await,
    )
    .await;
    server
        .wait_for("recovery by the background prober", || async {
            chat().await.0 == 200
        })
        .await;
    assert_eq!(
        server.log().matches("upstream endpoint reachable").count(),
        1,
        "{}",
        server.log()
    );
}

/// The background probers follow the configuration: an upstream that a reload
/// removes is no longer probed, and the one that replaces it is.
#[tokio::test]
async fn cli_hot_reload_stops_probing_a_removed_upstream() {
    let first = upstream("model-a").await;
    let second = upstream("model-b").await;
    let server = Server::start_with(
        &format!("upstream_base_url: {}/v1\n", first.uri()),
        PROBE_EVERY_SECOND,
    )
    .await;
    // The startup probe plus at least one periodic probe.
    server
        .wait_for("periodic probing", || async {
            model_probes(&first).await >= 2
        })
        .await;
    let contents = std::fs::read_to_string(&server.config).unwrap();
    std::fs::write(
        &server.config,
        contents.replace(&first.uri(), &second.uri()),
    )
    .unwrap();
    server
        .wait_for("model catalog reload", || async {
            server.model().await == "model-b"
        })
        .await;
    let settled = model_probes(&second).await + 1;
    server
        .wait_for("probing of the replacement", || async {
            model_probes(&second).await >= settled
        })
        .await;
    let first_probes = model_probes(&first).await;
    server
        .wait_for("two more probe rounds", || async {
            model_probes(&second).await >= settled + 2
        })
        .await;
    assert_eq!(model_probes(&first).await, first_probes);
}
