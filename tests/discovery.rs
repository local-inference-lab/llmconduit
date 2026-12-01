//! Discovered servers joining and leaving a running gateway. The servers
//! are wiremock or axum upstreams on loopback, advertised through an injected
//! discovery source, so no test touches multicast or another machine.

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use futures::StreamExt;
use llmconduit::AppOptions;
use llmconduit::discovery::{
    DiscoveryEvent, DiscoveryEvents, DiscoverySource, LOAD_BALANCE_GROUP, ResolvedInstance,
    SERVICE_TYPE,
};
use llmconduit::reload::ReloadableApp;
use serde_json::json;
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;
use tokio_util::task::AbortOnDropHandle;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const ID_B: &str = "b2c3d4e5f6071829";
const ID_C: &str = "c3d4e5f60718293a";

/// A discovery source whose one browsing session yields the events a test
/// sends.
struct Injected {
    events: Mutex<Option<mpsc::UnboundedReceiver<DiscoveryEvent>>>,
    sessions: AtomicUsize,
}

impl DiscoverySource for Injected {
    fn browse(&self) -> Result<DiscoveryEvents, String> {
        self.sessions.fetch_add(1, Ordering::SeqCst);
        let events = self
            .events
            .lock()
            .unwrap()
            .take()
            .ok_or("the injected source browses once")?;
        Ok(Box::pin(UnboundedReceiverStream::new(events)))
    }
}

/// A gateway serving a configuration file from a temporary directory, with an
/// injected discovery source.
struct Gateway {
    app: ReloadableApp,
    source: Arc<Injected>,
    events: mpsc::UnboundedSender<DiscoveryEvent>,
    dir: PathBuf,
    config: PathBuf,
    url: String,
    client: reqwest::Client,
    _server: AbortOnDropHandle<()>,
}

impl Gateway {
    async fn start(contents: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("llmconduit-discovery-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&dir).unwrap();
        let config = dir.join("config.yaml");
        std::fs::write(&config, contents).unwrap();
        let (events, received) = mpsc::unbounded_channel();
        let source = Arc::new(Injected {
            events: Mutex::new(Some(received)),
            sessions: AtomicUsize::new(0),
        });
        let app = ReloadableApp::load_with_discovery(
            config.clone(),
            Vec::new(),
            None,
            AppOptions::default(),
            source.clone(),
        )
        .await
        .unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let router = app.router();
        let server = AbortOnDropHandle::new(tokio::spawn(async move {
            axum::serve(listener, router).await.unwrap();
        }));
        Self {
            app,
            source,
            events,
            dir,
            config,
            url,
            client: reqwest::Client::new(),
            _server: server,
        }
    }

    /// Advertise a server at `address` whose TXT record is the valid default
    /// (plain HTTP, mounted at `/`, no key, no native protocols) with `txt`
    /// applied over it.
    fn advertise(&self, name: &str, id: &str, address: &SocketAddr, txt: &[(&str, &str)]) {
        let record: BTreeMap<String, String> = [
            ("txtvers", "1"),
            ("path", "/"),
            ("tls", "0"),
            ("auth", "0"),
            ("id", id),
        ]
        .into_iter()
        .chain(txt.iter().copied())
        .map(|(key, value)| (key.to_string(), value.to_string()))
        .collect();
        self.events
            .send(DiscoveryEvent::Resolved(ResolvedInstance {
                fullname: format!("{name}.{SERVICE_TYPE}"),
                port: address.port(),
                addresses: vec![address.ip()],
                txt: record,
            }))
            .unwrap();
    }

    fn withdraw(&self, name: &str) {
        self.events
            .send(DiscoveryEvent::Removed(format!("{name}.{SERVICE_TYPE}")))
            .unwrap();
    }

    /// The ids `/v1/models` lists, in order. Empty when the request fails.
    async fn models(&self) -> Vec<String> {
        let Ok(response) = self
            .client
            .get(format!("{}/v1/models", self.url))
            .send()
            .await
        else {
            return Vec::new();
        };
        let body: serde_json::Value = response.json().await.unwrap_or_default();
        body["data"]
            .as_array()
            .map(|entries| {
                entries
                    .iter()
                    .filter_map(|entry| entry["id"].as_str().map(ToString::to_string))
                    .collect()
            })
            .unwrap_or_default()
    }

    async fn wait_for_models(&self, expected: &[&str]) {
        let waited = tokio::time::timeout(Duration::from_secs(10), async {
            while self.models().await != expected {
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        })
        .await;
        assert!(
            waited.is_ok(),
            "timed out waiting for models {expected:?}; serving {:?}",
            self.models().await
        );
    }

    async fn chat(&self, model: &str) -> reqwest::Response {
        self.client
            .post(format!("{}/v1/chat/completions", self.url))
            .json(&json!({"model": model, "messages": [{"role": "user", "content": "hello"}]}))
            .send()
            .await
            .unwrap()
    }

    /// Names and load-balance groups of the active configuration's upstreams.
    fn upstreams(&self) -> Vec<(String, Option<String>)> {
        self.app
            .gateway()
            .config()
            .upstreams
            .iter()
            .map(|upstream| (upstream.name.clone(), upstream.load_balance_group.clone()))
            .collect()
    }

    fn write_config(&self, contents: &str) {
        let temporary = self.config.with_extension("tmp");
        std::fs::write(&temporary, contents).unwrap();
        std::fs::rename(temporary, &self.config).unwrap();
    }
}

impl Drop for Gateway {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// An upstream that lists `model` and answers every chat completion with one
/// chunk whose content is `model`.
async fn upstream(model: &str) -> MockServer {
    upstream_mounted_at("", model).await
}

/// [`upstream`] with its routes below the path prefix `mount`.
async fn upstream_mounted_at(mount: &str, model: &str) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path(format!("{mount}/v1/models")))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "object": "list", "data": [{"id": model, "object": "model"}]
        })))
        .mount(&server)
        .await;
    let chunk = json!({
        "id": "chat-discovery", "model": model,
        "choices": [{"index": 0, "delta": {"content": model}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}
    });
    Mock::given(method("POST"))
        .and(path(format!("{mount}/v1/chat/completions")))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(format!("data: {chunk}\n\ndata: [DONE]\n\n")),
        )
        .mount(&server)
        .await;
    server
}

fn chat_requests(requests: &[wiremock::Request]) -> Vec<&wiremock::Request> {
    requests
        .iter()
        .filter(|request| request.url.path() == "/v1/chat/completions")
        .collect()
}

#[tokio::test]
async fn a_discovered_server_serves_its_model_until_its_advertisement_is_removed() {
    let configured = upstream("model-a").await;
    let discovered = upstream("model-b").await;
    let gateway = Gateway::start(&format!(
        "upstream_base_url: {}/v1\ndiscovery:\n  enabled: true\n  api_key: discovery-key\n",
        configured.uri()
    ))
    .await;
    // The first generation is built from the file alone.
    assert_eq!(gateway.models().await, ["model-a"]);
    assert_eq!(gateway.upstreams(), []);

    gateway.advertise("maxwell:8000", ID_B, discovered.address(), &[("auth", "1")]);
    // A discovered upstream puts the gateway in routing mode, where the
    // top-level upstream does not serve.
    gateway.wait_for_models(&["model-b"]).await;
    assert_eq!(
        gateway.upstreams(),
        [(
            "maxwell:8000".to_string(),
            Some(LOAD_BALANCE_GROUP.to_string())
        )]
    );
    let response = gateway.chat("model-b").await;
    assert!(response.status().is_success());
    let body: serde_json::Value = response.json().await.unwrap();
    assert_eq!(body["choices"][0]["message"]["content"], "model-b");

    // The server advertised that it requires a key, so every request to it,
    // probes included, carries the discovery key.
    let requests = discovered.received_requests().await.unwrap();
    assert_eq!(chat_requests(&requests).len(), 1);
    for request in &requests {
        assert_eq!(
            request.headers.get("authorization").unwrap(),
            "Bearer discovery-key",
            "{}",
            request.url
        );
    }
    assert!(chat_requests(&configured.received_requests().await.unwrap()).is_empty());

    gateway.withdraw("maxwell:8000");
    gateway.wait_for_models(&["model-a"]).await;
    assert_eq!(gateway.upstreams(), []);
    let response = gateway.chat("model-a").await;
    assert!(response.status().is_success());
    assert_eq!(
        chat_requests(&configured.received_requests().await.unwrap()).len(),
        1
    );
}

#[tokio::test]
async fn discovered_servers_join_configured_upstreams_and_a_configured_one_wins() {
    let configured = upstream("model-a").await;
    let discovered = upstream("model-b").await;
    let gateway = Gateway::start(&format!(
        "discovery:\n  enabled: true\nupstreams:\n  - name: maxwell:8000\n    upstream_base_url: {}/v1\n",
        configured.uri()
    ))
    .await;
    // One advertisement is the configured upstream itself; one requires a key
    // that is not configured; one has no supported TXT version.
    gateway.advertise("faraday:8000", ID_C, configured.address(), &[]);
    gateway.advertise(
        "lorentz:8000",
        "00000000000000d0",
        discovered.address(),
        &[("auth", "1")],
    );
    gateway.advertise(
        "planck:8000",
        "00000000000000e0",
        discovered.address(),
        &[("txtvers", "2")],
    );
    gateway.advertise("maxwell:8000", ID_B, discovered.address(), &[]);
    gateway.wait_for_models(&["model-a", "model-b"]).await;
    // The discovered server's instance name is taken by the configured
    // upstream, so its upstream name carries the start of its id.
    assert_eq!(
        gateway.upstreams(),
        [
            ("maxwell:8000".to_string(), None),
            (
                "maxwell:8000-b2c3d4e5".to_string(),
                Some(LOAD_BALANCE_GROUP.to_string())
            ),
        ]
    );
    for (model, server) in [("model-a", &configured), ("model-b", &discovered)] {
        let response = gateway.chat(model).await;
        assert!(response.status().is_success());
        let body: serde_json::Value = response.json().await.unwrap();
        assert_eq!(body["choices"][0]["message"]["content"], model);
        assert_eq!(
            chat_requests(&server.received_requests().await.unwrap()).len(),
            1
        );
    }
}

#[tokio::test]
async fn a_native_protocol_from_the_txt_record_is_forwarded_unconverted() {
    let configured = upstream("model-a").await;
    let discovered = upstream("model-b").await;
    let gateway = Gateway::start(&format!(
        "discovery:\n  enabled: true\nupstreams:\n  - name: configured\n    upstream_base_url: {}/v1\n",
        configured.uri()
    ))
    .await;
    gateway.advertise(
        "maxwell:8000",
        ID_B,
        discovered.address(),
        &[("protocols", "chat-completions,responses,messages")],
    );
    gateway.wait_for_models(&["model-a", "model-b"]).await;

    let sent = json!({
        "model": "model-b",
        "messages": [{"role": "user", "content": "hello"}],
        "vendor_extension": {"kept": true},
    });
    let response = gateway
        .client
        .post(format!("{}/v1/chat/completions", gateway.url))
        .json(&sent)
        .send()
        .await
        .unwrap();
    assert!(response.status().is_success());
    let requests = discovered.received_requests().await.unwrap();
    let forwarded = chat_requests(&requests);
    assert_eq!(forwarded.len(), 1);
    let received: serde_json::Value = serde_json::from_slice(&forwarded[0].body).unwrap();
    assert_eq!(received, sent);
}

#[tokio::test]
async fn a_server_mounted_under_a_path_prefix_is_probed_and_called_below_it() {
    let configured = upstream("model-a").await;
    let discovered = upstream_mounted_at("/ai", "model-b").await;
    let gateway = Gateway::start(&format!(
        "discovery:\n  enabled: true\nupstreams:\n  - name: configured\n    upstream_base_url: {}/v1\n",
        configured.uri()
    ))
    .await;
    gateway.advertise(
        "maxwell:8000",
        ID_B,
        discovered.address(),
        &[("path", "/ai")],
    );
    gateway.wait_for_models(&["model-a", "model-b"]).await;

    let response = gateway.chat("model-b").await;
    assert!(response.status().is_success());
    let body: serde_json::Value = response.json().await.unwrap();
    assert_eq!(body["choices"][0]["message"]["content"], "model-b");
    let requests = discovered.received_requests().await.unwrap();
    let chats = requests
        .iter()
        .filter(|request| request.url.path() == "/ai/v1/chat/completions")
        .count();
    assert_eq!(chats, 1);
}

#[tokio::test]
async fn an_advertisement_without_a_required_key_is_not_served() {
    let configured = upstream("model-a").await;
    let incomplete = upstream("model-b").await;
    let complete = upstream("model-c").await;
    let gateway = Gateway::start(&format!(
        "discovery:\n  enabled: true\nupstreams:\n  - name: configured\n    upstream_base_url: {}/v1\n",
        configured.uri()
    ))
    .await;
    // A record under key names the profile does not define, and records with
    // one required key left out.
    for (name, txt) in [
        (
            "faraday:8000",
            vec![("v", "1"), ("id", ID_C), ("path", "/v1")],
        ),
        (
            "lorentz:8000",
            vec![("txtvers", "1"), ("path", "/"), ("auth", "0")],
        ),
        (
            "planck:8000",
            vec![("txtvers", "1"), ("path", "/"), ("tls", "0")],
        ),
        (
            "ampere:8000",
            vec![("txtvers", "1"), ("tls", "0"), ("auth", "0")],
        ),
    ] {
        gateway
            .events
            .send(DiscoveryEvent::Resolved(ResolvedInstance {
                fullname: format!("{name}.{SERVICE_TYPE}"),
                port: incomplete.address().port(),
                addresses: vec![incomplete.address().ip()],
                txt: txt
                    .into_iter()
                    .map(|(key, value)| (key.to_string(), value.to_string()))
                    .collect(),
            }))
            .unwrap();
    }
    gateway.advertise("maxwell:8000", ID_B, complete.address(), &[]);
    gateway.wait_for_models(&["model-a", "model-c"]).await;
    assert_eq!(
        gateway.upstreams(),
        [
            ("configured".to_string(), None),
            (
                "maxwell:8000".to_string(),
                Some(LOAD_BALANCE_GROUP.to_string())
            ),
        ]
    );
    // No probe and no request goes to a server whose advertisement is ignored.
    let requests = incomplete.received_requests().await.unwrap();
    assert!(
        requests
            .iter()
            .all(|request| !request.url.path().starts_with("/v1")),
        "{requests:?}"
    );
}

#[tokio::test]
async fn two_servers_that_advertise_the_same_id_are_both_served() {
    let configured = upstream("model-a").await;
    let first = upstream("model-b").await;
    let second = upstream("model-c").await;
    let gateway = Gateway::start(&format!(
        "discovery:\n  enabled: true\nupstreams:\n  - name: configured\n    upstream_base_url: {}/v1\n",
        configured.uri()
    ))
    .await;
    gateway.advertise("faraday:8317", "8F3B", first.address(), &[]);
    gateway.advertise("maxwell:8317", "8F3B", second.address(), &[]);
    gateway
        .wait_for_models(&["model-a", "model-b", "model-c"])
        .await;
    for (model, server) in [("model-b", &first), ("model-c", &second)] {
        let response = gateway.chat(model).await;
        assert!(response.status().is_success());
        let body: serde_json::Value = response.json().await.unwrap();
        assert_eq!(body["choices"][0]["message"]["content"], model);
        assert_eq!(
            chat_requests(&server.received_requests().await.unwrap()).len(),
            1
        );
    }

    // Withdrawing one leaves the other in service.
    gateway.withdraw("faraday:8317");
    gateway.wait_for_models(&["model-a", "model-c"]).await;
}

#[tokio::test]
async fn strict_routing_applies_to_discovered_servers() {
    let configured = upstream("model-a").await;
    let discovered = upstream("model-b").await;
    let gateway = Gateway::start(&format!(
        "strict_routing: true\ndiscovery:\n  enabled: true\nupstreams:\n  - name: configured\n    upstream_base_url: {}/v1\n",
        configured.uri()
    ))
    .await;
    gateway.advertise("maxwell:8000", ID_B, discovered.address(), &[]);
    gateway.wait_for_models(&["model-a", "model-b"]).await;

    let exact = gateway.chat("model-b").await;
    assert!(exact.status().is_success());
    let body: serde_json::Value = exact.json().await.unwrap();
    assert_eq!(body["choices"][0]["message"]["content"], "model-b");

    // A name that only resembles the discovered model is not guessed.
    let inexact = gateway.chat("MODEL_B").await;
    assert_eq!(inexact.status(), 400);
    let error = inexact.text().await.unwrap();
    assert!(error.contains("strict_routing"), "{error}");

    gateway.withdraw("maxwell:8000");
    gateway.wait_for_models(&["model-a"]).await;
    assert_eq!(gateway.chat("model-b").await.status(), 400);
}

#[tokio::test]
async fn a_file_change_keeps_discovered_servers_and_the_file_setting_starts_and_stops_discovery() {
    let first = upstream("model-a").await;
    let second = upstream("model-c").await;
    let discovered = upstream("model-b").await;
    let config = |server: &MockServer, enabled: bool| {
        format!(
            "discovery:\n  enabled: {enabled}\nupstreams:\n  - name: configured\n    upstream_base_url: {}/v1\n",
            server.uri()
        )
    };
    let gateway = Gateway::start(&config(&first, false)).await;
    // The advertisement waits unread: nothing browses while discovery is off.
    gateway.advertise("maxwell:8000", ID_B, discovered.address(), &[]);
    tokio::time::sleep(Duration::from_millis(1200)).await;
    assert_eq!(gateway.models().await, ["model-a"]);
    assert_eq!(gateway.source.sessions.load(Ordering::SeqCst), 0);

    // Enabling discovery in the file starts browsing.
    gateway.write_config(&config(&first, true));
    gateway.wait_for_models(&["model-a", "model-b"]).await;
    assert_eq!(gateway.source.sessions.load(Ordering::SeqCst), 1);

    // A file change is applied with the discovered server still in place.
    gateway.write_config(&config(&second, true));
    gateway.wait_for_models(&["model-c", "model-b"]).await;
    let response = gateway.chat("model-b").await;
    assert!(response.status().is_success());
    assert_eq!(gateway.source.sessions.load(Ordering::SeqCst), 1);

    // Disabling discovery in the file removes the discovered upstreams.
    gateway.write_config(&config(&second, false));
    gateway.wait_for_models(&["model-c"]).await;
    assert_eq!(gateway.upstreams(), [("configured".to_string(), None)]);
}

#[tokio::test]
async fn an_in_flight_stream_completes_on_the_generation_a_discovery_change_replaced() {
    use axum::{
        Json, Router,
        body::Body,
        response::Response,
        routing::{get, post},
    };
    use tokio::sync::Notify;

    let finish = Arc::new(Notify::new());
    let release = finish.clone();
    let streaming = Router::new()
        .route(
            "/v1/models",
            get(|| async { Json(json!({"data": [{"id": "model-a"}]})) }),
        )
        .route(
            "/v1/chat/completions",
            post(move || {
                let release = release.clone();
                async move {
                    let stream = async_stream::stream! {
                        yield Ok::<_, std::convert::Infallible>(format!("data: {}\n\n", json!({
                            "id": "chat-a",
                            "choices": [{"index": 0, "delta": {"content": "from-a-"}, "finish_reason": null}]
                        })));
                        release.notified().await;
                        yield Ok(format!("data: {}\n\ndata: [DONE]\n\n", json!({
                            "id": "chat-a",
                            "choices": [{"index": 0, "delta": {"content": "finished"}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
                        })));
                    };
                    Response::builder()
                        .header("content-type", "text/event-stream")
                        .body(Body::from_stream(stream))
                        .unwrap()
                }
            }),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let streaming_url = format!("http://{}", listener.local_addr().unwrap());
    let _streaming = AbortOnDropHandle::new(tokio::spawn(async move {
        axum::serve(listener, streaming).await.unwrap();
    }));
    let discovered = upstream("model-b").await;
    let gateway = Gateway::start(&format!(
        "discovery:\n  enabled: true\nupstreams:\n  - name: configured\n    upstream_base_url: {streaming_url}/v1\n"
    ))
    .await;

    let response = gateway
        .client
        .post(format!("{}/v1/responses", gateway.url))
        .json(&json!({"model": "model-a", "input": "hello", "stream": true, "store": false}))
        .send()
        .await
        .unwrap();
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

    let before = gateway.app.gateway();
    gateway.advertise("maxwell:8000", ID_B, discovered.address(), &[]);
    gateway.wait_for_models(&["model-a", "model-b"]).await;
    assert!(!Arc::ptr_eq(&before, &gateway.app.gateway()));
    let response = gateway.chat("model-b").await;
    assert!(response.status().is_success());

    finish.notify_one();
    tokio::time::timeout(Duration::from_secs(5), async {
        while let Some(chunk) = stream.next().await {
            body.push_str(std::str::from_utf8(&chunk.unwrap()).unwrap());
        }
    })
    .await
    .expect("the stream on the replaced generation completes");
    assert!(body.contains("response.completed"), "{body}");
    assert!(body.contains("finished"), "{body}");
}
