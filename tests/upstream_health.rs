//! Upstream health through the real leaf client: what a failing response
//! leaves behind, the fail-fast for an unreachable standalone upstream, and
//! the model catalog served while an upstream is down.

use axum::Router;
use axum::body::Body;
use http::Request;
use llmconduit::config::{Config, PersistedConfig};
use serde_json::{Value, json};
use std::net::SocketAddr;
use std::time::Duration;
use tower::ServiceExt;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn sse(content: &str) -> String {
    let chunk = json!({"id": "chat-1", "choices": [{"index": 0,
        "delta": {"content": content}, "finish_reason": null}]});
    let end = json!({"id": "chat-1", "choices": [{"index": 0,
        "delta": {}, "finish_reason": "stop"}]});
    format!("data: {chunk}\n\ndata: {end}\n\ndata: [DONE]\n\n")
}

async fn mount_models(server: &MockServer, models: &[&str]) {
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "object": "list",
            "data": models.iter().map(|id| json!({"id": id, "object": "model"})).collect::<Vec<_>>()
        })))
        .mount(server)
        .await;
}

async fn mount_chat_ok(server: &MockServer, content: &str) {
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(sse(content)),
        )
        .mount(server)
        .await;
}

/// A server on its own listener, so dropping it closes the port and a new
/// server can later be started on the same address.
async fn closable_server() -> (MockServer, SocketAddr) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = MockServer::builder().listener(listener).start().await;
    (server, address)
}

/// Shut `server` down and return once connections to `address` are refused.
async fn refused(server: MockServer, address: SocketAddr) {
    drop(server);
    tokio::time::timeout(Duration::from_secs(5), async {
        while tokio::net::TcpStream::connect(address).await.is_ok() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("the stopped server keeps accepting connections");
}

async fn restarted(address: SocketAddr) -> MockServer {
    MockServer::builder()
        .listener(std::net::TcpListener::bind(address).unwrap())
        .start()
        .await
}

fn config(value: Value) -> Config {
    let persisted: PersistedConfig = serde_json::from_value(value).unwrap();
    Config::from_persisted(&persisted).unwrap()
}

/// One upstream as the gateway's only upstream: directly (`routing == false`,
/// reported as `primary`) or as the single entry of `upstreams` named `solo`.
fn single_upstream_config(base_url: &str, routing: bool) -> (Config, &'static str) {
    if routing {
        (
            config(json!({"upstreams": [{"name": "solo", "upstream_base_url": base_url}]})),
            "solo",
        )
    } else {
        (config(json!({"upstream_base_url": base_url})), "primary")
    }
}

async fn chat(app: &Router, model: &str) -> (u16, Value) {
    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": model,
                        "stream": false,
                        "messages": [{"role": "user", "content": "hi"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status().as_u16();
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
        .await
        .unwrap();
    (status, serde_json::from_slice(&bytes).unwrap())
}

async fn legacy_completion(app: &Router, model: &str) -> (u16, String) {
    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({"model": model, "prompt": "hi"}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status().as_u16();
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
        .await
        .unwrap();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

async fn listed_model_ids(app: &Router) -> (u16, Vec<String>) {
    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status().as_u16();
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
        .await
        .unwrap();
    let body: Value = serde_json::from_slice(&bytes).unwrap();
    let ids = body["data"]
        .as_array()
        .map(|entries| {
            entries
                .iter()
                .map(|entry| entry["id"].as_str().unwrap().to_string())
                .collect()
        })
        .unwrap_or_default();
    (status, ids)
}

async fn chat_hits(server: &MockServer) -> usize {
    server
        .received_requests()
        .await
        .unwrap()
        .iter()
        .filter(|request| request.url.path() == "/v1/chat/completions")
        .count()
}

fn message(body: &Value) -> &str {
    body["error"]["message"].as_str().unwrap_or_default()
}

/// A 500 from a standalone upstream is that request's error only. Any number
/// of them leaves the upstream in service: the next request is dialed and
/// served.
#[tokio::test]
async fn a_500_from_a_standalone_upstream_does_not_affect_the_next_request() {
    for routing in [false, true] {
        let server = MockServer::start().await;
        mount_models(&server, &["model-a"]).await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(500).set_body_string("kaboom-detail"))
            .up_to_n_times(4)
            .mount(&server)
            .await;
        mount_chat_ok(&server, "served").await;
        let (config, _) = single_upstream_config(&format!("{}/v1", server.uri()), routing);
        let app = llmconduit::build_app(config).await;

        for attempt in 1..=4 {
            let (status, body) = chat(&app, "model-a").await;
            assert_eq!(status, 502, "routing={routing}: {body}");
            assert!(message(&body).contains("500"), "routing={routing}: {body}");
            assert_eq!(chat_hits(&server).await, attempt, "routing={routing}");
        }
        let (status, body) = chat(&app, "model-a").await;
        assert_eq!(status, 200, "routing={routing}: {body}");
        assert_eq!(body["choices"][0]["message"]["content"], "served");
        assert!(
            !body.to_string().contains("kaboom-detail"),
            "routing={routing}: {body}"
        );
    }
}

/// An error frame inside a 200 stream fails that request and leaves the
/// standalone upstream in service.
#[tokio::test]
async fn an_in_stream_error_frame_from_a_standalone_upstream_does_not_affect_the_next_request() {
    for routing in [false, true] {
        let server = MockServer::start().await;
        mount_models(&server, &["model-a"]).await;
        let error_frame =
            json!({"error": {"type": "server_error", "message": "engine-fault-detail"}});
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(format!("data: {error_frame}\n\ndata: [DONE]\n\n")),
            )
            .up_to_n_times(4)
            .mount(&server)
            .await;
        mount_chat_ok(&server, "served").await;
        let (config, _) = single_upstream_config(&format!("{}/v1", server.uri()), routing);
        let app = llmconduit::build_app(config).await;

        for attempt in 1..=4 {
            let (status, body) = chat(&app, "model-a").await;
            assert_eq!(status, 502, "routing={routing}: {body}");
            assert!(
                message(&body).contains("engine-fault-detail"),
                "routing={routing}: {body}"
            );
            assert_eq!(chat_hits(&server).await, attempt, "routing={routing}");
        }
        let (status, body) = chat(&app, "model-a").await;
        assert_eq!(status, 200, "routing={routing}: {body}");
        assert_eq!(body["choices"][0]["message"]["content"], "served");
    }
}

/// A refused connection marks a standalone upstream unreachable. Later requests
/// fail at once with a 502 that names the upstream and carries nothing from the
/// request that hit the refusal. The endpoint coming back changes nothing until
/// a probe reaches it; after that requests are served again.
#[tokio::test]
async fn refused_connection_fails_fast_naming_the_upstream_and_recovers_after_a_probe() {
    for routing in [false, true] {
        let (server, address) = closable_server().await;
        mount_models(&server, &["model-a"]).await;
        let (config, name) = single_upstream_config(&format!("http://{address}/v1"), routing);
        let (app, gateway) = llmconduit::build_app_with_gateway(config).await;
        refused(server, address).await;

        let (status, body) = chat(&app, "model-a").await;
        assert_eq!(status, 502, "routing={routing}: {body}");
        let dial_failure = message(&body).to_string();
        assert!(
            dial_failure.starts_with("upstream chat request failed:"),
            "routing={routing}: {body}"
        );

        let unreachable = format!("upstream {name:?} is unreachable");
        for _ in 0..3 {
            let (status, body) = chat(&app, "model-a").await;
            assert_eq!(status, 502, "routing={routing}: {body}");
            assert_eq!(message(&body), unreachable, "routing={routing}");
        }
        let (status, body) = legacy_completion(&app, "model-a").await;
        assert_eq!(status, 502, "routing={routing}: {body}");
        assert_eq!(
            serde_json::from_str::<Value>(&body).unwrap()["error"]["message"],
            unreachable.as_str(),
            "routing={routing}"
        );
        // The last good model list is still served.
        assert_eq!(
            listed_model_ids(&app).await,
            (200, vec!["model-a".to_string()]),
            "routing={routing}"
        );

        let server = restarted(address).await;
        mount_models(&server, &["model-a"]).await;
        mount_chat_ok(&server, "back").await;
        let (status, body) = chat(&app, "model-a").await;
        assert_eq!(status, 502, "routing={routing}: {body}");
        assert_eq!(message(&body), unreachable, "routing={routing}");
        assert_eq!(chat_hits(&server).await, 0, "routing={routing}");

        gateway.probe_upstreams().await;
        let (status, body) = chat(&app, "model-a").await;
        assert_eq!(status, 200, "routing={routing}: {body}");
        assert_eq!(body["choices"][0]["message"]["content"], "back");
    }
}

/// A probe that finds a standalone upstream down marks it without any request
/// having failed, and a probe that finds it up restores it.
#[tokio::test]
async fn a_failed_probe_marks_a_standalone_upstream_unreachable() {
    let (server, address) = closable_server().await;
    mount_models(&server, &["model-a"]).await;
    let (config, _) = single_upstream_config(&format!("http://{address}/v1"), true);
    let (app, gateway) = llmconduit::build_app_with_gateway(config).await;
    refused(server, address).await;
    gateway.probe_upstreams().await;

    let (status, body) = chat(&app, "model-a").await;
    assert_eq!(status, 502, "{body}");
    assert_eq!(message(&body), "upstream \"solo\" is unreachable");

    let server = restarted(address).await;
    mount_models(&server, &["model-a"]).await;
    mount_chat_ok(&server, "back").await;
    gateway.probe_upstreams().await;
    let (status, body) = chat(&app, "model-a").await;
    assert_eq!(status, 200, "{body}");
}

/// With an upstream down, `/v1/models` keeps listing its last good models
/// beside those of the upstreams that are up. Under strict routing a request
/// for one of the down upstream's models gets the unreachable 502, while an
/// unknown model still gets the strict-routing 400.
#[tokio::test]
async fn catalog_keeps_a_down_upstreams_models_and_strict_routing_reports_unreachable() {
    let (down, address) = closable_server().await;
    mount_models(&down, &["model-down"]).await;
    let up = MockServer::start().await;
    mount_models(&up, &["model-up"]).await;
    mount_chat_ok(&up, "served").await;
    let config = config(json!({
        "strict_routing": true,
        "upstreams": [
            {"name": "flaky", "upstream_base_url": format!("http://{address}/v1")},
            {"name": "steady", "upstream_base_url": format!("{}/v1", up.uri())}
        ]
    }));
    let (app, gateway) = llmconduit::build_app_with_gateway(config).await;
    let both = (200, vec!["model-down".to_string(), "model-up".to_string()]);
    assert_eq!(listed_model_ids(&app).await, both);

    refused(down, address).await;
    gateway.probe_upstreams().await;

    assert_eq!(listed_model_ids(&app).await, both);
    let (status, body) = chat(&app, "model-down").await;
    assert_eq!(status, 502, "{body}");
    assert_eq!(message(&body), "upstream \"flaky\" is unreachable");
    let (status, body) = chat(&app, "model-up").await;
    assert_eq!(status, 200, "{body}");
    let (status, body) = chat(&app, "model-nowhere").await;
    assert_eq!(status, 400, "{body}");
    assert!(message(&body).contains("strict_routing"), "{body}");
    assert_eq!(chat_hits(&up).await, 1);
}

/// A fallback chain never fails a request because of health state alone: with
/// the primary unreachable the fallback serves, and with every member marked
/// the members are still attempted.
#[tokio::test]
async fn a_fallback_chain_skips_an_unreachable_primary_and_still_attempts_when_all_are_marked() {
    let (primary, primary_address) = closable_server().await;
    mount_models(&primary, &["model-a"]).await;
    let (fallback, fallback_address) = closable_server().await;
    mount_chat_ok(&fallback, "fallback").await;
    let config = config(json!({
        "upstream_base_url": format!("http://{primary_address}/v1"),
        "fallback_upstreams": [
            {"name": "backup", "upstream_base_url": format!("http://{fallback_address}/v1")}
        ]
    }));
    let (app, gateway) = llmconduit::build_app_with_gateway(config).await;
    refused(primary, primary_address).await;
    gateway.probe_upstreams().await;

    for _ in 0..3 {
        let (status, body) = chat(&app, "model-a").await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["choices"][0]["message"]["content"], "fallback");
    }

    refused(fallback, fallback_address).await;
    gateway.probe_upstreams().await;
    // Both members are unreachable. The request is attempted anyway, so its
    // error is a dial failure of its own, not a refusal from health state.
    let (status, body) = chat(&app, "model-a").await;
    assert_eq!(status, 502, "{body}");
    assert!(
        message(&body).starts_with("upstream chat request failed:"),
        "{body}"
    );

    let fallback = restarted(fallback_address).await;
    mount_chat_ok(&fallback, "fallback again").await;
    // No probe has run: the attempt itself finds the fallback and restores it.
    let (status, body) = chat(&app, "model-a").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["choices"][0]["message"]["content"], "fallback again");
}

/// The configured request timeout bounds the wait for response headers, and
/// timing out leaves a standalone upstream in service.
#[tokio::test]
async fn header_timeout_fails_the_request_and_leaves_the_standalone_upstream_in_service() {
    let server = MockServer::start().await;
    mount_models(&server, &["model-a"]).await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_delay(Duration::from_secs(30))
                .insert_header("content-type", "text/event-stream")
                .set_body_string(sse("late")),
        )
        .up_to_n_times(1)
        .mount(&server)
        .await;
    mount_chat_ok(&server, "served").await;
    let mut config = config(json!({
        "upstreams": [{"name": "solo", "upstream_base_url": format!("{}/v1", server.uri())}]
    }));
    config.request_timeout = Duration::from_millis(250);
    let app = llmconduit::build_app(config).await;

    let started = std::time::Instant::now();
    let (status, body) = chat(&app, "model-a").await;
    assert_eq!(status, 502, "{body}");
    assert_eq!(
        message(&body),
        "upstream chat request timed out waiting for response headers"
    );
    assert!(started.elapsed() < Duration::from_secs(10));

    let (status, body) = chat(&app, "model-a").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["choices"][0]["message"]["content"], "served");
}
