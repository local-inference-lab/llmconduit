//! Health, probe and legacy-completions routes, and the headers of streaming
//! responses.

mod common;

use axum::body::Body;
use axum::http::Request;
use common::test_config;
use common::v1_url;
use llmconduit::config::Config;
use pretty_assertions::assert_eq;
use serde_json::json;
use tower::ServiceExt;
use wiremock::Mock;
use wiremock::MockServer;
use wiremock::ResponseTemplate;
use wiremock::matchers::body_json;
use wiremock::matchers::header;
use wiremock::matchers::method;
use wiremock::matchers::path;

#[tokio::test]
async fn proxies_completions_endpoint_passthrough() {
    let server = MockServer::start().await;
    let request_body = json!({
        "model": "GLM-5",
        "prompt": "hello",
        "stream": false,
        "max_tokens": 8
    });
    let upstream_body = json!({
        "id": "cmpl-1",
        "object": "text_completion",
        "choices": [{ "text": "ok", "index": 0, "finish_reason": "stop" }]
    });
    Mock::given(method("POST"))
        .and(path("/v1/completions"))
        .and(header("authorization", "Bearer upstream-secret"))
        .and(header("content-type", "application/json"))
        .and(header("x-trace-id", "trace-1"))
        .and(body_json(request_body.clone()))
        .respond_with(
            ResponseTemplate::new(202)
                .insert_header("x-upstream", "yes")
                .set_body_json(upstream_body.clone()),
        )
        .mount(&server)
        .await;

    let config = Config {
        upstream_base_url: v1_url(&server.uri()),
        upstream_api_key: Some("upstream-secret".to_string()),
        brave_api_key: None,
        ..test_config()
    };
    let app = llmconduit::build_app(config).await;
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .header("authorization", "Bearer client-secret")
                .header("x-trace-id", "trace-1")
                .body(Body::from(
                    serde_json::to_vec(&request_body).expect("serialize request"),
                ))
                .expect("request"),
        )
        .await
        .expect("response");

    assert_eq!(response.status().as_u16(), 202);
    assert_eq!(
        response
            .headers()
            .get("x-upstream")
            .and_then(|value| value.to_str().ok()),
        Some("yes")
    );
    let body_bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .expect("read body");
    let body: serde_json::Value = serde_json::from_slice(&body_bytes).expect("json body");
    assert_eq!(body, upstream_body);
}

#[tokio::test]
async fn head_and_options_probes_return_204_with_allow_header() {
    let config = test_config();
    let app = llmconduit::build_app(config).await;

    for (method, path, expected_allow) in [
        ("HEAD", "/v1/messages", "POST, HEAD, OPTIONS"),
        ("OPTIONS", "/v1/messages", "POST, HEAD, OPTIONS"),
    ] {
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(method)
                    .uri(path)
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("response");

        assert_eq!(
            response.status().as_u16(),
            204,
            "{method} {path} should return 204"
        );
        let allow_header = response
            .headers()
            .get("allow")
            .and_then(|v| v.to_str().ok());
        assert_eq!(
            allow_header,
            Some(expected_allow),
            "{method} {path} should have correct Allow header"
        );
    }
}

#[tokio::test]
async fn health_endpoint_returns_healthy() {
    let config = test_config();
    let app = llmconduit::build_app(config).await;

    let response = app
        .oneshot(
            Request::builder()
                .uri("/health")
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("response");

    assert_eq!(response.status().as_u16(), 200);
    let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .expect("read body");
    let body: serde_json::Value = serde_json::from_slice(&bytes).expect("json body");
    assert_eq!(body["status"], "healthy");
}

#[tokio::test]
async fn root_endpoint_returns_ok() {
    let config = test_config();
    let app = llmconduit::build_app(config).await;

    let response = app
        .oneshot(
            Request::builder()
                .uri("/")
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("response");

    assert_eq!(response.status().as_u16(), 200);
    let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .expect("read body");
    let body: serde_json::Value = serde_json::from_slice(&bytes).expect("json body");
    assert_eq!(body["status"], "ok");
}
