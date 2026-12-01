//! `GET /v1/models`: the proxied upstream list, the Anthropic-shaped list with
//! pagination, and the list under fallback and routing configurations.

mod common;

use axum::body::Body;
use axum::http::Request;
use common::fallback_upstream_config;
use common::test_config;
use common::upstream_config;
use common::v1_url;
use llmconduit::config::Config;
use llmconduit::config::FallbackUpstreamConfig;
use llmconduit::config::UpstreamConfig;
use pretty_assertions::assert_eq;
use serde_json::json;
use tower::ServiceExt;
use wiremock::Mock;
use wiremock::MockServer;
use wiremock::ResponseTemplate;
use wiremock::matchers::header;
use wiremock::matchers::method;
use wiremock::matchers::path;

#[tokio::test]
async fn fallback_models_endpoint_filters_to_provider_model_override() {
    let primary = MockServer::start().await;
    let fallback = MockServer::start().await;

    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(503).set_body_string("primary unavailable"))
        .mount(&primary)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("etag", "\"fallback-etag\"")
                .set_body_json(json!({
                    "object": "list",
                    "data": [
                        {"id": "other-model", "object": "model", "owned_by": "fallback"},
                        {"id": "fallback-model", "object": "model", "owned_by": "fallback"}
                    ]
                })),
        )
        .mount(&fallback)
        .await;

    let mut config = test_config();
    config.upstream_base_url = v1_url(&primary.uri());
    config.fallback_upstreams = vec![FallbackUpstreamConfig {
        upstream_model: Some("fallback-model".to_string()),
        ..fallback_upstream_config("fallback", v1_url(&fallback.uri()))
    }];

    let app = llmconduit::build_app(config).await;
    let response = app
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("response");

    assert_eq!(response.status().as_u16(), 200);
    assert!(response.headers().get("etag").is_none());
    let body_bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .expect("read body");
    let body: serde_json::Value = serde_json::from_slice(&body_bytes).expect("json body");
    assert_eq!(
        body,
        json!({
            "object": "list",
            "data": [
                {"id": "fallback-model", "object": "model", "owned_by": "fallback"}
            ]
        })
    );
}

#[tokio::test]
async fn fallback_models_endpoint_without_provider_model_override_passes_list_through() {
    let primary = MockServer::start().await;
    let fallback = MockServer::start().await;
    let fallback_body = json!({
        "object": "list",
        "data": [
            {"id": "fallback-a", "object": "model"},
            {"id": "fallback-b", "object": "model"}
        ]
    });

    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(503).set_body_string("primary unavailable"))
        .mount(&primary)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("etag", "\"fallback-etag\"")
                .set_body_json(fallback_body.clone()),
        )
        .mount(&fallback)
        .await;

    let mut config = test_config();
    config.upstream_base_url = v1_url(&primary.uri());
    config.fallback_upstreams = vec![fallback_upstream_config(
        "fallback",
        v1_url(&fallback.uri()),
    )];

    let app = llmconduit::build_app(config).await;
    let response = app
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("response");

    assert_eq!(response.status().as_u16(), 200);
    assert_eq!(
        response
            .headers()
            .get("etag")
            .and_then(|value| value.to_str().ok()),
        Some("\"fallback-etag\"")
    );
    let body_bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .expect("read body");
    let body: serde_json::Value = serde_json::from_slice(&body_bytes).expect("json body");
    assert_eq!(body, fallback_body);
}

#[tokio::test]
async fn proxies_models_endpoint_with_etag() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("etag", "\"etag-1\"")
                .set_body_json(json!({
                    "data": [{"id": "glm-5.1"}]
                })),
        )
        .mount(&server)
        .await;

    let config = Config {
        upstream_base_url: v1_url(&server.uri()),
        brave_api_key: None,
        ..test_config()
    };
    let app = llmconduit::build_app(config).await;
    let response = app
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("response");

    assert_eq!(response.status().as_u16(), 200);
    assert_eq!(
        response
            .headers()
            .get("etag")
            .and_then(|value| value.to_str().ok()),
        Some("\"etag-1\"")
    );
    let body_bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .expect("read body");
    let body: serde_json::Value = serde_json::from_slice(&body_bytes).expect("json body");
    assert_eq!(
        body,
        json!({
            "data": [{"id": "glm-5.1"}]
        })
    );
}

#[tokio::test]
async fn proxies_models_endpoint_with_upstream_api_key() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .and(header("authorization", "Bearer upstream-secret"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"id": "glm-5.1"}]
        })))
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
                .uri("/v1/models")
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("response");

    assert_eq!(response.status().as_u16(), 200);
}

#[tokio::test]
async fn transforms_models_endpoint_for_anthropic_clients() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("etag", "\"upstream-etag\"")
                .set_body_json(json!({
                    "object": "list",
                    "data": [
                        {
                            "id": "glm-5.1",
                            "object": "model",
                            "created": 1760000000,
                            "owned_by": "zai",
                            "context_length": 131072,
                            "max_output_tokens": 8192
                        },
                        {
                            "id": "qwen3",
                            "created_at": "2025-02-19T00:00:00Z",
                            "display_name": "Qwen 3",
                            "capabilities": {
                                "thinking": {
                                    "supported": true
                                }
                            }
                        }
                    ]
                })),
        )
        .mount(&server)
        .await;

    let config = Config {
        upstream_base_url: v1_url(&server.uri()),
        brave_api_key: None,
        ..test_config()
    };
    let app = llmconduit::build_app(config).await;
    let response = app
        .oneshot(
            Request::builder()
                .uri("/v1/models?limit=1")
                .header("anthropic-version", "2023-06-01")
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("response");

    assert_eq!(response.status().as_u16(), 200);
    assert!(response.headers().get("etag").is_none());
    let body_bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .expect("read body");
    let body: serde_json::Value = serde_json::from_slice(&body_bytes).expect("json body");
    assert_eq!(body["has_more"], true);
    assert_eq!(body["first_id"], "glm-5.1");
    assert_eq!(body["last_id"], "glm-5.1");
    let models = body["data"].as_array().expect("data array");
    assert_eq!(models.len(), 1);
    assert_eq!(models[0]["id"], "glm-5.1");
    assert_eq!(models[0]["type"], "model");
    assert_eq!(models[0]["display_name"], "glm-5.1");
    assert_eq!(models[0]["created_at"], "2025-10-09T08:53:20Z");
    assert_eq!(models[0]["max_input_tokens"], 131072);
    assert_eq!(models[0]["max_tokens"], 8192);
    assert_eq!(models[0]["capabilities"]["thinking"]["supported"], false);
    assert_eq!(models[0]["capabilities"]["image_input"]["supported"], false);
    assert_eq!(
        models[0]["capabilities"]["structured_outputs"]["supported"],
        false
    );
}

#[tokio::test]
async fn paginates_anthropic_models_transform_with_cursors() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [
                {"id": "model-a"},
                {"id": "model-b"},
                {"id": "model-c"}
            ]
        })))
        .mount(&server)
        .await;

    let config = Config {
        upstream_base_url: v1_url(&server.uri()),
        brave_api_key: None,
        ..test_config()
    };
    let app = llmconduit::build_app(config).await;
    let response = app
        .oneshot(
            Request::builder()
                .uri("/v1/models?after_id=model-a&limit=2")
                .header("anthropic-version", "2023-06-01")
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("response");

    assert_eq!(response.status().as_u16(), 200);
    let body_bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .expect("read body");
    let body: serde_json::Value = serde_json::from_slice(&body_bytes).expect("json body");
    assert_eq!(body["has_more"], false);
    assert_eq!(body["first_id"], "model-b");
    assert_eq!(body["last_id"], "model-c");
    let ids = body["data"]
        .as_array()
        .expect("data array")
        .iter()
        .map(|model| model["id"].as_str().expect("model id"))
        .collect::<Vec<_>>();
    assert_eq!(ids, vec!["model-b", "model-c"]);
}

#[tokio::test]
async fn explicit_upstreams_models_endpoint_returns_primary_union_and_hides_fallbacks() {
    let first = MockServer::start().await;
    let second = MockServer::start().await;
    let fallback = MockServer::start().await;

    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "object": "list",
            "data": [
                {"id": "first-model", "object": "model", "owned_by": "first"},
                {"id": "shared-model", "object": "model", "owned_by": "first"}
            ]
        })))
        .mount(&first)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "object": "list",
            "data": [
                {"id": "second-model", "object": "model", "owned_by": "second"},
                {"id": "shared-model", "object": "model", "owned_by": "second"}
            ]
        })))
        .mount(&second)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"id": "fallback-only"}]
        })))
        .mount(&fallback)
        .await;

    let mut config = test_config();
    config.upstreams = vec![
        UpstreamConfig {
            fallback_upstreams: vec![FallbackUpstreamConfig {
                upstream_model: Some("fallback-only".to_string()),
                ..fallback_upstream_config("fallback", v1_url(&fallback.uri()))
            }],
            ..upstream_config("first", v1_url(&first.uri()))
        },
        upstream_config("second", v1_url(&second.uri())),
    ];

    let app = llmconduit::build_app(config).await;
    let response = app
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("response");

    assert_eq!(response.status().as_u16(), 200);
    assert!(response.headers().get("etag").is_none());
    let body_bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .expect("read body");
    let body: serde_json::Value = serde_json::from_slice(&body_bytes).expect("json body");
    let ids = body["data"]
        .as_array()
        .expect("data array")
        .iter()
        .map(|entry| entry["id"].as_str().expect("model id"))
        .collect::<Vec<_>>();
    assert_eq!(ids, vec!["first-model", "shared-model", "second-model"]);
}
