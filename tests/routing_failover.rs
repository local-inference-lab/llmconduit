//! Model routing across `upstreams` and failover to fallback upstreams,
//! against wiremock upstream servers.

mod common;

use axum::body::Body;
use axum::http::Request;
use common::chat_text_sse_body;
use common::fallback_upstream_config;
use common::test_config;
use common::upstream_config;
use common::v1_url;
use llmconduit::config::FallbackUpstreamConfig;
use llmconduit::config::UpstreamConfig;
use pretty_assertions::assert_eq;
use serde_json::Map as JsonMap;
use serde_json::json;
use tower::ServiceExt;
use wiremock::Mock;
use wiremock::MockServer;
use wiremock::ResponseTemplate;
use wiremock::matchers::body_partial_json;
use wiremock::matchers::method;
use wiremock::matchers::path;

#[tokio::test]
async fn chat_completions_routes_normalized_model_to_first_matching_upstream() {
    let first = MockServer::start().await;
    let second = MockServer::start().await;

    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"id": "qwen-3.5"}]
        })))
        .mount(&first)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"id": "glm-5.1"}]
        })))
        .mount(&second)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(json!({"model": "glm-5.1"})))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(chat_text_sse_body("chat-second", "second")),
        )
        .mount(&second)
        .await;

    let mut config = test_config();
    config.upstreams = vec![
        upstream_config("first", v1_url(&first.uri())),
        upstream_config("second", v1_url(&second.uri())),
    ];

    let app = llmconduit::build_app(config).await;
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "GLM 5 1",
                        "stream": false,
                        "messages": [{"role": "user", "content": "hi"}]
                    })
                    .to_string(),
                ))
                .expect("request"),
        )
        .await
        .expect("response");

    assert_eq!(response.status().as_u16(), 200);
    let body_bytes = axum::body::to_bytes(response.into_body(), 4096)
        .await
        .expect("read body");
    let body: serde_json::Value = serde_json::from_slice(&body_bytes).expect("json body");
    assert_eq!(body["model"], "glm-5.1");
    assert_eq!(
        body["choices"][0]["message"]["content"].as_str(),
        Some("second")
    );

    let first_chat_requests = first
        .received_requests()
        .await
        .expect("first requests")
        .into_iter()
        .filter(|request| {
            request.method.as_str() == "POST" && request.url.path() == "/v1/chat/completions"
        })
        .count();
    assert_eq!(first_chat_requests, 0);
}

#[tokio::test]
async fn chat_completions_defaults_missing_and_unavailable_models_to_first_upstream_model() {
    let first = MockServer::start().await;
    let second = MockServer::start().await;

    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"id": "first-model"}]
        })))
        .mount(&first)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"id": "second-model"}]
        })))
        .mount(&second)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(json!({"model": "first-model"})))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(chat_text_sse_body("chat-first", "first")),
        )
        .mount(&first)
        .await;

    let mut config = test_config();
    config.upstreams = vec![
        upstream_config("first", v1_url(&first.uri())),
        upstream_config("second", v1_url(&second.uri())),
    ];
    let app = llmconduit::build_app(config).await;

    for body in [
        json!({
            "stream": false,
            "messages": [{"role": "user", "content": "missing"}]
        }),
        json!({
            "model": "not-currently-provided",
            "stream": false,
            "messages": [{"role": "user", "content": "unavailable"}]
        }),
    ] {
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .expect("request"),
            )
            .await
            .expect("response");
        assert_eq!(response.status().as_u16(), 200);
        let body_bytes = axum::body::to_bytes(response.into_body(), 4096)
            .await
            .expect("read body");
        let body: serde_json::Value = serde_json::from_slice(&body_bytes).expect("json body");
        assert_eq!(body["model"], "first-model");
    }

    let first_chat_requests = first
        .received_requests()
        .await
        .expect("first requests")
        .into_iter()
        .filter(|request| {
            request.method.as_str() == "POST" && request.url.path() == "/v1/chat/completions"
        })
        .count();
    let second_chat_requests = second
        .received_requests()
        .await
        .expect("second requests")
        .into_iter()
        .filter(|request| {
            request.method.as_str() == "POST" && request.url.path() == "/v1/chat/completions"
        })
        .count();
    assert_eq!(first_chat_requests, 2);
    assert_eq!(second_chat_requests, 0);
}

#[tokio::test]
async fn selected_upstream_failure_uses_nested_fallback_not_next_routing_upstream() {
    let first = MockServer::start().await;
    let fallback = MockServer::start().await;
    let second = MockServer::start().await;

    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"id": "first-model"}]
        })))
        .mount(&first)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"id": "second-model"}]
        })))
        .mount(&second)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(json!({"model": "first-model"})))
        .respond_with(ResponseTemplate::new(503).set_body_string("first unavailable"))
        .mount(&first)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(json!({"model": "fallback-model"})))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(chat_text_sse_body("chat-fallback", "fallback")),
        )
        .mount(&fallback)
        .await;

    let mut config = test_config();
    config.upstreams = vec![
        UpstreamConfig {
            fallback_upstreams: vec![FallbackUpstreamConfig {
                upstream_model: Some("fallback-model".to_string()),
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
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "first-model",
                        "stream": false,
                        "messages": [{"role": "user", "content": "hi"}]
                    })
                    .to_string(),
                ))
                .expect("request"),
        )
        .await
        .expect("response");

    assert_eq!(response.status().as_u16(), 200);
    let body_bytes = axum::body::to_bytes(response.into_body(), 4096)
        .await
        .expect("read body");
    let body: serde_json::Value = serde_json::from_slice(&body_bytes).expect("json body");
    assert_eq!(
        body["choices"][0]["message"]["content"].as_str(),
        Some("fallback")
    );

    let fallback_chat_requests = fallback
        .received_requests()
        .await
        .expect("fallback requests")
        .into_iter()
        .filter(|request| {
            request.method.as_str() == "POST" && request.url.path() == "/v1/chat/completions"
        })
        .count();
    let second_chat_requests = second
        .received_requests()
        .await
        .expect("second requests")
        .into_iter()
        .filter(|request| {
            request.method.as_str() == "POST" && request.url.path() == "/v1/chat/completions"
        })
        .count();
    assert_eq!(fallback_chat_requests, 1);
    assert_eq!(second_chat_requests, 0);
}

#[tokio::test]
async fn exposed_fallback_model_alias_is_listed_and_routes_to_declaring_fallback() {
    let first = MockServer::start().await;
    let fallback = MockServer::start().await;

    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"id": "local-default"}]
        })))
        .mount(&first)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(json!({"model": "GLM-5.1"})))
        .respond_with(ResponseTemplate::new(503).set_body_string("local unavailable"))
        .mount(&first)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(json!({"model": "z-ai/glm-5.1"})))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(chat_text_sse_body("chat-fallback", "fallback alias")),
        )
        .mount(&fallback)
        .await;

    let mut config = test_config();
    config.upstreams = vec![UpstreamConfig {
        fallback_upstreams: vec![FallbackUpstreamConfig {
            upstream_model: Some("z-ai/glm-5.1".to_string()),
            exposed_model: Some("GLM-5.1".to_string()),
            ..fallback_upstream_config("fallback", v1_url(&fallback.uri()))
        }],
        ..upstream_config("first", v1_url(&first.uri()))
    }];

    let app = llmconduit::build_app(config).await;
    let models_response = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("models response");
    assert_eq!(models_response.status().as_u16(), 200);
    let models_body_bytes = axum::body::to_bytes(models_response.into_body(), 4096)
        .await
        .expect("read models body");
    let models_body: serde_json::Value =
        serde_json::from_slice(&models_body_bytes).expect("valid models json");
    let ids = models_body["data"]
        .as_array()
        .expect("data array")
        .iter()
        .map(|entry| entry["id"].as_str().expect("model id"))
        .collect::<Vec<_>>();
    assert_eq!(ids, vec!["local-default", "GLM-5.1"]);

    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "GLM-5.1",
                        "stream": false,
                        "messages": [{"role": "user", "content": "hi"}]
                    })
                    .to_string(),
                ))
                .expect("request"),
        )
        .await
        .expect("response");

    assert_eq!(response.status().as_u16(), 200);
    let body_bytes = axum::body::to_bytes(response.into_body(), 4096)
        .await
        .expect("read body");
    let body: serde_json::Value = serde_json::from_slice(&body_bytes).expect("json body");
    assert_eq!(body["model"], "GLM-5.1");
    assert_eq!(
        body["choices"][0]["message"]["content"].as_str(),
        Some("fallback alias")
    );

    let first_chat_requests = first
        .received_requests()
        .await
        .expect("first requests")
        .into_iter()
        .filter(|request| {
            request.method.as_str() == "POST" && request.url.path() == "/v1/chat/completions"
        })
        .count();
    let fallback_chat_requests = fallback
        .received_requests()
        .await
        .expect("fallback requests")
        .into_iter()
        .filter(|request| {
            request.method.as_str() == "POST" && request.url.path() == "/v1/chat/completions"
        })
        .count();
    assert_eq!(first_chat_requests, 0);
    assert_eq!(fallback_chat_requests, 1);
}

/// A primary that keeps answering 503 is tried first until it has failed three
/// requests in a row; after that the fallback serves without the primary being
/// dialed. Every request is served by the fallback throughout.
#[tokio::test]
async fn chat_completions_fails_over_and_tries_a_repeatedly_failing_primary_last() {
    let primary = MockServer::start().await;
    let fallback = MockServer::start().await;

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(json!({ "model": "primary-model" })))
        .respond_with(ResponseTemplate::new(503).set_body_string("primary unavailable"))
        .mount(&primary)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(json!({ "model": "fallback-model" })))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(chat_text_sse_body("chat-fallback", "fallback ok")),
        )
        .mount(&fallback)
        .await;

    let mut config = test_config();
    config.upstream_base_url = v1_url(&primary.uri());
    config.upstream_model = Some("primary-model".to_string());
    config.fallback_upstreams = vec![FallbackUpstreamConfig {
        upstream_model: Some("fallback-model".to_string()),
        upstream_chat_kwargs: JsonMap::from_iter([
            (
                "provider".to_string(),
                json!({
                    "order": ["z-ai"],
                    "allow_fallbacks": true
                }),
            ),
            (
                "chat_template_kwargs".to_string(),
                json!({
                    "fallback_default": true,
                    "shared": "fallback"
                }),
            ),
        ]),
        ..fallback_upstream_config("fallback", v1_url(&fallback.uri()))
    }];
    config.model_profiles = std::collections::BTreeMap::from([(
        "client-model".to_string(),
        llmconduit::config::ModelProfile {
            upstream_model: None,
            system_prompt_prefix: None,
            upstream_chat_kwargs: JsonMap::from_iter([(
                "chat_template_kwargs".to_string(),
                json!({
                    "model_default": true,
                    "shared": "model"
                }),
            )]),
            ..Default::default()
        },
    )]);

    let app = llmconduit::build_app(config).await;
    let request_body = json!({
        "model": "client-model",
        "stream": false,
        "messages": [
            { "role": "user", "content": "Hi" }
        ]
    });

    for _ in 0..5 {
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::to_string(&request_body).expect("serialize"),
                    ))
                    .expect("request"),
            )
            .await
            .expect("response");

        assert_eq!(response.status().as_u16(), 200);
        let body_bytes = axum::body::to_bytes(response.into_body(), 4096)
            .await
            .expect("read body");
        let body: serde_json::Value = serde_json::from_slice(&body_bytes).expect("valid json");
        assert_eq!(
            body["choices"][0]["message"]["content"].as_str(),
            Some("fallback ok")
        );
    }

    let primary_chat_requests = primary
        .received_requests()
        .await
        .expect("recorded primary requests")
        .into_iter()
        .filter(|request| {
            request.method.as_str() == "POST" && request.url.path() == "/v1/chat/completions"
        })
        .collect::<Vec<_>>();
    assert_eq!(
        primary_chat_requests.len(),
        3,
        "the primary is dialed for the first three requests and tried last after that"
    );

    let fallback_chat_requests = fallback
        .received_requests()
        .await
        .expect("recorded fallback requests")
        .into_iter()
        .filter(|request| {
            request.method.as_str() == "POST" && request.url.path() == "/v1/chat/completions"
        })
        .collect::<Vec<_>>();
    assert_eq!(fallback_chat_requests.len(), 5);
    for request in fallback_chat_requests {
        let body: serde_json::Value = request.body_json().expect("chat request json");
        assert_eq!(body["model"].as_str(), Some("fallback-model"));
        assert_eq!(
            body["provider"],
            json!({
                "order": ["z-ai"],
                "allow_fallbacks": true
            })
        );
        // T1: profile `upstream_chat_kwargs` resolve at the LEAF against the FINAL
        // provider model ("fallback-model"), not the request alias ("client-model").
        // The failover target has no profile of its own, so the request-alias
        // profile's `chat_template_kwargs` ({model_default, shared:"model"}) do
        // NOT bleed onto the fallback — only the fallback PROVIDER's own kwargs
        // ({fallback_default, shared:"fallback"}) reach the backend.
        assert_eq!(
            body["chat_template_kwargs"],
            json!({
                "fallback_default": true,
                "shared": "fallback"
            })
        );
        assert!(
            body["chat_template_kwargs"]["model_default"].is_null(),
            "request-alias profile kwargs must not apply to a failover target (T1)"
        );
    }
}
