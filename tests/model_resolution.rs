//! How the model name of a request resolves against the upstream model
//! catalog and the configured model override.

mod common;

use axum::body::Body;
use axum::http::Request;
use common::MockResponse;
use common::MockSearch;
use common::MockUpstream;
use common::base_request;
use common::chat_completion_sse_body;
use common::collect_stream;
use common::test_config;
use common::test_gateway;
use common::test_gateway_with_config;
use common::text_response;
use common::upstream_config;
use common::user_message;
use common::v1_url;
use llmconduit::config::Config;
use pretty_assertions::assert_eq;
use serde_json::json;
use std::sync::Arc;
use std::sync::Mutex as StdMutex;
use tower::ServiceExt;
use wiremock::Mock;
use wiremock::MockServer;
use wiremock::ResponseTemplate;
use wiremock::matchers::method;
use wiremock::matchers::path;

#[tokio::test]
async fn uses_configured_upstream_model_override() {
    let upstream = MockUpstream::default();
    upstream
        .push_response(
            MockResponse::new("chat-1")
                .text("hello")
                .usage_with_details(12, 5, 17, Some(3), Some(2)),
        )
        .await;
    let gateway = test_gateway_with_config(
        upstream.clone(),
        MockSearch::default(),
        Config {
            upstream_model: Some("grok-4".to_string()),
            brave_api_key: None,
            ..test_config()
        },
    );

    let _ = collect_stream(
        gateway
            .stream_responses(base_request(vec![user_message("hello")]))
            .await
            .expect("stream"),
    )
    .await;

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].model, "grok-4");
    assert_eq!(
        requests[0]
            .stream_options
            .as_ref()
            .map(|opts| opts.include_usage),
        Some(true)
    );
    assert_eq!(requests[0].extra_body.get("stream_options"), None);
}

#[tokio::test]
async fn normalizes_model_name_from_upstream_catalog() {
    let upstream = MockUpstream::default();
    upstream.set_supported_models(["Qwen3.5"]).await;
    upstream
        .push_response(text_response("chat-1", "hello"))
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());

    let mut request = base_request(vec![user_message("hello")]);
    request.model = "some-client-alias".to_string();

    let _ = collect_stream(gateway.stream_responses(request).await.expect("stream")).await;

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].model, "Qwen3.5");
}

#[tokio::test]
async fn single_supported_backend_model_overrides_configured_model_alias() {
    let upstream = MockUpstream::default();
    upstream
        .set_supported_models(["deepseek-r1-distill-qwen-32b"])
        .await;
    upstream
        .push_response(text_response("chat-1", "hello"))
        .await;
    let gateway = test_gateway_with_config(
        upstream.clone(),
        MockSearch::default(),
        Config {
            upstream_model: Some("alias-from-config".to_string()),
            ..test_config()
        },
    );

    let _ = collect_stream(
        gateway
            .stream_responses(base_request(vec![user_message("hello")]))
            .await
            .expect("stream"),
    )
    .await;

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].model, "deepseek-r1-distill-qwen-32b");
}

#[tokio::test]
async fn normalizes_model_name_variants_against_the_upstream_catalog() {
    let upstream = MockUpstream::default();
    upstream.set_supported_models(["glm-5.1"]).await;
    upstream
        .push_response(text_response("chat-1", "first"))
        .await;
    upstream
        .push_response(text_response("chat-2", "second"))
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());

    let mut first = base_request(vec![user_message("hello")]);
    first.model = "GLM-5.1".to_string();
    let _ = collect_stream(
        gateway
            .clone()
            .stream_responses(first)
            .await
            .expect("first stream"),
    )
    .await;

    let mut second = base_request(vec![user_message("hello again")]);
    second.model = "GLM 5 1".to_string();
    let _ = collect_stream(
        gateway
            .stream_responses(second)
            .await
            .expect("second stream"),
    )
    .await;

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0].model, "glm-5.1");
    assert_eq!(requests[1].model, "glm-5.1");
}

/// The engine keeps no catalog of its own: every resolution reads the upstream
/// client's current catalog, so a change there applies to the next request.
#[tokio::test]
async fn model_resolution_reads_the_upstream_catalog_on_every_request() {
    let upstream = MockUpstream::default();
    upstream.set_supported_models(["model-before"]).await;
    let mut config = test_config();
    config.strict_routing = true;
    let gateway = test_gateway_with_config(upstream.clone(), MockSearch::default(), config);

    assert_eq!(
        gateway.resolve_request_model("").await.unwrap(),
        "model-before"
    );
    assert_eq!(
        gateway.resolve_request_model("").await.unwrap(),
        "model-before"
    );
    assert_eq!(upstream.supported_model_queries().await, 2);

    upstream.set_supported_models(["model-after"]).await;
    assert_eq!(
        gateway.resolve_request_model("").await.unwrap(),
        "model-after"
    );
    assert!(gateway.resolve_request_model("model-before").await.is_err());
    assert_eq!(upstream.supported_model_queries().await, 4);
}

/// Through the real leaf, `GET /v1/models` and inference both read the last
/// probed model list: a change at the upstream is invisible until a probe runs,
/// and visible to both immediately after.
async fn assert_model_catalog_follows_probes(routing: bool) {
    let server = MockServer::start().await;
    let catalog = Arc::new(StdMutex::new(json!({
        "object": "list",
        "data": [{"id": "model-before", "max_model_len": 8192}]
    })));
    let models = catalog.clone();
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(move |_: &wiremock::Request| {
            ResponseTemplate::new(200).set_body_json(models.lock().unwrap().clone())
        })
        .mount(&server)
        .await;
    let models = catalog.clone();
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(move |request: &wiremock::Request| {
            let body: serde_json::Value = serde_json::from_slice(&request.body).unwrap();
            let model = models.lock().unwrap()["data"][0]["id"].clone();
            if body["model"] != model {
                return ResponseTemplate::new(404)
                    .set_body_json(json!({"error": {"message": "model does not exist"}}));
            }
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(chat_completion_sse_body(&[json!({
                    "id": "chat-refresh",
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "delta": {"content": model},
                        "finish_reason": "stop"
                    }]
                })]))
        })
        .mount(&server)
        .await;

    let mut config = test_config();
    config.strict_routing = true;
    config.upstream_base_url = v1_url(&server.uri());
    if routing {
        config.upstreams = vec![upstream_config(
            "swappable",
            config.upstream_base_url.clone(),
        )];
    }
    let (app, gateway) = llmconduit::build_app_with_gateway(config).await;
    let listed_models = || async {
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
        assert_eq!(response.status().as_u16(), 200);
        let bytes = axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();
        serde_json::from_slice::<serde_json::Value>(&bytes).unwrap()["data"].clone()
    };
    let chat = |model: &'static str| {
        let app = app.clone();
        async move {
            let response = app
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header("content-type", "application/json")
                        .body(Body::from(
                            json!({
                                "model": model,
                                "stream": false,
                                "messages": [{"role": "user", "content": "hello"}]
                            })
                            .to_string(),
                        ))
                        .unwrap(),
                )
                .await
                .unwrap();
            let status = response.status().as_u16();
            let bytes = axum::body::to_bytes(response.into_body(), 4096)
                .await
                .unwrap();
            let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            (status, body)
        }
    };

    for (index, model) in ["model-before", "model-after"].into_iter().enumerate() {
        let context_limit = if index == 0 { 8192 } else { 16384 };
        if index > 0 {
            *catalog.lock().unwrap() = json!({
                "object": "list",
                "data": [{"id": model, "max_model_len": context_limit}]
            });
            // No probe has run since the upstream changed: the listing and
            // strict resolution still describe the previous model list.
            assert_eq!(
                listed_models().await,
                json!([{"id": "model-before", "max_model_len": 8192}]),
                "routing={routing}"
            );
            let (status, body) = chat(model).await;
            assert_eq!(status, 400, "routing={routing}: {body}");
            gateway.probe_upstreams().await;
        }
        assert_eq!(
            listed_models().await,
            json!([{"id": model, "max_model_len": context_limit}]),
            "routing={routing}"
        );
        let (status, body) = chat(model).await;
        assert_eq!(status, 200, "routing={routing}: {body}");
        assert_eq!(body["model"], model);
        assert_eq!(body["choices"][0]["message"]["content"], model);
        if routing {
            let plan = gateway
                .upstream_client()
                .backend_candidate_plan(model)
                .await;
            assert_eq!(plan.candidates[0].context_limit, Some(context_limit));
        }
    }
    assert!(gateway.resolve_request_model("model-before").await.is_err());
    assert_eq!(
        gateway.resolve_request_model("").await.unwrap(),
        "model-after"
    );
}

#[tokio::test]
async fn model_catalog_follows_the_probed_model_list() {
    for routing in [false, true] {
        assert_model_catalog_follows_probes(routing).await;
    }
}

#[tokio::test]
async fn ambiguous_catalog_match_defaults_to_first_backend_model() {
    let upstream = MockUpstream::default();
    upstream.set_supported_models(["foo-1", "foo1"]).await;
    upstream
        .push_response(text_response("chat-1", "hello"))
        .await;
    let gateway = test_gateway(upstream.clone(), MockSearch::default());

    let mut request = base_request(vec![user_message("hello")]);
    request.model = "FOO 1".to_string();

    let _ = collect_stream(
        gateway
            .stream_responses(request.clone())
            .await
            .expect("stream"),
    )
    .await;

    let requests = upstream.requests().await;
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].model, "foo-1");
}
