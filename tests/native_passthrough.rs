//! Native pass-through through the real leaf client: a request whose upstream
//! speaks the client's protocol is forwarded to the same path with only the
//! documented patches, and the upstream's response is relayed byte for byte.

use axum::Router;
use axum::body::Body;
use http::Request;
use llmconduit::AppOptions;
use llmconduit::config::{Config, PersistedConfig};
use serde_json::{Value, json};
use std::net::SocketAddr;
use std::time::Duration;
use tower::ServiceExt;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const SSE: &str = "text/event-stream";

/// The chat stream the engine path consumes when a request is not forwarded.
fn engine_chat_sse(content: &str) -> String {
    let chunk = json!({"id": "chat-1", "choices": [{"index": 0,
        "delta": {"content": content}, "finish_reason": null}]});
    let end = json!({"id": "chat-1", "choices": [{"index": 0,
        "delta": {}, "finish_reason": "stop"}]});
    format!("data: {chunk}\n\ndata: {end}\n\ndata: [DONE]\n\n")
}

async fn mount_models(server: &MockServer) {
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "object": "list",
            "data": [{"id": "served-model", "object": "model"}]
        })))
        .mount(server)
        .await;
}

/// An upstream that lists `served-model` and answers chat completions with a
/// stream the engine path can consume.
async fn upstream() -> MockServer {
    let server = MockServer::start().await;
    mount_models(&server).await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(engine_chat_sse("from-engine"), SSE))
        .with_priority(10)
        .mount(&server)
        .await;
    server
}

/// Answer POSTs to `route` on `server` with `response`, ahead of the default
/// chat mock.
async fn mount(server: &MockServer, route: &str, response: ResponseTemplate) {
    Mock::given(method("POST"))
        .and(path(route))
        .respond_with(response)
        .with_priority(1)
        .mount(server)
        .await;
}

fn config(value: Value) -> Config {
    let persisted: PersistedConfig = serde_json::from_value(value).unwrap();
    Config::from_persisted(&persisted).unwrap()
}

/// One upstream that speaks all three protocols natively, addressed with its
/// own key, with `alias` mapped to its model and a system prompt prefix.
fn native_config(server: &MockServer) -> Value {
    json!({
        "upstream_base_url": format!("{}/v1", server.uri()),
        "upstream_api_key": "upstream-key",
        "native_apis": ["chat", "messages", "responses"],
        "model_profiles": {"alias": {
            "upstream_model": "served-model", "system_prompt_prefix": "PREFIX"
        }}
    })
}

async fn serve(value: Value) -> Router {
    llmconduit::build_app(config(value)).await
}

struct Reply {
    status: u16,
    headers: http::HeaderMap,
    body: Vec<u8>,
}

impl Reply {
    fn text(&self) -> String {
        String::from_utf8(self.body.clone()).unwrap()
    }
}

/// POST `body` as a client that carries its own credentials and a cookie.
async fn post(app: &Router, route: &str, body: &str) -> Reply {
    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(route)
                .header("content-type", "application/json")
                .header("authorization", "Bearer client-key")
                .header("x-api-key", "client-secret")
                .header("cookie", "session=1")
                .header("anthropic-version", "2023-06-01")
                .header("anthropic-beta", "beta-1")
                .header("x-custom", "kept")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status().as_u16();
    let headers = response.headers().clone();
    // A relayed stream that ends in an error yields the bytes received so far.
    let mut body = Vec::new();
    let mut stream = response.into_body().into_data_stream();
    while let Some(Ok(chunk)) = futures::StreamExt::next(&mut stream).await {
        body.extend_from_slice(&chunk);
    }
    Reply {
        status,
        headers,
        body,
    }
}

/// The POSTs `server` received on `route`, oldest first.
async fn received(server: &MockServer, route: &str) -> Vec<wiremock::Request> {
    server
        .received_requests()
        .await
        .unwrap()
        .into_iter()
        .filter(|request| request.method.as_str() == "POST" && request.url.path() == route)
        .collect()
}

fn body_text(request: &wiremock::Request) -> String {
    String::from_utf8(request.body.clone()).unwrap()
}

fn body_json(request: &wiremock::Request) -> Value {
    serde_json::from_slice(&request.body).unwrap()
}

/// One protocol's client body with `stream` left as `STREAM`, the body the
/// upstream must receive for it, and a streamed and a buffered upstream reply.
struct Case {
    route: &'static str,
    client: &'static str,
    forwarded: &'static str,
    stream_reply: &'static str,
    json_reply: &'static str,
}

const CASES: [Case; 3] = [
    Case {
        route: "/v1/chat/completions",
        client: r#"{"zeta":1,"model":"alias","stream":STREAM,"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"hi"}],"alpha":{"b":1,"a":2}}"#,
        forwarded: r#"{"zeta":1,"model":"served-model","stream":STREAM,"messages":[{"role":"system","content":"PREFIX\n\nBe brief."},{"role":"user","content":"hi"}],"alpha":{"b":1,"a":2}}"#,
        stream_reply: ": keep-alive\n\ndata: {\"id\":\"c1\",\"model\":\"upstream-name\",\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\ndata:  {\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}\r\n\r\ndata: [DONE]\n\n",
        json_reply: "{ \"id\" : \"c1\",\n  \"model\":\"upstream-name\", \"choices\": [] }",
    },
    Case {
        route: "/v1/messages",
        client: r#"{"max_tokens":16,"model":"alias","system":"Be brief.","messages":[{"role":"user","content":"hi"}],"stream":STREAM,"metadata":{"z":1,"a":2}}"#,
        forwarded: r#"{"max_tokens":16,"model":"served-model","system":"PREFIX\n\nBe brief.","messages":[{"role":"user","content":"hi"}],"stream":STREAM,"metadata":{"z":1,"a":2}}"#,
        stream_reply: "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"model\":\"upstream-name\"}}\n\nevent: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hello\"}}\n\nevent: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
        json_reply: "{\"type\":\"message\",  \"model\":\"upstream-name\",\"content\":[]}",
    },
    Case {
        route: "/v1/responses",
        client: r#"{"stream":STREAM,"model":"alias","instructions":"Be brief.","input":"hi","store":true,"client_metadata":{"b":1,"a":2}}"#,
        forwarded: r#"{"stream":STREAM,"model":"served-model","instructions":"PREFIX\n\nBe brief.","input":"hi","store":false,"client_metadata":{"b":1,"a":2}}"#,
        stream_reply: "event: response.created\ndata: {\"type\":\"response.created\",\"sequence_number\":0}\n\nevent: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"Hello\"}\n\nevent: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"model\":\"upstream-name\"}}\n\n",
        json_reply: "{\"object\":\"response\" , \"model\":\"upstream-name\",\"output\":[]}",
    },
];

#[tokio::test]
async fn each_protocol_is_forwarded_with_only_the_documented_patches_and_relayed_byte_for_byte() {
    for case in &CASES {
        for (stream, reply, content_type) in [
            ("true", case.stream_reply, SSE),
            ("false", case.json_reply, "application/json"),
        ] {
            let server = upstream().await;
            mount(
                &server,
                case.route,
                ResponseTemplate::new(200)
                    .insert_header("x-request-id", "req-1")
                    .set_body_raw(reply, content_type),
            )
            .await;
            let app = serve(native_config(&server)).await;
            let label = format!("{} stream={stream}", case.route);

            let response = post(&app, case.route, &case.client.replace("STREAM", stream)).await;
            assert_eq!(response.status, 200, "{label}");
            assert_eq!(response.text(), reply, "{label}");
            assert_eq!(response.headers["x-request-id"], "req-1", "{label}");
            assert_eq!(response.headers["content-type"], content_type, "{label}");
            assert_eq!(response.headers["x-llmconduit-model"], "served-model");
            assert_eq!(response.headers["x-llmconduit-requested"], "alias");

            let requests = received(&server, case.route).await;
            assert_eq!(requests.len(), 1, "{label}");
            assert_eq!(
                body_text(&requests[0]),
                case.forwarded.replace("STREAM", stream),
                "{label}"
            );
            let headers = &requests[0].headers;
            assert_eq!(headers["authorization"], "Bearer upstream-key", "{label}");
            assert!(!headers.contains_key("x-api-key"), "{label}");
            assert!(!headers.contains_key("cookie"), "{label}");
            assert_eq!(headers["anthropic-version"], "2023-06-01", "{label}");
            assert_eq!(headers["anthropic-beta"], "beta-1", "{label}");
            assert_eq!(headers["x-custom"], "kept", "{label}");
            if case.route != "/v1/chat/completions" {
                assert!(
                    received(&server, "/v1/chat/completions").await.is_empty(),
                    "{label}"
                );
            }
        }
    }
}

#[tokio::test]
async fn an_upstream_error_status_is_relayed_with_its_body() {
    let server = upstream().await;
    let error = "{\"error\":{\"type\":\"invalid_request_error\",\"message\":\"prompt of 9 tokens exceeds this server's context\"}}";
    mount(
        &server,
        "/v1/messages",
        ResponseTemplate::new(400)
            .insert_header("x-request-id", "req-9")
            .set_body_raw(error, "application/json"),
    )
    .await;
    let app = serve(native_config(&server)).await;
    let response = post(
        &app,
        "/v1/messages",
        &CASES[1].client.replace("STREAM", "true"),
    )
    .await;
    assert_eq!(response.status, 400);
    assert_eq!(response.text(), error);
    assert_eq!(response.headers["x-request-id"], "req-9");
    // The upstream rejected the request itself, so nothing is held against it.
    let next = post(
        &app,
        "/v1/messages",
        &CASES[1].client.replace("STREAM", "true"),
    )
    .await;
    assert_eq!(next.status, 400);
    assert_eq!(received(&server, "/v1/messages").await.len(), 2);
}

/// A non-streamed chat request reaches the upstream with `stream` as the
/// client sent it when forwarded, and as a forced `stream: true` when the
/// engine lowers it.
async fn chat_was_forwarded_natively(server: &MockServer) -> bool {
    let requests = received(server, "/v1/chat/completions").await;
    assert_eq!(requests.len(), 1);
    body_json(&requests[0])["stream"] == json!(false)
}

#[tokio::test]
async fn an_upstream_without_native_apis_takes_the_engine_path() {
    let server = upstream().await;
    let mut value = native_config(&server);
    value.as_object_mut().unwrap().remove("native_apis");
    let app = serve(value).await;
    let response = post(
        &app,
        "/v1/chat/completions",
        &CASES[0].client.replace("STREAM", "false"),
    )
    .await;
    assert_eq!(response.status, 200);
    assert!(
        response.text().contains("from-engine"),
        "{}",
        response.text()
    );
    assert!(!chat_was_forwarded_natively(&server).await);

    let response = post(
        &app,
        "/v1/messages",
        &CASES[1].client.replace("STREAM", "false"),
    )
    .await;
    assert_eq!(response.status, 200);
    assert!(received(&server, "/v1/messages").await.is_empty());
}

#[tokio::test]
async fn only_the_listed_protocols_are_forwarded() {
    let server = upstream().await;
    let mut value = native_config(&server);
    value["native_apis"] = json!(["chat"]);
    let app = serve(value).await;
    let response = post(
        &app,
        "/v1/chat/completions",
        &CASES[0].client.replace("STREAM", "false"),
    )
    .await;
    // The upstream's bytes are relayed as they are, here the default mock's
    // event stream, where the engine would build a chat completion object.
    assert_eq!(response.text(), engine_chat_sse("from-engine"));
    assert!(chat_was_forwarded_natively(&server).await);
    for (route, request) in [
        ("/v1/messages", CASES[1].client.replace("STREAM", "false")),
        (
            "/v1/responses",
            r#"{"model":"alias","input":"hi"}"#.to_string(),
        ),
    ] {
        let response = post(&app, route, &request).await;
        assert_eq!(response.status, 200, "{route}");
        assert!(received(&server, route).await.is_empty(), "{route}");
    }
}

const HOSTED_MESSAGES: &str = r#"{"max_tokens":16,"model":"alias","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"web_search_20250305","name":"web_search"},{"name":"lookup","input_schema":{"type":"object"}}],"tool_choice":{"type":"tool","name":"web_search"}}"#;
const HOSTED_RESPONSES: &str =
    r#"{"model":"alias","input":"hi","tools":[{"type":"web_search"}],"tool_choice":"required"}"#;

#[tokio::test]
async fn a_hosted_search_tool_takes_the_engine_path_when_a_search_backend_is_configured() {
    let server = upstream().await;
    let mut value = native_config(&server);
    value["brave_api_key"] = json!("brave-key");
    let app = serve(value).await;
    for (route, body) in [
        ("/v1/messages", HOSTED_MESSAGES),
        ("/v1/responses", HOSTED_RESPONSES),
    ] {
        let response = post(&app, route, body).await;
        assert_eq!(response.status, 200, "{route}: {}", response.text());
        assert!(received(&server, route).await.is_empty(), "{route}");
    }
    assert_eq!(received(&server, "/v1/chat/completions").await.len(), 2);
}

#[tokio::test]
async fn a_hosted_search_tool_is_stripped_and_the_request_stays_native_without_a_search_backend() {
    let server = upstream().await;
    for route in ["/v1/messages", "/v1/responses"] {
        mount(
            &server,
            route,
            ResponseTemplate::new(200).set_body_raw("{}", "application/json"),
        )
        .await;
    }
    let app = serve(native_config(&server)).await;

    assert_eq!(
        post(&app, "/v1/messages", HOSTED_MESSAGES).await.status,
        200
    );
    let forwarded = body_json(&received(&server, "/v1/messages").await[0]);
    assert_eq!(
        forwarded["tools"],
        json!([{"name": "lookup", "input_schema": {"type": "object"}}])
    );
    assert_eq!(forwarded["tool_choice"], json!({"type": "auto"}));

    assert_eq!(
        post(&app, "/v1/responses", HOSTED_RESPONSES).await.status,
        200
    );
    let forwarded = body_json(&received(&server, "/v1/responses").await[0]);
    assert!(forwarded.get("tools").is_none());
    assert_eq!(forwarded["tool_choice"], "auto");
    assert!(received(&server, "/v1/chat/completions").await.is_empty());
}

#[tokio::test]
async fn a_profile_with_roles_takes_the_engine_path() {
    let server = upstream().await;
    let mut value = native_config(&server);
    value["model_profiles"]["alias"]["roles"] = json!({"*": {}});
    let app = serve(value).await;
    let response = post(
        &app,
        "/v1/messages",
        &CASES[1].client.replace("STREAM", "false"),
    )
    .await;
    assert_eq!(response.status, 200, "{}", response.text());
    assert!(received(&server, "/v1/messages").await.is_empty());
    assert_eq!(received(&server, "/v1/chat/completions").await.len(), 1);
}

#[tokio::test]
async fn a_fallback_chain_with_a_member_that_lacks_the_protocol_takes_the_engine_path() {
    let primary = upstream().await;
    let fallback = upstream().await;
    let chain = |fallback_apis: Value| {
        json!({"upstreams": [{
            "name": "primary",
            "upstream_base_url": format!("{}/v1", primary.uri()),
            "native_apis": ["messages"],
            "fallback_upstreams": [{
                "name": "fallback",
                "upstream_base_url": format!("{}/v1", fallback.uri()),
                "native_apis": fallback_apis
            }]
        }]})
    };
    let request =
        r#"{"max_tokens":16,"model":"served-model","messages":[{"role":"user","content":"hi"}]}"#;

    let mixed = serve(chain(json!([]))).await;
    assert_eq!(post(&mixed, "/v1/messages", request).await.status, 200);
    assert!(received(&primary, "/v1/messages").await.is_empty());
    assert_eq!(received(&primary, "/v1/chat/completions").await.len(), 1);

    mount(
        &primary,
        "/v1/messages",
        ResponseTemplate::new(200).set_body_raw("{}", "application/json"),
    )
    .await;
    let uniform = serve(chain(json!(["messages"]))).await;
    assert_eq!(post(&uniform, "/v1/messages", request).await.status, 200);
    assert_eq!(received(&primary, "/v1/messages").await.len(), 1);
    assert_eq!(received(&primary, "/v1/chat/completions").await.len(), 1);
}

#[test]
fn an_unknown_native_apis_value_is_a_config_error_naming_it() {
    let persisted: PersistedConfig = serde_json::from_value(json!({
        "upstreams": [{"upstream_base_url": "http://127.0.0.1:1/v1", "native_apis": ["chat", "grpc"]}]
    }))
    .unwrap();
    let error = Config::from_persisted(&persisted).unwrap_err();
    assert!(error.contains("upstreams[0].native_apis"), "{error}");
    assert!(error.contains("\"grpc\""), "{error}");
}

#[test]
fn native_apis_parse_at_every_upstream_position_and_survive_a_config_round_trip() {
    use llmconduit::config::NativeApi::{Chat, Messages, Responses};
    let url = "http://127.0.0.1:1/v1";
    let persisted: PersistedConfig = serde_json::from_value(json!({
        "upstream_base_url": url,
        "native_apis": ["chat", "Messages", "chat"],
        "fallback_upstreams": [{"upstream_base_url": url, "native_apis": ["responses"]}],
        "upstreams": [{
            "upstream_base_url": url,
            "native_apis": ["messages"],
            "fallback_upstreams": [{"upstream_base_url": url, "native_apis": ["chat"]}]
        }],
        "model_routes": {
            "claude-*": {"url": url, "native_apis": ["messages", "responses"]},
            "plain": url
        }
    }))
    .unwrap();
    let reparsed: PersistedConfig =
        serde_json::from_value(serde_json::to_value(&persisted).unwrap()).unwrap();
    assert_eq!(reparsed, persisted);

    let config = Config::from_persisted(&persisted).unwrap();
    assert_eq!(config.native_apis, vec![Chat, Messages]);
    assert_eq!(config.fallback_upstreams[0].native_apis, vec![Responses]);
    assert_eq!(config.upstreams[0].native_apis, vec![Messages]);
    assert_eq!(
        config.upstreams[0].fallback_upstreams[0].native_apis,
        vec![Chat]
    );
    assert_eq!(
        config.model_routes[0].native_apis,
        vec![Messages, Responses]
    );
    assert!(config.model_routes[1].native_apis.is_empty());
    assert!(
        Config::from_persisted(&PersistedConfig::default())
            .unwrap()
            .native_apis
            .is_empty()
    );
}

/// A primary with one fallback, both speaking chat natively.
fn chain_config(primary_url: &str, fallback: &MockServer) -> Value {
    json!({
        "upstream_base_url": primary_url,
        "native_apis": ["chat"],
        "fallback_upstreams": [{
            "name": "fallback",
            "upstream_base_url": format!("{}/v1", fallback.uri()),
            "native_apis": ["chat"]
        }]
    })
}

const CHAT_STREAM: &str =
    r#"{"model":"served-model","stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
const FALLBACK_REPLY: &str =
    "data: {\"choices\":[{\"delta\":{\"content\":\"from-fallback\"}}]}\n\ndata: [DONE]\n\n";
const ERROR_STREAM: &str = ": queued\n\ndata: {\"error\":{\"type\":\"server_error\",\"code\":\"capacity_exhausted\",\"message\":\"native request queue is full\"}}\n\n";

async fn fallback_upstream() -> MockServer {
    let fallback = upstream().await;
    mount(
        &fallback,
        "/v1/chat/completions",
        ResponseTemplate::new(200).set_body_raw(FALLBACK_REPLY, SSE),
    )
    .await;
    fallback
}

#[tokio::test]
async fn a_503_from_the_first_candidate_fails_over_to_the_second() {
    let primary = upstream().await;
    mount(
        &primary,
        "/v1/chat/completions",
        ResponseTemplate::new(503).set_body_string("native request queue is full"),
    )
    .await;
    let fallback = fallback_upstream().await;
    let app = serve(chain_config(&format!("{}/v1", primary.uri()), &fallback)).await;
    let response = post(&app, "/v1/chat/completions", CHAT_STREAM).await;
    assert_eq!(response.status, 200);
    assert_eq!(response.text(), FALLBACK_REPLY);
    assert_eq!(received(&primary, "/v1/chat/completions").await.len(), 1);
}

#[tokio::test]
async fn a_refused_connection_on_the_first_candidate_fails_over_to_the_second() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address: SocketAddr = listener.local_addr().unwrap();
    let primary = MockServer::builder().listener(listener).start().await;
    mount_models(&primary).await;
    let fallback = fallback_upstream().await;
    let app = serve(chain_config(&format!("http://{address}/v1"), &fallback)).await;
    drop(primary);
    tokio::time::timeout(Duration::from_secs(5), async {
        while tokio::net::TcpStream::connect(address).await.is_ok() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("the stopped server keeps accepting connections");

    let response = post(&app, "/v1/chat/completions", CHAT_STREAM).await;
    assert_eq!(response.status, 200);
    assert_eq!(response.text(), FALLBACK_REPLY);
}

#[tokio::test]
async fn a_stream_that_opens_with_an_error_event_fails_over_to_the_second_candidate() {
    let primary = upstream().await;
    mount(
        &primary,
        "/v1/chat/completions",
        ResponseTemplate::new(200).set_body_raw(ERROR_STREAM, SSE),
    )
    .await;
    let fallback = fallback_upstream().await;
    let app = serve(chain_config(&format!("{}/v1", primary.uri()), &fallback)).await;
    let response = post(&app, "/v1/chat/completions", CHAT_STREAM).await;
    assert_eq!(response.status, 200);
    assert_eq!(response.text(), FALLBACK_REPLY);
    assert_eq!(received(&primary, "/v1/chat/completions").await.len(), 1);
    assert_eq!(received(&fallback, "/v1/chat/completions").await.len(), 1);
}

#[tokio::test]
async fn a_single_candidate_whose_stream_opens_with_an_error_event_is_relayed_as_it_is() {
    let cases = [
        ("/v1/chat/completions", CHAT_STREAM, ERROR_STREAM),
        (
            "/v1/messages",
            r#"{"max_tokens":16,"model":"served-model","stream":true,"messages":[{"role":"user","content":"hi"}]}"#,
            "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"full\"}}\n\n",
        ),
        (
            "/v1/responses",
            r#"{"model":"served-model","stream":true,"input":"hi"}"#,
            "event: response.failed\ndata: {\"type\":\"response.failed\",\"response\":{\"error\":{\"code\":\"capacity_exhausted\",\"message\":\"full\"}}}\n\n",
        ),
    ];
    for (route, request, error_stream) in cases {
        let server = upstream().await;
        mount(
            &server,
            route,
            ResponseTemplate::new(200).set_body_raw(error_stream, SSE),
        )
        .await;
        let app = serve(native_config(&server)).await;
        let response = post(&app, route, request).await;
        assert_eq!(response.status, 200, "{route}");
        assert_eq!(response.text(), error_stream, "{route}");
        // Nothing is held against a standalone upstream for an error frame.
        assert_eq!(
            post(&app, route, request).await.text(),
            error_stream,
            "{route}"
        );
    }
}

#[tokio::test]
async fn a_load_balance_group_retries_a_sibling_and_relays_the_last_failure_when_all_fail() {
    let a = upstream().await;
    let b = upstream().await;
    let group = json!({"upstreams": [
        {"name": "a", "load_balance_group": "replicas", "native_apis": ["chat"],
            "upstream_base_url": format!("{}/v1", a.uri())},
        {"name": "b", "load_balance_group": "replicas", "native_apis": ["chat"],
            "upstream_base_url": format!("{}/v1", b.uri())}
    ]});
    mount(
        &a,
        "/v1/chat/completions",
        ResponseTemplate::new(503).set_body_string("a is full"),
    )
    .await;
    mount(
        &b,
        "/v1/chat/completions",
        ResponseTemplate::new(200).set_body_raw(FALLBACK_REPLY, SSE),
    )
    .await;
    let app = serve(group.clone()).await;
    for _ in 0..2 {
        let response = post(&app, "/v1/chat/completions", CHAT_STREAM).await;
        assert_eq!(response.status, 200);
        assert_eq!(response.text(), FALLBACK_REPLY);
    }

    b.reset().await;
    mount_models(&b).await;
    mount(
        &b,
        "/v1/chat/completions",
        ResponseTemplate::new(429).set_body_string("b is full"),
    )
    .await;
    let app = serve(group).await;
    let response = post(&app, "/v1/chat/completions", CHAT_STREAM).await;
    // `a` is reserved first and answers 503, then `b` answers 429: the last
    // member's response is the one relayed, and each member is tried once.
    assert_eq!(response.status, 429);
    assert_eq!(response.text(), "b is full");
    assert_eq!(received(&b, "/v1/chat/completions").await.len(), 1);
}

#[tokio::test]
async fn the_upstream_request_log_records_the_forwarded_body() {
    let server = upstream().await;
    mount(
        &server,
        "/v1/messages",
        ResponseTemplate::new(200).set_body_raw("{}", "application/json"),
    )
    .await;
    let log_path = std::env::temp_dir().join(format!(
        "llmconduit-native-request-log-{}-{}.jsonl",
        std::process::id(),
        server.address().port()
    ));
    let mut value = native_config(&server);
    value["upstream_request_log_path"] = json!(log_path.to_str().unwrap());
    let app = serve(value).await;
    post(
        &app,
        "/v1/messages",
        &CASES[1].client.replace("STREAM", "false"),
    )
    .await;
    let log = std::fs::read_to_string(&log_path).unwrap();
    let _ = std::fs::remove_file(&log_path);
    assert_eq!(
        log,
        format!("{}\n", CASES[1].forwarded.replace("STREAM", "false"))
    );
}

/// Read one request from `socket`. A POST is answered with the head of a
/// chunked event-stream response and `true`; any other request with a 404.
async fn accept_post(socket: &mut tokio::net::TcpStream) -> bool {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let mut request = Vec::new();
    let mut buffer = [0u8; 4096];
    let head_end = loop {
        match socket.read(&mut buffer).await {
            Ok(read) if read > 0 => request.extend_from_slice(&buffer[..read]),
            _ => return false,
        }
        if let Some(end) = request.windows(4).position(|window| window == b"\r\n\r\n") {
            break end + 4;
        }
    };
    let head = String::from_utf8_lossy(&request[..head_end]).to_ascii_lowercase();
    if !head.starts_with("post") {
        let _ = socket
            .write_all(b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\n\r\n")
            .await;
        return false;
    }
    let content_length: usize = head
        .lines()
        .find_map(|line| line.strip_prefix("content-length:"))
        .and_then(|value| value.trim().parse().ok())
        .unwrap_or(0);
    while request.len() < head_end + content_length {
        match socket.read(&mut buffer).await {
            Ok(read) if read > 0 => request.extend_from_slice(&buffer[..read]),
            _ => return false,
        }
    }
    socket
        .write_all(
            b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nx-request-id: req-7\r\n\
              transfer-encoding: chunked\r\n\r\n",
        )
        .await
        .is_ok()
}

async fn write_chunk(socket: &mut tokio::net::TcpStream, chunk: &str) -> bool {
    use tokio::io::AsyncWriteExt;
    let framed = format!("{:x}\r\n{chunk}\r\n", chunk.len());
    socket.write_all(framed.as_bytes()).await.is_ok() && socket.flush().await.is_ok()
}

/// A server that answers every POST with a chunked event stream whose chunks
/// are written `pause` apart, and every other request with 404.
async fn chunked_sse_server(chunks: Vec<String>, pause: Duration) -> SocketAddr {
    use tokio::io::AsyncWriteExt;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            let chunks = chunks.clone();
            tokio::spawn(async move {
                if !accept_post(&mut socket).await {
                    return;
                }
                for chunk in chunks {
                    if !write_chunk(&mut socket, &chunk).await {
                        return;
                    }
                    tokio::time::sleep(pause).await;
                }
                let _ = socket.write_all(b"0\r\n\r\n").await;
            });
        }
    });
    address
}

/// A server that answers every POST with response headers and `before`, and
/// sends `after` and the end of the stream only once `release` is notified.
async fn gated_sse_server(
    before: &'static str,
    after: &'static str,
) -> (SocketAddr, std::sync::Arc<tokio::sync::Notify>) {
    use tokio::io::AsyncWriteExt;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let release = std::sync::Arc::new(tokio::sync::Notify::new());
    let gate = release.clone();
    tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            let gate = gate.clone();
            tokio::spawn(async move {
                if !accept_post(&mut socket).await || !write_chunk(&mut socket, before).await {
                    return;
                }
                gate.notified().await;
                if write_chunk(&mut socket, after).await {
                    let _ = socket.write_all(b"0\r\n\r\n").await;
                }
            });
        }
    });
    (address, release)
}

const QUEUED_COMMENT: &str = ": queued\n\n";
const FIRST_EVENT: &str = "data: {\"choices\":[{\"delta\":{\"content\":\"late\"}}]}\n\n";

/// POST a streamed chat request and assert that the response headers and the
/// upstream's comment line reach the client while the upstream still holds
/// back its first event, and that the event follows once it is released.
async fn assert_relayed_before_the_first_event(app: Router, release: &tokio::sync::Notify) {
    let guard = Duration::from_secs(10);
    let response = tokio::time::timeout(
        guard,
        app.oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(CHAT_STREAM))
                .unwrap(),
        ),
    )
    .await
    .expect("response headers arrive before the first event")
    .unwrap();
    assert_eq!(response.status(), 200);
    assert_eq!(response.headers()["x-request-id"], "req-7");

    let mut body = response.into_body().into_data_stream();
    let mut received = Vec::new();
    while received.len() < QUEUED_COMMENT.len() {
        let chunk = tokio::time::timeout(guard, futures::StreamExt::next(&mut body))
            .await
            .expect("the comment line arrives before the first event")
            .expect("the stream is still open")
            .unwrap();
        received.extend_from_slice(&chunk);
    }
    assert_eq!(String::from_utf8(received).unwrap(), QUEUED_COMMENT);

    release.notify_one();
    let mut rest = Vec::new();
    while let Some(chunk) = tokio::time::timeout(guard, futures::StreamExt::next(&mut body))
        .await
        .expect("the stream ends after the first event")
    {
        rest.extend_from_slice(&chunk.unwrap());
    }
    assert_eq!(String::from_utf8(rest).unwrap(), FIRST_EVENT);
}

#[tokio::test]
async fn a_single_candidate_stream_is_relayed_before_its_first_event() {
    let (address, release) = gated_sse_server(QUEUED_COMMENT, FIRST_EVENT).await;
    let app = serve(json!({
        "upstream_base_url": format!("http://{address}/v1"),
        "native_apis": ["chat"]
    }))
    .await;
    assert_relayed_before_the_first_event(app, &release).await;
}

#[tokio::test]
async fn the_last_candidate_of_a_chain_is_relayed_before_its_first_event() {
    let primary = upstream().await;
    mount(
        &primary,
        "/v1/chat/completions",
        ResponseTemplate::new(503).set_body_string("primary is full"),
    )
    .await;
    let (address, release) = gated_sse_server(QUEUED_COMMENT, FIRST_EVENT).await;
    let app = serve(json!({
        "upstream_base_url": format!("{}/v1", primary.uri()),
        "native_apis": ["chat"],
        "fallback_upstreams": [{
            "name": "fallback",
            "upstream_base_url": format!("http://{address}/v1"),
            "native_apis": ["chat"]
        }]
    }))
    .await;
    assert_relayed_before_the_first_event(app, &release).await;
    assert_eq!(received(&primary, "/v1/chat/completions").await.len(), 1);
}

#[tokio::test]
async fn a_frame_over_the_cap_ends_the_relayed_stream() {
    let first = "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n";
    let oversized = format!("data: {}\n\n", "x".repeat(4096));

    // The oversized frame arrives after the first event was relayed: the
    // client keeps what it received and the stream ends there.
    let address = chunked_sse_server(
        vec![first.to_string(), oversized.clone(), first.to_string()],
        Duration::from_millis(100),
    )
    .await;
    let app = serve(json!({
        "upstream_base_url": format!("http://{address}/v1"),
        "native_apis": ["chat"],
        "max_sse_frame_bytes": 1024
    }))
    .await;
    let response = post(&app, "/v1/chat/completions", CHAT_STREAM).await;
    assert_eq!(response.status, 200);
    assert_eq!(response.text(), first);

    // The oversized frame arrives in the upstream's first chunk. While another
    // candidate is left, the held attempt fails and the next candidate serves.
    let primary = upstream().await;
    mount(
        &primary,
        "/v1/chat/completions",
        ResponseTemplate::new(200).set_body_raw(format!("{first}{oversized}"), SSE),
    )
    .await;
    let fallback = fallback_upstream().await;
    let mut value = chain_config(&format!("{}/v1", primary.uri()), &fallback);
    value["max_sse_frame_bytes"] = json!(1024);
    let response = post(&serve(value).await, "/v1/chat/completions", CHAT_STREAM).await;
    assert_eq!(response.status, 200);
    assert_eq!(response.text(), FALLBACK_REPLY);

    // From the only candidate the same chunk ends the stream before any byte
    // of it is relayed.
    let mut value = native_config(&primary);
    value["max_sse_frame_bytes"] = json!(1024);
    let response = post(&serve(value).await, "/v1/chat/completions", CHAT_STREAM).await;
    assert_eq!(response.status, 200);
    assert_eq!(response.text(), "");
}

#[tokio::test]
async fn a_stream_that_goes_silent_ends_after_the_request_timeout() {
    let first = "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n";
    let address = chunked_sse_server(
        vec![first.to_string(), first.to_string()],
        Duration::from_secs(30),
    )
    .await;
    let app = serve(json!({
        "upstream_base_url": format!("http://{address}/v1"),
        "native_apis": ["chat"],
        "request_timeout_secs": 1
    }))
    .await;
    let response = tokio::time::timeout(
        Duration::from_secs(10),
        post(&app, "/v1/chat/completions", CHAT_STREAM),
    )
    .await
    .expect("the relay ends when the upstream goes silent");
    assert_eq!(response.status, 200);
    assert_eq!(response.text(), first);
}

#[tokio::test]
async fn count_tokens_is_forwarded_to_an_upstream_that_speaks_messages() {
    let server = upstream().await;
    mount(
        &server,
        "/v1/messages/count_tokens",
        ResponseTemplate::new(200).set_body_raw("{\"input_tokens\": 42}", "application/json"),
    )
    .await;
    let app = serve(native_config(&server)).await;
    let request = r#"{"model":"alias","system":"Be brief.","messages":[{"role":"user","content":"hi"}],"temperature":1}"#;
    let response = post(&app, "/v1/messages/count_tokens", request).await;
    assert_eq!(response.status, 200);
    assert_eq!(response.text(), "{\"input_tokens\": 42}");
    let requests = received(&server, "/v1/messages/count_tokens").await;
    assert_eq!(
        body_text(&requests[0]),
        r#"{"model":"served-model","system":"PREFIX\n\nBe brief.","messages":[{"role":"user","content":"hi"}],"temperature":1}"#
    );
    assert_eq!(requests[0].headers["authorization"], "Bearer upstream-key");
    assert_eq!(requests[0].headers["anthropic-version"], "2023-06-01");
    assert!(!requests[0].headers.contains_key("x-api-key"));
}

/// Open a WebSocket to `/v1/responses` on a served `router`, send `payload` as
/// one masked frame with `opcode`, and return the text frames the server sends
/// before it closes.
async fn responses_ws_turn(router: Router, opcode: u8, payload: &[u8]) -> Vec<String> {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, router.into_make_service()).await;
    });
    let mut stream = tokio::net::TcpStream::connect(address).await.unwrap();
    stream
        .write_all(
            b"GET /v1/responses HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: Upgrade\r\n\
              Upgrade: websocket\r\nSec-WebSocket-Version: 13\r\n\
              Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n",
        )
        .await
        .unwrap();
    let mut head = Vec::new();
    while !head.ends_with(b"\r\n\r\n") {
        head.push(stream.read_u8().await.unwrap());
    }
    assert!(
        head.starts_with(b"HTTP/1.1 101"),
        "{}",
        String::from_utf8_lossy(&head)
    );

    let mask = [0x11u8, 0x22, 0x33, 0x44];
    let mut frame = vec![0x80 | opcode];
    match payload.len() {
        len if len < 126 => frame.push(0x80 | len as u8),
        len => {
            frame.push(0x80 | 126);
            frame.extend_from_slice(&(len as u16).to_be_bytes());
        }
    }
    frame.extend_from_slice(&mask);
    frame.extend(
        payload
            .iter()
            .enumerate()
            .map(|(i, byte)| byte ^ mask[i % 4]),
    );
    stream.write_all(&frame).await.unwrap();

    let mut frames = Vec::new();
    loop {
        let mut header = [0u8; 2];
        if stream.read_exact(&mut header).await.is_err() {
            break;
        }
        let len = match header[1] & 0x7f {
            126 => stream.read_u16().await.unwrap() as usize,
            127 => stream.read_u64().await.unwrap() as usize,
            len => len as usize,
        };
        let mut payload = vec![0u8; len];
        stream.read_exact(&mut payload).await.unwrap();
        match header[0] & 0x0f {
            0x1 => frames.push(String::from_utf8(payload).unwrap()),
            0x8 => break,
            _ => {}
        }
    }
    server.abort();
    frames
}

#[tokio::test]
async fn a_websocket_turn_is_forwarded_as_a_streamed_post_and_relayed_as_text_frames() {
    let request = r#"{"model":"alias","input":"hi","store":true}"#;
    let compressed = zstd::encode_all(request.as_bytes(), 0).unwrap();
    for (opcode, payload) in [(0x1u8, request.as_bytes()), (0x2u8, compressed.as_slice())] {
        let server = upstream().await;
        mount(
            &server,
            "/v1/responses",
            ResponseTemplate::new(200).set_body_raw(CASES[2].stream_reply, SSE),
        )
        .await;
        let app = serve(native_config(&server)).await;
        let frames = responses_ws_turn(app, opcode, payload).await;
        assert_eq!(
            frames,
            [
                r#"{"type":"response.created","sequence_number":0}"#,
                r#"{"type":"response.output_text.delta","delta":"Hello"}"#,
                r#"{"type":"response.completed","response":{"model":"upstream-name"}}"#,
            ],
            "opcode {opcode}"
        );
        let requests = received(&server, "/v1/responses").await;
        assert_eq!(requests.len(), 1);
        assert_eq!(
            body_text(&requests[0]),
            r#"{"model":"served-model","input":"hi","store":false,"stream":true,"instructions":"PREFIX"}"#
        );
        assert_eq!(requests[0].headers["authorization"], "Bearer upstream-key");
        assert!(received(&server, "/v1/chat/completions").await.is_empty());
    }
}

#[tokio::test]
async fn a_websocket_turn_reports_an_upstream_error_status_as_response_failed() {
    let server = upstream().await;
    mount(
        &server,
        "/v1/responses",
        ResponseTemplate::new(400).set_body_string("store is not supported"),
    )
    .await;
    let app = serve(native_config(&server)).await;
    let frames = responses_ws_turn(app, 0x1, br#"{"model":"alias","input":"hi"}"#).await;
    assert_eq!(frames.len(), 1);
    let frame: Value = serde_json::from_str(&frames[0]).unwrap();
    assert_eq!(frame["type"], "response.failed");
    let message = frame["response"]["error"]["message"].as_str().unwrap();
    assert!(
        message.contains("400") && message.contains("store is not supported"),
        "{message}"
    );
}

#[tokio::test]
async fn the_debug_ui_sees_a_native_streaming_request() {
    for case in &CASES {
        let server = upstream().await;
        mount(
            &server,
            case.route,
            ResponseTemplate::new(200).set_body_raw(case.stream_reply, SSE),
        )
        .await;
        let (app, gateway) = llmconduit::build_app_with_gateway_and_options(
            config(native_config(&server)),
            None,
            AppOptions {
                with_debug_ui: true,
            },
        )
        .await;
        let response = post(&app, case.route, &case.client.replace("STREAM", "true")).await;
        assert_eq!(response.text(), case.stream_reply, "{}", case.route);

        let snapshot = serde_json::to_value(gateway.debug_snapshot()).unwrap();
        let messages = snapshot["messages"].as_array().unwrap();
        let of_type = |kind: &str| -> Vec<&Value> {
            messages
                .iter()
                .filter(|message| message["type"] == kind)
                .collect()
        };
        let requests = of_type("request_upsert");
        assert_eq!(requests.len(), 1, "{}", case.route);
        let request = &requests[0]["request"];
        assert_eq!(request["model"], "alias", "{}", case.route);
        assert_eq!(request["status"], "completed", "{}", case.route);
        assert_eq!(
            request["stats"]["user_messages"],
            json!(if case.route == "/v1/responses" { 0 } else { 1 })
        );
        assert!(
            request["response_id"]
                .as_str()
                .unwrap()
                .starts_with("resp_")
        );

        let events = of_type("event_append");
        let event = |kind: &str| {
            events
                .iter()
                .find(|message| message["event"]["kind"] == kind)
                .unwrap_or_else(|| panic!("{}: no {kind} event", case.route))["event"]
                .clone()
        };
        let client_payload = event("request_payload")["payload_preview"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(client_payload.contains("\"alias\""), "{client_payload}");
        let forwarded = event("upstream_request")["payload_preview"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(forwarded.contains("\"served-model\""), "{forwarded}");
        assert!(forwarded.contains("PREFIX"), "{forwarded}");

        let output: String = of_type("segment_append")
            .iter()
            .filter(|message| message["segment"]["kind"] == "output")
            .map(|message| message["segment"]["text"].as_str().unwrap())
            .collect();
        assert_eq!(output, "Hello", "{}", case.route);
    }
}

#[tokio::test]
async fn the_debug_ui_sees_a_failed_native_request() {
    let server = upstream().await;
    mount(
        &server,
        "/v1/chat/completions",
        ResponseTemplate::new(200).set_body_raw(ERROR_STREAM, SSE),
    )
    .await;
    let (app, gateway) = llmconduit::build_app_with_gateway_and_options(
        config(native_config(&server)),
        None,
        AppOptions {
            with_debug_ui: true,
        },
    )
    .await;
    post(&app, "/v1/chat/completions", CHAT_STREAM).await;
    let snapshot = serde_json::to_value(gateway.debug_snapshot()).unwrap();
    let request = snapshot["messages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|message| message["type"] == "request_upsert")
        .unwrap()["request"]
        .clone();
    assert_eq!(request["status"], "failed");
    assert_eq!(request["error"], "native request queue is full");
}
