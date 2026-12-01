//! What the `/debug` page is told and served: the request summary, attempt
//! and outcome events the hub reports for both request paths, the upstreams
//! report, and the page's static assets.

use axum::Router;
use axum::body::Body;
use http::Request;
use llmconduit::AppOptions;
use llmconduit::config::{Config, PersistedConfig};
use llmconduit::engine::Gateway;
use pretty_assertions::assert_eq;
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::Duration;
use tower::ServiceExt;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const SSE: &str = "text/event-stream";
const CLIENT: &str = "claude-cli/2.1.0 (external, cli)";

fn sse(events: &[Value]) -> String {
    let mut body: String = events
        .iter()
        .map(|event| format!("data: {event}\n\n"))
        .collect();
    body.push_str("data: [DONE]\n\n");
    body
}

/// A chat stream with reasoning, an answer, a finish reason and usage that
/// reports cached and reasoning tokens.
fn chat_stream(finish_reason: &str) -> String {
    sse(&[
        json!({"id": "c1", "choices": [{"index": 0, "delta": {"reasoning_content": "hm"}, "finish_reason": null}]}),
        json!({"id": "c1", "choices": [{"index": 0, "delta": {"content": "Hello"}, "finish_reason": null}]}),
        json!({"id": "c1", "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]}),
        json!({"id": "c1", "choices": [], "usage": {
            "prompt_tokens": 20, "completion_tokens": 9, "total_tokens": 29,
            "prompt_tokens_details": {"cached_tokens": 5},
            "completion_tokens_details": {"reasoning_tokens": 3}
        }}),
    ])
}

async fn mount_models(server: &MockServer, entries: Value) {
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(json!({"object": "list", "data": entries})),
        )
        .mount(server)
        .await;
}

/// An upstream that lists `served-model`.
async fn upstream() -> MockServer {
    let server = MockServer::start().await;
    mount_models(&server, json!([{"id": "served-model", "object": "model"}])).await;
    server
}

async fn mount(server: &MockServer, route: &str, response: ResponseTemplate) {
    Mock::given(method("POST"))
        .and(path(route))
        .respond_with(response)
        .mount(server)
        .await;
}

fn stream_reply(body: String) -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_raw(body, SSE)
}

fn base(server: &MockServer) -> String {
    format!("{}/v1", server.uri())
}

async fn serve(value: Value) -> (Router, Arc<Gateway>) {
    let persisted: PersistedConfig = serde_json::from_value(value).expect("config parses");
    let config = Config::from_persisted(&persisted).expect("config resolves");
    llmconduit::build_app_with_gateway_and_options(
        config,
        None,
        AppOptions {
            with_debug_ui: true,
        },
    )
    .await
}

/// POST `body` to `route` and read the whole response.
async fn post(app: &Router, route: &str, body: &Value) -> (u16, String) {
    post_raw(app, route, body.to_string()).await
}

async fn post_raw(app: &Router, route: &str, body: String) -> (u16, String) {
    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(route)
                .header("content-type", "application/json")
                .header("user-agent", CLIENT)
                .body(Body::from(body))
                .expect("request"),
        )
        .await
        .expect("response");
    let status = response.status().as_u16();
    let bytes = axum::body::to_bytes(response.into_body(), 4 * 1024 * 1024)
        .await
        .expect("response body");
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

async fn get(app: &Router, uri: &str) -> axum::response::Response {
    app.clone()
        .oneshot(
            Request::builder()
                .uri(uri)
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("response")
}

/// What the hub retains, once no request is running any more: the engine
/// reports its terminal status from a task of its own.
struct Recorded {
    messages: Vec<Value>,
}

impl Recorded {
    async fn settled(gateway: &Gateway) -> Self {
        for _ in 0..500 {
            let snapshot = serde_json::to_value(gateway.debug_snapshot()).expect("snapshot");
            let recorded = Recorded {
                messages: snapshot["messages"].as_array().cloned().unwrap_or_default(),
            };
            let requests = recorded.of_type("request_upsert");
            if !requests.is_empty()
                && requests
                    .iter()
                    .all(|message| message["request"]["status"] != "running")
            {
                return recorded;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("the request did not reach a terminal status");
    }

    fn of_type(&self, kind: &str) -> Vec<&Value> {
        self.messages
            .iter()
            .filter(|message| message["type"] == kind)
            .collect()
    }

    /// The summary of the only retained request.
    fn request(&self) -> &Value {
        let requests = self.of_type("request_upsert");
        assert_eq!(requests.len(), 1, "one request is retained");
        &requests[0]["request"]
    }

    fn events(&self, kind: &str) -> Vec<&Value> {
        self.of_type("event_append")
            .into_iter()
            .map(|message| &message["event"])
            .filter(|event| event["kind"] == kind)
            .collect()
    }

    /// `(kind, upstream, round, attempt, status, failure, will_retry)` of
    /// every attempt event in order.
    fn attempts(&self) -> Vec<Value> {
        self.of_type("event_append")
            .into_iter()
            .map(|message| &message["event"])
            .filter(|event| event.get("attempt").is_some())
            .map(|event| {
                let attempt = &event["attempt"];
                json!([
                    event["kind"],
                    attempt["upstream"],
                    attempt["round"],
                    attempt["attempt"],
                    attempt.get("status").cloned().unwrap_or(Value::Null),
                    attempt.get("failure").cloned().unwrap_or(Value::Null),
                    attempt.get("will_retry").cloned().unwrap_or(json!(false)),
                ])
            })
            .collect()
    }

    fn segments(&self) -> Vec<&Value> {
        self.of_type("segment_append")
            .into_iter()
            .map(|message| &message["segment"])
            .collect()
    }

    fn usage(&self) -> Value {
        let mut usage = self
            .of_type("usage")
            .last()
            .copied()
            .cloned()
            .expect("usage was reported");
        let fields = usage.as_object_mut().expect("usage object");
        fields.remove("type");
        fields.remove("response_id");
        usage
    }
}

fn payload(event: &Value) -> Value {
    serde_json::from_str(event["payload_preview"].as_str().expect("payload body"))
        .expect("payload is JSON")
}

#[tokio::test]
async fn an_engine_request_reports_origin_target_timing_usage_and_the_clients_own_body() {
    let server = upstream().await;
    mount(
        &server,
        "/v1/chat/completions",
        stream_reply(chat_stream("stop")),
    )
    .await;
    let (app, gateway) = serve(json!({
        "upstream_base_url": base(&server),
        "upstream_api_key": "upstream-key",
        "model_profiles": {"alias": {"upstream_model": "served-model"}}
    }))
    .await;
    let body = json!({
        "model": "alias", "max_tokens": 64, "stream": true,
        "thinking": {"type": "enabled", "budget_tokens": 32},
        "messages": [{"role": "user", "content": "hi"}]
    });
    let (status, _) = post(&app, "/v1/messages", &body).await;
    assert_eq!(status, 200);

    let recorded = Recorded::settled(&gateway).await;
    let request = recorded.request();
    assert_eq!(
        request["origin"],
        json!({"protocol": "messages", "path": "engine", "client": CLIENT, "stream": true})
    );
    assert_eq!(request["model"], "alias", "the model the client named");
    assert_eq!(request["preview"], "hi");
    assert_eq!(
        request["upstream"],
        json!({"name": "primary", "base_url": base(&server), "model": "served-model"})
    );
    assert_eq!(request["upstream_requests"], 1);
    assert_eq!(request["status"], "completed");
    assert_eq!(request["http_status"], 200);
    assert_eq!(request["finish_reason"], "stop");
    let started = request["started_at_ms"].as_u64().expect("start time");
    let first_token = request["first_token_at_ms"].as_u64().expect("first token");
    let completed = request["completed_at_ms"]
        .as_u64()
        .expect("completion time");
    assert!(started <= first_token && first_token <= completed);
    assert_eq!(
        recorded.usage(),
        json!({"prompt": 20, "completion": 9, "total": 29, "cached": 5, "reasoning": 3})
    );

    // The request payload is the Messages body as sent, not its converted form.
    let client_payload = payload(recorded.events("request_payload")[0]);
    assert_eq!(client_payload, body);
    let upstream_request = recorded.events("upstream_request")[0];
    assert_eq!(payload(upstream_request)["model"], "served-model");
    assert_eq!(
        upstream_request["attempt"],
        json!({
            "upstream": "primary", "base_url": base(&server), "model": "served-model",
            "round": 1, "attempt": 1
        })
    );
    assert_eq!(
        recorded.attempts(),
        [
            json!(["upstream_request", "primary", 1, 1, null, null, false]),
            json!(["upstream_response", "primary", 1, 1, 200, null, false]),
        ]
    );
    let outcome = &recorded.events("upstream_response")[0]["attempt"];
    assert!(outcome["elapsed_ms"].is_u64());
    assert!(
        !serde_json::to_string(&recorded.messages)
            .expect("snapshot")
            .contains("upstream-key"),
        "the upstream key is not reported"
    );
}

/// One native request per protocol against an upstream whose stream names a
/// tool, reports usage and gives a finish reason.
#[tokio::test]
async fn native_requests_report_usage_finish_reason_and_named_tool_calls() {
    struct Case {
        route: &'static str,
        protocol: &'static str,
        request: Value,
        stream: String,
        finish_reason: &'static str,
        usage: Value,
    }
    let cases = [
        Case {
            route: "/v1/chat/completions",
            protocol: "chat",
            request: json!({"model": "served-model", "stream": true,
                "messages": [{"role": "user", "content": "read it"}]}),
            stream: sse(&[
                json!({"choices": [{"index": 0, "delta": {"content": "On it."}}]}),
                json!({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_1",
                    "type": "function", "function": {"name": "read_file", "arguments": "{\"path\""}}]}}]}),
                json!({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0,
                    "function": {"arguments": ":\"a.rs\"}"}}]}}]}),
                json!({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}),
                json!({"choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 6, "total_tokens": 17,
                    "prompt_tokens_details": {"cached_tokens": 4},
                    "completion_tokens_details": {"reasoning_tokens": 2}}}),
            ]),
            finish_reason: "tool_calls",
            usage: json!({"prompt": 11, "completion": 6, "total": 17, "cached": 4, "reasoning": 2}),
        },
        Case {
            route: "/v1/messages",
            protocol: "messages",
            request: json!({"model": "served-model", "stream": true, "max_tokens": 64,
                "messages": [{"role": "user", "content": "read it"}]}),
            stream: [
                ("message_start", json!({"type": "message_start", "message": {"usage":
                    {"input_tokens": 7, "cache_read_input_tokens": 4, "output_tokens": 0}}})),
                ("content_block_start", json!({"type": "content_block_start", "index": 0,
                    "content_block": {"type": "text", "text": ""}})),
                ("content_block_delta", json!({"type": "content_block_delta", "index": 0,
                    "delta": {"type": "text_delta", "text": "On it."}})),
                ("content_block_start", json!({"type": "content_block_start", "index": 1,
                    "content_block": {"type": "tool_use", "id": "call_1", "name": "read_file", "input": {}}})),
                ("content_block_delta", json!({"type": "content_block_delta", "index": 1,
                    "delta": {"type": "input_json_delta", "partial_json": "{\"path\":\"a.rs\"}"}})),
                ("message_delta", json!({"type": "message_delta", "delta": {"stop_reason": "tool_use"},
                    "usage": {"output_tokens": 6}})),
                ("message_stop", json!({"type": "message_stop"})),
            ]
            .iter()
            .map(|(event, data)| format!("event: {event}\ndata: {data}\n\n"))
            .collect(),
            finish_reason: "tool_use",
            usage: json!({"prompt": 11, "completion": 6, "total": 17, "cached": 4, "reasoning": 0}),
        },
        Case {
            route: "/v1/responses",
            protocol: "responses",
            request: json!({"model": "served-model", "stream": true, "input": "read it"}),
            stream: [
                json!({"type": "response.output_text.delta", "delta": "On it."}),
                json!({"type": "response.output_item.added", "item": {"type": "function_call",
                    "id": "fc_1", "call_id": "call_1", "name": "read_file", "arguments": ""}}),
                json!({"type": "response.function_call_arguments.delta", "item_id": "fc_1",
                    "delta": "{\"path\":\"a.rs\"}"}),
                json!({"type": "response.completed", "response": {"status": "completed", "usage": {
                    "input_tokens": 11, "output_tokens": 6, "total_tokens": 17,
                    "input_tokens_details": {"cached_tokens": 4},
                    "output_tokens_details": {"reasoning_tokens": 2}}}}),
            ]
            .iter()
            .map(|data| format!("event: {}\ndata: {data}\n\n", data["type"].as_str().unwrap()))
            .collect(),
            finish_reason: "completed",
            usage: json!({"prompt": 11, "completion": 6, "total": 17, "cached": 4, "reasoning": 2}),
        },
    ];
    for case in cases {
        let server = upstream().await;
        mount(&server, case.route, stream_reply(case.stream)).await;
        let (app, gateway) = serve(json!({
            "upstream_base_url": base(&server),
            "native_apis": ["chat", "messages", "responses"]
        }))
        .await;
        let (status, _) = post(&app, case.route, &case.request).await;
        assert_eq!(status, 200, "{}", case.route);

        let recorded = Recorded::settled(&gateway).await;
        let request = recorded.request();
        assert_eq!(
            request["origin"],
            json!({"protocol": case.protocol, "path": "native", "client": CLIENT, "stream": true}),
            "{}",
            case.route
        );
        assert_eq!(request["status"], "completed", "{}", case.route);
        assert_eq!(request["preview"], "read it", "{}", case.route);
        assert_eq!(request["http_status"], 200, "{}", case.route);
        assert_eq!(
            request["finish_reason"], case.finish_reason,
            "{}",
            case.route
        );
        assert_eq!(
            request["upstream"]["model"], "served-model",
            "{}",
            case.route
        );
        assert!(request["first_token_at_ms"].is_u64(), "{}", case.route);
        assert_eq!(recorded.usage(), case.usage, "{}", case.route);

        let segments = recorded.segments();
        let tool_calls: Vec<_> = segments
            .iter()
            .filter(|segment| segment["kind"] == "tool_call")
            .collect();
        assert_eq!(tool_calls.len(), 1, "{}: one run per tool call", case.route);
        assert_eq!(tool_calls[0]["call_id"], "call_1", "{}", case.route);
        assert_eq!(tool_calls[0]["name"], "read_file", "{}", case.route);
        assert_eq!(
            tool_calls[0]["text"], "{\"path\":\"a.rs\"}",
            "{}",
            case.route
        );
        let output: String = segments
            .iter()
            .filter(|segment| segment["kind"] == "output")
            .map(|segment| segment["text"].as_str().unwrap())
            .collect();
        assert_eq!(output, "On it.", "{}", case.route);
        assert_eq!(
            recorded.attempts(),
            [
                json!(["upstream_request", "primary", 1, 1, null, null, false]),
                json!(["upstream_response", "primary", 1, 1, 200, null, false]),
            ],
            "{}",
            case.route
        );
    }
}

#[tokio::test]
async fn a_fallback_chain_reports_each_attempt_and_the_failover_on_both_paths() {
    for native in [false, true] {
        let failing = upstream().await;
        mount(
            &failing,
            "/v1/chat/completions",
            ResponseTemplate::new(503).set_body_string("model is loading"),
        )
        .await;
        let serving = upstream().await;
        mount(
            &serving,
            "/v1/chat/completions",
            stream_reply(chat_stream("stop")),
        )
        .await;
        let native_apis = if native { json!(["chat"]) } else { json!([]) };
        let (app, gateway) = serve(json!({
            "upstream_base_url": base(&failing),
            "native_apis": native_apis,
            "fallback_upstreams": [{
                "name": "spare", "upstream_base_url": base(&serving), "native_apis": native_apis
            }]
        }))
        .await;
        let (status, _) = post(
            &app,
            "/v1/chat/completions",
            &json!({"model": "served-model", "stream": true,
                "messages": [{"role": "user", "content": "hi"}]}),
        )
        .await;
        assert_eq!(status, 200, "native={native}");

        let recorded = Recorded::settled(&gateway).await;
        assert_eq!(
            recorded.attempts(),
            [
                json!(["upstream_request", "primary", 1, 1, null, null, false]),
                json!(["upstream_response", "primary", 1, 1, 503, "status", true]),
                json!(["upstream_request", "spare", 1, 2, null, null, false]),
                json!(["upstream_response", "spare", 1, 2, 200, null, false]),
            ],
            "native={native}"
        );
        let request = recorded.request();
        assert_eq!(
            request["origin"]["path"],
            if native { "native" } else { "engine" }
        );
        assert_eq!(request["status"], "completed", "native={native}");
        assert_eq!(request["upstream"]["name"], "spare", "native={native}");
        assert_eq!(request["upstream"]["base_url"], base(&serving));
        assert_eq!(request["upstream_requests"], 2, "native={native}");
        let failed = recorded.events("upstream_response")[0];
        assert!(
            failed["attempt"]["message"]
                .as_str()
                .is_some_and(|message| message.contains("503")),
            "native={native}: {failed}"
        );
    }
}

/// In a load-balance group a sibling takes over a 503 but not a 400, and the
/// outcome of the failed attempt says which.
#[tokio::test]
async fn a_load_balance_group_reports_whether_a_sibling_is_tried() {
    for (status, will_retry) in [(503, true), (400, false)] {
        let failing = upstream().await;
        mount(
            &failing,
            "/v1/chat/completions",
            ResponseTemplate::new(status).set_body_string("no"),
        )
        .await;
        let serving = upstream().await;
        mount(
            &serving,
            "/v1/chat/completions",
            stream_reply(chat_stream("stop")),
        )
        .await;
        let (app, gateway) = serve(json!({
            "upstreams": [
                {"name": "a", "upstream_base_url": base(&failing), "load_balance_group": "pool"},
                {"name": "b", "upstream_base_url": base(&serving), "load_balance_group": "pool"}
            ]
        }))
        .await;
        post(
            &app,
            "/v1/chat/completions",
            &json!({"model": "served-model", "stream": true,
                "messages": [{"role": "user", "content": "hi"}]}),
        )
        .await;
        let recorded = Recorded::settled(&gateway).await;
        let attempts = recorded.attempts();
        assert_eq!(
            attempts[..2],
            [
                json!(["upstream_request", "a", 1, 1, null, null, false]),
                json!(["upstream_response", "a", 1, 1, status, "status", will_retry]),
            ],
            "status {status}"
        );
        let request = recorded.request();
        if will_retry {
            assert_eq!(
                attempts[2..],
                [
                    json!(["upstream_request", "b", 1, 2, null, null, false]),
                    json!(["upstream_response", "b", 1, 2, 200, null, false]),
                ]
            );
            assert_eq!(request["status"], "completed");
        } else {
            assert_eq!(attempts.len(), 2, "no sibling is tried after a 400");
            assert_eq!(request["status"], "failed");
            assert_eq!(request["upstream"]["name"], "a");
        }
    }
}

#[tokio::test]
async fn a_request_refused_before_dispatch_is_reported_as_failed() {
    let server = upstream().await;
    let (app, gateway) = serve(json!({"upstream_base_url": base(&server)})).await;

    // More stop sequences than the engine accepts: a 400 before any turn.
    let body = json!({
        "model": "served-model", "stream": true, "stop": ["a", "b", "c", "d", "e"],
        "messages": [{"role": "user", "content": "hi"}]
    });
    let (status, _) = post(&app, "/v1/chat/completions", &body).await;
    assert_eq!(status, 400);
    let recorded = Recorded::settled(&gateway).await;
    let request = recorded.request();
    assert_eq!(request["status"], "failed");
    assert_eq!(request["http_status"], 400);
    assert_eq!(request["model"], "served-model");
    assert_eq!(
        request["origin"],
        json!({"protocol": "chat", "path": "engine", "client": CLIENT, "stream": true})
    );
    assert!(
        request["error"]
            .as_str()
            .is_some_and(|error| error.contains("stop")),
        "{request}"
    );
    assert_eq!(payload(recorded.events("request_payload")[0]), body);
    assert!(recorded.events("upstream_request").is_empty());
    assert!(request.get("upstream").is_none());
}

#[tokio::test]
async fn a_body_the_extractor_rejects_is_reported_with_its_text() {
    let server = upstream().await;
    let (app, gateway) = serve(json!({"upstream_base_url": base(&server)})).await;
    let (status, reply) = post_raw(&app, "/v1/messages", "{\"model\": ".to_string()).await;
    assert!((400..500).contains(&status), "{status}");
    assert!(!reply.is_empty(), "the rejection keeps its body");

    let recorded = Recorded::settled(&gateway).await;
    let request = recorded.request();
    assert_eq!(request["status"], "failed");
    assert_eq!(request["http_status"], status);
    assert_eq!(request["origin"]["protocol"], "messages");
    assert_eq!(request["error"], reply);
    assert_eq!(
        payload(recorded.events("request_payload")[0]),
        json!("{\"model\": "),
        "a body that is not JSON is shown as text"
    );
}

#[tokio::test]
async fn an_output_cut_at_the_token_limit_is_incomplete_on_both_paths() {
    for native in [false, true] {
        let server = upstream().await;
        mount(
            &server,
            "/v1/chat/completions",
            stream_reply(chat_stream("length")),
        )
        .await;
        let (app, gateway) = serve(json!({
            "upstream_base_url": base(&server),
            "native_apis": if native { json!(["chat"]) } else { json!([]) }
        }))
        .await;
        post(
            &app,
            "/v1/chat/completions",
            &json!({"model": "served-model", "stream": true, "max_tokens": 1,
                "messages": [{"role": "user", "content": "hi"}]}),
        )
        .await;
        let recorded = Recorded::settled(&gateway).await;
        let request = recorded.request();
        assert_eq!(request["status"], "incomplete", "native={native}");
        assert_eq!(request["finish_reason"], "length", "native={native}");
        assert!(request["error"].is_null(), "native={native}");
        let status = recorded.of_type("request_status");
        assert_eq!(status[0]["status"], "incomplete", "native={native}");
    }
}

#[tokio::test]
async fn a_legacy_completion_is_reported_with_its_protocol_and_response() {
    let server = upstream().await;
    let reply = json!({
        "id": "cmpl-1", "object": "text_completion",
        "choices": [{"index": 0, "text": " world", "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}
    });
    mount(
        &server,
        "/v1/completions",
        ResponseTemplate::new(200).set_body_json(&reply),
    )
    .await;
    let (app, gateway) = serve(json!({"upstream_base_url": base(&server)})).await;
    let body = json!({"model": "served-model", "prompt": "hello"});
    let (status, _) = post(&app, "/v1/completions", &body).await;
    assert_eq!(status, 200);

    let recorded = Recorded::settled(&gateway).await;
    let request = recorded.request();
    assert_eq!(
        request["origin"],
        json!({"protocol": "completions", "path": "native", "client": CLIENT, "stream": false})
    );
    assert_eq!(request["status"], "completed");
    assert_eq!(request["finish_reason"], "stop");
    assert_eq!(request["preview"], "hello");
    assert_eq!(request["upstream"]["name"], "primary");
    assert_eq!(payload(recorded.events("request_payload")[0]), body);
    assert_eq!(payload(recorded.events("upstream_request")[0]), body);
    assert_eq!(payload(recorded.events("final_response")[0]), reply);
    assert_eq!(
        recorded.usage(),
        json!({"prompt": 2, "completion": 1, "total": 3, "cached": 0, "reasoning": 0})
    );
}

#[tokio::test]
async fn nothing_is_recorded_and_no_debug_route_exists_without_the_debug_ui() {
    let server = upstream().await;
    mount(
        &server,
        "/v1/chat/completions",
        stream_reply(chat_stream("stop")),
    )
    .await;
    let persisted: PersistedConfig =
        serde_json::from_value(json!({"upstream_base_url": base(&server)})).expect("config");
    let (app, gateway) =
        llmconduit::build_app_with_gateway(Config::from_persisted(&persisted).expect("config"))
            .await;
    let (status, _) = post(
        &app,
        "/v1/chat/completions",
        &json!({"model": "served-model", "stream": true,
            "messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;
    assert_eq!(status, 200);
    assert!(gateway.debug_snapshot().messages.is_empty());
    for uri in [
        "/debug",
        "/debug/app.js",
        "/debug/core.js",
        "/debug/upstreams",
    ] {
        assert_eq!(get(&app, uri).await.status().as_u16(), 404, "{uri}");
    }
}

#[tokio::test]
async fn the_snapshot_opens_with_protocol_version_4() {
    let server = upstream().await;
    let (_app, gateway) = serve(json!({"upstream_base_url": base(&server)})).await;
    let snapshot = serde_json::to_value(gateway.debug_snapshot()).expect("snapshot");
    assert_eq!(snapshot["messages"][0]["type"], "hello");
    assert_eq!(snapshot["messages"][0]["protocol_version"], 4);
}

async fn upstreams_report(app: &Router) -> (Value, String) {
    let response = get(app, "/debug/upstreams").await;
    assert_eq!(response.status().as_u16(), 200);
    let headers = response.headers();
    assert_eq!(
        headers
            .get(http::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok()),
        Some("application/json")
    );
    assert_eq!(
        headers
            .get(http::header::CACHE_CONTROL)
            .and_then(|value| value.to_str().ok()),
        Some("no-store")
    );
    assert!(headers.contains_key(http::header::CONTENT_SECURITY_POLICY));
    let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .expect("report body");
    let text = String::from_utf8(bytes.to_vec()).expect("utf8");
    (serde_json::from_str(&text).expect("report is JSON"), text)
}

#[tokio::test]
async fn the_upstreams_report_describes_routing_health_and_models_without_keys() {
    let first = MockServer::start().await;
    mount_models(
        &first,
        json!([
            {"id": "big-model", "object": "model", "max_model_len": 131072},
            {"id": "plain-model", "object": "model"}
        ]),
    )
    .await;
    let spare = upstream().await;
    let routed = upstream().await;
    // Nothing listens here, so the startup probe finds the endpoint unreachable.
    let dead = "http://127.0.0.1:1/v1";
    let (app, _gateway) = serve(json!({
        "upstream_probe_interval_secs": 7,
        "connect_timeout_secs": 2,
        "upstreams": [
            {
                "name": "first", "upstream_base_url": base(&first),
                "upstream_api_key": "first-secret-key",
                "native_apis": ["chat", "messages"], "load_balance_group": "pool",
                "fallback_upstreams": [{
                    "name": "spare", "upstream_base_url": base(&spare),
                    "upstream_api_key": "spare-secret-key", "upstream_model": "served-model"
                }]
            },
            {"name": "down", "upstream_base_url": dead, "load_balance_group": "pool"}
        ],
        "model_routes": {
            "claude-*": {"url": base(&routed), "model": "served-model", "api_key": "route-secret-key",
                "native_apis": ["messages"]}
        }
    }))
    .await;

    let (report, text) = upstreams_report(&app).await;
    assert!(
        !text.contains("secret-key"),
        "no API key is reported: {text}"
    );
    assert!(report["generated_at_ms"].as_u64().is_some_and(|at| at > 0));
    assert_eq!(report["probe_interval_secs"], 7);
    assert_eq!(report["strict_routing"], false);
    assert_eq!(report["discovery"], false);
    let upstreams = report["upstreams"].as_array().expect("upstreams");
    let names: Vec<_> = upstreams
        .iter()
        .map(|upstream| upstream["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["first", "spare", "down", "route-claude-*"]);
    let [first_up, spare_up, down_up, route_up] = [0, 1, 2, 3].map(|index| &upstreams[index]);

    assert_eq!(first_up["base_url"], base(&first));
    assert_eq!(first_up["role"], "primary");
    assert_eq!(first_up["discovered"], false);
    assert_eq!(first_up["native_apis"], json!(["chat", "messages"]));
    assert_eq!(first_up["load_balance_group"], "pool");
    assert_eq!(first_up["fallbacks"], json!(["spare"]));
    assert_eq!(first_up["fallback_of"], Value::Null);
    assert_eq!(first_up["reachable"], true);
    assert_eq!(first_up["unreachable_for_ms"], Value::Null);
    assert!(first_up["last_probe_age_ms"].is_u64());
    assert_eq!(first_up["last_error"], Value::Null);
    assert_eq!(first_up["backing_off"], false);
    assert_eq!(first_up["outstanding"], 0);
    assert_eq!(first_up["in_catalog"], true);
    assert_eq!(
        first_up["models"],
        json!([
            {"id": "big-model", "context_limit": 131072},
            {"id": "plain-model", "context_limit": null}
        ])
    );

    assert_eq!(spare_up["role"], "fallback");
    assert_eq!(spare_up["fallback_of"], "first");
    assert_eq!(spare_up["upstream_model"], "served-model");
    assert_eq!(spare_up["load_balance_group"], Value::Null);
    assert_eq!(spare_up["outstanding"], Value::Null);
    assert_eq!(spare_up["in_catalog"], false);
    assert_eq!(spare_up["reachable"], true);

    assert_eq!(down_up["base_url"], dead);
    assert_eq!(down_up["reachable"], false);
    assert!(down_up["unreachable_for_ms"].is_u64());
    assert!(
        down_up["last_error"]
            .as_str()
            .is_some_and(|error| !error.is_empty())
    );
    assert_eq!(down_up["models"], json!([]));
    assert_eq!(down_up["load_balance_group"], "pool");

    assert_eq!(route_up["role"], "route");
    assert_eq!(route_up["routes"], json!(["claude-*"]));
    assert_eq!(route_up["upstream_model"], "served-model");
    assert_eq!(route_up["native_apis"], json!(["messages"]));
    assert_eq!(route_up["in_catalog"], false);
    assert_eq!(route_up["base_url"], base(&routed));
}

#[tokio::test]
async fn the_upstreams_report_covers_a_single_upstream_and_its_top_level_fallbacks() {
    let server = upstream().await;
    let (app, _gateway) = serve(json!({"upstream_base_url": base(&server)})).await;
    let (report, _) = upstreams_report(&app).await;
    let upstreams = report["upstreams"].as_array().expect("upstreams");
    assert_eq!(upstreams.len(), 1);
    assert_eq!(upstreams[0]["name"], "primary");
    assert_eq!(upstreams[0]["role"], "primary");
    assert_eq!(upstreams[0]["outstanding"], Value::Null);
    assert_eq!(
        upstreams[0]["models"],
        json!([{"id": "served-model", "context_limit": null}])
    );

    let spare = upstream().await;
    let (app, _gateway) = serve(json!({
        "upstream_base_url": base(&server),
        "fallback_upstreams": [{"name": "spare", "upstream_base_url": base(&spare)}]
    }))
    .await;
    let (report, _) = upstreams_report(&app).await;
    let upstreams = report["upstreams"].as_array().expect("upstreams");
    assert_eq!(
        upstreams
            .iter()
            .map(|upstream| (
                upstream["name"].as_str().unwrap(),
                upstream["role"].as_str().unwrap()
            ))
            .collect::<Vec<_>>(),
        [("primary", "primary"), ("spare", "fallback")]
    );
    assert_eq!(upstreams[0]["fallbacks"], json!(["spare"]));
    assert_eq!(upstreams[1]["fallback_of"], "primary");
}

#[tokio::test]
async fn the_page_and_its_assets_are_served_without_inline_code() {
    let server = upstream().await;
    let (app, _gateway) = serve(json!({"upstream_base_url": base(&server)})).await;

    let assets = [
        ("/debug", "text/html; charset=utf-8"),
        ("/debug/app.js", "text/javascript; charset=utf-8"),
        ("/debug/ui.js", "text/javascript; charset=utf-8"),
        ("/debug/core.js", "text/javascript; charset=utf-8"),
        ("/debug/app.css", "text/css; charset=utf-8"),
    ];
    let mut bodies = Vec::new();
    for (uri, content_type) in assets {
        let response = get(&app, uri).await;
        assert_eq!(response.status().as_u16(), 200, "{uri}");
        let headers = response.headers();
        assert_eq!(
            headers
                .get(http::header::CONTENT_TYPE)
                .and_then(|value| value.to_str().ok()),
            Some(content_type),
            "{uri}"
        );
        let csp = headers
            .get(http::header::CONTENT_SECURITY_POLICY)
            .and_then(|value| value.to_str().ok())
            .expect("a CSP");
        assert!(csp.contains("script-src 'self';"), "{uri}: {csp}");
        assert!(csp.contains("style-src 'self';"), "{uri}: {csp}");
        assert!(!csp.contains("unsafe-inline"), "{uri}: {csp}");
        assert!(!csp.contains("unsafe-eval"), "{uri}: {csp}");
        assert_eq!(
            headers
                .get(http::header::CACHE_CONTROL)
                .and_then(|value| value.to_str().ok()),
            Some("no-store"),
            "{uri}"
        );
        let bytes = axum::body::to_bytes(response.into_body(), 8 * 1024 * 1024)
            .await
            .expect("asset body");
        assert!(!bytes.is_empty(), "{uri}");
        bodies.push(String::from_utf8(bytes.to_vec()).expect("utf8"));
    }

    // The shell loads its stylesheet and entry module from the gateway and
    // carries neither inline script nor inline style.
    let html = &bodies[0];
    assert!(html.contains("href=\"/debug/app.css\""), "{html}");
    assert!(html.contains("src=\"/debug/app.js\""), "{html}");
    assert!(!html.contains("<style"), "{html}");
    assert!(!html.contains(" style=\""), "{html}");
    assert!(
        !html.contains("http://") && !html.contains("https://"),
        "{html}"
    );
    // The modules import each other by relative paths under `/debug/`.
    assert!(bodies[1].contains("from \"./core.js\""));
    assert!(bodies[1].contains("from \"./ui.js\""));
    assert!(bodies[2].contains("from \"./core.js\""));
    assert!(!bodies[3].contains("import "), "core.js imports nothing");
    // Nothing the page loads names an outside origin to fetch from.
    for (body, (uri, _)) in bodies.iter().zip(assets) {
        for needle in ["@import", "url(http", "//fonts.", "//cdn."] {
            assert!(!body.contains(needle), "{uri} contains {needle}");
        }
    }

    for uri in [
        "/debug/missing.js",
        "/debug/index.html",
        "/debug/..%2Fmain.rs",
    ] {
        let response = get(&app, uri).await;
        assert_eq!(response.status().as_u16(), 404, "{uri}");
        assert!(
            response
                .headers()
                .contains_key(http::header::CONTENT_SECURITY_POLICY),
            "{uri}"
        );
    }
}

/// The preview is the last thing a person typed: a user turn that only
/// returns tool results is passed over, and whitespace is collapsed.
#[tokio::test]
async fn the_preview_is_the_last_user_text_on_both_paths() {
    let long = format!("  first line\n\n\tsecond   line {}", "x".repeat(600));
    let messages = json!([
        {"role": "user", "content": long},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "call_1", "name": "read_file", "input": {"path": "a.rs"}}
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "call_1", "content": "fn main() {}"}
        ]}
    ]);
    for native in [false, true] {
        let server = upstream().await;
        mount(
            &server,
            "/v1/chat/completions",
            stream_reply(chat_stream("stop")),
        )
        .await;
        mount(
            &server,
            "/v1/messages",
            stream_reply("event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n".to_string()),
        )
        .await;
        let (app, gateway) = serve(json!({
            "upstream_base_url": base(&server),
            "native_apis": if native { json!(["messages"]) } else { json!([]) }
        }))
        .await;
        let (status, _) = post(
            &app,
            "/v1/messages",
            &json!({"model": "served-model", "max_tokens": 16, "stream": true, "messages": messages}),
        )
        .await;
        assert_eq!(status, 200, "native={native}");
        let recorded = Recorded::settled(&gateway).await;
        let preview = recorded.request()["preview"]
            .as_str()
            .expect("preview")
            .to_string();
        assert!(
            preview.starts_with("first line second line xxx"),
            "native={native}: {preview}"
        );
        assert_eq!(preview.chars().count(), 240, "native={native}");
    }
}
