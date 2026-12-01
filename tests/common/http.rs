//! Request helpers for driving the router in process.

use axum::Router;
use axum::body::Body;
use axum::http::Request;
use axum::response::Response;
use llmconduit::engine::Gateway;
use serde_json::Value;
use std::sync::Arc;
use tower::ServiceExt;

fn json_post(uri: &str, body: &Value) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_string(body).expect("serialize")))
        .expect("request")
}

/// POST `body` as JSON to a router built over `gateway` and return the
/// response with its body unread.
pub async fn post_json(gateway: &Arc<Gateway>, uri: &str, body: &Value) -> Response {
    llmconduit::build_app_from_gateway(Arc::clone(gateway))
        .oneshot(json_post(uri, body))
        .await
        .expect("response")
}

/// Read a response body to the end as UTF-8.
pub async fn body_text(response: Response) -> String {
    let bytes = axum::body::to_bytes(response.into_body(), 4 * 1024 * 1024)
        .await
        .expect("body");
    String::from_utf8(bytes.to_vec()).expect("utf8")
}

/// POST `body` as JSON to `app` and return the status with the body text.
pub async fn post_json_text(app: &Router, uri: &str, body: Value) -> (u16, String) {
    let response = app
        .clone()
        .oneshot(json_post(uri, &body))
        .await
        .expect("response");
    let status = response.status().as_u16();
    (status, body_text(response).await)
}
