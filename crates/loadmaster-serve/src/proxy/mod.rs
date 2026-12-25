//! The single-port OpenAI-compatible proxy, plus admin and metrics endpoints.
//!
//! A request to a model goes through [`forward`], which runs four named stages in order.
//! Each stage has its own file, and a feature that acts at that point fills in that file:
//!
//! 1. [`precheck`], before a load: is the request valid, and for which model is it?
//! 2. [`client`]: which project sent it?
//! 3. [`admit`]: wait for the model, and take a lease on it.
//! 4. [`observe`]: wraps the response stream on its way back to the client.

mod admit;
mod client;
mod observe;
mod precheck;

use std::collections::HashMap;
use std::sync::Arc;

use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use serde_json::{Value, json};
use tokio::sync::Notify;

use crate::metrics::traffic::Finished;
use crate::queue::RETRY_AFTER_S;
use crate::supervisor::{Error, RESPONSE_GRACE, Supervisor};

/// Requests carry images as base64; allow large bodies.
const MAX_BODY: usize = 64 << 20;
/// Hop-by-hop headers are not forwarded (RFC 9110 §7.6.1), nor is the length we may change.
const HOP: &[&str] = &[
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
];

#[derive(Clone)]
pub struct Routes {
    /// Name or alias -> model name.
    pub by_name: HashMap<String, String>,
    /// Model names in lockfile order, for `/v1/models`.
    pub listed: Vec<String>,
}

#[derive(Clone)]
struct App {
    sup: Arc<Supervisor>,
    routes: Arc<Routes>,
    http: reqwest::Client,
    shutdown: Arc<Notify>,
}

/// A request that passed [`precheck`]: what the stages after it work on.
struct Request {
    /// The lockfile name of the model the request is for.
    model: String,
    /// The parsed body. Its `model` is still the name or alias the client sent.
    json: Value,
    /// Who sent it, from the [`client`] stage.
    project: String,
}

/// One model's entry in `/loadmaster/status`: the supervisor's state, then one object per
/// metric source that has a status section (`traffic`, `resources`, `queue`, `projects`).
#[derive(serde::Serialize)]
struct ModelStatus {
    #[serde(flatten)]
    model: crate::supervisor::Status,
    #[serde(flatten)]
    sections: serde_json::Map<String, Value>,
    /// How memory is shared out. The answer is a list of models, so this repeats in each.
    memory: crate::memory::Memory,
}

pub fn router(sup: Arc<Supervisor>, routes: Routes, shutdown: Arc<Notify>) -> Router {
    let app = App {
        sup,
        routes: Arc::new(routes),
        http: reqwest::Client::builder().build().expect("default client"),
        shutdown,
    };
    Router::new()
        .route("/health", get(|| async { "ok" }))
        .route("/v1/models", get(models))
        .route("/metrics", get(metrics))
        .route("/loadmaster/status", get(status))
        .route("/loadmaster/events", get(events))
        .route("/loadmaster/swap/{name}", post(swap))
        .route("/loadmaster/unload/{name}", post(unload))
        .route("/loadmaster/shutdown", post(shutdown_now))
        .fallback(forward)
        .layer(axum::extract::DefaultBodyLimit::max(MAX_BODY))
        .with_state(app)
}

fn error(status: StatusCode, message: impl Into<String>, code: &str) -> Response {
    let body =
        json!({ "error": { "message": message.into(), "type": "loadmaster_error", "code": code } });
    (status, axum::Json(body)).into_response()
}

fn sup_error(e: Error) -> Response {
    match &e {
        Error::Unknown(_) => error(StatusCode::NOT_FOUND, e.to_string(), "model_not_found"),
        Error::Timeout { loading, .. } => {
            let code = if *loading {
                "model_loading"
            } else {
                "queue_timeout"
            };
            let mut r = error(StatusCode::SERVICE_UNAVAILABLE, e.to_string(), code);
            r.headers_mut()
                .insert(header::RETRY_AFTER, HeaderValue::from(RETRY_AFTER_S));
            r
        }
        Error::Closed => error(
            StatusCode::SERVICE_UNAVAILABLE,
            e.to_string(),
            "shutting_down",
        ),
        Error::CannotFit { .. } => error(
            StatusCode::SERVICE_UNAVAILABLE,
            e.to_string(),
            "insufficient_memory",
        ),
        Error::Failed { .. } => error(StatusCode::BAD_GATEWAY, e.to_string(), "model_failed"),
    }
}

async fn models(State(app): State<App>) -> Response {
    let status: HashMap<String, _> = app
        .sup
        .status()
        .into_iter()
        .map(|s| (s.name.clone(), s))
        .collect();
    let data: Vec<Value> = app
        .routes
        .listed
        .iter()
        .map(|n| {
            json!({
                "id": n,
                "object": "model",
                "owned_by": "loadmaster",
                "status": status.get(n).map(|s| s.state),
            })
        })
        .collect();
    axum::Json(json!({ "object": "list", "data": data })).into_response()
}

async fn metrics(State(app): State<App>) -> Response {
    (
        [(header::CONTENT_TYPE, "text/plain; version=0.0.4")],
        app.sup.metrics.render(),
    )
        .into_response()
}

async fn status(State(app): State<App>) -> Response {
    let memory = app.sup.memory();
    let models: Vec<ModelStatus> = app
        .sup
        .status()
        .into_iter()
        .map(|model| ModelStatus {
            sections: app.sup.metrics.status(&model.name),
            memory: memory.clone(),
            model,
        })
        .collect();
    axum::Json(models).into_response()
}

#[derive(serde::Deserialize)]
struct EventsQuery {
    /// Only events after this number.
    #[serde(default)]
    after: u64,
    /// Go on with new events until the server ends.
    #[serde(default)]
    follow: bool,
}

/// What the server did: one JSON object per line and event, oldest first (ADR 0034).
async fn events(State(app): State<App>, Query(q): Query<EventsQuery>) -> Response {
    let follow = app.sup.log.follow();
    let stream = futures_util::stream::unfold(
        (app.sup, follow, q.after, true),
        move |(sup, mut follow, mut after, first)| async move {
            loop {
                // Read before the events: what comes later wakes the next wait.
                let ended = follow.borrow_and_update().1;
                let new = sup.log.after(after);
                if let Some(last) = new.last() {
                    after = last.seq;
                    let mut lines = Vec::new();
                    for e in &new {
                        serde_json::to_writer(&mut lines, e).expect("an event is plain JSON");
                        lines.push(b'\n');
                    }
                    let lines = Ok::<_, std::convert::Infallible>(Bytes::from(lines));
                    return Some((lines, (sup, follow, after, false)));
                }
                if !q.follow || ended {
                    return None;
                }
                if first {
                    // The headers go out now, and not with the first event.
                    return Some((Ok(Bytes::from_static(b"\n")), (sup, follow, after, false)));
                }
                follow.changed().await.ok()?;
            }
        },
    );
    (
        [(header::CONTENT_TYPE, "application/x-ndjson")],
        Body::from_stream(stream),
    )
        .into_response()
}

async fn swap(State(app): State<App>, Path(name): Path<String>) -> Response {
    let Some(target) = app.routes.by_name.get(&name) else {
        return sup_error(Error::Unknown(name));
    };
    match app.sup.swap(target).await {
        Ok(()) => axum::Json(json!({ "ready": target })).into_response(),
        Err(e) => sup_error(e),
    }
}

async fn unload(State(app): State<App>, Path(name): Path<String>) -> Response {
    let Some(target) = app.routes.by_name.get(&name) else {
        return sup_error(Error::Unknown(name));
    };
    match app.sup.unload(target).await {
        Ok(()) => axum::Json(json!({ "unloaded": target })).into_response(),
        Err(e) => sup_error(e),
    }
}

async fn shutdown_now(State(app): State<App>) -> Response {
    let in_flight = app.sup.in_flight();
    app.shutdown.notify_one();
    axum::Json(json!({
        "shutting_down": true,
        "in_flight": in_flight,
        "grace_s": RESPONSE_GRACE.as_secs(),
    }))
    .into_response()
}

/// Route by the JSON body's `model`, load if needed, and stream the backend's response
/// back unchanged.
async fn forward(
    State(app): State<App>,
    method: Method,
    uri: Uri,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let mut req = match precheck::run(&app, &body) {
        Ok(r) => r,
        Err(refused) => return refused,
    };
    client::run(&app, &mut req, &headers);
    let lease = match admit::run(&app, &req).await {
        Ok(l) => l,
        Err(refused) => {
            let nothing = Finished::default();
            app.sup
                .metrics
                .clients
                .finish(&req.model, &req.project, &nothing, true);
            return refused;
        }
    };
    // Backends see the lockfile name (vLLM only answers to its served name).
    req.json["model"] = Value::String(req.model.clone());
    let body = serde_json::to_vec(&req.json).expect("re-serialising parsed JSON");

    let path = uri.path_and_query().map_or("/", |p| p.as_str());
    let url = format!("http://127.0.0.1:{}{path}", lease.port);
    let mut backend = app.http.request(method, &url).body(body);
    for (k, v) in &headers {
        if !HOP.contains(&k.as_str()) {
            backend = backend.header(k, v);
        }
    }
    let mut watch = observe::start(&app, &req);
    let answer = tokio::select! {
        r = backend.send() => r,
        _ = app.sup.until_cut() => {
            watch.cut();
            return sup_error(Error::Closed);
        }
    };
    let resp = match answer {
        Ok(r) => r,
        Err(e) => {
            return error(
                StatusCode::BAD_GATEWAY,
                format!("backend unreachable: {e}"),
                "backend_error",
            );
        }
    };
    watch.answered(resp.status().as_u16());
    let mut out = Response::builder().status(resp.status().as_u16());
    for (k, v) in resp.headers() {
        if !HOP.contains(&k.as_str()) {
            out = out.header(k, v);
        }
    }
    let stream = observe::wrap(watch, lease, resp.bytes_stream(), app.sup.until_cut());
    out.body(Body::from_stream(stream)).unwrap_or_else(|e| {
        error(
            StatusCode::BAD_GATEWAY,
            format!("bad backend response: {e}"),
            "backend_error",
        )
    })
}
