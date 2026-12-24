//! Stage 1, before a load: refuse a request that cannot be served, and name its model.
//!
//! The body must be JSON with a `model` that `models.lock` knows. Then the prompt must fit
//! the context that model is loaded with (ADR 0028): a prompt that is too long goes to a
//! larger-context entry of the same model, or is refused with the numbers. This happens
//! before a load, so a request that cannot be served never makes the server swap models.

use axum::body::Bytes;
use axum::http::StatusCode;
use axum::response::Response;
use serde_json::Value;

use super::{App, Request, error};
use crate::context::Verdict;
use crate::events::Event;

/// The request to serve, or the response that refuses it.
// The refusal is a whole response, made once for a refused request: no need to box it.
#[allow(clippy::result_large_err)]
pub(super) fn run(app: &App, body: &Bytes) -> Result<Request, Response> {
    let json: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(_) if body.is_empty() => {
            return Err(error(
                StatusCode::BAD_REQUEST,
                "request has no JSON body naming a `model`",
                "missing_model",
            ));
        }
        Err(e) => {
            return Err(error(
                StatusCode::BAD_REQUEST,
                format!("body is not JSON: {e}"),
                "invalid_json",
            ));
        }
    };
    let Some(requested) = json.get("model").and_then(Value::as_str).map(str::to_owned) else {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "request has no `model` field",
            "missing_model",
        ));
    };
    let Some(model) = app.routes.by_name.get(&requested).cloned() else {
        app.sup.emit(|| Event::UnknownModel {
            requested: requested.clone(),
        });
        return Err(error(
            StatusCode::NOT_FOUND,
            format!("no model or alias `{requested}` in models.lock"),
            "model_not_found",
        ));
    };
    let model = match app.sup.context_table().map(|t| t.decide(&model, &json)) {
        None | Some(Verdict::Fits) => model,
        Some(Verdict::Route { to }) => {
            tracing::info!("prompt too long for {model}: sending the request to {to}");
            app.sup.emit(|| Event::Rerouted {
                model,
                to: to.clone(),
            });
            to
        }
        Some(Verdict::TooLong(e)) => {
            app.sup.emit(|| Event::TooLong {
                model,
                prompt_tokens: e.prompt.tokens,
                ctx: e.ctx,
            });
            // OpenAI's status and code for a prompt over the context window.
            return Err(error(
                StatusCode::BAD_REQUEST,
                e.to_string(),
                "context_length_exceeded",
            ));
        }
    };
    Ok(Request {
        model,
        json,
        project: String::new(),
    })
}
