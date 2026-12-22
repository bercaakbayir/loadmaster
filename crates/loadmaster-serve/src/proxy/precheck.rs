//! Stage 1, before a load: refuse a request that cannot be served, and name its model.
//!
//! Today: the body must be JSON with a `model` that `models.lock` knows. A check that must
//! happen before a model is loaded (for example, does the prompt fit the context?) goes
//! here, after the model is known.

use axum::body::Bytes;
use axum::http::StatusCode;
use axum::response::Response;
use serde_json::Value;

use super::{App, Request, error};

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
        return Err(error(
            StatusCode::NOT_FOUND,
            format!("no model or alias `{requested}` in models.lock"),
            "model_not_found",
        ));
    };
    Ok(Request { model, json })
}
