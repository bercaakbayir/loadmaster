//! Stage 3: wait for the model, and take a lease on it.
//!
//! The supervisor's queue does the waiting (ADR 0026): the request takes its turn in arrival
//! order while the model loads, while its parallel slots are in use, or while other models
//! finish their requests to make room. A request that waits the whole limit is refused with
//! a 503 that says what it waited for, and a `Retry-After` header.

use axum::response::Response;

use super::{App, Request, sup_error};
use crate::supervisor::Lease;

/// A lease on the ready model, or the response that says why there is none.
// The refusal is a whole response, made once for a refused request: no need to box it.
#[allow(clippy::result_large_err)]
pub(super) async fn run(app: &App, req: &Request) -> Result<Lease, Response> {
    app.sup.acquire(&req.model).await.map_err(sup_error)
}
