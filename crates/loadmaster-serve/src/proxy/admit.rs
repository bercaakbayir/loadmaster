//! Stage 2: wait for the model, and take a lease on it.
//!
//! Today: ask the supervisor, which loads the model if needed (and evicts others for the
//! room) and waits at most the load timeout. A queue, or a limit on parallel requests,
//! goes here.

use axum::response::Response;

use super::{App, Request, sup_error};
use crate::supervisor::Lease;

/// A lease on the ready model, or the response that says why there is none.
// The refusal is a whole response, made once for a refused request: no need to box it.
#[allow(clippy::result_large_err)]
pub(super) async fn run(app: &App, req: &Request) -> Result<Lease, Response> {
    app.sup.acquire(&req.model).await.map_err(sup_error)
}
