//! Stage 2, before the wait for a model: which project sent the request (ADR 0037).
//!
//! It does nothing yet. The task that counts requests per project reads the label from the
//! headers here and keeps it in the [`Request`], for the stages after this one.

use axum::http::HeaderMap;

use super::Request;

/// Look at who sent the request. It never refuses one and changes nothing in the answer.
pub(super) fn run(_req: &mut Request, _headers: &HeaderMap) {}
