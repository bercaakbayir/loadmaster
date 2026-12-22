//! Requests that wait for a model, and the parallel slots in use. Empty until the task that builds it fills in
//! [`render`].

use super::Context;

pub(super) fn render(_cx: &Context) -> String {
    String::new()
}
