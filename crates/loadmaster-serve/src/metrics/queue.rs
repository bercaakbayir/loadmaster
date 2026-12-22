//! Requests that wait for a model, and the parallel slots in use.
//! Empty until the task that builds it fills in this file: the numbers go in [`Queue`],
//! the `/metrics` families in `render` and the `/loadmaster/status` object in `status`.

use serde_json::{Value, json};

use super::Source;

pub struct Queue {}

impl Queue {
    /// `names` are the models, in lockfile order.
    pub fn new(_names: &[String]) -> Self {
        Queue {}
    }
}

impl Source for Queue {
    fn render(&self, _out: &mut String) {}

    fn status(&self, _model: &str) -> Option<(&'static str, Value)> {
        Some(("queue", json!({})))
    }
}
