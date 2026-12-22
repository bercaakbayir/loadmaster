//! Live traffic per model: requests in flight, tokens per second, time to the first token.
//! Empty until the task that builds it fills in this file: the numbers go in [`Traffic`],
//! the `/metrics` families in `render` and the `/loadmaster/status` object in `status`.

use serde_json::{Value, json};

use super::Source;

pub struct Traffic {}

impl Traffic {
    /// `names` are the models, in lockfile order.
    pub fn new(_names: &[String]) -> Self {
        Traffic {}
    }
}

impl Source for Traffic {
    fn render(&self, _out: &mut String) {}

    fn status(&self, _model: &str) -> Option<(&'static str, Value)> {
        Some(("traffic", json!({})))
    }
}
