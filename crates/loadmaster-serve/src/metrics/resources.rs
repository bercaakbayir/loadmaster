//! What each model's process uses now: GPU memory, RAM and CPU.
//! Empty until the task that builds it fills in this file: the numbers go in [`Resources`],
//! the `/metrics` families in `render` and the `/loadmaster/status` object in `status`.

use serde_json::{Value, json};

use super::Source;

pub struct Resources {}

impl Resources {
    /// `names` are the models, in lockfile order.
    pub fn new(_names: &[String]) -> Self {
        Resources {}
    }
}

impl Source for Resources {
    fn render(&self, _out: &mut String) {}

    fn status(&self, _model: &str) -> Option<(&'static str, Value)> {
        Some(("resources", json!({})))
    }
}
