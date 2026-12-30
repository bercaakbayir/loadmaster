//! `/metrics` in the Prometheus text exposition format, and the per-model sections of
//! `/loadmaster/status`.
//!
//! Both are built from metric sources, in the order of [`Metrics::sources`]. Each source
//! has its own file and keeps its own numbers. A feature that measures something fills in
//! its source file and edits nothing else: [`lifecycle`] holds the load and eviction
//! counters, [`traffic`] the live speed, [`resources`] the measured memory, CPU and GPU, [`queue`] the
//! request queue, and [`clients`] the requests per project.

pub mod clients;
pub mod lifecycle;
pub mod queue;
pub mod resources;
pub mod traffic;

use std::time::Duration;

use serde_json::Value;

/// One group of numbers about the models.
pub trait Source: Send + Sync {
    /// Append this source's metric families to the `/metrics` text: for each family a
    /// `# HELP` line, a `# TYPE` line, then one sample per model. Nothing, if it has none.
    fn render(&self, out: &mut String);

    /// This source's object in one model's `/loadmaster/status` entry, with the key it
    /// goes under. `None` for a source with no status section.
    fn status(&self, _model: &str) -> Option<(&'static str, Value)> {
        None
    }
}

pub struct Metrics {
    pub lifecycle: lifecycle::Lifecycle,
    pub traffic: traffic::Traffic,
    pub resources: resources::Resources,
    pub queue: queue::Queue,
    pub clients: clients::Clients,
}

impl Metrics {
    pub fn new(names: &[String]) -> Self {
        Metrics {
            lifecycle: lifecycle::Lifecycle::new(names),
            traffic: traffic::Traffic::new(names),
            resources: resources::Resources::new(names),
            queue: queue::Queue::new(names),
            clients: clients::Clients::default(),
        }
    }

    /// Every source, in the order of the output.
    fn sources(&self) -> [&dyn Source; 5] {
        [
            &self.lifecycle,
            &self.traffic,
            &self.resources,
            &self.queue,
            &self.clients,
        ]
    }

    pub fn request(&self, name: &str) {
        self.lifecycle.request(name);
    }

    pub fn loaded(&self, name: &str, took: Duration, bytes: u64) {
        self.lifecycle.loaded(name, took, bytes);
    }

    pub fn unloaded(&self, name: &str) {
        self.lifecycle.unloaded(name);
    }

    pub fn eviction(&self, name: &str) {
        self.lifecycle.eviction(name);
    }

    /// The `/metrics` text.
    pub fn render(&self) -> String {
        let mut out = String::new();
        for source in self.sources() {
            source.render(&mut out);
        }
        out
    }

    /// The sections that the sources add to one model's `/loadmaster/status` entry.
    pub fn status(&self, model: &str) -> serde_json::Map<String, Value> {
        self.sources()
            .into_iter()
            .filter_map(|s| s.status(model))
            .map(|(key, value)| (key.to_owned(), value))
            .collect()
    }
}

/// A label value, escaped for the text exposition format.
pub(crate) fn escape(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn after_some_events() -> Metrics {
        let m = Metrics::new(&["alpha".to_owned(), "we\"ird\\name".to_owned()]);
        m.request("alpha");
        m.request("alpha");
        m.request("nope");
        m.loaded("alpha", Duration::from_millis(1250), 10 << 30);
        m.loaded("we\"ird\\name", Duration::from_millis(500), 1 << 30);
        m.eviction("we\"ird\\name");
        m.unloaded("we\"ird\\name");
        m
    }

    /// `lifecycle.expected.txt` is what `/metrics` printed for these events before the
    /// split into sources (loadmaster 0.3.0). The other sources add their families after
    /// it and change nothing in it.
    #[test]
    fn metrics_text_starts_with_the_0_3_0_text_byte_for_byte() {
        let text = after_some_events().render();
        let expected = include_str!("lifecycle.expected.txt");
        assert!(text.starts_with(expected), "{text}");
        // Every family after it is announced, and no family is there twice.
        let mut families: Vec<&str> = text
            .lines()
            .filter_map(|l| l.strip_prefix("# TYPE "))
            .map(|l| l.split(' ').next().unwrap())
            .collect();
        let n = families.len();
        families.sort_unstable();
        families.dedup();
        assert_eq!(families.len(), n);
    }

    #[test]
    fn each_model_has_a_section_per_source() {
        let sections = after_some_events().status("alpha");
        let keys: Vec<&str> = sections.keys().map(String::as_str).collect();
        assert_eq!(keys, ["projects", "queue", "resources", "traffic"]);
        for key in &keys[1..] {
            assert!(sections[*key].is_object(), "{key}");
        }
    }
}
