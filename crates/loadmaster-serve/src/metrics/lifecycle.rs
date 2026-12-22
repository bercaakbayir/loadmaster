//! The model lifecycle counters: loads, evictions, requests, load time and resident bytes.

use std::collections::VecDeque;
use std::fmt::Write;
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime};

use super::{Source, escape};

#[derive(Default, Clone)]
struct Counters {
    loads: u64,
    evictions: u64,
    requests: u64,
    load_seconds_sum: f64,
    resident_bytes: u64,
    /// Between a finished load and the unload after it.
    resident: bool,
}

/// A load, an unload or an eviction, with its time: what the history records (ADR 0021).
#[derive(Debug, Clone, PartialEq)]
pub struct Event {
    pub at: SystemTime,
    /// The same moment on the clock that never goes back, to measure time loaded.
    pub instant: Instant,
    pub model: String,
    pub kind: EventKind,
    /// For a load: how long it took, and the planned footprint.
    pub took: Option<Duration>,
    pub bytes: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventKind {
    Load,
    Unload,
    Evict,
}

/// Events wait here for the recorder. With no recorder, the oldest are dropped.
const MAX_EVENTS: usize = 4096;

pub struct Lifecycle {
    by_model: Mutex<Vec<(String, Counters)>>,
    events: Mutex<VecDeque<Event>>,
}

impl Lifecycle {
    pub fn new(names: &[String]) -> Self {
        Lifecycle {
            by_model: Mutex::new(
                names
                    .iter()
                    .map(|n| (n.clone(), Counters::default()))
                    .collect(),
            ),
            events: Mutex::new(VecDeque::new()),
        }
    }

    fn event(&self, model: &str, kind: EventKind, took: Option<Duration>, bytes: Option<u64>) {
        let mut events = self.events.lock().unwrap();
        if events.len() == MAX_EVENTS {
            events.pop_front();
        }
        events.push_back(Event {
            at: SystemTime::now(),
            instant: Instant::now(),
            model: model.to_owned(),
            kind,
            took,
            bytes,
        });
    }

    /// The events since the last call, oldest first.
    pub fn take_events(&self) -> Vec<Event> {
        self.events.lock().unwrap().drain(..).collect()
    }

    /// The planned footprint of `name` while it is resident, else 0.
    pub fn resident_bytes(&self, name: &str) -> u64 {
        self.by_model
            .lock()
            .unwrap()
            .iter()
            .find(|(n, _)| n == name)
            .map_or(0, |(_, c)| c.resident_bytes)
    }

    /// Gives whether `name` is a model.
    fn with(&self, name: &str, f: impl FnOnce(&mut Counters)) -> bool {
        match self
            .by_model
            .lock()
            .unwrap()
            .iter_mut()
            .find(|(n, _)| n == name)
        {
            Some((_, c)) => {
                f(c);
                true
            }
            None => false,
        }
    }

    pub fn request(&self, name: &str) {
        self.with(name, |c| c.requests += 1);
    }

    pub fn loaded(&self, name: &str, took: Duration, bytes: u64) {
        if self.with(name, |c| {
            c.loads += 1;
            c.load_seconds_sum += took.as_secs_f64();
            c.resident_bytes = bytes;
            c.resident = true;
        }) {
            self.event(name, EventKind::Load, Some(took), Some(bytes));
        }
    }

    pub fn unloaded(&self, name: &str) {
        // A load that failed is stopped too: only a model that was loaded has an unload.
        let mut was_resident = false;
        self.with(name, |c| {
            was_resident = std::mem::take(&mut c.resident);
            c.resident_bytes = 0;
        });
        if was_resident {
            self.event(name, EventKind::Unload, None, None);
        }
    }

    pub fn eviction(&self, name: &str) {
        if self.with(name, |c| c.evictions += 1) {
            self.event(name, EventKind::Evict, None, None);
        }
    }

    /// Whether `name` is loaded now.
    pub fn resident(&self, name: &str) -> bool {
        self.by_model
            .lock()
            .unwrap()
            .iter()
            .any(|(n, c)| n == name && c.resident)
    }
}

impl Source for Lifecycle {
    fn render(&self, o: &mut String) {
        let models = self.by_model.lock().unwrap().clone();
        let mut family =
            |name: &str, kind: &str, help: &str, value: &dyn Fn(&Counters) -> String| {
                writeln!(o, "# HELP {name} {help}").unwrap();
                writeln!(o, "# TYPE {name} {kind}").unwrap();
                for (m, c) in &models {
                    writeln!(o, "{name}{{model=\"{}\"}} {}", escape(m), value(c)).unwrap();
                }
            };
        family(
            "loadmaster_model_loads_total",
            "counter",
            "Times the model finished loading.",
            &|c| c.loads.to_string(),
        );
        family(
            "loadmaster_model_evictions_total",
            "counter",
            "Times the model was unloaded to make room.",
            &|c| c.evictions.to_string(),
        );
        family(
            "loadmaster_model_requests_total",
            "counter",
            "Requests routed to the model.",
            &|c| c.requests.to_string(),
        );
        family(
            "loadmaster_model_load_seconds_sum",
            "counter",
            "Total seconds spent loading the model.",
            &|c| format!("{:.3}", c.load_seconds_sum),
        );
        family(
            "loadmaster_model_load_seconds_count",
            "counter",
            "Number of completed loads (with _sum, mean load time).",
            &|c| c.loads.to_string(),
        );
        family(
            "loadmaster_model_resident_bytes",
            "gauge",
            "Planned footprint of the model while resident, else 0.",
            &|c| c.resident_bytes.to_string(),
        );
    }
}
