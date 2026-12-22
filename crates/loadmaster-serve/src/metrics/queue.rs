//! Requests that wait for a model (ADR 0026): how many wait now, and how long they waited.
//!
//! The supervisor reports each request as it enters and leaves the queue. A request that is
//! served at once still passes through, with a wait near zero.

use std::collections::BTreeMap;
use std::fmt::Write;
use std::sync::Mutex;
use std::time::Instant;

use serde_json::{Value, json};

use super::{Source, escape};

/// How a request left the queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// It got its model.
    Served,
    /// It waited the whole limit.
    TimedOut,
    /// Its client went away, or the model could not serve it at all.
    Left,
}

#[derive(Default)]
struct Counters {
    /// Sequence number -> when the request entered. The first entry is the oldest.
    waiting: BTreeMap<u64, Instant>,
    served: u64,
    wait_seconds_sum: f64,
    wait_seconds_max: f64,
    timeouts: u64,
}

impl Counters {
    fn oldest_wait_seconds(&self) -> f64 {
        self.waiting
            .values()
            .next()
            .map_or(0.0, |since| since.elapsed().as_secs_f64())
    }
}

pub struct Queue {
    by_model: Mutex<Vec<(String, Counters)>>,
}

impl Queue {
    /// `names` are the models, in lockfile order.
    pub fn new(names: &[String]) -> Self {
        Queue {
            by_model: Mutex::new(
                names
                    .iter()
                    .map(|n| (n.clone(), Counters::default()))
                    .collect(),
            ),
        }
    }

    fn with(&self, name: &str, f: impl FnOnce(&mut Counters)) {
        if let Some((_, c)) = self
            .by_model
            .lock()
            .unwrap()
            .iter_mut()
            .find(|(n, _)| n == name)
        {
            f(c);
        }
    }

    /// Request `seq` for model `name` joined the queue.
    pub fn enter(&self, name: &str, seq: u64) {
        self.with(name, |c| {
            c.waiting.insert(seq, Instant::now());
        });
    }

    /// Request `seq` left the queue. A second call for the same request does nothing.
    pub fn leave(&self, name: &str, seq: u64, outcome: Outcome) {
        self.with(name, |c| {
            let Some(since) = c.waiting.remove(&seq) else {
                return;
            };
            match outcome {
                Outcome::Served => {
                    let waited = since.elapsed().as_secs_f64();
                    c.served += 1;
                    c.wait_seconds_sum += waited;
                    c.wait_seconds_max = c.wait_seconds_max.max(waited);
                }
                Outcome::TimedOut => c.timeouts += 1,
                Outcome::Left => {}
            }
        });
    }
}

impl Source for Queue {
    fn render(&self, o: &mut String) {
        let models = self.by_model.lock().unwrap();
        let mut family =
            |name: &str, kind: &str, help: &str, value: &dyn Fn(&Counters) -> String| {
                writeln!(o, "# HELP {name} {help}").unwrap();
                writeln!(o, "# TYPE {name} {kind}").unwrap();
                for (m, c) in models.iter() {
                    writeln!(o, "{name}{{model=\"{}\"}} {}", escape(m), value(c)).unwrap();
                }
            };
        family(
            "loadmaster_queue_depth",
            "gauge",
            "Requests waiting for the model now.",
            &|c| c.waiting.len().to_string(),
        );
        family(
            "loadmaster_queue_oldest_wait_seconds",
            "gauge",
            "How long the oldest waiting request has waited, else 0.",
            &|c| format!("{:.3}", c.oldest_wait_seconds()),
        );
        family(
            "loadmaster_queue_wait_seconds_sum",
            "counter",
            "Total seconds that served requests waited for the model.",
            &|c| format!("{:.3}", c.wait_seconds_sum),
        );
        family(
            "loadmaster_queue_wait_seconds_count",
            "counter",
            "Requests that got the model (with _sum, mean wait).",
            &|c| c.served.to_string(),
        );
        family(
            "loadmaster_queue_timeouts_total",
            "counter",
            "Requests that waited the whole queue limit and got an error.",
            &|c| c.timeouts.to_string(),
        );
    }

    fn status(&self, model: &str) -> Option<(&'static str, Value)> {
        let models = self.by_model.lock().unwrap();
        let (_, c) = models.iter().find(|(n, _)| n == model)?;
        let ms = |seconds: f64| (seconds * 1000.0).round() as u64;
        let mean = if c.served == 0 {
            0.0
        } else {
            c.wait_seconds_sum / c.served as f64
        };
        Some((
            "queue",
            json!({
                "waiting": c.waiting.len(),
                "oldest_wait_ms": ms(c.oldest_wait_seconds()),
                "served": c.served,
                "wait_ms_mean": ms(mean),
                "wait_ms_max": ms(c.wait_seconds_max),
                "timeouts": c.timeouts,
            }),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_who_waits_and_how_each_request_left() {
        let q = Queue::new(&["a".to_owned(), "b".to_owned()]);
        q.enter("a", 1);
        q.enter("a", 2);
        q.enter("a", 3);
        q.enter("b", 4);
        q.leave("a", 1, Outcome::Served);
        q.leave("a", 1, Outcome::TimedOut); // already gone: not counted twice
        q.leave("a", 2, Outcome::TimedOut);
        q.leave("b", 4, Outcome::Left);
        let (_, a) = q.status("a").unwrap();
        assert_eq!(
            (&a["waiting"], &a["served"], &a["timeouts"]),
            (&json!(1), &json!(1), &json!(1))
        );
        let (_, b) = q.status("b").unwrap();
        assert_eq!(
            (&b["waiting"], &b["served"], &b["timeouts"]),
            (&json!(0), &json!(0), &json!(0))
        );

        let mut text = String::new();
        q.render(&mut text);
        for line in [
            "# TYPE loadmaster_queue_depth gauge",
            "loadmaster_queue_depth{model=\"a\"} 1",
            "loadmaster_queue_depth{model=\"b\"} 0",
            "loadmaster_queue_wait_seconds_count{model=\"a\"} 1",
            "loadmaster_queue_timeouts_total{model=\"a\"} 1",
            "loadmaster_queue_oldest_wait_seconds{model=\"b\"} 0.000",
        ] {
            assert!(text.contains(line), "missing `{line}` in:\n{text}");
        }
    }
}
