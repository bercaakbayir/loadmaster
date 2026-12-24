//! Live traffic per model: requests in flight, generation speed in tokens per second and
//! time to the first token (ADR 0019).
//!
//! The proxy's observe stage feeds this: [`Traffic::begin`] when a request goes to the
//! backend, [`Traffic::generated`] for each streamed chunk with generated text, and
//! [`Traffic::finish`] when the response ends. Only counts and times are kept, never text.

use std::collections::VecDeque;
use std::fmt::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{Source, escape};

/// The live speed of a request is its tokens over about this much time, so it follows a
/// change in speed and does not jump with each chunk.
const WINDOW: Duration = Duration::from_secs(5);
/// How often a request keeps a mark to measure the window from.
const MARK_EVERY: Duration = Duration::from_millis(250);
/// A speed over less time than this is noise, so there is none yet.
const MIN_SPAN: Duration = Duration::from_millis(50);

/// A request that is at the backend now.
struct Flight {
    id: u64,
    /// Generated tokens seen so far (one streamed chunk counts as one token).
    tokens: u64,
    /// `(when, tokens then)`, oldest first. Empty until the first token.
    marks: VecDeque<(Instant, u64)>,
}

impl Flight {
    /// Tokens per second over the window; `None` before the second token.
    fn tok_s(&self, now: Instant) -> Option<f64> {
        let (at, tokens) = *self.marks.front()?;
        let span = now.saturating_duration_since(at);
        (span >= MIN_SPAN && self.tokens > tokens)
            .then(|| (self.tokens - tokens) as f64 / span.as_secs_f64())
    }
}

/// What finished requests added up to since `up` started.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Totals {
    pub requests: u64,
    pub gen_tokens: u64,
    pub prompt_tokens: u64,
    /// Seconds of generation, for the requests whose speed is known.
    pub gen_seconds: f64,
    /// Tokens generated in `gen_seconds`.
    pub timed_tokens: u64,
    pub ttft_seconds: f64,
    pub ttft_count: u64,
    pub last_tok_s: Option<f64>,
    pub last_ttft: Option<Duration>,
}

#[derive(Default)]
struct Model {
    flying: Vec<Flight>,
    done: Totals,
}

/// What the observe stage measured for one response. `None` is "the response did not say".
#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub struct Finished {
    pub gen_tokens: Option<u64>,
    pub prompt_tokens: Option<u64>,
    pub gen_tok_s: Option<f64>,
    /// Streamed responses only.
    pub ttft: Option<Duration>,
}

/// One model's traffic at one moment: its `traffic` object in `/loadmaster/status`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Snapshot {
    /// A request is generating now, so `tok_s` is a live number.
    pub live: bool,
    /// Requests at the backend now.
    pub requests: usize,
    /// The sum of the live speeds of the requests that generate now.
    pub tok_s: Option<f64>,
    /// The speed of the last finished request whose speed is known.
    pub last_tok_s: Option<f64>,
    /// Tokens over seconds of generation, for all finished requests since `up` started.
    pub avg_tok_s: Option<f64>,
    pub last_ttft_ms: Option<f64>,
    pub avg_ttft_ms: Option<f64>,
    /// Finished requests, and their tokens, since `up` started.
    pub requests_total: u64,
    pub gen_tokens_total: u64,
    pub prompt_tokens_total: u64,
}

pub struct Traffic {
    by_model: Mutex<Vec<(String, Model)>>,
    next_id: AtomicU64,
}

fn round1(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}

impl Traffic {
    /// `names` are the models, in lockfile order.
    pub fn new(names: &[String]) -> Self {
        Traffic {
            by_model: Mutex::new(
                names
                    .iter()
                    .map(|n| (n.clone(), Model::default()))
                    .collect(),
            ),
            next_id: AtomicU64::new(1),
        }
    }

    fn with<T>(&self, name: &str, f: impl FnOnce(&mut Model) -> T) -> Option<T> {
        self.by_model
            .lock()
            .unwrap()
            .iter_mut()
            .find(|(n, _)| n == name)
            .map(|(_, m)| f(m))
    }

    /// A request went to `name`'s backend. Gives the id to report its progress with.
    pub fn begin(&self, name: &str) -> u64 {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        self.with(name, |m| {
            m.flying.push(Flight {
                id,
                tokens: 0,
                marks: VecDeque::new(),
            });
        });
        id
    }

    /// The request's stream carried `n` more generated tokens at `now`.
    pub fn generated(&self, name: &str, id: u64, n: u64, now: Instant) {
        self.with(name, |m| {
            let Some(f) = m.flying.iter_mut().find(|f| f.id == id) else {
                return;
            };
            f.tokens += n;
            if f.marks
                .back()
                .is_none_or(|(at, _)| now.saturating_duration_since(*at) >= MARK_EVERY)
            {
                f.marks.push_back((now, f.tokens));
            }
            // Keep one mark that is a window old, and none older.
            while f.marks.len() > 1 && now.saturating_duration_since(f.marks[1].0) >= WINDOW {
                f.marks.pop_front();
            }
        });
    }

    /// The request's response ended (or was cut).
    pub fn finish(&self, name: &str, id: u64, fin: &Finished) {
        self.with(name, |m| {
            let before = m.flying.len();
            m.flying.retain(|f| f.id != id);
            if m.flying.len() == before {
                return;
            }
            let d = &mut m.done;
            d.requests += 1;
            d.gen_tokens += fin.gen_tokens.unwrap_or(0);
            d.prompt_tokens += fin.prompt_tokens.unwrap_or(0);
            if let (Some(tokens), Some(rate)) = (fin.gen_tokens, fin.gen_tok_s)
                && rate > 0.0
            {
                d.gen_seconds += tokens as f64 / rate;
                d.timed_tokens += tokens;
                d.last_tok_s = Some(rate);
            }
            if let Some(t) = fin.ttft {
                d.ttft_seconds += t.as_secs_f64();
                d.ttft_count += 1;
                d.last_ttft = Some(t);
            }
        });
    }

    /// What the model's finished requests added up to; `None` for a name that is not a
    /// model. The history records the difference between two of these.
    pub fn totals(&self, name: &str) -> Option<Totals> {
        self.with(name, |m| m.done.clone())
    }

    /// The model's traffic at `now`; `None` for a name that is not a model.
    pub fn snapshot(&self, name: &str, now: Instant) -> Option<Snapshot> {
        self.with(name, |m| snapshot(m, now))
    }
}

fn snapshot(m: &Model, now: Instant) -> Snapshot {
    let live: Vec<f64> = m.flying.iter().filter_map(|f| f.tok_s(now)).collect();
    let d = &m.done;
    Snapshot {
        live: !live.is_empty(),
        requests: m.flying.len(),
        tok_s: (!live.is_empty()).then(|| round1(live.iter().sum())),
        last_tok_s: d.last_tok_s.map(round1),
        avg_tok_s: (d.gen_seconds > 0.0).then(|| round1(d.timed_tokens as f64 / d.gen_seconds)),
        last_ttft_ms: d.last_ttft.map(|t| round1(t.as_secs_f64() * 1000.0)),
        avg_ttft_ms: (d.ttft_count > 0)
            .then(|| round1(d.ttft_seconds / d.ttft_count as f64 * 1000.0)),
        requests_total: d.requests,
        gen_tokens_total: d.gen_tokens,
        prompt_tokens_total: d.prompt_tokens,
    }
}

impl Source for Traffic {
    fn render(&self, o: &mut String) {
        let now = Instant::now();
        let models: Vec<(String, Snapshot, Totals)> = self
            .by_model
            .lock()
            .unwrap()
            .iter()
            .map(|(n, m)| (n.clone(), snapshot(m, now), m.done.clone()))
            .collect();
        let mut family =
            |name: &str, kind: &str, help: &str, value: &dyn Fn(&Snapshot, &Totals) -> String| {
                writeln!(o, "# HELP {name} {help}").unwrap();
                writeln!(o, "# TYPE {name} {kind}").unwrap();
                for (m, s, t) in &models {
                    writeln!(o, "{name}{{model=\"{}\"}} {}", escape(m), value(s, t)).unwrap();
                }
            };
        family(
            "loadmaster_model_requests_in_flight",
            "gauge",
            "Requests at the model's backend now.",
            &|s, _| s.requests.to_string(),
        );
        family(
            "loadmaster_model_generation_tokens_per_second",
            "gauge",
            "Live generation speed: the sum over the requests that generate now, else 0.",
            &|s, _| format!("{:.1}", s.tok_s.unwrap_or(0.0)),
        );
        family(
            "loadmaster_model_last_generation_tokens_per_second",
            "gauge",
            "Generation speed of the last finished request, else 0.",
            &|s, _| format!("{:.1}", s.last_tok_s.unwrap_or(0.0)),
        );
        family(
            "loadmaster_model_generated_tokens_total",
            "counter",
            "Tokens the model generated in finished requests.",
            &|_, t| t.gen_tokens.to_string(),
        );
        family(
            "loadmaster_model_prompt_tokens_total",
            "counter",
            "Prompt tokens of finished requests.",
            &|_, t| t.prompt_tokens.to_string(),
        );
        family(
            "loadmaster_model_generation_seconds_sum",
            "counter",
            "Seconds of generation in finished requests whose speed is known.",
            &|_, t| format!("{:.3}", t.gen_seconds),
        );
        family(
            "loadmaster_model_generation_seconds_count",
            "counter",
            "Tokens generated in those seconds (count over sum, mean tokens per second).",
            &|_, t| t.timed_tokens.to_string(),
        );
        family(
            "loadmaster_model_time_to_first_token_seconds_sum",
            "counter",
            "Total time to the first token of streamed responses.",
            &|_, t| format!("{:.3}", t.ttft_seconds),
        );
        family(
            "loadmaster_model_time_to_first_token_seconds_count",
            "counter",
            "Streamed responses with a first token (with _sum, mean time to first token).",
            &|_, t| t.ttft_count.to_string(),
        );
        family(
            "loadmaster_model_last_time_to_first_token_seconds",
            "gauge",
            "Time to the first token of the last streamed response, else 0.",
            &|_, t| format!("{:.3}", t.last_ttft.map_or(0.0, |d| d.as_secs_f64())),
        );
    }

    fn status(&self, model: &str) -> Option<(&'static str, Value)> {
        let snap = self.snapshot(model, Instant::now())?;
        Some((
            "traffic",
            serde_json::to_value(snap).expect("a snapshot is JSON"),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn traffic() -> Traffic {
        Traffic::new(&["alpha".to_owned(), "beta".to_owned()])
    }

    /// One token every 20 ms from `start`, for `n` tokens: 50 tok/s.
    fn stream(t: &Traffic, id: u64, start: Instant, n: u64) -> Instant {
        let mut now = start;
        for i in 0..n {
            now = start + Duration::from_millis(20 * i);
            t.generated("alpha", id, 1, now);
        }
        now
    }

    #[test]
    fn a_stream_has_a_live_speed_and_several_streams_add_up() {
        let t = traffic();
        let t0 = Instant::now();
        let a = t.begin("alpha");
        // In flight, but nothing generated yet: not live.
        let s = t.snapshot("alpha", t0).unwrap();
        assert_eq!((s.live, s.requests, s.tok_s), (false, 1, None));

        let now = stream(&t, a, t0, 101);
        let s = t.snapshot("alpha", now).unwrap();
        assert_eq!((s.live, s.requests, s.tok_s), (true, 1, Some(50.0)));

        // A second request at the same speed: the sum, and two requests.
        let b = t.begin("alpha");
        stream(&t, b, t0, 101);
        let s = t.snapshot("alpha", now).unwrap();
        assert_eq!((s.live, s.requests, s.tok_s), (true, 2, Some(100.0)));

        // The other model is not touched.
        let s = t.snapshot("beta", now).unwrap();
        assert_eq!((s.live, s.requests, s.tok_s), (false, 0, None));
        assert_eq!(t.snapshot("nope", now), None);
    }

    #[test]
    fn the_live_speed_follows_the_last_seconds_not_the_whole_stream() {
        let t = traffic();
        let t0 = Instant::now();
        let a = t.begin("alpha");
        // 20 s at 50 tok/s, then 10 s at 10 tok/s.
        let mut now = stream(&t, a, t0, 1000);
        for _ in 0..100 {
            now += Duration::from_millis(100);
            t.generated("alpha", a, 1, now);
        }
        let s = t.snapshot("alpha", now).unwrap();
        assert_eq!(s.tok_s, Some(10.0));
        // A stream that stalls slows down, and does not keep its old speed.
        let s = t.snapshot("alpha", now + Duration::from_secs(20)).unwrap();
        assert!(s.tok_s.unwrap() < 3.0, "{s:?}");
    }

    #[test]
    fn an_idle_model_shows_its_last_and_average_speed_as_not_live() {
        let t = traffic();
        let t0 = Instant::now();
        for (tokens, rate, ttft_ms) in [(100, 50.0, 40), (300, 25.0, 60)] {
            let id = t.begin("alpha");
            stream(&t, id, t0, tokens);
            t.finish(
                "alpha",
                id,
                &Finished {
                    gen_tokens: Some(tokens),
                    prompt_tokens: Some(10),
                    gen_tok_s: Some(rate),
                    ttft: Some(Duration::from_millis(ttft_ms)),
                },
            );
        }
        // A request with no numbers (an error body) counts as a request and nothing else.
        let id = t.begin("alpha");
        t.finish("alpha", id, &Finished::default());
        // Finishing twice, or an unknown id, changes nothing.
        t.finish("alpha", id, &Finished::default());

        let s = t.snapshot("alpha", t0).unwrap();
        assert_eq!(
            s,
            Snapshot {
                live: false,
                requests: 0,
                tok_s: None,
                last_tok_s: Some(25.0),
                // 400 tokens in 2 s + 12 s.
                avg_tok_s: Some(28.6),
                last_ttft_ms: Some(60.0),
                avg_ttft_ms: Some(50.0),
                requests_total: 3,
                gen_tokens_total: 400,
                prompt_tokens_total: 20,
            }
        );
        let (key, v) = t.status("alpha").unwrap();
        assert_eq!(key, "traffic");
        assert_eq!(v["live"], false);
        assert_eq!(v["tok_s"], Value::Null);
        assert_eq!(v["last_tok_s"], 25.0);
    }

    #[test]
    fn metrics_text_has_speed_and_time_to_first_token_per_model() {
        let t = traffic();
        let id = t.begin("alpha");
        t.finish(
            "alpha",
            id,
            &Finished {
                gen_tokens: Some(128),
                prompt_tokens: Some(24),
                gen_tok_s: Some(41.2),
                ttft: Some(Duration::from_millis(35)),
            },
        );
        t.begin("beta");
        let mut text = String::new();
        t.render(&mut text);
        for line in [
            "# TYPE loadmaster_model_generation_tokens_per_second gauge",
            "loadmaster_model_requests_in_flight{model=\"alpha\"} 0",
            "loadmaster_model_requests_in_flight{model=\"beta\"} 1",
            "loadmaster_model_generation_tokens_per_second{model=\"alpha\"} 0.0",
            "loadmaster_model_last_generation_tokens_per_second{model=\"alpha\"} 41.2",
            "loadmaster_model_generated_tokens_total{model=\"alpha\"} 128",
            "loadmaster_model_prompt_tokens_total{model=\"alpha\"} 24",
            "loadmaster_model_generation_seconds_sum{model=\"alpha\"} 3.107",
            "loadmaster_model_generation_seconds_count{model=\"alpha\"} 128",
            "loadmaster_model_time_to_first_token_seconds_sum{model=\"alpha\"} 0.035",
            "loadmaster_model_time_to_first_token_seconds_count{model=\"alpha\"} 1",
            "loadmaster_model_last_time_to_first_token_seconds{model=\"alpha\"} 0.035",
        ] {
            assert!(text.lines().any(|l| l == line), "no `{line}` in:\n{text}");
        }
    }
}
