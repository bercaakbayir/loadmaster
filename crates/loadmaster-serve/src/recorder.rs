//! The history recorder: every [`RECORD_EVERY`], store what the metric sources hold in
//! the state database, so the numbers survive a restart of `loadmaster up` (ADR 0021).
//!
//! It reads the metric sources and nothing else: the newest resource sample of each
//! loaded model, the traffic totals (it stores the difference since its last write),
//! the lifecycle events, and the requests per project (ADR 0037). So it stores counts,
//! sizes, times and project labels. It never sees a request or
//! a response, and stores no text from them.
//!
//! SQLite blocks, so one thread owns the database and writes what the recorder sends it.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::mpsc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use loadmaster_state::Db;
use loadmaster_state::clients::{self, ProjectUsage};
use loadmaster_state::history::{self, Batch, Event, EventKind, Sample, TOTAL, Usage};

use crate::metrics::lifecycle;
use crate::metrics::traffic::Totals;
use crate::supervisor::Supervisor;

/// How often the recorder writes.
pub const RECORD_EVERY: Duration = Duration::from_secs(10);
/// How often old rows are deleted.
const PRUNE_EVERY: Duration = Duration::from_secs(3600);

fn unix(t: SystemTime) -> i64 {
    t.duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64)
}

/// The sum, or unknown when any part is unknown.
fn sum<T: std::iter::Sum<T>>(parts: impl Iterator<Item = Option<T>>) -> Option<T> {
    parts.sum()
}

/// What the last batch ended with.
struct Before {
    at: Instant,
    totals: HashMap<String, Totals>,
    resident: HashSet<String>,
}

impl Before {
    fn new(at: Instant) -> Self {
        Before {
            at,
            totals: HashMap::new(),
            resident: HashSet::new(),
        }
    }
}

/// How long a model was loaded between `start` and `end`, and whether it is loaded at
/// `end`, from its events in between.
fn loaded_time<'a>(
    resident: bool,
    events: impl Iterator<Item = &'a lifecycle::Event>,
    start: Instant,
    end: Instant,
) -> (Duration, bool) {
    let mut since = resident.then_some(start);
    let mut total = Duration::ZERO;
    for e in events {
        let at = e.instant.clamp(start, end);
        match e.kind {
            lifecycle::EventKind::Load => since = since.or(Some(at)),
            lifecycle::EventKind::Unload => {
                total += since
                    .take()
                    .map_or(Duration::ZERO, |s| at.duration_since(s));
            }
            lifecycle::EventKind::Evict => {}
        }
    }
    if let Some(s) = since {
        total += end.duration_since(s);
    }
    (total, since.is_some())
}

/// What to store now: a sample per loaded model and one for all of them, and the usage
/// and the events since `before`, which becomes the state at `end`. `now` is `end` on the
/// wall clock.
fn collect(sup: &Supervisor, before: &mut Before, end: Instant, now: SystemTime) -> Batch {
    let m = &sup.metrics;
    let events = m.lifecycle.take_events();
    let mut batch = Batch {
        at: unix(now),
        ..Batch::default()
    };
    for name in sup.names() {
        let (loaded, resident) = loaded_time(
            before.resident.contains(name),
            events.iter().filter(|e| e.model == name),
            before.at,
            end,
        );
        if resident {
            before.resident.insert(name.to_owned());
        } else {
            before.resident.remove(name);
        }
        let totals = m.traffic.totals(name).unwrap_or_default();
        let old = before
            .totals
            .insert(name.to_owned(), totals.clone())
            .unwrap_or_default();
        let usage = Usage {
            model: name.to_owned(),
            loaded_seconds: loaded.as_secs_f64(),
            requests: totals.requests.saturating_sub(old.requests),
            prompt_tokens: totals.prompt_tokens.saturating_sub(old.prompt_tokens),
            gen_tokens: totals.gen_tokens.saturating_sub(old.gen_tokens),
            gen_seconds: (totals.gen_seconds - old.gen_seconds).max(0.0),
            timed_tokens: totals.timed_tokens.saturating_sub(old.timed_tokens),
            ttft_seconds: (totals.ttft_seconds - old.ttft_seconds).max(0.0),
            ttft_count: totals.ttft_count.saturating_sub(old.ttft_count),
        };
        if usage.loaded_seconds > 0.0 || usage.requests > 0 {
            batch.usage.push(usage);
        }
        if resident && let Some(u) = m.resources.usage(name) {
            batch.samples.push(Sample {
                model: name.to_owned(),
                memory_bytes: u.memory_bytes,
                gpu_memory_bytes: u.gpu_memory_bytes,
                cpu_percent: u.cpu_percent,
                gpu_percent: u.gpu_percent,
                planned_bytes: m.lifecycle.resident_bytes(name),
                tok_s: m.traffic.snapshot(name, end).and_then(|s| s.tok_s),
            });
        }
    }
    before.at = end;
    if !batch.samples.is_empty() {
        let s = &batch.samples;
        let live: Vec<f64> = s.iter().filter_map(|x| x.tok_s).collect();
        let total = Sample {
            model: TOTAL.to_owned(),
            memory_bytes: sum(s.iter().map(|x| x.memory_bytes)),
            gpu_memory_bytes: sum(s.iter().map(|x| x.gpu_memory_bytes)),
            cpu_percent: sum(s.iter().map(|x| x.cpu_percent)),
            gpu_percent: sum(s.iter().map(|x| x.gpu_percent)),
            planned_bytes: s.iter().map(|x| x.planned_bytes).sum(),
            tok_s: (!live.is_empty()).then(|| live.iter().sum()),
        };
        batch.samples.push(total);
    }
    batch.events = events
        .into_iter()
        .map(|e| Event {
            at: unix(e.at),
            model: e.model,
            kind: match e.kind {
                lifecycle::EventKind::Load => EventKind::Load,
                lifecycle::EventKind::Unload => EventKind::Unload,
                lifecycle::EventKind::Evict => EventKind::Evict,
            },
            load_ms: e.took.map(|t| t.as_millis() as u64),
            planned_bytes: e.bytes,
        })
        .collect();
    batch
}

enum Message {
    Store(Batch),
    /// Requests per project up to this time.
    Projects(i64, Vec<ProjectUsage>),
    Prune(i64),
}

/// Writes the history of one running server.
pub struct Recorder {
    sup: Arc<Supervisor>,
    before: Before,
    pruned: Instant,
    to_writer: Option<mpsc::Sender<Message>>,
    writer: Option<std::thread::JoinHandle<()>>,
}

impl Recorder {
    /// Start the thread that owns `db`, and delete rows that are too old.
    pub fn start(sup: Arc<Supervisor>, mut db: Db) -> Recorder {
        sup.metrics.clients.start_recording();
        let (to_writer, inbox) = mpsc::channel();
        let writer = std::thread::spawn(move || {
            for message in inbox {
                let result = match message {
                    Message::Store(batch) => history::record(&mut db, &batch),
                    Message::Projects(at, usage) => clients::record(&mut db, at, &usage),
                    Message::Prune(now) => history::prune(&mut db, now).map(|_| ()),
                };
                if let Err(e) = result {
                    tracing::warn!("history: {e}");
                }
            }
        });
        let _ = to_writer.send(Message::Prune(unix(SystemTime::now())));
        Recorder {
            sup,
            before: Before::new(Instant::now()),
            pruned: Instant::now(),
            to_writer: Some(to_writer),
            writer: Some(writer),
        }
    }

    /// Store what happened since the last call.
    pub fn tick(&mut self) {
        let now = Instant::now();
        let wall = SystemTime::now();
        let batch = collect(&self.sup, &mut self.before, now, wall);
        let Some(to_writer) = &self.to_writer else {
            return;
        };
        if !batch.is_empty() {
            let _ = to_writer.send(Message::Store(batch));
        }
        let projects = self.sup.metrics.clients.take();
        if !projects.is_empty() {
            let _ = to_writer.send(Message::Projects(unix(wall), projects));
        }
        if now.duration_since(self.pruned) >= PRUNE_EVERY {
            self.pruned = now;
            let _ = to_writer.send(Message::Prune(unix(SystemTime::now())));
        }
    }

    /// Wait until everything sent so far is in the database, and close it.
    pub async fn finish(&mut self) {
        self.to_writer = None;
        if let Some(writer) = self.writer.take() {
            let _ = tokio::task::spawn_blocking(move || writer.join()).await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::resources;
    use crate::metrics::traffic::Finished;
    use crate::process::LaunchSpec;
    use crate::supervisor::{ModelSpec, Options};

    const GIB: u64 = 1 << 30;

    fn supervisor() -> Arc<Supervisor> {
        let opts = Options {
            budget: 0,
            load_timeout: Duration::ZERO,
            idle_unload: Duration::ZERO,
            max_restarts: 0,
            backoff: Duration::ZERO,
            stop_grace: Duration::ZERO,
        };
        let spec = |name: &str| ModelSpec {
            name: name.into(),
            launch: LaunchSpec {
                argv: Vec::new(),
                env: Vec::new(),
                log: format!("{name}.log").into(),
                ready_path: "/health".into(),
            },
            bytes: 0,
            keep_warm: false,
            idle_unload: None,
        };
        Supervisor::new(opts, vec![spec("alpha"), spec("beta")])
    }

    /// alpha is loaded, sampled, and has served one request. beta did nothing.
    fn busy(sup: &Supervisor) {
        let m = &sup.metrics;
        m.loaded("alpha", Duration::from_millis(1500), 6 * GIB);
        m.resources.set(
            "alpha",
            Some(resources::Usage {
                memory_bytes: Some(5 * GIB),
                gpu_memory_bytes: None,
                gpu_memory: None,
                cpu_percent: Some(250.0),
                gpu_percent: None,
                processes: 1,
            }),
        );
        let id = m.traffic.begin("alpha");
        m.traffic.finish(
            "alpha",
            id,
            &Finished {
                gen_tokens: Some(100),
                prompt_tokens: Some(20),
                gen_tok_s: Some(50.0),
                ttft: Some(Duration::from_millis(40)),
            },
        );
    }

    #[test]
    fn a_batch_has_samples_usage_since_the_last_one_and_events() {
        let sup = supervisor();
        let start = Instant::now();
        let after = |s| start + Duration::from_secs(s);
        let mut before = Before::new(start);
        busy(&sup);
        let now = UNIX_EPOCH + Duration::from_secs(1_797_933_600);
        let mut b = collect(&sup, &mut before, after(10), now);
        // Loaded from the end of the load, a moment after the start.
        assert!((9.0..=10.0).contains(&b.usage[0].loaded_seconds));
        b.usage[0].loaded_seconds = 10.0;
        assert_eq!(b.at, 1_797_933_600);
        // One sample for alpha, and the same numbers for all models together.
        let alpha = Sample {
            model: "alpha".into(),
            memory_bytes: Some(5 * GIB),
            gpu_memory_bytes: None,
            cpu_percent: Some(250.0),
            gpu_percent: None,
            planned_bytes: 6 * GIB,
            tok_s: None,
        };
        let total = Sample {
            model: TOTAL.into(),
            ..alpha.clone()
        };
        assert_eq!(b.samples, [alpha, total]);
        assert_eq!(
            b.usage,
            [Usage {
                model: "alpha".into(),
                loaded_seconds: 10.0,
                requests: 1,
                prompt_tokens: 20,
                gen_tokens: 100,
                gen_seconds: 2.0,
                timed_tokens: 100,
                ttft_seconds: 0.04,
                ttft_count: 1,
            }]
        );
        assert_eq!(b.events.len(), 1);
        assert_eq!(
            (
                b.events[0].kind,
                b.events[0].load_ms,
                b.events[0].planned_bytes
            ),
            (EventKind::Load, Some(1500), Some(6 * GIB))
        );

        // Nothing new: the time loaded goes on, the counts do not repeat.
        let b = collect(&sup, &mut before, after(20), now);
        assert_eq!((b.usage[0].loaded_seconds, b.usage[0].requests), (10.0, 0));
        assert_eq!(b.usage[0].gen_tokens, 0);
        assert!(b.events.is_empty());

        // Unloaded: an event, and then nothing at all.
        sup.metrics.unloaded("alpha");
        sup.metrics.resources.set("alpha", None);
        let b = collect(&sup, &mut before, after(30), now);
        assert!(b.samples.is_empty() && b.usage.is_empty());
        assert_eq!(b.events[0].kind, EventKind::Unload);
        // Unloading a model that is not loaded is not an event.
        sup.metrics.unloaded("alpha");
        assert!(collect(&sup, &mut before, after(40), now).is_empty());
    }

    #[test]
    fn time_loaded_is_counted_from_the_events_not_in_whole_ticks() {
        let start = Instant::now();
        let at = |s| start + Duration::from_secs(s);
        let event = |s, kind| lifecycle::Event {
            at: SystemTime::now(),
            instant: at(s),
            model: "alpha".into(),
            kind,
            took: None,
            bytes: None,
        };
        use lifecycle::EventKind::{Evict, Load, Unload};
        let time = |resident, events: &[lifecycle::Event]| {
            let (t, r) = loaded_time(resident, events.iter(), start, at(10));
            (t.as_secs(), r)
        };
        assert_eq!(time(true, &[]), (10, true));
        assert_eq!(time(false, &[]), (0, false));
        assert_eq!(time(false, &[event(7, Load)]), (3, true));
        assert_eq!(time(true, &[event(4, Evict), event(4, Unload)]), (4, false));
        // Loaded and unloaded between two ticks, then loaded again.
        let e = [event(1, Load), event(3, Unload), event(8, Load)];
        assert_eq!(time(false, &e), (4, true));
    }

    #[tokio::test]
    async fn the_recorder_writes_to_the_database_and_a_second_one_adds_to_it() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("state.db");
        // Two runs of the server on the same file.
        for _ in 0..2 {
            let sup = supervisor();
            let mut recorder = Recorder::start(Arc::clone(&sup), Db::open(&file).unwrap());
            busy(&sup);
            recorder.tick();
            sup.metrics.unloaded("alpha");
            recorder.tick();
            recorder.finish().await;
        }
        let db = Db::open(&file).unwrap();
        let all = history::summaries(&db, 0, i64::MAX / 2).unwrap();
        let alpha = all.iter().find(|s| s.model == "alpha").unwrap();
        assert_eq!((alpha.requests, alpha.gen_tokens), (2, 200));
        assert_eq!((alpha.loads, alpha.unloads), (2, 2));
        assert_eq!(alpha.tok_s(), Some(50.0));
        assert_eq!(alpha.memory.max, Some((5 * GIB) as f64));
        assert_eq!(alpha.planned_bytes, 6 * GIB);
        assert_eq!(all[0].model, TOTAL);
        assert_eq!(all[0].requests, 2);
    }
}
