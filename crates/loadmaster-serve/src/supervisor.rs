//! Model lifecycle: load on demand, evict by footprint, restart on crash, unload when idle.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tokio::sync::{Notify, oneshot, watch};

use crate::event_log::EventLog;
use crate::events::{
    Activity, Blocker, Cause, Cut, Event, ModelActivity, Sink, StopReason, Unload, Wait,
};
use crate::memory::{self, Budget, Memory};
use crate::metrics::Metrics;
use crate::metrics::queue::Outcome;
use crate::process::{self, LaunchSpec, NotReady};
use crate::queue::{Action, Blocked, ModelView, Queue, RETRY_AFTER_S};

#[derive(Debug, Clone)]
pub struct Options {
    /// Bytes models may use together (GPU budget minus headroom).
    pub budget: u64,
    pub load_timeout: Duration,
    /// Default idle unload; zero means never.
    pub idle_unload: Duration,
    pub max_restarts: u32,
    /// First restart delay; doubles each time.
    pub backoff: Duration,
    pub stop_grace: Duration,
}

/// How long a response that runs may go on after the server was told to stop.
pub const RESPONSE_GRACE: Duration = Duration::from_secs(5);
/// How long a runtime has to end after SIGTERM when the server stops, before SIGKILL. An
/// eviction gives it [`Options::stop_grace`].
pub const RUNTIME_GRACE: Duration = Duration::from_secs(3);

/// How far the stop of the server is (ADR 0031).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Stage {
    Serving,
    /// No new requests; the running responses may finish until the given time.
    Stopping(Instant),
    /// The running responses are cut.
    Cut,
    /// Runtimes are killed, not asked.
    Kill,
}

#[derive(Debug, Clone)]
pub struct ModelSpec {
    pub name: String,
    pub launch: LaunchSpec,
    /// Bytes this model adds while resident (footprint minus the shared headroom).
    pub bytes: u64,
    pub keep_warm: bool,
    pub idle_unload: Option<Duration>,
}

/// How requests wait for a model (ADR 0026).
#[derive(Debug, Clone, Default)]
pub struct QueueOptions {
    /// The longest a request waits in the queue. `None`: as long as `Options::load_timeout`.
    pub timeout: Option<Duration>,
    /// Model name -> requests its backend serves at once; more wait in the queue. A model
    /// that is not listed has no limit.
    pub slots: HashMap<String, u32>,
    /// Models to keep resident together.
    pub group: Option<Group>,
}

/// The active co-residency group (ADR 0029). Its models must fit the budget together.
#[derive(Debug, Clone)]
pub struct Group {
    pub name: String,
    pub models: Vec<String>,
    /// After a model outside the group took a member's place, the member returns when no
    /// outside model was used for this long.
    pub return_after: Duration,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum State {
    Stopped,
    Loading,
    Ready,
    Stopping,
    Failed,
}

struct Slot {
    state: State,
    port: Option<u16>,
    pid: Option<u32>,
    restarts: u32,
    error: Option<String>,
    last_used: Instant,
    /// When the current load attempt began.
    loading_since: Instant,
    stop: Option<watch::Sender<bool>>,
}

struct Model {
    spec: ModelSpec,
    /// The parallel slot limit; `None` is no limit.
    slots: Option<u32>,
    /// In the active group.
    group: bool,
    /// The user unloaded it: the group does not bring it back until it is asked for.
    held: AtomicBool,
    slot: std::sync::Mutex<Slot>,
    /// Woken on every state change.
    changed: Notify,
    in_flight: AtomicU32,
    lru: AtomicU64,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Error {
    #[error("no model named `{0}`")]
    Unknown(String),
    #[error("`{name}` failed to start: {reason}; see {log}")]
    Failed {
        name: String,
        reason: String,
        log: String,
    },
    /// The request waited the whole queue limit.
    #[error(
        "`{name}` waited {}s in the queue, the limit: {why}; retry in {RETRY_AFTER_S}s",
        .limit.as_secs_f64()
    )]
    Timeout {
        name: String,
        limit: Duration,
        /// What the request was waiting for.
        why: String,
        /// The model itself was still starting (the others wait for a slot or a swap).
        loading: bool,
    },
    #[error("`{name}` needs {need} bytes but this machine's budget frees at most {available}")]
    CannotFit {
        name: String,
        need: u64,
        available: u64,
    },
    #[error("the server is shutting down")]
    Closed,
}

#[derive(Debug, Clone, Serialize)]
pub struct Status {
    pub name: String,
    pub state: State,
    pub pid: Option<u32>,
    pub port: Option<u16>,
    pub resident_bytes: u64,
    pub restarts: u32,
    pub in_flight: u32,
    /// The parallel slot limit; `None` is no limit.
    pub slots: Option<u32>,
    pub keep_warm: bool,
    /// The active group this model is in.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
    pub error: Option<String>,
    pub log: String,
}

/// Held while a request uses a model; the model is not evicted while any are alive.
pub struct Lease {
    model: Arc<Supervisor>,
    idx: usize,
    pub port: u16,
}

impl Drop for Lease {
    fn drop(&mut self) {
        let m = &self.model.models[self.idx];
        m.in_flight.fetch_sub(1, Ordering::SeqCst);
        m.slot.lock().unwrap().last_used = Instant::now();
        // A slot is free, and the model may now be idle enough to swap out.
        self.model.pump();
    }
}

/// What a waiting request is answered with: the port of its ready model, or why not.
type Answer = Result<u16, Error>;

/// The way back to a waiting request, and who sent it.
struct Waiter {
    tx: oneshot::Sender<Answer>,
    model: usize,
    cause: Cause,
}

/// The queue and the way back to each waiting request.
struct Sched {
    queue: Queue,
    answer: HashMap<u64, Waiter>,
    closed: bool,
}

/// One request's place in the queue. Dropping it gives the place up, also when the client
/// went away while the request waited, and returns a slot that was granted but never used.
struct Ticket<'a> {
    sup: &'a Arc<Supervisor>,
    idx: usize,
    seq: u64,
    rx: oneshot::Receiver<Answer>,
    outcome: Outcome,
}

impl Ticket<'_> {
    fn lease(&mut self, port: u16) -> Lease {
        self.outcome = Outcome::Served;
        Lease {
            model: Arc::clone(self.sup),
            idx: self.idx,
            port,
        }
    }
}

impl Drop for Ticket<'_> {
    fn drop(&mut self) {
        let name = &self.sup.models[self.idx].spec.name;
        self.sup.metrics.queue.leave(name, self.seq, self.outcome);
        // After `close` no answer can arrive; one that already did is still readable.
        self.rx.close();
        let unused = self.rx.try_recv();
        {
            let mut sched = self.sup.sched.lock().unwrap();
            sched.queue.remove(self.seq);
            sched.answer.remove(&self.seq);
        }
        match unused {
            Ok(Ok(port)) => drop(self.lease(port)), // pumps
            _ => self.sup.pump(),
        }
    }
}

pub struct Supervisor {
    opts: Options,
    queue_timeout: Duration,
    group: Option<Group>,
    models: Vec<Model>,
    /// The request queue. Lock order: `sched`, then a model's `slot`.
    sched: std::sync::Mutex<Sched>,
    tick: AtomicU64,
    http: reqwest::Client,
    pub metrics: Metrics,
    /// What the proxy checks prompt sizes against (ADR 0028); unset: no check.
    context: std::sync::OnceLock<crate::context::Table>,
    /// Told about each step; unset: nobody listens.
    events: std::sync::OnceLock<Sink>,
    /// The newest events, for `/loadmaster/events`.
    pub(crate) log: EventLog,
    stage: watch::Sender<Stage>,
    /// A model got ready or was unloaded since the last memory report.
    memory_changed: AtomicBool,
}

impl Supervisor {
    /// Give the proxy the contexts of the models, once, before serving. Without it the
    /// proxy does not look at prompt sizes.
    pub fn set_context_table(&self, table: crate::context::Table) {
        let _ = self.context.set(table);
    }

    pub fn context_table(&self) -> Option<&crate::context::Table> {
        self.context.get()
    }

    /// Tell `sink` about every [`Event`] from here on. Set it once, before serving.
    pub fn set_events(&self, sink: Sink) {
        let _ = self.events.set(sink);
    }

    pub(crate) fn emit(&self, event: impl FnOnce() -> Event) {
        let event = event();
        self.log.push(&event);
        if let Some(sink) = self.events.get() {
            sink(event);
        }
    }

    /// How memory is shared out: the newest sample, and the budget as the queue sees it.
    pub fn memory(&self) -> Memory {
        let resident = |s: State| matches!(s, State::Ready | State::Loading | State::Stopping);
        let mut planned_bytes = 0;
        let mut loaded = Vec::new();
        for m in &self.models {
            let (state, pid) = {
                let s = m.slot.lock().unwrap();
                (s.state, s.pid)
            };
            if resident(state) {
                planned_bytes += m.spec.bytes;
                if pid.is_some() {
                    loaded.push(memory::Loaded {
                        name: m.spec.name.clone(),
                        state,
                        planned_bytes: m.spec.bytes,
                        usage: self.metrics.resources.usage(&m.spec.name),
                    });
                }
            }
        }
        let budget = Budget {
            bytes: self.opts.budget,
            planned_bytes,
            left_bytes: self.opts.budget.saturating_sub(planned_bytes),
        };
        memory::split(budget, self.metrics.resources.machine().as_ref(), &loaded)
    }

    pub(crate) fn take_memory_changed(&self) -> bool {
        self.memory_changed.swap(false, Ordering::SeqCst)
    }

    pub(crate) fn report_memory(&self) {
        if !self.is_stopping() {
            self.emit(|| Event::Memory(self.memory()));
        }
    }

    /// What every model does now, for a live display.
    pub fn activity(&self) -> Activity {
        let mut waiting = vec![0; self.models.len()];
        {
            let sched = self.sched.lock().unwrap();
            let requests = sched.answer.values().filter(|w| w.cause == Cause::Request);
            requests.for_each(|w| waiting[w.model] += 1);
        }
        let now = Instant::now();
        let memory = self.memory();
        Activity {
            stopping: self.is_stopping(),
            grace_left: match *self.stage.borrow() {
                Stage::Stopping(until) if self.in_flight() > 0 => {
                    Some(until.saturating_duration_since(now))
                }
                _ => None,
            },
            models: self
                .models
                .iter()
                .zip(waiting)
                .map(|(m, waiting)| {
                    let (state, since) = {
                        let s = m.slot.lock().unwrap();
                        (s.state, s.loading_since)
                    };
                    let traffic = self.metrics.traffic.snapshot(&m.spec.name, now);
                    ModelActivity {
                        name: m.spec.name.clone(),
                        state,
                        loading_for: (state == State::Loading)
                            .then(|| now.saturating_duration_since(since)),
                        waiting,
                        requests: traffic.as_ref().map_or(0, |t| t.requests),
                        tok_s: traffic.and_then(|t| t.tok_s),
                        bytes: m.spec.bytes,
                        measured: memory.of(&m.spec.name),
                    }
                })
                .collect(),
        }
    }

    /// Responses that run now, of all models.
    pub(crate) fn in_flight(&self) -> u32 {
        self.models
            .iter()
            .map(|m| m.in_flight.load(Ordering::SeqCst))
            .sum()
    }

    fn is_stopping(&self) -> bool {
        *self.stage.borrow() != Stage::Serving
    }

    /// The server was told to stop. From here on every request is refused, also those that
    /// wait, and the models that answer nobody are unloaded. The others go on.
    pub(crate) fn begin_shutdown(self: &Arc<Self>, why: StopReason) {
        self.stage
            .send_replace(Stage::Stopping(Instant::now() + RESPONSE_GRACE));
        let refused = {
            let mut sched = self.sched.lock().unwrap();
            // No request is granted after this, so the count of running ones only falls.
            sched.closed = true;
            let requests = sched.answer.values().filter(|w| w.cause == Cause::Request);
            requests.count()
        };
        self.emit(|| Event::Stopping {
            why,
            in_flight: self.in_flight(),
            refused,
            grace: RESPONSE_GRACE,
        });
        self.pump();
        for (i, m) in self.models.iter().enumerate() {
            if m.in_flight.load(Ordering::SeqCst) == 0 {
                self.report_unload(i, Unload::Shutdown);
                self.begin_stop(i);
            }
        }
    }

    /// Until no response runs.
    pub(crate) async fn drained(&self) {
        while self.in_flight() > 0 {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    /// Cut the responses that still run; with [`Cut::AtOnce`] also kill every runtime.
    pub(crate) fn cut(&self, why: Cut) {
        self.emit(|| Event::Cutting {
            why,
            in_flight: self.in_flight(),
        });
        self.stage.send_replace(match why {
            Cut::Limit(_) => Stage::Cut,
            Cut::AtOnce(_) => Stage::Kill,
        });
    }

    /// Until the running responses are cut.
    pub(crate) fn until_cut(&self) -> impl Future<Output = ()> + Send + 'static {
        self.reached(|s| s >= Stage::Cut)
    }

    fn reached(&self, is_it: fn(Stage) -> bool) -> impl Future<Output = ()> + Send + 'static {
        let mut stage = self.stage.subscribe();
        async move {
            if stage.wait_for(|s| is_it(*s)).await.is_err() {
                // The supervisor is gone, and never got there.
                std::future::pending::<()>().await;
            }
        }
    }

    /// How long a runtime may take to end after SIGTERM: less when the server stops, and no
    /// time at all when it must stop at once.
    async fn patience(&self) {
        let stopping = self.reached(|s| s != Stage::Serving);
        tokio::select! {
            _ = tokio::time::sleep(self.opts.stop_grace) => {}
            _ = async { stopping.await; tokio::time::sleep(RUNTIME_GRACE).await } => {}
            _ = self.reached(|s| s == Stage::Kill) => {}
        }
    }

    pub fn new(opts: Options, specs: Vec<ModelSpec>) -> Arc<Self> {
        Self::with_queue(opts, QueueOptions::default(), specs)
    }

    pub fn with_queue(opts: Options, queue: QueueOptions, specs: Vec<ModelSpec>) -> Arc<Self> {
        let names: Vec<String> = specs.iter().map(|s| s.name.clone()).collect();
        Arc::new(Supervisor {
            queue_timeout: queue.timeout.unwrap_or(opts.load_timeout),
            group: queue.group.clone(),
            opts,
            models: specs
                .into_iter()
                .map(|spec| Model {
                    slots: queue.slots.get(&spec.name).copied(),
                    group: queue
                        .group
                        .as_ref()
                        .is_some_and(|g| g.models.contains(&spec.name)),
                    held: AtomicBool::new(false),
                    spec,
                    slot: std::sync::Mutex::new(Slot {
                        state: State::Stopped,
                        port: None,
                        pid: None,
                        restarts: 0,
                        error: None,
                        last_used: Instant::now(),
                        loading_since: Instant::now(),
                        stop: None,
                    }),
                    changed: Notify::new(),
                    in_flight: AtomicU32::new(0),
                    lru: AtomicU64::new(0),
                })
                .collect(),
            sched: std::sync::Mutex::new(Sched {
                queue: Queue::new(names.len()),
                answer: HashMap::new(),
                closed: false,
            }),
            tick: AtomicU64::new(1),
            http: reqwest::Client::new(),
            metrics: Metrics::new(&names),
            context: std::sync::OnceLock::new(),
            events: std::sync::OnceLock::new(),
            log: EventLog::new(),
            stage: watch::Sender::new(Stage::Serving),
            memory_changed: AtomicBool::new(false),
        })
    }

    fn index(&self, name: &str) -> Result<usize, Error> {
        self.models
            .iter()
            .position(|m| m.spec.name == name)
            .ok_or_else(|| Error::Unknown(name.to_owned()))
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.models.iter().map(|m| m.spec.name.as_str())
    }

    /// Change a model's slot, then let the queue react.
    fn set(self: &Arc<Self>, idx: usize, f: impl FnOnce(&mut Slot)) {
        f(&mut self.models[idx].slot.lock().unwrap());
        self.models[idx].changed.notify_waiters();
        self.pump();
    }

    /// A lease on a ready model. The request waits in the queue, in arrival order, while
    /// the model loads, while its parallel slots are in use, or while other models finish
    /// their requests to make room. It waits at most `queue_timeout`; a load that started
    /// goes on after the request gave up.
    pub async fn acquire(self: &Arc<Self>, name: &str) -> Result<Lease, Error> {
        self.acquire_for(name, Cause::Request).await
    }

    async fn acquire_for(self: &Arc<Self>, name: &str, cause: Cause) -> Result<Lease, Error> {
        let idx = self.index(name)?;
        self.models[idx].held.store(false, Ordering::SeqCst);
        self.metrics.request(name);
        let (tx, rx) = oneshot::channel();
        let seq = {
            let mut sched = self.sched.lock().unwrap();
            if sched.closed {
                return Err(Error::Closed);
            }
            let seq = sched.queue.push(idx);
            sched.answer.insert(
                seq,
                Waiter {
                    tx,
                    model: idx,
                    cause: cause.clone(),
                },
            );
            seq
        };
        self.metrics.queue.enter(name, seq);
        let mut ticket = Ticket {
            sup: self,
            idx,
            seq,
            rx,
            outcome: Outcome::Left,
        };
        self.pump();
        self.report_wait(idx, seq, &cause);
        let answer = match tokio::time::timeout(self.queue_timeout, &mut ticket.rx).await {
            Ok(answer) => answer.unwrap_or(Err(Error::Closed)),
            Err(_) => {
                // The answer may have arrived with the timeout: it wins.
                ticket.rx.close();
                match ticket.rx.try_recv() {
                    Ok(answer) => answer,
                    Err(_) => {
                        ticket.outcome = Outcome::TimedOut;
                        Err(self.timed_out(idx, seq))
                    }
                }
            }
        };
        if let Err(error) = &answer
            && *error != Error::Closed
        {
            self.emit(|| Event::Refused {
                model: name.to_owned(),
                cause,
                error: error.clone(),
            });
        }
        answer.map(|port| ticket.lease(port))
    }

    /// Tell the event sink what request `seq` waits for, if it has no answer yet.
    fn report_wait(&self, idx: usize, seq: u64, cause: &Cause) {
        // A load that nobody asked for by hand has its own event; its wait is no news.
        if !matches!(cause, Cause::Request | Cause::Swap) {
            return;
        }
        let sched = self.sched.lock().unwrap();
        if !sched.answer.contains_key(&seq) {
            return;
        }
        let (views, _) = self.views();
        self.emit(|| Event::Waiting {
            model: self.models[idx].spec.name.clone(),
            cause: cause.clone(),
            wait: self.wait_for(&sched.queue, idx, &views),
            ahead: sched.queue.ahead(seq),
        });
    }

    /// What a request for model `idx` waits for now.
    fn wait_for(&self, queue: &Queue, idx: usize, views: &[ModelView]) -> Wait {
        match queue.blocked(idx, views, self.opts.budget) {
            Blocked::Loading => Wait::Loading,
            Blocked::Slots => Wait::Slots(views[idx].slots),
            Blocked::Swap(mut out) => {
                if out.is_empty() {
                    // Only models that are already on their way out.
                    out = (0..views.len())
                        .filter(|&i| views[i].state == State::Stopping)
                        .collect();
                }
                Wait::Room(
                    out.into_iter()
                        .map(|i| Blocker {
                            model: self.models[i].spec.name.clone(),
                            in_flight: views[i].in_flight,
                            state: views[i].state,
                        })
                        .collect(),
                )
            }
        }
    }

    /// The error for a request that waited the whole limit: it says what it waited for.
    fn timed_out(&self, idx: usize, seq: u64) -> Error {
        let sched = self.sched.lock().unwrap();
        let (views, _) = self.views();
        let ahead = sched.queue.ahead(seq);
        let wait = self.wait_for(&sched.queue, idx, &views);
        let mut why = match &wait {
            Wait::Loading => "it is still loading".to_owned(),
            Wait::Slots(Some(1)) => "its one parallel slot is in use".to_owned(),
            Wait::Slots(Some(n)) => format!("its {n} parallel slots are in use"),
            Wait::Slots(None) => "it had no free slot".to_owned(),
            Wait::Room(out) => {
                let busy: Vec<String> = out
                    .iter()
                    .filter(|b| b.in_flight > 0 || b.state == State::Loading)
                    .map(|b| match b.in_flight {
                        0 => format!("`{}` (loading)", b.model),
                        1 => format!("`{}` (1 request in flight)", b.model),
                        n => format!("`{}` ({n} requests in flight)", b.model),
                    })
                    .collect();
                if busy.is_empty() {
                    "it waits for memory that other models are freeing".to_owned()
                } else {
                    format!(
                        "it does not fit beside {}, which must finish first",
                        busy.join(" and ")
                    )
                }
            }
        };
        match ahead {
            0 => {}
            1 => why.push_str(", and 1 request is ahead of it"),
            n => why.push_str(&format!(", and {n} requests are ahead of it")),
        }
        Error::Timeout {
            name: self.models[idx].spec.name.clone(),
            limit: self.queue_timeout,
            why,
            loading: wait == Wait::Loading,
        }
    }

    /// The models as the queue sees them, and the port of each.
    fn views(&self) -> (Vec<ModelView>, Vec<Option<u16>>) {
        self.models
            .iter()
            .map(|m| {
                let slot = m.slot.lock().unwrap();
                let view = ModelView {
                    state: slot.state,
                    in_flight: m.in_flight.load(Ordering::SeqCst),
                    slots: m.slots,
                    bytes: m.spec.bytes,
                    last_used: m.lru.load(Ordering::SeqCst),
                    keep_warm: m.spec.keep_warm,
                    group: m.group,
                };
                (view, slot.port)
            })
            .unzip()
    }

    /// Let the queue decide what can happen now, and do it: answer requests, launch models,
    /// stop idle models to make room. Called after every event the queue cares about. It
    /// never waits: a stop or a load finishes later, and that change pumps again.
    fn pump(self: &Arc<Self>) {
        let mut sched = self.sched.lock().unwrap();
        if sched.closed {
            for seq in sched.queue.drain() {
                if let Some(w) = sched.answer.remove(&seq) {
                    let _ = w.tx.send(Err(Error::Closed));
                }
            }
            return;
        }
        let (mut views, ports) = self.views();
        for action in sched.queue.step(&mut views, self.opts.budget) {
            match action {
                Action::Grant { seq, model } => {
                    let m = &self.models[model];
                    let (Some(w), Some(port)) = (sched.answer.remove(&seq), ports[model]) else {
                        continue;
                    };
                    m.in_flight.fetch_add(1, Ordering::SeqCst);
                    m.lru
                        .store(self.tick.fetch_add(1, Ordering::SeqCst), Ordering::SeqCst);
                    if w.tx.send(Ok(port)).is_err() {
                        // The request left; its ticket pumps again once we are done here.
                        m.in_flight.fetch_sub(1, Ordering::SeqCst);
                    }
                }
                Action::Fail { seq, model } => {
                    let m = &self.models[model];
                    let reason = m.slot.lock().unwrap().error.clone().unwrap_or_default();
                    if let Some(w) = sched.answer.remove(&seq) {
                        let _ = w.tx.send(Err(Error::Failed {
                            name: m.spec.name.clone(),
                            reason,
                            log: m.spec.launch.log.display().to_string(),
                        }));
                    }
                }
                Action::Refuse {
                    seq,
                    model,
                    need,
                    available,
                } => {
                    if let Some(w) = sched.answer.remove(&seq) {
                        let _ = w.tx.send(Err(Error::CannotFit {
                            name: self.models[model].spec.name.clone(),
                            need,
                            available,
                        }));
                    }
                }
                Action::Launch { model } => {
                    let (tx, rx) = watch::channel(false);
                    {
                        let mut s = self.models[model].slot.lock().unwrap();
                        s.state = State::Loading;
                        s.loading_since = Instant::now();
                        s.error = None;
                        s.stop = Some(tx);
                    }
                    self.models[model].changed.notify_waiters();
                    self.emit(|| Event::Loading {
                        model: self.models[model].spec.name.clone(),
                        // The oldest request for the model is the one that started it.
                        cause: sched
                            .answer
                            .iter()
                            .filter(|(_, w)| w.model == model)
                            .min_by_key(|(seq, _)| **seq)
                            .map_or(Cause::Request, |(_, w)| w.cause.clone()),
                        bytes: self.models[model].spec.bytes,
                    });
                    tokio::spawn(Arc::clone(self).instance(model, rx));
                }
                Action::Stop { model, to_load } => {
                    let name = &self.models[model].spec.name;
                    tracing::info!(
                        "evicting {name} to make room for {}",
                        self.models[to_load].spec.name
                    );
                    self.metrics.eviction(name);
                    self.emit(|| Event::Unloading {
                        model: name.clone(),
                        why: Unload::Evicted(self.models[to_load].spec.name.clone()),
                    });
                    self.begin_stop(model);
                }
            }
        }
    }

    /// Tell a model's process to stop, without waiting for it. A ready model takes no new
    /// requests from here on.
    fn begin_stop(&self, idx: usize) {
        let mut s = self.models[idx].slot.lock().unwrap();
        if matches!(s.state, State::Ready | State::Loading) {
            s.state = State::Stopping;
        }
        if let Some(tx) = &s.stop {
            let _ = tx.send(true);
        }
    }

    /// Load `name` now and wait until it is ready or failed. It takes its turn in the queue
    /// like a request, so models that are serving finish first. A `failed` model gets a
    /// fresh set of restarts.
    pub async fn swap(self: &Arc<Self>, name: &str) -> Result<(), Error> {
        self.load(name, Cause::Swap).await
    }

    /// [`Supervisor::swap`] for the models that `up` loads at the start.
    pub(crate) async fn preload(self: &Arc<Self>, name: &str) -> Result<(), Error> {
        let grouped = self.models[self.index(name)?].group;
        let cause = match &self.group {
            Some(g) if grouped => Cause::Group(g.name.clone()),
            _ => Cause::KeepWarm,
        };
        self.load(name, cause).await
    }

    /// [`Supervisor::swap`], with the reason for the load.
    pub async fn load(self: &Arc<Self>, name: &str, cause: Cause) -> Result<(), Error> {
        let idx = self.index(name)?;
        let state = self.models[idx].slot.lock().unwrap().state;
        if state == State::Failed {
            self.unload(name).await?;
        }
        drop(self.acquire_for(name, cause).await?);
        Ok(())
    }

    /// One model's process lifecycle: start, wait ready, watch, restart, stop.
    async fn instance(self: Arc<Self>, idx: usize, mut stop: watch::Receiver<bool>) {
        let m = &self.models[idx];
        let name = m.spec.name.clone();
        loop {
            let started = Instant::now();
            let port = match process::free_port() {
                Ok(p) => p,
                Err(e) => return self.fail(idx, format!("no free port: {e}")),
            };
            let mut child = match process::spawn(&m.spec.launch, port) {
                Ok(c) => c,
                Err(e) => {
                    return self.fail(
                        idx,
                        format!("cannot start `{}`: {e}", m.spec.launch.argv[0]),
                    );
                }
            };
            self.set(idx, |s| s.pid = child.id());
            let ready = tokio::select! {
                r = process::wait_ready(&self.http, &mut child, port, &m.spec.launch.ready_path, self.opts.load_timeout) => r,
                _ = stop.changed() => {
                    child.stop(self.patience()).await;
                    return self.stopped(idx);
                }
            };
            let exit = match ready {
                Ok(()) => {
                    let took = started.elapsed();
                    self.metrics.loaded(&name, took, m.spec.bytes);
                    tracing::info!(
                        "{name} ready on port {port} after {:.1}s",
                        took.as_secs_f64()
                    );
                    self.emit(|| Event::Ready {
                        model: name.clone(),
                        took,
                    });
                    self.set(idx, |s| {
                        s.state = State::Ready;
                        s.port = Some(port);
                        s.last_used = Instant::now();
                    });
                    self.memory_changed.store(true, Ordering::SeqCst);
                    tokio::select! {
                        status = child.wait() => {
                            // Its memory is free from here until a restart is ready.
                            self.metrics.unloaded(&name);
                            format!("exited unexpectedly ({})", status.map_or("unknown".into(), |s| s.to_string()))
                        }
                        _ = stop.changed() => {
                            self.set(idx, |s| s.state = State::Stopping);
                            child.stop(self.patience()).await;
                            return self.stopped(idx);
                        }
                    }
                }
                Err(NotReady::Exited(Some(code))) => {
                    format!("exited before ready (exit code {code})")
                }
                Err(NotReady::Exited(None)) => {
                    "exited before ready (killed by a signal)".to_owned()
                }
                Err(NotReady::Timeout) => {
                    child.stop(self.patience()).await;
                    format!("not ready after {}s", self.opts.load_timeout.as_secs())
                }
            };
            if self.is_stopping() {
                // A runtime that ends now is not started again.
                self.report_unload(idx, Unload::Shutdown);
                return self.stopped(idx);
            }
            let restarts = {
                let mut s = m.slot.lock().unwrap();
                s.port = None;
                s.pid = None;
                if s.restarts < self.opts.max_restarts {
                    s.restarts += 1;
                    Some(s.restarts)
                } else {
                    None
                }
            };
            let Some(restarts) = restarts else {
                tracing::info!("{name} {exit}; giving up");
                return self.fail(
                    idx,
                    format!("{exit}; gave up after {} restarts", self.opts.max_restarts),
                );
            };
            tracing::info!(
                "{name} {exit}; restart {restarts}/{}",
                self.opts.max_restarts
            );
            let delay = self.opts.backoff * 2u32.pow(restarts.saturating_sub(1).min(6));
            self.emit(|| Event::Restarting {
                model: name.clone(),
                reason: exit,
                attempt: restarts,
                max: self.opts.max_restarts,
                delay,
                log: m.spec.launch.log.display().to_string(),
            });
            self.set(idx, |s| {
                s.state = State::Loading;
                s.loading_since = Instant::now();
            });
            tokio::select! {
                _ = tokio::time::sleep(delay) => {}
                _ = stop.changed() => return self.stopped(idx),
            }
        }
    }

    fn fail(self: &Arc<Self>, idx: usize, reason: String) {
        let spec = &self.models[idx].spec;
        self.metrics.unloaded(&spec.name);
        self.emit(|| Event::Failed {
            model: spec.name.clone(),
            reason: reason.clone(),
            log: spec.launch.log.display().to_string(),
        });
        self.set(idx, |s| {
            s.state = State::Failed;
            s.error = Some(reason);
            s.port = None;
            s.pid = None;
            s.stop = None;
        });
        self.process_gone(&spec.name);
    }

    fn stopped(self: &Arc<Self>, idx: usize) {
        self.metrics.unloaded(&self.models[idx].spec.name);
        self.set(idx, |s| {
            s.state = State::Stopped;
            s.port = None;
            s.pid = None;
            s.stop = None;
        });
        self.process_gone(&self.models[idx].spec.name);
    }

    /// The numbers of a process that ended are not those of the next one.
    fn process_gone(&self, name: &str) {
        self.metrics.resources.set(name, None);
        self.memory_changed.store(true, Ordering::SeqCst);
    }

    async fn stop_idx(&self, idx: usize) {
        let m = &self.models[idx];
        loop {
            let notified = m.changed.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            let done = {
                let mut s = m.slot.lock().unwrap();
                match s.state {
                    State::Stopped => true,
                    State::Failed => {
                        // Clear the failure so the next request may try again.
                        s.state = State::Stopped;
                        s.restarts = 0;
                        true
                    }
                    _ => {
                        if let Some(tx) = &s.stop {
                            let _ = tx.send(true);
                        }
                        false
                    }
                }
            };
            if done {
                return;
            }
            notified.await;
        }
    }

    /// Say that a model is about to be unloaded, if it is loaded and nobody said so yet.
    fn report_unload(&self, idx: usize, why: Unload) {
        let m = &self.models[idx];
        let state = m.slot.lock().unwrap().state;
        if matches!(state, State::Loading | State::Ready) {
            self.emit(|| Event::Unloading {
                model: m.spec.name.clone(),
                why,
            });
        }
    }

    /// Unload a model now, also when it is serving (also clears a `failed` state).
    pub async fn unload(&self, name: &str) -> Result<(), Error> {
        let idx = self.index(name)?;
        self.models[idx].held.store(true, Ordering::SeqCst);
        self.report_unload(idx, Unload::Asked);
        self.stop_idx(idx).await;
        Ok(())
    }

    /// Refuse the requests that wait and every later one, then stop every model.
    pub async fn shutdown(self: &Arc<Self>) {
        self.sched.lock().unwrap().closed = true;
        self.pump();
        let all = 0..self.models.len();
        for i in all.clone() {
            self.report_unload(i, Unload::Shutdown);
            self.begin_stop(i);
        }
        futures_util::future::join_all(all.map(|i| self.stop_idx(i))).await;
    }

    /// Unload idle models; run periodically.
    pub async fn reap_idle(&self) {
        for (i, m) in self.models.iter().enumerate() {
            let idle = m.spec.idle_unload.unwrap_or(self.opts.idle_unload);
            let expired = {
                // Under the queue lock, so no request is granted between the check and the stop.
                let sched = self.sched.lock().unwrap();
                let expired = {
                    let s = m.slot.lock().unwrap();
                    s.state == State::Ready
                        && !m.spec.keep_warm
                        && !m.group
                        && !idle.is_zero()
                        && m.in_flight.load(Ordering::SeqCst) == 0
                        && sched.queue.depth(i) == 0
                        && s.last_used.elapsed() >= idle
                };
                if expired {
                    self.report_unload(i, Unload::Idle(idle));
                    self.begin_stop(i);
                }
                expired
            };
            if expired {
                tracing::info!("unloading {} after {}s idle", m.spec.name, idle.as_secs());
                self.stop_idx(i).await;
            }
        }
    }

    /// Bring back the models of the active group that made room for a model outside it;
    /// run periodically. A member returns at once when it fits beside what is loaded, else
    /// when nobody waits and no outside model was used for `return_after`. It takes its turn
    /// in the queue, like a request. A member that failed or that the user unloaded stays out.
    pub fn restore_group(self: &Arc<Self>) {
        let Some(group) = &self.group else { return };
        let missing: Vec<String> = {
            let sched = self.sched.lock().unwrap();
            if sched.closed || sched.queue.waiting() > 0 {
                return;
            }
            let (views, _) = self.views();
            let missing: Vec<usize> = (0..views.len())
                .filter(|&i| {
                    let m = &self.models[i];
                    m.group && views[i].state == State::Stopped && !m.held.load(Ordering::SeqCst)
                })
                .collect();
            let resident =
                |v: &ModelView| matches!(v.state, State::Ready | State::Loading | State::Stopping);
            let held: u64 = views.iter().filter(|v| resident(v)).map(|v| v.bytes).sum();
            let need: u64 = missing.iter().map(|&i| views[i].bytes).sum();
            let outsiders_idle = self.models.iter().zip(&views).all(|(m, v)| {
                m.group
                    || !resident(v)
                    || (v.state == State::Ready
                        && v.in_flight == 0
                        && m.slot.lock().unwrap().last_used.elapsed() >= group.return_after)
            });
            if held + need > self.opts.budget && !outsiders_idle {
                return;
            }
            missing
                .into_iter()
                .map(|i| self.models[i].spec.name.clone())
                .collect()
        };
        for name in missing {
            tracing::info!("group {}: loading {name}", group.name);
            let sup = Arc::clone(self);
            let cause = Cause::Group(group.name.clone());
            tokio::spawn(async move {
                match sup.acquire_for(&name, cause).await {
                    Ok(lease) => drop(lease),
                    Err(e) => {
                        tracing::info!("group: {e}");
                        // Trying again each second would not make it fit.
                        if let (Error::CannotFit { .. }, Ok(i)) = (e, sup.index(&name)) {
                            sup.models[i].held.store(true, Ordering::SeqCst);
                        }
                    }
                }
            });
        }
    }

    pub fn status(&self) -> Vec<Status> {
        self.models
            .iter()
            .map(|m| {
                let s = m.slot.lock().unwrap();
                let resident = matches!(s.state, State::Ready | State::Loading | State::Stopping);
                Status {
                    name: m.spec.name.clone(),
                    state: s.state,
                    pid: s.pid,
                    port: s.port,
                    resident_bytes: if resident { m.spec.bytes } else { 0 },
                    restarts: s.restarts,
                    in_flight: m.in_flight.load(Ordering::SeqCst),
                    slots: m.slots,
                    keep_warm: m.spec.keep_warm,
                    group: self
                        .group
                        .as_ref()
                        .filter(|_| m.group)
                        .map(|g| g.name.clone()),
                    error: s.error.clone(),
                    log: m.spec.launch.log.display().to_string(),
                }
            })
            .collect()
    }
}
