//! The Served screen: the server, live. It shows what the server does now, each model's
//! speed, load and memory, and the events that `up` prints, and it starts, loads, unloads
//! and stops.
//!
//! The server is its own process, so it goes on when this program ends. Its numbers come
//! from `/loadmaster/status` and its events from `/loadmaster/events` (ADR 0034).

use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::Child;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use loadmaster_lock::Lockfile;
use loadmaster_serve::State as ModelState;
use loadmaster_serve::event_log::Logged;
use loadmaster_serve::events::{Activity, Event, ModelActivity};
use loadmaster_serve::memory::Memory;
use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::text::{Line, Span, Text};
use ratatui::widgets::{Cell, Paragraph, Row, Table, TableState};
use serde_json::Value;

use super::dialog::{Act, Dialog};
use super::widgets::{self, bold, ctx_label, fg, g1, hint_lines, pal};
use super::{App, Msg, Overlay, Screen, short_path};
use crate::cmd::console::text;
use crate::cmd::report::llama_log::{self, Kind, LoadLog};
use crate::ui::{self, Style};

/// How often the server is asked for its numbers: while this screen shows, and otherwise.
const POLL: Duration = Duration::from_secs(1);
const POLL_HIDDEN: Duration = Duration::from_secs(4);
/// Before the events are asked for again, after the answer broke off.
const FOLLOW_AGAIN: Duration = Duration::from_secs(3);
/// How often the logs of the loaded models are read for their buffer sizes.
const LOGS: Duration = Duration::from_secs(5);
/// Events that are kept, as many as the server keeps.
const EVENTS: usize = 500;
/// The end of a log file that is shown.
const LOG_TAIL: u64 = 64 * 1024;

/// Here a key does what Ctrl-C does in the terminal of `up`.
const STOP_KEY: &str = "d stops at once";

const ANSI: Style = Style {
    color: true,
    wrap: false,
};

/// What the panel below the table shows on a small terminal.
#[derive(Default, Clone, Copy, PartialEq, Eq, Debug)]
enum Panel {
    #[default]
    Activity,
    Memory,
    Entry,
}

/// The server stops and lets the running responses finish until `until`.
struct Stopping {
    until: Option<SystemTime>,
}

#[derive(Default)]
pub(super) struct State {
    lock: Option<Lockfile>,
    lock_err: Option<String>,
    /// The supervisor's `/loadmaster/status`, by model name.
    status: HashMap<String, Value>,
    memory: Option<Memory>,
    /// Whether a supervisor answered the last poll (`None` before the first).
    running: Option<bool>,
    polling: bool,
    last_poll: Option<Instant>,
    table: TableState,
    panel: Panel,
    /// The server that this program started, and since when it is starting.
    child: Option<Child>,
    starting: Option<Instant>,
    stopping: Option<Stopping>,
    events: VecDeque<Logged>,
    /// The events that are skipped at the end, to read older ones.
    back: usize,
    /// The number of the thread that reads the events now.
    reader: Option<u64>,
    follow_after: Option<Instant>,
    events_err: Option<String>,
    /// `x` was pressed once on this model; a second `x` removes it.
    confirm_remove: Option<String>,
    /// What each running model's log says it allocated, by model name.
    logs: HashMap<String, LoadLog>,
    reading: bool,
    logs_read: Option<Instant>,
}

fn base_url(l: &Lockfile) -> String {
    text::url(&l.proxy.listen)
}

fn up_log() -> PathBuf {
    super::super::state_dir().join("logs").join("up.log")
}

/// The last lines of a log file.
fn tail(path: &Path) -> std::io::Result<String> {
    let mut f = std::fs::File::open(path)?;
    let from = f.metadata()?.len().saturating_sub(LOG_TAIL);
    f.seek(SeekFrom::Start(from))?;
    let mut bytes = Vec::new();
    f.take(LOG_TAIL).read_to_end(&mut bytes)?;
    let text = String::from_utf8_lossy(&bytes);
    // The first line may have lost its start.
    let text = match from {
        0 => &text[..],
        _ => text.split_once('\n').map_or("", |(_, rest)| rest),
    };
    Ok(text.replace('\r', "\n").replace('\t', "    "))
}

impl State {
    fn is_up(&self) -> bool {
        self.running == Some(true)
    }

    fn state_of(&self, name: &str) -> Option<ModelState> {
        serde_json::from_value(self.status.get(name)?["state"].clone()).ok()
    }

    fn number(&self, name: &str, group: &str, key: &str) -> Option<f64> {
        self.status.get(name)?[group][key].as_f64()
    }

    /// Requests at a model's backend.
    fn requests(&self, name: &str) -> usize {
        self.number(name, "traffic", "requests").unwrap_or(0.0) as usize
    }

    /// The time of the newest load of a model that is loading.
    fn loading_since(&self, name: &str) -> Option<SystemTime> {
        self.events.iter().rev().find_map(|l| match &l.event {
            Event::Loading { model, .. } if model == name => {
                Some(UNIX_EPOCH + Duration::from_millis(l.at_ms))
            }
            _ => None,
        })
    }

    /// What the server does now, for the same line that `up` shows.
    fn activity(&self) -> Activity {
        let models = self.lock.iter().flat_map(|l| &l.models);
        Activity {
            stopping: self.stopping.is_some(),
            grace_left: self.stopping.as_ref().and_then(|s| {
                s.until?
                    .duration_since(SystemTime::now())
                    .ok()
                    .filter(|d| !d.is_zero())
            }),
            models: models
                .filter_map(|m| {
                    let state = self.state_of(&m.name)?;
                    let since = self.loading_since(&m.name);
                    Some(ModelActivity {
                        name: m.name.clone(),
                        state,
                        loading_for: (state == ModelState::Loading)
                            .then(|| since?.elapsed().ok())
                            .flatten(),
                        waiting: self.number(&m.name, "queue", "waiting").unwrap_or(0.0) as usize,
                        requests: self.requests(&m.name),
                        tok_s: self.number(&m.name, "traffic", "tok_s"),
                        bytes: self.status[&m.name]["resident_bytes"].as_u64().unwrap_or(0),
                        measured: self.memory.as_ref().and_then(|x| x.of(&m.name)),
                    })
                })
                .collect(),
        }
    }
}

impl App {
    pub(super) fn served_reload(&mut self) {
        let s = &mut self.served;
        match Lockfile::load(&self.lock_path) {
            Ok(l) => {
                s.lock = Some(l);
                s.lock_err = None;
            }
            Err(e) => {
                s.lock = None;
                s.lock_err = self.lock_path.exists().then(|| e.to_string());
            }
        }
        let n = s.lock.as_ref().map_or(0, |l| l.models.len());
        match s.table.selected() {
            _ if n == 0 => s.table.select(None),
            None => s.table.select(Some(0)),
            Some(i) if i >= n => s.table.select(Some(n - 1)),
            Some(_) => {}
        }
    }

    /// Ask for the numbers at the next tick.
    pub(super) fn served_poll_now(&mut self) {
        self.served.last_poll = None;
    }

    /// The URL of a server that goes on after this program ends.
    pub(super) fn served_stays(&self) -> Option<String> {
        let s = &self.served;
        (s.is_up() && s.stopping.is_none() || s.starting.is_some())
            .then(|| s.lock.as_ref().map(base_url))
            .flatten()
    }

    pub(super) fn served_tick(&mut self) {
        self.served_child();
        let every = if self.screen == Screen::Served || self.served.starting.is_some() {
            POLL
        } else {
            POLL_HIDDEN
        };
        let s = &mut self.served;
        let Some(lock) = &s.lock else { return };
        let base = base_url(lock);
        // The events of the server that answers, once.
        if s.is_up()
            && s.reader.is_none()
            && s.follow_after.is_none_or(|t| t.elapsed() > FOLLOW_AGAIN)
        {
            self.served_follow(&base);
        }
        let s = &mut self.served;
        if s.polling || s.last_poll.is_some_and(|t| t.elapsed() < every) {
            return;
        }
        s.polling = true;
        s.last_poll = Some(Instant::now());
        let url = format!("{base}/loadmaster/status");
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let r = reqwest::blocking::Client::builder()
                .timeout(Duration::from_secs(2))
                .build()
                .and_then(|c| c.get(&url).send())
                .and_then(|r| r.error_for_status())
                .and_then(|r| r.json::<Value>())
                .map(|v| v.as_array().cloned().unwrap_or_default())
                .map_err(|e| e.to_string());
            let _ = tx.send(Msg::Status(r));
        });
    }

    /// Read the server's events on a thread until it ends.
    fn served_follow(&mut self, base: &str) {
        let reader = self.id();
        let s = &mut self.served;
        s.reader = Some(reader);
        s.follow_after = Some(Instant::now());
        s.events_err = None;
        let url = format!("{base}/loadmaster/events?follow=true");
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let read = || -> Result<(), String> {
                let r = reqwest::blocking::Client::builder()
                    .connect_timeout(Duration::from_secs(2))
                    .timeout(None)
                    .build()
                    .and_then(|c| c.get(&url).send())
                    .map_err(|e| e.to_string())?;
                if r.status().as_u16() == 404 {
                    return Err(
                        "this server was started by an older loadmaster, which does not tell its events"
                            .to_owned(),
                    );
                }
                for line in BufReader::new(r).lines() {
                    let line = line.map_err(|e| e.to_string())?;
                    if let Ok(e) = serde_json::from_str::<Logged>(&line)
                        && tx.send(Msg::Event(reader, Box::new(e))).is_err()
                    {
                        break;
                    }
                }
                Ok(())
            };
            let why = read().err();
            let _ = tx.send(Msg::EventsEnd(reader, why));
        });
    }

    pub(super) fn served_event(&mut self, reader: u64, e: Logged) {
        let s = &mut self.served;
        if s.reader != Some(reader) {
            return;
        }
        // The first event of an answer: the list starts again.
        if s.events.back().is_none_or(|l| e.seq <= l.seq) {
            s.events.clear();
            s.back = 0;
        }
        match &e.event {
            Event::Stopping {
                in_flight, grace, ..
            } => {
                let at = UNIX_EPOCH + Duration::from_millis(e.at_ms);
                s.stopping = Some(Stopping {
                    until: (*in_flight > 0).then(|| at + *grace),
                });
            }
            Event::Cutting { .. } => s.stopping = Some(Stopping { until: None }),
            // Something loaded, failed or went: the numbers changed.
            Event::Ready { .. } | Event::Failed { .. } | Event::Unloading { .. } => {
                s.last_poll = None;
            }
            _ => {}
        }
        if s.events.len() == EVENTS {
            s.events.pop_front();
        }
        s.events.push_back(e);
        if s.back > 0 {
            // Stay on the event that is being read.
            s.back = (s.back + 1).min(s.events.len());
        }
    }

    pub(super) fn served_events_end(&mut self, reader: u64, why: Option<String>) {
        let s = &mut self.served;
        if s.reader != Some(reader) {
            return;
        }
        s.reader = None;
        s.follow_after = Some(Instant::now());
        s.events_err = why;
        s.last_poll = None;
        if s.stopping.is_some() {
            self.served_gone();
            self.say("the server stopped");
        }
    }

    fn served_gone(&mut self) {
        let s = &mut self.served;
        s.running = Some(false);
        s.stopping = None;
        s.status.clear();
        s.logs.clear();
        s.memory = None;
    }

    /// Look at the server that this program started: it may have ended.
    fn served_child(&mut self) {
        let Some(child) = &mut self.served.child else {
            return;
        };
        let Ok(Some(status)) = child.try_wait() else {
            return;
        };
        self.served.child = None;
        self.served.last_poll = None;
        if self.served.starting.take().is_some() {
            let path = up_log();
            let log = tail(&path).unwrap_or_default();
            self.warn(format!(
                "the server did not start ({status}); its log is {}",
                path.display()
            ));
            if !self.may_open_on(super::Screen::Served) {
                return;
            }
            let mut text = widgets::ansi_text(log.trim_end());
            text.lines.extend([
                Line::raw(""),
                Line::from(Span::styled(
                    format!("This is all of {}.", path.display()),
                    fg(pal::MUTED),
                )),
            ]);
            self.overlay = Some(Overlay {
                title: "the server did not start".into(),
                text,
                scroll: 0,
            });
        } else if !status.success() {
            self.warn(format!(
                "the server ended ({status}); its log is {}",
                up_log().display()
            ));
        }
    }

    pub(super) fn served_status(&mut self, r: Result<Vec<Value>, String>) {
        let s = &mut self.served;
        s.polling = false;
        let v = match r {
            Ok(v) => v,
            Err(_) => {
                // While it stops it answers no more; the events say when it has ended.
                if s.stopping.is_none() || s.reader.is_none() {
                    self.served_gone();
                }
                return;
            }
        };
        s.running = Some(true);
        s.memory = v
            .first()
            .and_then(|m| serde_json::from_value(m["memory"].clone()).ok());
        s.status = v
            .into_iter()
            .filter_map(|m| Some((m["name"].as_str()?.to_owned(), m)))
            .collect();
        // Read the logs of the loaded models off the UI thread: the buffers of each
        // device are only there.
        if !s.reading && s.logs_read.is_none_or(|t| t.elapsed() > LOGS) {
            let logs: Vec<(String, String)> = s
                .status
                .iter()
                .filter(|(_, v)| v["pid"].is_u64())
                .filter_map(|(n, v)| Some((n.clone(), v["log"].as_str()?.to_owned())))
                .collect();
            s.reading = true;
            let tx = self.tx.clone();
            std::thread::spawn(move || {
                let logs = logs
                    .into_iter()
                    .filter_map(|(n, path)| {
                        Some((n, llama_log::parse(&std::fs::read_to_string(path).ok()?)))
                    })
                    .collect();
                let _ = tx.send(Msg::Logs(logs));
            });
        }
        if self.served.starting.take().is_some() {
            let url = self.served.lock.as_ref().map(base_url).unwrap_or_default();
            self.say(format!("the server answers on {url}"));
        }
    }

    #[cfg(test)]
    pub(super) fn served_names(&self) -> Vec<String> {
        self.served
            .lock
            .iter()
            .flat_map(|l| l.models.iter().map(|m| m.name.clone()))
            .collect()
    }

    pub(super) fn served_logs(&mut self, logs: HashMap<String, LoadLog>) {
        self.served.reading = false;
        self.served.logs_read = Some(Instant::now());
        self.served.logs = logs;
    }

    /// The names of the models that hold memory now.
    pub(super) fn served_loaded(&self) -> Vec<String> {
        let s = &self.served;
        let mut names: Vec<String> = s
            .status
            .keys()
            .filter(|n| matches!(s.state_of(n), Some(ModelState::Ready | ModelState::Loading)))
            .cloned()
            .collect();
        names.sort();
        names
    }

    /// The supervisor's newest measurement of a loaded model (ADR 0020).
    fn measured(&self, name: &str) -> Option<&Value> {
        let r = &self.served.status.get(name)?["resources"];
        (r["sampled"] == true).then_some(r)
    }

    /// The selected entry's CPU/GPU split as launched, and, while it runs, what it really
    /// uses: its process and the buffers its log reports per device.
    fn served_allocation(&self, m: &loadmaster_lock::Model) -> Vec<Line<'static>> {
        let mut lines = Vec::new();
        let label = |k: &str| Span::styled(format!(" {k:<9}"), fg(pal::MUTED));
        // The split from the frozen flags, drawn one cell per layer.
        let n_layer = self
            .models
            .models
            .iter()
            .find(|x| loadmaster_lock::source_string(&x.info.source, &x.info.path) == m.source)
            .map(|x| x.info.n_layer);
        if m.runtime == "llama.cpp"
            && let Some(n) = n_layer
        {
            let (pl, split) = super::live::flags_placement(&m.flags, n);
            let (devs, experts) = super::layers::layer_map(pl, n, &split);
            let mut spans = vec![label("split")];
            for (il, d) in devs.iter().enumerate() {
                let c = super::layers::dev_color(*d);
                let cell = if *d == super::layers::Dev::Cpu {
                    "░"
                } else if experts.get(il).copied().unwrap_or(false) {
                    "▄"
                } else {
                    "█"
                };
                spans.push(Span::styled(cell, fg(c)));
            }
            let gpu = devs
                .iter()
                .filter(|d| **d != super::layers::Dev::Cpu)
                .count();
            spans.push(Span::styled(
                format!(
                    "  {gpu}/{} slots on GPU{}",
                    n + 1,
                    if pl.n_cpu_moe > 0 {
                        format!(", experts of {} layers on CPU", pl.n_cpu_moe)
                    } else {
                        String::new()
                    }
                ),
                fg(pal::TEXT),
            ));
            lines.push(Line::from(spans));
        }
        let Some(st) = self.served.status.get(&m.name) else {
            return lines;
        };
        if let Some(r) = self.measured(&m.name) {
            let percent = |v: &Value| {
                v.as_f64()
                    .map_or("unknown".to_owned(), |p| format!("{p:.0}%"))
            };
            let mut spans = vec![
                label("live"),
                Span::styled(format!("CPU {}", percent(&r["cpu_percent"])), bold(pal::OK)),
            ];
            for (what, key) in [
                ("memory", "memory_bytes"),
                ("GPU memory", "gpu_memory_bytes"),
            ] {
                if let Some(b) = r[key].as_u64() {
                    spans.push(Span::styled(
                        format!("  ·  {what} {} GiB", g1(b)),
                        fg(pal::TEXT),
                    ));
                }
            }
            spans.push(Span::styled(
                format!(
                    "  ·  GPU {}  ·  pid {}",
                    percent(&r["gpu_percent"]),
                    st["pid"].as_u64().unwrap_or(0)
                ),
                fg(pal::MUTED),
            ));
            lines.push(Line::from(spans));
        }
        match self.served.logs.get(&m.name) {
            Some(log) if !log.buffers.is_empty() || log.offloaded.is_some() => {
                let mut spans = vec![label("log")];
                if let Some((a, b)) = log.offloaded {
                    spans.push(Span::styled(
                        format!("offloaded {a}/{b} layers to GPU  "),
                        bold(pal::TEXT),
                    ));
                }
                let mut devices = log.devices();
                devices.push("CPU".into());
                for d in devices {
                    let mib = |k| log.mib(&d, k);
                    let total = mib(Kind::Model) + mib(Kind::Kv) + mib(Kind::Rs) + mib(Kind::Compute);
                    if total <= 0.0 {
                        continue;
                    }
                    spans.push(Span::styled(format!("{d} "), bold(pal::ACCENT)));
                    spans.push(Span::styled(
                        format!(
                            "{:.1} GiB (weights {:.1}, KV {:.1}, compute {:.1})  ",
                            total / 1024.0,
                            mib(Kind::Model) / 1024.0,
                            (mib(Kind::Kv) + mib(Kind::Rs)) / 1024.0,
                            mib(Kind::Compute) / 1024.0
                        ),
                        fg(pal::TEXT),
                    ));
                }
                lines.push(Line::from(spans));
            }
            Some(_) => lines.push(Line::from(vec![
                label("log"),
                Span::styled(
                    "no buffer sizes in the log; add `-lv 4` to this entry's flags to see each device's buffers",
                    fg(pal::MUTED),
                ),
            ])),
            None => {}
        }
        lines
    }

    fn served_selected(&self) -> Option<&loadmaster_lock::Model> {
        let l = self.served.lock.as_ref()?;
        l.models.get(self.served.table.selected()?)
    }

    /// Run a request to the supervisor on a thread; its outcome comes back as a message.
    fn served_admin(
        &self,
        path: String,
        timeout: Duration,
        ok: impl FnOnce(&Value) -> String + Send + 'static,
    ) {
        let Some(lock) = &self.served.lock else {
            return;
        };
        let url = format!("{}{path}", base_url(lock));
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let r = reqwest::blocking::Client::builder()
                .timeout(timeout)
                .build()
                .and_then(|c| c.post(&url).send())
                .map_err(|e| format!("no answer from the server: {e}"))
                .and_then(|resp| {
                    let status = resp.status();
                    let body: Value = resp.json().unwrap_or(Value::Null);
                    if status.is_success() {
                        Ok(ok(&body))
                    } else {
                        Err(body["error"]["message"]
                            .as_str()
                            .unwrap_or(status.as_str())
                            .to_owned())
                    }
                });
            let _ = tx.send(Msg::Done(r));
        });
    }

    pub(super) fn served_keys(&self) -> Vec<(&'static str, &'static str)> {
        let s = &self.served;
        let mut keys = match (s.running, &s.stopping) {
            (_, Some(_)) => vec![("d", "stop at once")],
            (Some(true), _) => vec![("⏎", "load"), ("o", "unload"), ("d", "stop")],
            _ => vec![("u", "start the server")],
        };
        keys.extend([
            ("v", "other panel"),
            ("L", "log"),
            ("x", "remove"),
            ("↑↓", "select"),
            ("?", "keys"),
        ]);
        keys
    }

    pub(super) fn served_key(&mut self, key: KeyEvent) {
        let confirm = self.served.confirm_remove.take();
        let n = self.served.lock.as_ref().map_or(0, |l| l.models.len());
        let mv = |s: &mut State, by: isize| {
            if n > 0 {
                let cur = s.table.selected().unwrap_or(0) as isize;
                s.table
                    .select(Some((cur + by).clamp(0, n as isize - 1) as usize));
            }
        };
        match key.code {
            KeyCode::Up | KeyCode::Char('k') => mv(&mut self.served, -1),
            KeyCode::Down | KeyCode::Char('j') => mv(&mut self.served, 1),
            KeyCode::PageUp => {
                let s = &mut self.served;
                s.back = (s.back + 5).min(s.events.len().saturating_sub(1));
            }
            KeyCode::PageDown => self.served.back = self.served.back.saturating_sub(5),
            KeyCode::End => self.served.back = 0,
            KeyCode::Char('v') => {
                self.served.panel = match self.served.panel {
                    Panel::Activity => Panel::Memory,
                    Panel::Memory => Panel::Entry,
                    Panel::Entry => Panel::Activity,
                };
            }
            KeyCode::Char('u') => self.served_ask_up(),
            KeyCode::Char('d') => self.served_ask_down(),
            KeyCode::Char('o') => {
                let Some(name) = self.served_selected().map(|m| m.name.clone()) else {
                    return;
                };
                let s = &self.served;
                match s.state_of(&name) {
                    None if !s.is_up() => self.warn("the server does not run: u starts it"),
                    None | Some(ModelState::Stopped) => self.warn(format!("{name} is not loaded")),
                    Some(_) if s.requests(&name) > 0 => {
                        let n = text::plural(s.requests(&name), "request");
                        self.dialog = Some(Dialog::confirm(
                            format!("unload {name}?"),
                            vec![Line::from(format!(
                                "It is answering {n} now. Unloading cuts the answer."
                            ))],
                            Act::Unload(name),
                        ));
                    }
                    Some(_) => self.served_unload(&name),
                }
            }
            KeyCode::Enter => {
                let Some(name) = self.served_selected().map(|m| m.name.clone()) else {
                    return;
                };
                let s = &self.served;
                if !s.is_up() {
                    return self.warn("the server does not run: u starts it");
                }
                if s.state_of(&name) == Some(ModelState::Ready) {
                    return self.say(format!("{name} is loaded already"));
                }
                let limit = s.lock.as_ref().map_or(300, |l| l.proxy.load_timeout_s);
                let done = format!("{name} is ready");
                self.served_admin(
                    format!("/loadmaster/swap/{name}"),
                    Duration::from_secs(limit + 30),
                    move |_| done,
                );
                self.say(format!("loading {name}…"));
            }
            KeyCode::Char('L') => {
                let Some(m) = self.served_selected() else {
                    return;
                };
                let log = self
                    .served
                    .status
                    .get(&m.name)
                    .and_then(|s| s["log"].as_str());
                let path = log.map_or_else(
                    || {
                        super::super::state_dir()
                            .join("logs")
                            .join(format!("{}.log", m.name))
                    },
                    PathBuf::from,
                );
                let text = match tail(&path) {
                    Ok(t) => t,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        format!("{} has no log yet: it was never loaded", m.name)
                    }
                    Err(e) => format!("{}: {e}", path.display()),
                };
                self.overlay = Some(Overlay {
                    title: format!("{} · {}", m.name, path.display()),
                    text: Text::raw(text),
                    scroll: usize::MAX / 2,
                });
            }
            KeyCode::Char('x') => {
                let Some(name) = self.served_selected().map(|m| m.name.clone()) else {
                    return;
                };
                if confirm.as_deref() == Some(name.as_str()) {
                    self.served_remove(&name);
                } else {
                    self.warn(format!("press x again to remove {name} from models.lock"));
                    self.served.confirm_remove = Some(name);
                }
            }
            _ => {}
        }
    }

    pub(super) fn served_unload(&mut self, name: &str) {
        let done = format!("{name} is unloaded; the next request for it loads it again");
        self.served_admin(
            format!("/loadmaster/unload/{name}"),
            Duration::from_secs(60),
            move |_| done,
        );
        self.say(format!("unloading {name}…"));
    }

    /// `u`: with groups in models.lock, ask which one to start with.
    fn served_ask_up(&mut self) {
        if self.refuse_pretend("the server") {
            return;
        }
        let s = &self.served;
        let Some(lock) = &s.lock else {
            let text = match &s.lock_err {
                Some(e) => format!("models.lock cannot be read: {e}"),
                None => "no models.lock yet: add a model on the Models screen with a".to_owned(),
            };
            return self.warn(text);
        };
        if s.is_up() || s.starting.is_some() {
            return self.warn("the server runs already");
        }
        if lock.models.is_empty() {
            return self.warn("models.lock has no model: add one on the Models screen with a");
        }
        if lock.groups.is_empty() {
            return self.served_up(None);
        }
        let mut items = vec![(
            "every model on its first request".to_owned(),
            Act::Start(None),
        )];
        items.extend(lock.groups.iter().map(|g| {
            (
                format!("group {}: load {} together", g.name, g.models.join(", ")),
                Act::Start(Some(g.name.clone())),
            )
        }));
        self.dialog = Some(Dialog::pick("start the server with", items));
    }

    /// Start `loadmaster up` as its own process, so it keeps serving after the TUI quits.
    pub(super) fn served_up(&mut self, group: Option<String>) {
        let r = (|| -> anyhow::Result<Child> {
            let log_path = up_log();
            std::fs::create_dir_all(log_path.parent().expect("the log is in a directory"))?;
            let log = std::fs::File::create(&log_path)?;
            let mut cmd = std::process::Command::new(&self.program);
            cmd.arg("up").arg("--lock").arg(&self.lock_path);
            if let Some(g) = &group {
                cmd.args(["--group", g]);
            }
            if let Some(file) = &self.hw.hw_file {
                cmd.arg("--hw-file").arg(file);
            }
            cmd.stdin(std::process::Stdio::null())
                .stdout(log.try_clone()?)
                .stderr(log);
            #[cfg(unix)]
            {
                use std::os::unix::process::CommandExt;
                // Its own process group: Ctrl-C in this terminal does not stop it.
                cmd.process_group(0);
            }
            Ok(cmd.spawn()?)
        })();
        match r {
            Ok(child) => {
                let s = &mut self.served;
                s.child = Some(child);
                s.starting = Some(Instant::now());
                s.events.clear();
                s.last_poll = None;
            }
            Err(e) => self.warn(format!("could not start `loadmaster up`: {e:#}")),
        }
    }

    fn served_ask_down(&mut self) {
        let s = &self.served;
        if s.stopping.is_some() {
            self.dialog = Some(Dialog::confirm(
                "stop at once?",
                vec![Line::from("The answers that still run are cut.")],
                Act::StopNow,
            ));
            return;
        }
        if !s.is_up() {
            return match s.starting {
                Some(_) => self.warn("the server is still starting"),
                None => self.warn("the server does not run"),
            };
        }
        let names: Vec<&String> = s.status.keys().collect();
        let running: usize = names.iter().map(|n| s.requests(n)).sum();
        let waiting: usize = names
            .iter()
            .map(|n| s.number(n, "queue", "waiting").unwrap_or(0.0) as usize)
            .sum();
        let mut lines = Vec::new();
        match running {
            0 => lines.push(Line::from("No answer runs now.")),
            n => lines.push(Line::from(format!(
                "{} now. The server lets the answers finish for some seconds, then cuts them.",
                match n {
                    1 => "1 answer runs".to_owned(),
                    n => format!("{n} answers run"),
                }
            ))),
        }
        if waiting > 0 {
            lines.push(Line::from(format!(
                "{} in the queue gets an error.",
                text::plural(waiting, "request")
            )));
        }
        let loaded = self.served_loaded();
        if !loaded.is_empty() {
            lines.push(Line::from(format!("Unloads {}.", loaded.join(", "))));
        }
        self.dialog = Some(Dialog::confirm("stop the server?", lines, Act::StopServer));
    }

    pub(super) fn served_down(&mut self) {
        self.served_admin(
            "/loadmaster/shutdown".into(),
            Duration::from_secs(5),
            |v| match (v["in_flight"].as_u64(), v["grace_s"].as_u64()) {
                (Some(n @ 1..), Some(grace)) => format!(
                    "stopping · waits up to {grace} s for {}",
                    text::plural(n as usize, "response")
                ),
                _ => "stopping".to_owned(),
            },
        );
    }

    /// What a second Ctrl-C does in the terminal of `up`.
    pub(super) fn served_stop_now(&mut self) {
        #[cfg(unix)]
        if let Some(pid) = self
            .served
            .child
            .as_ref()
            .and_then(|c| rustix::process::Pid::from_raw(c.id() as i32))
        {
            return match rustix::process::kill_process(pid, rustix::process::Signal::INT) {
                Ok(()) => self.say("stopping at once"),
                Err(e) => self.warn(format!("could not signal the server: {e}")),
            };
        }
        self.warn("this server was not started here: press Ctrl-C in its own terminal");
    }

    fn served_remove(&mut self, name: &str) {
        let r = (|| -> anyhow::Result<()> {
            let mut l = Lockfile::load(&self.lock_path)?;
            l.models.retain(|m| m.name != name);
            l.save(&self.lock_path, true)?;
            Ok(())
        })();
        match r {
            Ok(()) => {
                self.say(format!("removed {name} from {}", self.lock_path.display()));
                self.served_reload();
                self.models_mark_locked();
            }
            Err(e) => self.warn(format!("{e:#}")),
        }
    }

    /// The state of the server, in words that read without colour.
    fn served_badge(&self) -> Span<'static> {
        let s = &self.served;
        if s.stopping.is_some() {
            return Span::styled(" ◐ stopping ", bold(pal::WARN));
        }
        if s.starting.is_some() {
            return Span::styled(" ◐ starting ", bold(pal::WARN));
        }
        match s.running {
            Some(true) => Span::styled(" ● running ", bold(pal::OK)),
            Some(false) => Span::styled(" ○ stopped ", bold(pal::MUTED)),
            None => Span::styled(" … checking ", bold(pal::MUTED)),
        }
    }

    /// What happens now, in one line.
    fn served_now(&self, width: usize) -> Line<'static> {
        let s = &self.served;
        if let Some(t) = s.starting {
            return Line::from(vec![
                Span::styled(format!(" {} ", widgets::spinner(t)), bold(pal::ACCENT)),
                Span::styled(
                    format!(
                        "starting · {:.0} s · reads models.lock and each model file's header",
                        t.elapsed().as_secs_f64()
                    ),
                    fg(pal::TEXT),
                ),
            ]);
        }
        let url = s.lock.as_ref().map(base_url).unwrap_or_default();
        match s.running {
            Some(true) => {
                let a = s.activity();
                let line = text::live_line(&a, &url, width.saturating_sub(1))
                    .replace(text::STOP_AT_ONCE, STOP_KEY);
                Line::from(Span::styled(format!(" {line}"), bold(pal::TEXT)))
            }
            Some(false) => Line::from(vec![
                Span::styled(" Press ", fg(pal::MUTED)),
                Span::styled("u", bold(pal::ACCENT)),
                Span::styled(
                    " to serve these models on one OpenAI-compatible port.",
                    fg(pal::MUTED),
                ),
            ]),
            None => Line::from(Span::styled(
                format!(" asking {url} if a server runs there…"),
                fg(pal::MUTED),
            )),
        }
    }

    pub(super) fn served_draw(&mut self, f: &mut Frame, area: Rect) {
        let s = &self.served;
        let Some(lock) = &s.lock else {
            let lines = match &s.lock_err {
                Some(e) => {
                    let mut lines = hint_lines(
                        "This models.lock cannot be read. Correct it in an editor:",
                        &[],
                    );
                    lines.push(Line::from(Span::styled(format!("  {e}"), fg(pal::BAD))));
                    lines
                }
                None => hint_lines(
                    &format!("No {} here yet.", self.lock_path.display()),
                    &[
                        "It lists the models to serve, with their settings.",
                        "1. Press 1 for Models, select a model and press a to add it.",
                        "2. Come back with 2 and press u to start the server.",
                    ],
                ),
            };
            let w = usize::from(area.width.saturating_sub(2));
            let lines: Vec<Line> = lines.iter().flat_map(|l| widgets::wrap(l, w, 2)).collect();
            f.render_widget(Paragraph::new(lines).block(widgets::panel("served")), area);
            return;
        };
        let n = lock.models.len() as u16;
        let listen = base_url(lock);
        let room = area.height.saturating_sub(4);
        let [top, table_area, below] = Layout::vertical([
            Constraint::Length(4),
            Constraint::Length((n + 3).clamp(4, (room / 2).max(4))),
            Constraint::Min(3),
        ])
        .areas(area);

        let head = Line::from(vec![
            self.served_badge(),
            Span::styled(listen, bold(pal::TEXT)),
            Span::styled(
                format!(
                    "  · {} · planned on {}",
                    text::plural(lock.models.len(), "model"),
                    lock.host.gpu
                ),
                fg(pal::MUTED),
            ),
        ]);
        let now = self.served_now(usize::from(top.width.saturating_sub(2)));
        f.render_widget(
            Paragraph::new(vec![head, now]).block(widgets::panel(format!(
                "server · {}",
                short_path(&self.lock_path, usize::from(top.width.saturating_sub(16)))
            ))),
            top,
        );
        self.served_table(f, table_area);

        if below.width >= 130 && below.height >= 12 {
            let [left, right] =
                Layout::horizontal([Constraint::Percentage(54), Constraint::Percentage(46)])
                    .areas(below);
            let memory = self.served_memory(usize::from(right.width.saturating_sub(2)));
            let height = (memory.len() as u16 + 2).min(right.height.saturating_sub(5));
            let [mem, entry] =
                Layout::vertical([Constraint::Length(height), Constraint::Min(5)]).areas(right);
            self.served_panel(f, left, Panel::Activity, false);
            self.served_panel(f, mem, Panel::Memory, false);
            self.served_panel(f, entry, Panel::Entry, false);
        } else {
            self.served_panel(f, below, self.served.panel, true);
        }
    }

    fn served_table(&mut self, f: &mut Frame, area: Rect) {
        let s = &self.served;
        let Some(lock) = &s.lock else { return };
        let wide = area.width >= 120;
        let mut head = vec![
            "STATE", "NAME", "TOK/S", "1ST TOK", "REQ", "WAIT", "CPU", "GPU", "MEM", "PLAN",
        ];
        if wide {
            head.extend(["RUNTIME", "CTX", "PORT", "RESTARTS", "WARM", "VERIFY"]);
        }
        let right = |s: String, c| Cell::from(Line::from(Span::styled(s, c)).right_aligned());
        let header = Row::new(head.iter().enumerate().map(|(i, h)| {
            let span = Span::styled(*h, bold(pal::MUTED));
            // Numbers are on the right, and so are their headings.
            Cell::from(match i {
                2..=9 | 11..=13 => Line::from(span).right_aligned(),
                _ => Line::from(span),
            })
        }));
        let rows: Vec<Row> = lock
            .models
            .iter()
            .map(|m| {
                let st = s.status.get(&m.name);
                let state = s.state_of(&m.name);
                let (word, sc) = match state {
                    Some(ModelState::Ready) => ("● ready", pal::OK),
                    Some(ModelState::Loading) => ("◐ load", pal::WARN),
                    Some(ModelState::Stopping) => ("◐ unload", pal::WARN),
                    Some(ModelState::Failed) => ("✗ failed", pal::BAD),
                    Some(ModelState::Stopped) => ("○ idle", pal::MUTED),
                    None => ("-", pal::MUTED),
                };
                let num = |group: &str, key: &str| s.number(&m.name, group, key);
                let dash = || "-".to_owned();
                let live = num("traffic", "tok_s");
                let (speed, speed_style) = match (live, num("traffic", "last_tok_s")) {
                    (Some(x), _) => (format!("▶{x:.1}"), bold(pal::OK)),
                    (None, Some(x)) => (format!("{x:.1}"), fg(pal::MUTED)),
                    _ => (dash(), fg(pal::MUTED)),
                };
                let first = num("traffic", "last_ttft_ms").map_or(dash(), |ms| {
                    if ms < 10_000.0 {
                        format!("{ms:.0} ms")
                    } else {
                        format!("{:.0} s", ms / 1000.0)
                    }
                });
                let count = |x: Option<f64>| match x {
                    Some(x) if x > 0.0 => (format!("{x:.0}"), bold(pal::TEXT)),
                    Some(_) => ("0".to_owned(), fg(pal::MUTED)),
                    None => (dash(), fg(pal::MUTED)),
                };
                let (req, req_style) = count(num("traffic", "requests"));
                let (wait, wait_style) = count(num("queue", "waiting"));
                let used = self.measured(&m.name);
                let percent = |k: &str| {
                    used.and_then(|r| r[k].as_f64())
                        .map_or(dash(), |p| format!("{p:.0}%"))
                };
                let memory = s
                    .memory
                    .as_ref()
                    .and_then(|x| x.of(&m.name))
                    .map_or(dash(), g1);
                let plan = st
                    .and_then(|v| v["resident_bytes"].as_u64())
                    .filter(|b| *b > 0)
                    .map(g1)
                    .or(m.footprint_gb.map(|g| {
                        let headroom = loadmaster_lock::gb_to_bytes(lock.host.headroom_gb);
                        g1(crate::cmd::serve::planned_bytes(m, g, headroom))
                    }))
                    .unwrap_or_else(dash);
                let mut cells = vec![
                    Cell::from(Span::styled(word, bold(sc))),
                    Cell::from(Span::styled(m.name.clone(), bold(pal::TEXT))),
                    right(speed, speed_style),
                    right(first, fg(pal::TEXT)),
                    right(req, req_style),
                    right(wait, wait_style),
                    right(percent("cpu_percent"), fg(pal::TEXT)),
                    right(percent("gpu_percent"), fg(pal::TEXT)),
                    right(memory, fg(pal::TEXT)),
                    right(plan, fg(pal::MUTED)),
                ];
                if wide {
                    let int = |k: &str| {
                        st.and_then(|v| v[k].as_u64())
                            .map_or(dash(), |n| n.to_string())
                    };
                    let verdict = m.verify.as_ref().map(|v| v.verdict.clone());
                    let c = match verdict.as_deref() {
                        Some("pass") => pal::OK,
                        Some("partial") => pal::WARN,
                        Some(_) => pal::BAD,
                        None => pal::MUTED,
                    };
                    cells.extend([
                        Cell::from(Span::styled(m.runtime.clone(), fg(pal::MUTED))),
                        right(ctx_label(m.ctx), fg(pal::TEXT)),
                        right(int("port"), fg(pal::TEXT)),
                        right(int("restarts"), fg(pal::TEXT)),
                        Cell::from(if m.keep_warm { "yes" } else { "" }),
                        Cell::from(Span::styled(verdict.unwrap_or_else(dash), fg(c))),
                    ]);
                }
                Row::new(cells)
            })
            .collect();
        let mut widths = vec![
            Constraint::Length(8),
            Constraint::Min(8),
            Constraint::Length(6),
            Constraint::Length(7),
            Constraint::Length(3),
            Constraint::Length(4),
            Constraint::Length(5),
            Constraint::Length(4),
            Constraint::Length(5),
            Constraint::Length(5),
        ];
        if wide {
            widths.extend([
                Constraint::Length(9),
                Constraint::Length(5),
                Constraint::Length(5),
                Constraint::Length(8),
                Constraint::Length(4),
                Constraint::Length(8),
            ]);
        }
        let table = Table::new(rows, widths)
            .header(header)
            .block(
                widgets::panel("models").title_top(
                    Line::from(Span::styled(
                        " ▶ live, else the last answer · MEM, PLAN in GiB ",
                        fg(pal::MUTED),
                    ))
                    .right_aligned(),
                ),
            )
            .row_highlight_style(ratatui::style::Style::default().bg(pal::SEL_BG))
            .highlight_symbol(Span::styled("▌", fg(pal::ACCENT)));
        f.render_stateful_widget(table, area, &mut self.served.table);
    }

    fn served_panel(&self, f: &mut Frame, area: Rect, panel: Panel, one_of: bool) {
        let width = usize::from(area.width.saturating_sub(2));
        let room = usize::from(area.height.saturating_sub(2));
        let (title, mut lines) = match panel {
            Panel::Activity => ("activity", self.served_activity(width, room)),
            Panel::Memory => ("memory", self.served_memory(width)),
            Panel::Entry => ("entry", self.served_entry(width)),
        };
        let mut block = widgets::panel(title);
        if one_of {
            let names = [Panel::Activity, Panel::Memory, Panel::Entry]
                .map(|p| format!("{p:?}").to_lowercase());
            let others: Vec<&str> = names
                .iter()
                .map(String::as_str)
                .filter(|n| *n != title)
                .collect();
            block = block.title_top(
                Line::from(Span::styled(
                    format!(" v: {} ", others.join(", ")),
                    fg(pal::MUTED),
                ))
                .right_aligned(),
            );
        }
        if panel == Panel::Activity && self.served.back > 0 {
            block = block.title_bottom(Line::from(Span::styled(
                format!(" {} newer · PgDn, End ", self.served.back),
                fg(pal::WARN),
            )));
        }
        lines.truncate(room);
        f.render_widget(Paragraph::new(lines).block(block), area);
    }

    /// The newest events that fit, in the words of `up`.
    fn served_activity(&self, width: usize, room: usize) -> Vec<Line<'static>> {
        let s = &self.served;
        if s.events.is_empty() {
            return match (&s.events_err, s.running, s.starting) {
                (Some(e), Some(true), _) => hint_lines("The events cannot be read.", &[e]),
                (_, _, Some(_)) => hint_lines(
                    "The server starts.",
                    &["Its events show here: loads, requests, evictions, problems."],
                ),
                (_, Some(true), _) => hint_lines(
                    "Nothing happened yet.",
                    &["Send a request, or press Enter to load the selected model."],
                ),
                _ => hint_lines(
                    "The server does not run.",
                    &[
                        "Press u to start it. Loads, requests and problems then show here,",
                        "as `lm up` prints them.",
                    ],
                ),
            };
        }
        let names = text::name_width(
            s.lock
                .iter()
                .flat_map(|l| &l.models)
                .map(|m| m.name.as_str()),
        );
        let mut out: Vec<Vec<Line>> = Vec::new();
        let mut used = 0;
        for l in s.events.iter().rev().skip(s.back) {
            let hms = self.clock.hms(UNIX_EPOCH + Duration::from_millis(l.at_ms));
            let line = text::event_line(&hms, &l.event, names, ANSI, &ui::tilde)
                .replace(text::STOP_AT_ONCE, STOP_KEY);
            let lines: Vec<Line> = widgets::ansi_text(line.trim_end())
                .lines
                .iter()
                .flat_map(|l| widgets::wrap(l, width, 10))
                .collect();
            used += lines.len();
            if used > room {
                break;
            }
            out.push(lines);
        }
        out.into_iter().rev().flatten().collect()
    }

    /// The memory bar of `status`.
    fn served_memory(&self, width: usize) -> Vec<Line<'static>> {
        let s = &self.served;
        let (Some(m), Some(lock)) = (&s.memory, &s.lock) else {
            return hint_lines(
                "No memory to show: the server does not run.",
                &["Press u to start it. Each loaded model then has its part of the bar."],
            );
        };
        let names: Vec<&str> = lock.models.iter().map(|m| m.name.as_str()).collect();
        let bar = crate::cmd::status::memory::section(m, &names, width, ANSI);
        widgets::ansi_text(bar.trim_matches('\n'))
            .lines
            .iter()
            .flat_map(|l| widgets::wrap(l, width, 2))
            .collect()
    }

    /// The selected entry of models.lock.
    fn served_entry(&self, width: usize) -> Vec<Line<'static>> {
        let Some(m) = self.served_selected() else {
            return hint_lines(
                "models.lock has no model.",
                &["Press 1 for Models, select one and press a to add it."],
            );
        };
        let mut lines = Vec::new();
        if let Some(err) = self
            .served
            .status
            .get(&m.name)
            .and_then(|v| v["error"].as_str())
        {
            lines.push(Line::from(vec![
                Span::styled(" ✗ ", bold(pal::BAD)),
                Span::styled(format!("{err} · L shows its log"), fg(pal::BAD)),
            ]));
        }
        lines.extend(self.served_allocation(m));
        let mut fact = |k: &str, v: String| {
            lines.push(Line::from(vec![
                Span::styled(format!(" {k:<9}"), fg(pal::MUTED)),
                Span::styled(v, fg(pal::TEXT)),
            ]));
        };
        let groups: Vec<&str> = self
            .served
            .lock
            .iter()
            .flat_map(|l| &l.groups)
            .filter(|g| g.models.contains(&m.name))
            .map(|g| g.name.as_str())
            .collect();
        if !groups.is_empty() {
            fact("groups", groups.join(", "));
        }
        if !m.aliases.is_empty() {
            fact("aliases", m.aliases.join(", "));
        }
        fact(
            "command",
            format!(
                "{} -c {} {}",
                m.runtime_bin,
                m.launch_ctx(),
                m.flags.join(" ")
            ),
        );
        fact("source", m.source.clone());
        lines
            .iter()
            .flat_map(|l| widgets::wrap(l, width, 10))
            .collect()
    }
}

#[cfg(test)]
pub(super) mod tests;
