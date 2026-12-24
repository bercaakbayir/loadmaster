//! The Serve screen: the server, live. It shows the address to use, each model's name,
//! state and speed, the memory, and the events that `up` prints, and it starts, loads,
//! unloads and stops.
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
use loadmaster_serve::memory::{Memory, Pool};
use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::text::{Line, Span, Text};
use ratatui::widgets::{Paragraph, TableState};
use serde_json::Value;

use super::charts::{self, Part};
use super::dialog::{Act, Dialog};
use super::widgets::{self, Col, bold, fg, g1, hint_lines, pal};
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

/// The views below the table. A wide terminal shows them side by side.
#[derive(Default, Clone, Copy, PartialEq, Eq, Debug)]
enum Panel {
    #[default]
    Activity,
    Memory,
    Entry,
    Projects,
}

const PANELS: [(Panel, &str); 4] = [
    (Panel::Activity, "activity"),
    (Panel::Memory, "memory"),
    (Panel::Entry, "entry"),
    (Panel::Projects, "projects"),
];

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
    /// The first line that shows of the memory and the entry view.
    scroll: usize,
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

fn memory_head(name: String, text: &str) -> Line<'static> {
    Line::from(vec![
        Span::styled(name, bold(pal::TEXT)),
        Span::styled(format!("  {text}"), fg(pal::MUTED)),
    ])
}

/// One measured memory: a bar when every part of it is known, else the sizes that are.
fn memory_pool(p: &Pool, names: &[&str], width: usize) -> Vec<Line<'static>> {
    let name = match p.gpu {
        Some(i) => format!("GPU{i} {}", p.name.trim_start_matches("NVIDIA ")),
        None => "RAM".to_owned(),
    };
    let text = format!(
        "{} GiB in use of {} GiB",
        g1(p.used_bytes),
        g1(p.total_bytes)
    );
    let mut lines = vec![memory_head(name, &text)];
    // The same model has the same letter in every bar.
    let place = |n: &str| names.iter().position(|x| *x == n).unwrap_or(0);
    let mut parts: Vec<Part> = p
        .models
        .iter()
        .filter_map(|m| {
            let mut part = Part::model(place(&m.name), &m.name, m.bytes?);
            part.note = match m.state {
                ModelState::Loading => ", loading".to_owned(),
                ModelState::Stopping => ", unloading".to_owned(),
                _ => String::new(),
            };
            Some(part)
        })
        .collect();
    let unknown: Vec<&str> = p
        .models
        .iter()
        .filter(|m| m.bytes.is_none())
        .map(|m| m.name.as_str())
        .collect();
    if unknown.is_empty() {
        if let Some(other) = p.other_bytes {
            parts.push(Part::other(other));
        }
        lines.extend(charts::bar(parts, p.total_bytes, width));
        if p.other_bytes.is_none() {
            lines.push(Line::from(Span::styled(
                "The system counts some memory of the models as free.",
                fg(pal::MUTED),
            )));
        }
    } else {
        lines.push(Line::from(Span::styled(
            format!(
                "no bar: the memory of {} is not known yet",
                unknown.join(", ")
            ),
            fg(pal::MUTED),
        )));
    }
    lines
}

impl State {
    #[cfg(test)]
    pub(super) fn asked_now(&mut self) {
        self.last_poll = Some(Instant::now());
    }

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
                        // The memory has a view of its own.
                        measured: None,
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
        let every = if matches!(self.screen, Screen::Serve | Screen::History)
            || self.served.starting.is_some()
        {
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
        self.history.new_server();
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
            if !self.may_open_on(super::Screen::Serve) {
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
        let asked_at = s.last_poll;
        s.memory = v
            .first()
            .and_then(|m| serde_json::from_value(m["memory"].clone()).ok());
        s.status = v
            .into_iter()
            .filter_map(|m| Some((m["name"].as_str()?.to_owned(), m)))
            .collect();
        self.history_counted(asked_at);
        let s = &mut self.served;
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

    /// What a model did since the server started: requests, prompt and generated tokens.
    pub(super) fn served_totals(&self) -> HashMap<String, [u64; 3]> {
        let s = &self.served;
        let of = |n: &str, k: &str| s.number(n, "traffic", k).unwrap_or(0.0) as u64;
        s.status
            .keys()
            .map(|n| {
                let keys = ["requests_total", "prompt_tokens_total", "gen_tokens_total"];
                (n.clone(), keys.map(|k| of(n, k)))
            })
            .collect()
    }

    pub(super) fn served_is_up(&self) -> bool {
        self.served.is_up()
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
    fn served_allocation(&self, m: &loadmaster_lock::Model, width: usize) -> Vec<Line<'static>> {
        let mut lines = Vec::new();
        let label = |k: &str| Span::styled(format!("{k:<9}"), fg(pal::MUTED));
        let fact = |k: &str, v: String| Line::from(vec![label(k), Span::styled(v, fg(pal::TEXT))]);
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
            let gpu = devs
                .iter()
                .filter(|d| **d != super::layers::Dev::Cpu)
                .count();
            lines.push(fact(
                "split",
                format!("{gpu}/{} layers on the GPU, the output head too", n + 1),
            ));
            let mut spans = Vec::new();
            for (il, d) in devs.iter().enumerate() {
                let c = super::layers::dev_color(*d);
                // The letters of the layer map, one column each.
                let cell = match d {
                    super::layers::Dev::Cpu => "c".to_owned(),
                    _ if experts.get(il).copied().unwrap_or(false) => "g".to_owned(),
                    super::layers::Dev::Gpu(i) => (i % 10).to_string(),
                };
                spans.push(Span::styled(cell, fg(c)));
            }
            let room = width.saturating_sub(10).max(8);
            for row in spans.chunks(room) {
                let mut row = row.to_vec();
                row.insert(0, label(""));
                lines.push(Line::from(row));
            }
            lines.push(fact(
                "",
                format!(
                    "one column for each layer: the digit is its GPU{}{}",
                    if gpu <= n as usize { ", c the CPU" } else { "" },
                    if pl.n_cpu_moe > 0 {
                        ", g has its experts on the CPU"
                    } else {
                        ""
                    }
                ),
            ));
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
        let models = s.lock.as_ref().map_or(0, |l| l.models.len());
        if models == 0 {
            return if self.models.models.is_empty() {
                vec![("1", "find a model")]
            } else {
                vec![("2", "add a model")]
            };
        }
        let mut keys = match (s.running, &s.stopping) {
            (_, Some(_)) => vec![("d", "stop at once")],
            (Some(true), _) => vec![
                ("Enter", "load"),
                ("o", "unload"),
                ("c", "copy curl"),
                ("d", "stop"),
            ],
            _ if s.starting.is_some() => vec![("c", "copy curl")],
            _ => vec![("u", "start the server"), ("c", "copy curl")],
        };
        keys.extend([
            ("v", "next view"),
            ("L", "log"),
            ("x", "remove"),
            ("↑↓", "select"),
        ]);
        keys
    }

    pub(super) fn served_key(&mut self, key: KeyEvent) {
        let confirm = self.served.confirm_remove.take();
        let n = self.served.lock.as_ref().map_or(0, |l| l.models.len());
        let s = &mut self.served;
        match key.code {
            KeyCode::Up | KeyCode::Char('k') => widgets::step(&mut s.table, n, -1),
            KeyCode::Down | KeyCode::Char('j') => widgets::step(&mut s.table, n, 1),
            KeyCode::PageUp if s.panel != Panel::Activity => {
                s.scroll = s.scroll.saturating_sub(5);
            }
            KeyCode::PageDown if s.panel != Panel::Activity => s.scroll += 5,
            KeyCode::PageUp => {
                s.back = (s.back + 5).min(s.events.len().saturating_sub(1));
            }
            KeyCode::PageDown => s.back = s.back.saturating_sub(5),
            KeyCode::End => s.back = 0,
            KeyCode::Char('v') => {
                let i = PANELS.iter().position(|(p, _)| *p == s.panel).unwrap_or(0);
                s.panel = PANELS[(i + 1) % PANELS.len()].0;
                s.scroll = 0;
            }
            KeyCode::Char('c') => self.served_copy(),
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

    /// `c`: a request to the selected model that a shell runs as it is.
    fn served_copy(&mut self) {
        let Some(line) = self.served_curl() else {
            return self.warn("no model to ask: add one in Library (2) with a");
        };
        let how = widgets::copy(&line);
        self.say(format!("{how}: {line}"));
    }

    fn served_curl(&self) -> Option<String> {
        let lock = self.served.lock.as_ref()?;
        let m = self.served_selected()?;
        let embedding = self.served_kind(m) == "embed";
        Some(text::curl(
            &text::url(&lock.proxy.listen),
            &m.name,
            embedding,
            "",
        ))
    }

    /// What the model takes: `chat`, `embed`, `vision`, `audio`, `omni`.
    fn served_kind(&self, m: &loadmaster_lock::Model) -> &'static str {
        let local = self.models.models.iter();
        let mut local = local
            .filter(|x| loadmaster_lock::source_string(&x.info.source, &x.info.path) == m.source);
        if let Some(x) = local.next() {
            return x.info.kind_label();
        }
        // The file was not found here: what the frozen flags say.
        let embeds = |f: &String| {
            let f = f.split('=').next().unwrap_or(f);
            ["--embedding", "--embeddings", "--pooling"].contains(&f)
        };
        match (m.flags.iter().any(embeds), &m.mmproj) {
            (true, _) => "embed",
            (_, Some(_)) => "vision",
            _ => "chat",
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
                None => "no models.lock yet: add a model in Library (2) with a".to_owned(),
            };
            return self.warn(text);
        };
        if s.is_up() || s.starting.is_some() {
            return self.warn("the server runs already");
        }
        if lock.models.is_empty() {
            return self.warn("models.lock has no model: add one in Library (2) with a");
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
                "{} in the queue: the answer is an error.",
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
        let (text, c) = if s.stopping.is_some() {
            ("◐ stopping", pal::WARN)
        } else if s.starting.is_some() {
            ("◐ starting", pal::WARN)
        } else {
            match s.running {
                Some(true) => ("● serving", pal::OK),
                None if s.lock.is_some() => ("… checking", pal::MUTED),
                _ => ("○ stopped", pal::MUTED),
            }
        };
        Span::styled(text, bold(c))
    }

    /// The state for the header, with the address when there is room.
    pub(super) fn served_state(&self, room: usize) -> Line<'static> {
        let badge = self.served_badge();
        let mut spans = vec![badge];
        if let Some(url) = self.served_stays() {
            let on = format!(" on {}", url.trim_start_matches("http://"));
            if spans[0].width() + on.chars().count() < room {
                spans.push(Span::styled(on, fg(pal::MUTED)));
            }
        }
        spans.push(Span::raw(" "));
        widgets::cut_line(Line::from(spans), room)
    }

    /// What happens now, in one line.
    fn served_now(&self, width: usize) -> Line<'static> {
        let s = &self.served;
        if let Some(t) = s.starting {
            return Line::from(vec![
                Span::styled(format!("{} ", widgets::spinner(t)), bold(pal::ACCENT)),
                Span::styled(
                    format!(
                        "starting · {:.0} s · reads the header of each model file",
                        t.elapsed().as_secs_f64()
                    ),
                    fg(pal::TEXT),
                ),
            ]);
        }
        let url = s.lock.as_ref().map(base_url).unwrap_or_default();
        match s.running {
            Some(true) => {
                // The address is in the line above.
                let place = format!(" on {url}");
                let room = width + place.chars().count();
                let line = text::live_line(&s.activity(), &url, room)
                    .replace(text::STOP_AT_ONCE, STOP_KEY)
                    .replace(&place, "");
                let line = widgets::cut(&line, width);
                Line::from(Span::styled(line, bold(pal::TEXT)))
            }
            Some(false) => Line::from(vec![
                Span::styled("the server does not run · ", fg(pal::MUTED)),
                Span::styled("u", bold(pal::ACCENT)),
                Span::styled(" starts it", fg(pal::MUTED)),
            ]),
            None => Line::from(Span::styled(
                "asking if a server runs there…",
                fg(pal::MUTED),
            )),
        }
    }

    pub(super) fn served_draw(&mut self, f: &mut Frame, area: Rect) {
        let s = &self.served;
        let lock = s.lock.as_ref().filter(|l| !l.models.is_empty());
        let Some(lock) = lock else {
            let found = !self.models.models.is_empty();
            let lines = match &s.lock_err {
                Some(e) => {
                    let mut lines = hint_lines(
                        "This models.lock cannot be read. Correct it in an editor:",
                        &[],
                    );
                    lines.push(Line::from(Span::styled(e.clone(), fg(pal::BAD))));
                    lines
                }
                None if found => hint_lines(
                    "No model to serve yet.",
                    &[
                        "Press 2 for Library, select a model and press a to add it.",
                        "Then come back with 3 and press u to start the server.",
                    ],
                ),
                None => hint_lines(
                    "No model to serve yet.",
                    &[
                        "Press 1 for Find: it shows models that run on this machine, and downloads one.",
                        "Then press 2 for Library and a to add it, and 3 and u to serve it.",
                    ],
                ),
            };
            let lines = widgets::wrap_all(&lines, widgets::inside(area), 0);
            let block = widgets::panel("endpoints");
            f.render_widget(Paragraph::new(lines).block(block), area);
            return;
        };
        let n = lock.models.len() as u16;
        let [top, below] = Layout::vertical([
            // Two lines, an empty one, the headings, and the models.
            Constraint::Length((n + 6).clamp(7, (area.height / 2).max(8))),
            Constraint::Min(3),
        ])
        .areas(area);
        self.served_endpoints(f, top);

        if below.width >= 130 && below.height >= 12 {
            let [left, right] =
                Layout::horizontal([Constraint::Percentage(54), Constraint::Percentage(46)])
                    .areas(below);
            let memory = self.served_memory(widgets::inside(right));
            let height = (memory.len() as u16 + 2).min(right.height.saturating_sub(5));
            let [mem, entry] =
                Layout::vertical([Constraint::Length(height), Constraint::Min(5)]).areas(right);
            let projects = self.served_projects(widgets::inside(left));
            let height = (projects.len() as u16 + 2).min(left.height / 2);
            let [left, who] =
                Layout::vertical([Constraint::Min(5), Constraint::Length(height)]).areas(left);
            for (area, panel) in [
                (left, Panel::Activity),
                (who, Panel::Projects),
                (mem, Panel::Memory),
                (entry, Panel::Entry),
            ] {
                self.served_panel(f, area, panel, false);
            }
        } else {
            self.served_panel(f, below, self.served.panel, true);
        }
    }

    /// The address and the models: what a client needs, and what happens now.
    fn served_endpoints(&mut self, f: &mut Frame, area: Rect) {
        let s = &self.served;
        let Some(lock) = &s.lock else { return };
        let title = format!("endpoints · {}", text::plural(lock.models.len(), "model"));
        let w = widgets::inside(area);
        let file = short_path(&self.lock_path, w.saturating_sub(title.chars().count() + 6));
        let block = widgets::panel(title)
            .title_top(
                Line::from(Span::styled(format!(" {file} "), fg(pal::MUTED))).right_aligned(),
            )
            .title_bottom(widgets::note(
                Span::styled(
                    "NAME is the \"model\" of a request · ▶ live, else the last answer",
                    fg(pal::MUTED),
                ),
                area,
            ));
        let inner = block.inner(area);
        f.render_widget(block, area);
        let [head, table] =
            Layout::vertical([Constraint::Length(3), Constraint::Min(2)]).areas(inner);
        let now = Span::styled(format!("{:<12}", "now"), fg(pal::MUTED));
        let mut now = vec![now];
        now.extend(self.served_now(w.saturating_sub(12)).spans);
        let badge = self.served_badge();
        let pad = " ".repeat(12usize.saturating_sub(badge.width()));
        let lines = vec![
            Line::from(vec![
                badge,
                Span::raw(pad),
                Span::styled(format!("{}/v1", base_url(lock)), bold(pal::TEXT)),
            ]),
            Line::from(now),
        ];
        let lines: Vec<Line> = lines.into_iter().map(|l| widgets::cut_line(l, w)).collect();
        f.render_widget(Paragraph::new(lines), head);
        self.served_table(f, table);
    }

    fn served_table(&mut self, f: &mut Frame, area: Rect) {
        let s = &self.served;
        let Some(lock) = &s.lock else { return };
        let rows = lock
            .models
            .iter()
            .map(|m| {
                let (word, sc) = match s.state_of(&m.name) {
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
                [
                    (word.to_owned(), bold(sc)),
                    (m.name.clone(), bold(pal::TEXT)),
                    (self.served_kind(m).to_owned(), fg(pal::MUTED)),
                    (speed, speed_style),
                    (first, fg(pal::TEXT)),
                    (req, req_style),
                    (wait, wait_style),
                    (percent("cpu_percent"), fg(pal::TEXT)),
                    (percent("gpu_percent"), fg(pal::TEXT)),
                ]
                .map(|(t, style)| Line::from(Span::styled(t, style)))
                .to_vec()
            })
            .collect();
        let cols = [
            Col::left("STATE", 8),
            Col::rest("NAME", 8),
            Col::left("KIND", 6),
            Col::right("TOK/S", 6),
            Col::right("1ST TOK", 7),
            Col::right("REQ", 3),
            Col::right("WAIT", 4),
            Col::right("CPU", 5),
            Col::right("GPU", 4),
        ];
        let block = ratatui::widgets::Block::default();
        widgets::table(f, area, block, &cols, rows, &mut self.served.table);
    }

    fn served_panel(&mut self, f: &mut Frame, area: Rect, panel: Panel, one_of: bool) {
        let width = widgets::inside(area);
        let name = PANELS.iter().find(|(p, _)| *p == panel).map_or("", |p| p.1);
        let mut block = if one_of {
            widgets::view_panel(&PANELS.map(|(_, n)| n), name)
        } else {
            widgets::panel(name)
        };
        let lines = match panel {
            Panel::Activity => {
                if self.served.back > 0 {
                    block = block.title_bottom(Line::from(Span::styled(
                        format!(" {} newer · PgDn, End ", self.served.back),
                        fg(pal::WARN),
                    )));
                }
                let room = usize::from(area.height.saturating_sub(2));
                let mut lines = self.served_activity(width, room);
                lines.truncate(room);
                return f.render_widget(Paragraph::new(lines).block(block), area);
            }
            Panel::Memory => self.served_memory(width),
            Panel::Entry => self.served_entry(width),
            Panel::Projects => self.served_projects(width),
        };
        let mut all = 0;
        let scroll = if one_of {
            &mut self.served.scroll
        } else {
            &mut all
        };
        widgets::scrolled(f, area, block, &lines, scroll);
    }

    /// The newest events that fit, in the words of `up`.
    fn served_activity(&self, width: usize, room: usize) -> Vec<Line<'static>> {
        let s = &self.served;
        // How the memory is shared out has a view of its own, which is always the newest.
        let told = || {
            s.events
                .iter()
                .filter(|l| !matches!(l.event, Event::Memory(_)))
        };
        let say = |head: &str, rest: &[&str]| widgets::wrap_all(&hint_lines(head, rest), width, 0);
        if told().next().is_none() {
            return match (&s.events_err, s.running, s.starting) {
                (Some(e), Some(true), _) => say("The events cannot be read.", &[e]),
                (_, _, Some(_)) => say(
                    "The server starts.",
                    &["Its events show here: loads, requests, evictions, problems."],
                ),
                (_, Some(true), _) => say(
                    "Nothing happened yet.",
                    &["Send a request, or press Enter to load the selected model."],
                ),
                _ => say(
                    "The server does not run.",
                    &[
                        "Press u to start it. Loads, requests and problems then show here, as `lm up` prints them.",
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
        for l in told().rev().skip(s.back) {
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

    /// The requests of each project since the server started (ADR 0037).
    fn of_projects(&self) -> Vec<(String, String, [u64; 3])> {
        let mut rows = Vec::new();
        for (model, v) in &self.served.status {
            for p in v["projects"].as_array().into_iter().flatten() {
                let n = |k: &str| p[k].as_u64().unwrap_or(0);
                let numbers = [n("requests"), n("errors"), n("gen_tokens")];
                let project = p["project"].as_str().unwrap_or("?").to_owned();
                rows.push((project, model.clone(), numbers));
            }
        }
        rows.sort();
        rows
    }

    /// The projects that call each model, since the server started.
    fn served_projects(&self, width: usize) -> Vec<Line<'static>> {
        let rows = self.of_projects();
        let how = "A client names its project with the header X-Loadmaster-Project, or with the API key lm-<project>. Without one its program name counts.";
        if rows.is_empty() {
            let head = if self.served.is_up() {
                "No project sent a request yet."
            } else {
                "The server does not run."
            };
            return widgets::wrap_all(&hint_lines(head, &[how]), width, 0);
        }
        // The newest answer that the events still have.
        let last = |project: &str, model: &str| {
            let mut events = self.served.events.iter().rev();
            events.find_map(|l| match &l.event {
                Event::Finished {
                    model: m,
                    project: p,
                    ..
                } if m == model && p == project => {
                    Some(self.clock.hms(UNIX_EPOCH + Duration::from_millis(l.at_ms)))
                }
                _ => None,
            })
        };
        let room = width.saturating_sub(36);
        let of_project = room * 2 / 5;
        let of_model = room - of_project;
        let mut lines = vec![Line::from(Span::styled(
            format!(
                "{:<of_project$} {:<of_model$} {:>6} {:>6} {:>9} {:>9}",
                "PROJECT", "MODEL", "REQ", "ERRORS", "OUT", "LAST"
            ),
            bold(pal::MUTED),
        ))];
        for (project, model, [requests, errors, out]) in rows {
            let at = last(&project, &model).unwrap_or_else(|| "-".to_owned());
            lines.push(Line::from(vec![
                Span::styled(
                    format!("{:<of_project$} ", widgets::cut(&project, of_project)),
                    bold(pal::TEXT),
                ),
                Span::styled(
                    format!("{:<of_model$} ", widgets::cut(&model, of_model)),
                    fg(pal::TEXT),
                ),
                Span::styled(format!("{requests:>6} "), fg(pal::TEXT)),
                Span::styled(
                    format!("{errors:>6} "),
                    fg(if errors > 0 { pal::BAD } else { pal::MUTED }),
                ),
                Span::styled(format!("{out:>9} {at:>9}"), fg(pal::MUTED)),
            ]));
        }
        lines
    }

    /// How the memory is shared out: each loaded model, other programs, and what is free, as
    /// the server measured it. Without a server, what this machine has now.
    fn served_memory(&self, width: usize) -> Vec<Line<'static>> {
        let s = &self.served;
        let mut lines = Vec::new();
        match (&s.memory, &s.lock) {
            (Some(m), Some(lock)) if !m.pools.is_empty() => {
                let names: Vec<&str> = lock.models.iter().map(|m| m.name.as_str()).collect();
                for p in &m.pools {
                    lines.extend(memory_pool(p, &names, width));
                }
                lines.push(Line::from(vec![
                    Span::styled("plan  ", bold(pal::TEXT)),
                    Span::styled(
                        format!(
                            "{} of {} GiB budget taken, {} GiB for another model",
                            g1(m.budget.planned_bytes),
                            g1(m.budget.bytes),
                            g1(m.budget.left_bytes)
                        ),
                        fg(pal::MUTED),
                    ),
                ]));
            }
            _ => lines.extend(self.memory_now(width)),
        }
        // The plan of each model, loaded or not.
        if let Some(lock) = &s.lock {
            let headroom = loadmaster_lock::gb_to_bytes(lock.host.headroom_gb);
            for m in &lock.models {
                let planned = m
                    .footprint_gb
                    .map(|g| crate::cmd::serve::planned_bytes(m, g, headroom));
                let measured = s.memory.as_ref().and_then(|x| x.of(&m.name));
                let mut text =
                    planned.map_or("no plan".to_owned(), |b| format!("planned {} GiB", g1(b)));
                match measured {
                    Some(b) => text.push_str(&format!(" · measured {} GiB", g1(b))),
                    None => text.push_str(" · not loaded"),
                }
                lines.push(Line::from(vec![
                    Span::styled(m.name.clone(), fg(pal::TEXT)),
                    Span::styled(format!("  {text}"), fg(pal::MUTED)),
                ]));
            }
        }
        widgets::wrap_all(&lines, width, 2)
    }

    /// The memory of each GPU and of the machine, from the newest reading.
    fn memory_now(&self, width: usize) -> Vec<Line<'static>> {
        let mut lines = Vec::new();
        if self.now.gpus.is_empty() {
            lines.push(Line::from(Span::styled(
                "no GPU detected (NVIDIA needs a driver with NVML; Apple needs Apple Silicon)",
                fg(pal::WARN),
            )));
        }
        for g in &self.now.gpus {
            let name = format!("GPU{} {}", g.index, g.name.trim_start_matches("NVIDIA "));
            let left = format!(
                "{} GiB usable of {} GiB",
                g1(g.usable_bytes),
                g1(g.total_bytes)
            );
            lines.push(memory_head(name, &left));
            // Unified memory is the memory of the machine, which has its bar below.
            if g.memory == loadmaster_hw::MemoryKind::Dedicated {
                let used = g.total_bytes.saturating_sub(g.usable_bytes);
                lines.extend(charts::bar(vec![Part::other(used)], g.total_bytes, width));
            }
        }
        let h = &self.now.host;
        let left = format!(
            "{} GiB free of {} GiB",
            g1(h.available_bytes),
            g1(h.total_bytes)
        );
        lines.push(memory_head("RAM".to_owned(), &left));
        let used = h.total_bytes.saturating_sub(h.available_bytes);
        lines.extend(charts::bar(vec![Part::other(used)], h.total_bytes, width));
        lines
    }

    /// The selected entry of models.lock.
    fn served_entry(&self, width: usize) -> Vec<Line<'static>> {
        let Some(m) = self.served_selected() else {
            return hint_lines(
                "models.lock has no model.",
                &["Press 2 for Library, select one and press a to add it."],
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
                Span::styled("✗ ", bold(pal::BAD)),
                Span::styled(format!("{err} · L shows its log"), fg(pal::BAD)),
            ]));
        }
        lines.extend(self.served_allocation(m, width));
        let mut fact = |k: &str, v: String| {
            lines.push(Line::from(vec![
                Span::styled(format!("{k:<9}"), fg(pal::MUTED)),
                Span::styled(v, fg(pal::TEXT)),
            ]));
        };
        let status = self.served.status.get(&m.name);
        let int = |k: &str| status.and_then(|v| v[k].as_u64());
        fact("runtime", m.runtime.clone());
        fact("context", format!("{} tokens for each request", m.ctx));
        if let Some(p) = int("port") {
            fact("port", format!("{p}, only for the server"));
        }
        if let Some(n) = int("restarts") {
            fact("restarts", n.to_string());
        }
        let projects: Vec<String> = self
            .of_projects()
            .into_iter()
            .filter(|(_, model, _)| *model == m.name)
            .map(|(project, _, n)| format!("{project} ({})", n[0]))
            .collect();
        if !projects.is_empty() {
            fact("projects", projects.join(", "));
        }
        if m.keep_warm {
            fact(
                "warm",
                "yes: it stays loaded, and is evicted last".to_owned(),
            );
        }
        if let Some(v) = &m.verify {
            fact("verify", v.verdict.clone());
        }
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
