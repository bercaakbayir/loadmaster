//! The Served screen: `models.lock` and the `up` supervisor.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use loadmaster_lock::Lockfile;

use crate::cmd::report::llama_log::{self, Kind, LoadLog};
use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::text::{Line, Span, Text};
use ratatui::widgets::{Cell, Paragraph, Row, Table, TableState, Wrap};
use serde_json::Value;

use super::widgets::{self, bold, ctx_label, fg, g1, pal};
use super::{App, Msg, Overlay};

/// How often the supervisor is asked what it has loaded.
const POLL: Duration = Duration::from_secs(2);

#[derive(Default)]
pub(super) struct State {
    lock: Option<Lockfile>,
    lock_err: Option<String>,
    /// The supervisor's `/loadmaster/status`, by model name.
    status: HashMap<String, Value>,
    /// Whether a supervisor answered the last poll (`None` before the first).
    running: Option<bool>,
    polling: bool,
    last_poll: Option<Instant>,
    table: TableState,
    /// `x` was pressed once on this model; a second `x` removes it.
    confirm_remove: Option<String>,
    /// Running model processes, by pid, and their logs, by model name.
    procs: HashMap<u32, super::live::Live>,
    logs: HashMap<String, LoadLog>,
    sampling: bool,
}

fn base_url(l: &Lockfile) -> String {
    format!("http://{}", l.proxy.listen)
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

    pub(super) fn served_poll(&mut self) {
        let s = &mut self.served;
        let Some(lock) = &s.lock else { return };
        if s.polling || s.last_poll.is_some_and(|t| t.elapsed() < POLL) {
            return;
        }
        s.polling = true;
        s.last_poll = Some(Instant::now());
        let url = format!("{}/loadmaster/status", base_url(lock));
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let r = reqwest::blocking::Client::builder()
                .timeout(Duration::from_secs(1))
                .build()
                .and_then(|c| c.get(&url).send())
                .and_then(|r| r.json::<Value>())
                .map(|v| v.as_array().cloned().unwrap_or_default())
                .map_err(|e| e.to_string());
            let _ = tx.send(Msg::Status(r));
        });
    }

    pub(super) fn served_status(&mut self, r: Result<Vec<Value>, String>) {
        let s = &mut self.served;
        s.polling = false;
        match r {
            Ok(v) => {
                s.running = Some(true);
                s.status = v
                    .into_iter()
                    .filter_map(|m| Some((m["name"].as_str()?.to_owned(), m)))
                    .collect();
                // Sample the running processes and read their logs, off the UI thread.
                if !s.sampling {
                    let pids: Vec<u32> = s
                        .status
                        .values()
                        .filter_map(|v| v["pid"].as_u64())
                        .filter_map(|p| u32::try_from(p).ok())
                        .collect();
                    let logs: Vec<(String, String)> = s
                        .status
                        .iter()
                        .filter_map(|(n, v)| Some((n.clone(), v["log"].as_str()?.to_owned())))
                        .collect();
                    s.sampling = true;
                    let tx = self.tx.clone();
                    std::thread::spawn(move || {
                        let procs = super::live::sample(&pids);
                        let logs = logs
                            .into_iter()
                            .filter_map(|(n, path)| {
                                Some((n, llama_log::parse(&std::fs::read_to_string(path).ok()?)))
                            })
                            .collect();
                        let _ = tx.send(Msg::Live(procs, logs));
                    });
                }
            }
            Err(_) => {
                s.running = Some(false);
                s.status.clear();
                s.procs.clear();
                s.logs.clear();
            }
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

    pub(super) fn served_live(
        &mut self,
        procs: HashMap<u32, super::live::Live>,
        logs: HashMap<String, LoadLog>,
    ) {
        self.served.sampling = false;
        self.served.procs = procs;
        self.served.logs = logs;
    }

    fn proc_of(&self, name: &str) -> Option<&super::live::Live> {
        let pid = self.served.status.get(name)?["pid"].as_u64()?;
        self.served.procs.get(&u32::try_from(pid).ok()?)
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
                let cell = if experts.get(il).copied().unwrap_or(false) {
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
        if let Some(l) = self.proc_of(&m.name) {
            let mut spans = vec![
                label("live"),
                Span::styled(format!("CPU {:.0}%", l.cpu_pct), bold(pal::OK)),
                Span::styled(
                    format!("  ·  RAM {} GiB resident", g1(l.rss)),
                    fg(pal::TEXT),
                ),
            ];
            if let Some(fp) = l.footprint {
                spans.push(Span::styled(
                    format!("  ·  footprint {} GiB (Metal buffers included)", g1(fp)),
                    fg(pal::TEXT),
                ));
            }
            if let Some(g) = l.gpu {
                spans.push(Span::styled(
                    format!("  ·  GPU {} GiB", g1(g)),
                    bold(pal::TEXT),
                ));
            }
            spans.push(Span::styled(
                format!("  ·  pid {}", st["pid"].as_u64().unwrap_or(0)),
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

    /// Run a request to the supervisor on a thread; its outcome comes back as a toast.
    fn served_admin(&self, path: String, timeout: Duration, ok: String) {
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
                .map_err(|e| format!("no supervisor answering: {e}"))
                .and_then(|resp| {
                    let status = resp.status();
                    let body: Value = resp.json().unwrap_or(Value::Null);
                    if status.is_success() {
                        Ok(ok)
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
            KeyCode::Char('u') => self.served_up(),
            KeyCode::Char('d') => {
                if self.served.running == Some(true) {
                    self.served_admin(
                        "/loadmaster/shutdown".into(),
                        Duration::from_secs(5),
                        "server stopping".into(),
                    );
                } else {
                    self.warn("no server running");
                }
            }
            KeyCode::Enter => {
                let Some(m) = self.served_selected() else {
                    return;
                };
                let name = m.name.clone();
                if self.served.running != Some(true) {
                    self.warn("start the server first with u");
                    return;
                }
                let timeout = self
                    .served
                    .lock
                    .as_ref()
                    .map_or(300, |l| l.proxy.load_timeout_s)
                    + 30;
                self.served_admin(
                    format!("/loadmaster/swap/{name}"),
                    Duration::from_secs(timeout),
                    format!("{name} is ready"),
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
                    std::path::PathBuf::from,
                );
                let text = std::fs::read_to_string(&path).map_or_else(
                    |e| format!("{}: {e}", path.display()),
                    |t| {
                        let lines: Vec<&str> = t.lines().collect();
                        lines[lines.len().saturating_sub(300)..].join("\n")
                    },
                );
                let scroll = text.lines().count().saturating_sub(20) as u16;
                self.overlay = Some(Overlay {
                    title: format!("{} · {}", m.name, path.display()),
                    text: Text::raw(text),
                    scroll,
                });
            }
            KeyCode::Char('x') => {
                let Some(m) = self.served_selected() else {
                    return;
                };
                let name = m.name.clone();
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

    /// Start `loadmaster up` as its own process, so it keeps serving after the TUI quits.
    fn served_up(&mut self) {
        if self.hw.pretend.is_some() || self.hw.hw_file.is_some() {
            self.warn(
                "`up` runs on this machine's real hardware; restart the TUI without --pretend",
            );
            return;
        }
        if self.served.lock.is_none() {
            self.warn("no models.lock yet: add a model on the Models screen with a");
            return;
        }
        if self.served.running == Some(true) {
            self.warn("the server is already running");
            return;
        }
        let r = (|| -> anyhow::Result<std::path::PathBuf> {
            let logs = super::super::state_dir().join("logs");
            std::fs::create_dir_all(&logs)?;
            let log_path = logs.join("up.log");
            let log = std::fs::File::create(&log_path)?;
            let mut cmd = std::process::Command::new(std::env::current_exe()?);
            cmd.arg("up")
                .arg("--lock")
                .arg(&self.lock_path)
                .stdin(std::process::Stdio::null())
                .stdout(log.try_clone()?)
                .stderr(log);
            #[cfg(unix)]
            {
                use std::os::unix::process::CommandExt;
                // Its own process group: Ctrl-C in this terminal does not stop it.
                cmd.process_group(0);
            }
            cmd.spawn()?;
            Ok(log_path)
        })();
        match r {
            Ok(log) => {
                let listen = self
                    .served
                    .lock
                    .as_ref()
                    .map_or(String::new(), |l| l.proxy.listen.clone());
                self.say(format!(
                    "started `loadmaster up` on http://{listen}; log in {}",
                    log.display()
                ));
                self.served.last_poll = None;
            }
            Err(e) => self.warn(format!("could not start `loadmaster up`: {e:#}")),
        }
    }

    pub(super) fn served_draw(&mut self, f: &mut Frame, area: Rect) {
        let s = &self.served;
        let Some(lock) = &s.lock else {
            let mut lines = vec![Line::raw("")];
            match &s.lock_err {
                Some(e) => lines.push(Line::from(Span::styled(format!("  {e}"), fg(pal::BAD)))),
                None => {
                    lines.push(Line::from(Span::styled(
                        format!("  No {} here yet.", self.lock_path.display()),
                        bold(pal::TEXT),
                    )));
                    lines.push(Line::from(Span::styled(
                        "  On the Models screen (1), pick a model and press a to add it; the file is created for this GPU.",
                        fg(pal::MUTED),
                    )));
                    lines.push(Line::from(Span::styled(
                        "  Then come back here and press u to serve every model on one OpenAI-compatible port.",
                        fg(pal::MUTED),
                    )));
                }
            }
            f.render_widget(Paragraph::new(lines).block(widgets::panel("served")), area);
            return;
        };

        let [top, table_area, detail] = Layout::vertical([
            Constraint::Length(3),
            Constraint::Min(5),
            Constraint::Length(10),
        ])
        .areas(area);

        let (badge, c) = match s.running {
            Some(true) => ("● running", pal::OK),
            Some(false) => ("○ stopped", pal::MUTED),
            None => ("… checking", pal::MUTED),
        };
        let resident: u64 = s
            .status
            .values()
            .filter_map(|v| v["resident_bytes"].as_u64())
            .sum();
        let budget = loadmaster_lock::gb_to_bytes(lock.host.vram_gb)
            .saturating_sub(loadmaster_lock::gb_to_bytes(lock.host.headroom_gb));
        let mut spans = vec![
            Span::styled(format!(" {badge} "), bold(c)),
            Span::styled(format!(" http://{}", lock.proxy.listen), bold(pal::TEXT)),
            Span::styled(
                format!(
                    "  · {} models · planned on {}  ",
                    lock.models.len(),
                    lock.host.gpu
                ),
                fg(pal::MUTED),
            ),
        ];
        spans.extend(widgets::meter(20, resident as f64 / budget.max(1) as f64));
        spans.push(Span::styled(
            format!("  {} of {} GiB loaded", g1(resident), g1(budget)),
            fg(pal::TEXT),
        ));
        f.render_widget(
            Paragraph::new(Line::from(spans)).block(widgets::panel(format!(
                "served · {}",
                self.lock_path.display()
            ))),
            top,
        );

        let header = Row::new(
            [
                "STATE", "NAME", "RUNTIME", "CTX", "GiB", "PORT", "RESIDENT", "CPU%", "MEM",
                "RESTARTS", "WARM", "VERIFY",
            ]
            .map(|h| Cell::from(Span::styled(h, bold(pal::MUTED)))),
        );
        let rows: Vec<Row> = lock
            .models
            .iter()
            .map(|m| {
                let st = s.status.get(&m.name);
                let state = st
                    .and_then(|v| v["state"].as_str())
                    .unwrap_or(if s.running == Some(true) { "idle" } else { "-" });
                let sc = match state {
                    "ready" => pal::OK,
                    "loading" | "stopping" => pal::WARN,
                    "failed" => pal::BAD,
                    _ => pal::MUTED,
                };
                let num = |k: &str| {
                    st.and_then(|v| v[k].as_u64())
                        .map_or("-".to_owned(), |n| n.to_string())
                };
                Row::new(vec![
                    Cell::from(Span::styled(state.to_owned(), bold(sc))),
                    Cell::from(Span::styled(m.name.clone(), bold(pal::TEXT))),
                    Cell::from(Span::styled(m.runtime.clone(), fg(pal::MUTED))),
                    Cell::from(Line::from(ctx_label(m.ctx)).right_aligned()),
                    Cell::from(
                        Line::from(m.footprint_gb.map_or("-".into(), |g| format!("{g:.1}")))
                            .right_aligned(),
                    ),
                    Cell::from(Line::from(num("port")).right_aligned()),
                    Cell::from(
                        Line::from(
                            st.and_then(|v| v["resident_bytes"].as_u64())
                                .filter(|b| *b > 0)
                                .map_or("-".into(), g1),
                        )
                        .right_aligned(),
                    ),
                    Cell::from(
                        Line::from(Span::styled(
                            self.proc_of(&m.name)
                                .map_or("-".into(), |l| format!("{:.0}", l.cpu_pct)),
                            fg(pal::OK),
                        ))
                        .right_aligned(),
                    ),
                    Cell::from(
                        Line::from(
                            self.proc_of(&m.name)
                                .map_or("-".into(), |l| g1(l.footprint.unwrap_or(l.rss))),
                        )
                        .right_aligned(),
                    ),
                    Cell::from(Line::from(num("restarts")).right_aligned()),
                    Cell::from(if m.keep_warm { "yes" } else { "" }),
                    Cell::from(Span::styled(
                        m.verify.as_ref().map_or("-".into(), |v| v.verdict.clone()),
                        fg(match m.verify.as_ref().map(|v| v.verdict.as_str()) {
                            Some("pass") => pal::OK,
                            Some("partial") => pal::WARN,
                            Some(_) => pal::BAD,
                            None => pal::MUTED,
                        }),
                    )),
                ])
            })
            .collect();
        let name_w = lock
            .models
            .iter()
            .map(|m| m.name.chars().count())
            .max()
            .unwrap_or(8)
            .clamp(8, 48) as u16;
        let table = Table::new(
            rows,
            [
                Constraint::Length(9),
                Constraint::Length(name_w),
                Constraint::Length(9),
                Constraint::Length(5),
                Constraint::Length(5),
                Constraint::Length(6),
                Constraint::Length(8),
                Constraint::Length(5),
                Constraint::Length(5),
                Constraint::Length(8),
                Constraint::Length(4),
                Constraint::Length(8),
            ],
        )
        .header(header)
        .block(widgets::panel("models.lock"))
        .row_highlight_style(ratatui::style::Style::default().bg(pal::SEL_BG))
        .highlight_symbol(Span::styled("▌", fg(pal::ACCENT)));
        f.render_stateful_widget(table, table_area, &mut self.served.table);

        let s = &self.served;
        let mut lines = Vec::new();
        if let Some(m) = self.served_selected() {
            let fact = |k: &str, v: String| {
                Line::from(vec![
                    Span::styled(format!(" {k:<9}"), fg(pal::MUTED)),
                    Span::styled(v, fg(pal::TEXT)),
                ])
            };
            lines.push(fact("source", m.source.clone()));
            lines.push(fact(
                "launch",
                format!("{} {}", m.runtime_bin, m.flags.join(" ")),
            ));
            if !m.aliases.is_empty() {
                lines.push(fact("aliases", m.aliases.join(", ")));
            }
            lines.extend(self.served_allocation(m));
            if let Some(err) = s.status.get(&m.name).and_then(|v| v["error"].as_str()) {
                lines.push(Line::from(vec![
                    Span::styled(" ✗ ", bold(pal::BAD)),
                    Span::styled(err.to_owned(), fg(pal::BAD)),
                ]));
            }
        }
        f.render_widget(
            Paragraph::new(lines)
                .block(widgets::panel("entry"))
                .wrap(Wrap { trim: false }),
            detail,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{app_in, press, screen};
    use super::*;
    use serde_json::json;

    #[test]
    fn empty_state_explains_how_to_start() {
        let dir = tempfile::tempdir().unwrap();
        let mut a = app_in("rtx 3090", dir.path().join("models.lock"));
        press(&mut a, KeyCode::Char('2'));
        assert!(screen(&mut a).contains("press a to add it"));
    }

    #[test]
    fn lists_entries_with_live_state_and_removes_on_double_x() {
        let dir = tempfile::tempdir().unwrap();
        let lock = dir.path().join("models.lock");
        let mut a = app_in("rtx 3090", lock.clone());
        press(&mut a, KeyCode::Char('a'));
        press(&mut a, KeyCode::Char('2'));
        let name = a.served.lock.as_ref().unwrap().models[0].name.clone();
        a.served_status(Ok(vec![json!({
            "name": name, "state": "ready", "port": 41001, "resident_bytes": 6u64 << 30,
            "restarts": 0
        })]));
        let s = screen(&mut a);
        assert!(
            s.contains("● running") && s.contains("ready") && s.contains("41001"),
            "{s}"
        );
        // `up` is refused under --pretend.
        press(&mut a, KeyCode::Char('u'));
        assert!(a.toast.as_ref().is_some_and(|t| t.bad));
        press(&mut a, KeyCode::Char('x'));
        assert_eq!(Lockfile::load(&lock).unwrap().models.len(), 1);
        press(&mut a, KeyCode::Char('x'));
        assert_eq!(Lockfile::load(&lock).unwrap().models.len(), 0);
    }
}
