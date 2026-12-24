//! The History screen: what `loadmaster history` prints, from the state database that the
//! server records into (ADR 0021).

use std::path::PathBuf;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use loadmaster_state::history::{self as store, Summary, TOTAL};
use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Cell, Paragraph, Row, Table, TableState};

use super::widgets::{self, bold, fg, g1, hint_lines, pal};
use super::{App, Msg, Screen};
use crate::cmd::StateArgs;
use crate::cmd::history::{
    DAY, HOUR, duration, first_token, gib_text, label, minute, of_plan, pair, percent_text, speed,
    step,
};

/// The ranges, and their words. The database keeps 90 days.
const RANGES: [(i64, &str); 4] = [
    (DAY, "last 24 hours"),
    (7 * DAY, "last 7 days"),
    (30 * DAY, "last 30 days"),
    (90 * DAY, "last 90 days"),
];
const REFRESH: Duration = Duration::from_secs(10);

pub(super) struct Data {
    since: i64,
    until: i64,
    path: PathBuf,
    /// The database is there.
    exists: bool,
    all: Vec<Summary>,
    /// The model that was asked for, its periods and its events.
    detail: Option<(String, Vec<Summary>, Vec<store::Event>)>,
}

pub(super) struct State {
    range: usize,
    /// The model that is shown by period.
    open: Option<String>,
    asked: Option<(u64, Instant)>,
    data: Option<Result<Data, String>>,
    read_at: Option<Instant>,
    table: TableState,
    scroll: usize,
}

impl Default for State {
    fn default() -> Self {
        State {
            range: 1,
            open: None,
            asked: None,
            data: None,
            read_at: None,
            table: TableState::default().with_selected(Some(0)),
            scroll: 0,
        }
    }
}

fn read(range: i64, model: Option<String>) -> anyhow::Result<Data> {
    let until = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64);
    let since = until - range;
    let state = StateArgs { state_db: None };
    let mut out = Data {
        since,
        until,
        path: state.path()?,
        exists: false,
        all: Vec::new(),
        detail: None,
    };
    if let Some(db) = state.open_existing()? {
        out.exists = true;
        out.all = store::summaries(&db, since, until)?;
        if let Some(m) = model {
            let periods = store::periods(&db, &m, since, until, step(since, until))?;
            let events = store::events(&db, &m, since, until)?;
            out.detail = Some((m, periods, events));
        }
    }
    Ok(out)
}

impl App {
    pub(super) fn history_tick(&mut self) {
        if self.screen != Screen::History || self.history.asked.is_some() {
            return;
        }
        if self.history.read_at.is_some_and(|t| t.elapsed() < REFRESH) {
            return;
        }
        let id = self.id();
        let h = &mut self.history;
        h.asked = Some((id, Instant::now()));
        let (range, model) = (RANGES[h.range].0, h.open.clone());
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let r = read(range, model).map_err(|e| format!("{e:#}"));
            let _ = tx.send(Msg::History(id, r));
        });
    }

    pub(super) fn history_read(&mut self, id: u64, r: Result<Data, String>) {
        let h = &mut self.history;
        if h.asked.map(|(i, _)| i) != Some(id) {
            return;
        }
        h.asked = None;
        h.read_at = Some(Instant::now());
        h.data = Some(r);
    }

    /// Read again at once, for another range or model. The old answer is dropped.
    fn history_again(&mut self) {
        self.history.asked = None;
        self.history.read_at = None;
        self.history.scroll = 0;
    }

    #[cfg(test)]
    pub(super) fn history_open(&self) -> Option<&str> {
        self.history.open.as_deref()
    }

    pub(super) fn history_close(&mut self) -> bool {
        let open = self.history.open.take().is_some();
        if open {
            self.history_again();
        }
        open
    }

    pub(super) fn history_keys(&self) -> Vec<(&'static str, &'static str)> {
        match self.history.open {
            Some(_) => vec![("Esc", "back"), ("←→", "range"), ("PgUp PgDn", "scroll")],
            None => vec![("Enter", "open"), ("←→", "range"), ("↑↓", "select")],
        }
    }

    pub(super) fn history_key(&mut self, key: KeyEvent) {
        let h = &mut self.history;
        let n = match &h.data {
            Some(Ok(d)) => d.all.len(),
            _ => 0,
        };
        if let Some(by) = widgets::steps(key.code) {
            if h.open.is_some() {
                h.scroll = h.scroll.saturating_add_signed(by);
            } else {
                widgets::step(&mut h.table, n, by);
            }
            return;
        }
        match key.code {
            KeyCode::Left | KeyCode::Char('h') if h.range > 0 => {
                h.range -= 1;
                self.history_again();
            }
            KeyCode::Right | KeyCode::Char('l') if h.range + 1 < RANGES.len() => {
                h.range += 1;
                self.history_again();
            }
            KeyCode::Enter if h.open.is_none() => {
                let Some(Ok(d)) = &h.data else { return };
                let Some(s) = h.table.selected().and_then(|i| d.all.get(i)) else {
                    return;
                };
                if s.model == TOTAL {
                    return self.warn("select one model below the total, then press Enter");
                }
                h.open = Some(s.model.clone());
                self.history_again();
            }
            _ => {}
        }
    }

    pub(super) fn history_draw(&mut self, f: &mut Frame, area: Rect) {
        let h = &mut self.history;
        let range = Line::from(vec![
            Span::styled(" ← ", bold(pal::ACCENT)),
            Span::styled(RANGES[h.range].1, bold(pal::TEXT)),
            Span::styled(" → ", bold(pal::ACCENT)),
        ])
        .right_aligned();
        let title = match &h.open {
            Some(m) => format!("history · {m}"),
            None => "history".to_owned(),
        };
        let block = widgets::panel(title).title_top(range);
        let width = widgets::inside(area);
        let say = |lines: Vec<Line<'static>>| {
            let lines: Vec<Line> = lines
                .iter()
                .flat_map(|l| widgets::wrap(l, width, 0))
                .collect();
            Paragraph::new(lines)
        };
        let d = match &h.data {
            None => {
                let lines = hint_lines("Reading the state database…", &[]);
                return f.render_widget(say(lines).block(block), area);
            }
            Some(Err(e)) => {
                let lines = hint_lines(
                    "The history cannot be read.",
                    &[e, "It is read again every 10 seconds."],
                );
                return f.render_widget(say(lines).block(block), area);
            }
            Some(Ok(d)) => d,
        };
        if d.all.is_empty() {
            let path = crate::ui::tilde(&d.path.display().to_string());
            let lines = if d.exists {
                hint_lines(
                    &format!("No model was used in the {}.", RANGES[h.range].1),
                    &["Press → for a longer range."],
                )
            } else {
                hint_lines(
                    "Nothing was recorded yet.",
                    &[
                        &format!("The server records what each model uses into {path}."),
                        "Press 3 for Serve and u to start it, then send some requests.",
                    ],
                )
            };
            return f.render_widget(say(lines).block(block), area);
        }
        let block = block.title_bottom(Line::from(Span::styled(
            format!(" {} to {} UTC ", minute(d.since), minute(d.until)),
            fg(pal::MUTED),
        )));

        if let Some(open) = &h.open {
            let Some((_, periods, events)) = d.detail.as_ref().filter(|(m, ..)| m == open) else {
                let lines = hint_lines("Reading the state database…", &[]);
                return f.render_widget(say(lines).block(block), area);
            };
            let step = step(d.since, d.until);
            let wide = area.width >= 120;
            let mut lines = vec![Line::from(Span::styled(
                format!(
                    " {:<16} {:>7} {:>5} {:>9} {:>10} {:>6} {:>11}{}",
                    if step == HOUR { "HOUR" } else { "DAY" },
                    "LOADED",
                    "REQ",
                    "TOKENS IN",
                    "TOKENS OUT",
                    "TOK/S",
                    "FIRST TOKEN",
                    if wide {
                        format!(" {:>21} {:>13} {:>11}", "MEMORY", "CPU", "GPU")
                    } else {
                        String::new()
                    }
                ),
                bold(pal::MUTED),
            ))];
            for p in periods {
                let start = minute(p.first_hour.div_euclid(step) * step);
                let start = if step == HOUR { &start } else { &start[..10] };
                lines.push(Line::from(format!(
                    " {start:<16} {:>7} {:>5} {:>9} {:>10} {:>6} {:>11}{}",
                    duration(p.loaded_seconds),
                    p.requests,
                    p.prompt_tokens,
                    p.gen_tokens,
                    speed(p),
                    first_token(p),
                    if wide {
                        format!(
                            " {:>21} {:>13} {:>11}",
                            pair(&p.memory, &gib_text),
                            pair(&p.cpu, &percent_text),
                            pair(&p.gpu, &percent_text)
                        )
                    } else {
                        String::new()
                    }
                )));
            }
            lines.push(Line::raw(""));
            lines.push(Line::from(Span::styled(
                format!(" LOADS AND UNLOADS · {}, the newest first", events.len()),
                bold(pal::MUTED),
            )));
            for e in events.iter().rev() {
                let took = e.load_ms.map_or(String::new(), |ms| {
                    format!("took {:.1} s", ms as f64 / 1000.0)
                });
                lines.push(Line::from(format!(
                    " {:<16} {:<9} {took}",
                    minute(e.at),
                    e.kind.as_str()
                )));
            }
            let room = usize::from(area.height.saturating_sub(2));
            h.scroll = h.scroll.min(lines.len().saturating_sub(room));
            f.render_widget(
                Paragraph::new(lines)
                    .block(block)
                    .scroll((h.scroll.min(usize::from(u16::MAX)) as u16, 0)),
                area,
            );
            return;
        }

        let [top, below] =
            Layout::vertical([Constraint::Min(5), Constraint::Length(8)]).areas(area);
        let right = |s: String| Cell::from(Line::from(s).right_aligned());
        let rows = d.all.iter().map(|s| {
            let style = if s.model == TOTAL {
                bold(pal::ACCENT)
            } else {
                bold(pal::TEXT)
            };
            Row::new(vec![
                Cell::from(Span::styled(label(s).to_owned(), style)),
                right(duration(s.loaded_seconds)),
                right(s.loads.to_string()),
                right(s.evictions.to_string()),
                right(s.requests.to_string()),
                right(s.prompt_tokens.to_string()),
                right(s.gen_tokens.to_string()),
                right(speed(s)),
            ])
        });
        let head = [
            "MODEL", "LOADED", "LOADS", "EVICTED", "REQ", "IN", "OUT", "TOK/S",
        ];
        let table = Table::new(
            rows,
            [
                Constraint::Min(16),
                Constraint::Length(7),
                Constraint::Length(5),
                Constraint::Length(7),
                Constraint::Length(6),
                Constraint::Length(9),
                Constraint::Length(9),
                Constraint::Length(6),
            ],
        )
        .header(Row::new(head.iter().enumerate().map(|(i, h)| {
            let l = Line::from(Span::styled(*h, bold(pal::MUTED)));
            Cell::from(if i > 0 { l.right_aligned() } else { l })
        })))
        .block(block)
        .row_highlight_style(ratatui::style::Style::default().bg(pal::SEL_BG))
        .highlight_symbol(Span::styled("▌", fg(pal::ACCENT)));
        if h.table.selected().is_some_and(|i| i >= d.all.len()) {
            h.table.select(Some(d.all.len() - 1));
        }
        f.render_stateful_widget(table, top, &mut h.table);

        let Some(s) = h.table.selected().and_then(|i| d.all.get(i)) else {
            return;
        };
        let fact = |k: &str, v: String, note: &str| {
            Line::from(vec![
                Span::styled(format!(" {k:<12}"), fg(pal::MUTED)),
                Span::styled(v, bold(pal::TEXT)),
                Span::styled(note.to_owned(), fg(pal::MUTED)),
            ])
        };
        let plan = match of_plan(s) {
            Some(p) => format!(
                "{} GiB, and the peak was {p:.0}% of it",
                g1(s.planned_bytes)
            ),
            None => "-".to_owned(),
        };
        let load = s
            .load_seconds()
            .map_or("-".to_owned(), |t| format!("{t:.1} s"));
        let lines = vec![
            fact(
                "memory",
                pair(&s.memory, &gib_text),
                "  peak / mean while loaded",
            ),
            fact("GPU memory", pair(&s.gpu_memory, &gib_text), ""),
            fact("planned", plan, ""),
            fact(
                "CPU · GPU",
                format!(
                    "{} · {}",
                    pair(&s.cpu, &percent_text),
                    pair(&s.gpu, &percent_text)
                ),
                "",
            ),
            fact("load time", load, ""),
            fact("first token", first_token(s), ""),
        ];
        f.render_widget(
            Paragraph::new(lines).block(widgets::panel(format!("fingerprint · {}", label(s)))),
            below,
        );
    }
}

#[cfg(test)]
pub(super) mod tests {
    use loadmaster_state::history::{Batch, Event, EventKind, Sample, Usage, record};

    use super::super::tests::{app, at_home, last_said, press, shows, small, wait, wait_for};
    use super::*;

    /// Four days of two models at fixed times, for the captures. `open` shows one model.
    pub(in crate::cmd::tui) fn sample(a: &mut App, names: [&str; 2], open: Option<&str>) {
        // 2026-12-22 12:00 UTC.
        const NOW: i64 = 1_797_940_800;
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("state.db");
        let state = StateArgs {
            state_db: Some(file),
        };
        let mut db = state.open().unwrap();
        for day in 0..4 {
            for (i, model) in names.into_iter().enumerate() {
                let n = (4 - day) as u64 * (i as u64 + 1);
                let at = NOW - day * DAY - i as i64 * HOUR;
                let sample = |model: &str| Sample {
                    model: model.into(),
                    memory_bytes: Some(1 << 30),
                    gpu_memory_bytes: Some((3 + i as u64) << 30),
                    cpu_percent: Some(50.0 + day as f64),
                    gpu_percent: Some(80.0),
                    planned_bytes: 6 << 30,
                    tok_s: Some(40.0),
                };
                let batch = Batch {
                    at,
                    samples: vec![sample(model), sample(TOTAL)],
                    usage: vec![Usage {
                        model: model.into(),
                        loaded_seconds: 600.0 * n as f64,
                        requests: 7 * n,
                        prompt_tokens: 12_340 * n,
                        gen_tokens: 4000 * n,
                        gen_seconds: 100.0 * n as f64,
                        timed_tokens: 4000 * n,
                        ttft_seconds: 0.7 * n as f64,
                        ttft_count: 7 * n,
                    }],
                    events: vec![Event {
                        at,
                        model: model.into(),
                        kind: EventKind::Load,
                        load_ms: Some(2500),
                        planned_bytes: Some(6 << 30),
                    }],
                };
                record(&mut db, &batch).unwrap();
            }
        }
        let (since, until) = (NOW - 7 * DAY, NOW);
        a.history.open = open.map(str::to_owned);
        a.history.data = Some(Ok(Data {
            since,
            until,
            path: "/home/ana/.loadmaster/state.db".into(),
            exists: true,
            all: store::summaries(&db, since, until).unwrap(),
            detail: open.map(|m| {
                let step = step(since, until);
                let periods = store::periods(&db, m, since, until, step).unwrap();
                (
                    m.to_owned(),
                    periods,
                    store::events(&db, m, since, until).unwrap(),
                )
            }),
        }));
    }

    /// A range without any use, or no database at all.
    pub(in crate::cmd::tui) fn nothing(a: &mut App, exists: bool) {
        a.history.data = Some(Ok(Data {
            since: 0,
            until: 0,
            path: "/home/ana/.loadmaster/state.db".into(),
            exists,
            all: Vec::new(),
            detail: None,
        }));
    }

    #[test]
    fn usage_and_fingerprints_per_model_and_in_total() {
        let test = "history::tests::usage_and_fingerprints_per_model_and_in_total";
        at_home(
            test,
            |_| Vec::new(),
            |_| {
                let mut a = app("rtx 3090");
                press(&mut a, KeyCode::Char('4'));
                shows(&mut a, &["Reading the state database"]);
                wait_for(&mut a, "Nothing was recorded yet");
                shows(&mut a, &["Press 3 for Serve", "state.db"]);

                let now = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .as_secs() as i64;
                let mut db = StateArgs { state_db: None }.open().unwrap();
                let sample = |model: &str| Sample {
                    model: model.into(),
                    memory_bytes: Some(1 << 30),
                    gpu_memory_bytes: Some(3 << 30),
                    cpu_percent: Some(50.0),
                    gpu_percent: None,
                    planned_bytes: 4 << 30,
                    tok_s: Some(40.0),
                };
                let batch = Batch {
                    at: now - 3 * DAY,
                    samples: vec![sample("alpha"), sample(TOTAL)],
                    usage: vec![Usage {
                        model: "alpha".into(),
                        loaded_seconds: 600.0,
                        requests: 7,
                        prompt_tokens: 1234,
                        gen_tokens: 400,
                        gen_seconds: 10.0,
                        timed_tokens: 400,
                        ttft_seconds: 0.7,
                        ttft_count: 7,
                    }],
                    events: vec![Event {
                        at: now - 3 * DAY,
                        model: "alpha".into(),
                        kind: EventKind::Load,
                        load_ms: Some(2500),
                        planned_bytes: Some(4 << 30),
                    }],
                };
                record(&mut db, &batch).unwrap();
                a.history_again();
                wait_for(&mut a, "alpha");
                shows(
                    &mut a,
                    &["total", "1234", "last 7 days", "fingerprint · total"],
                );
                press(&mut a, KeyCode::Enter);
                assert!(last_said(&a).contains("select one model"));
                press(&mut a, KeyCode::Down);
                a.toast = None;
                shows(
                    &mut a,
                    &[
                        "fingerprint · alpha",
                        "75% of it",
                        "3.0 GiB / 3.0 GiB",
                        "unknown",
                    ],
                );

                // One model by day, then by hour in a short range, where it was not used.
                press(&mut a, KeyCode::Enter);
                wait_for(&mut a, "LOADS AND UNLOADS");
                shows(
                    &mut a,
                    &["history · alpha", "DAY", "40.0", "100 ms", "took 2.5 s"],
                );
                press(&mut a, KeyCode::Esc);
                press(&mut a, KeyCode::Left);
                wait(&mut a, "range", |a| small(a).contains("No model was used"));
                shows(&mut a, &["last 24 hours", "longer range"]);
            },
        );
    }

    #[test]
    fn a_database_that_cannot_be_read_says_so() {
        let mut a = app("rtx 3090");
        a.screen = Screen::History;
        a.history.data = Some(Err("disk error".into()));
        shows(&mut a, &["cannot be read", "disk error"]);
    }
}
