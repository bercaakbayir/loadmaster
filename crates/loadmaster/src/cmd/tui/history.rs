//! The History screen: what `loadmaster history` prints, from the state database that the
//! server records into (ADR 0021).

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use loadmaster_state::Db;
use loadmaster_state::clients::{self, ProjectUsage};
use loadmaster_state::history::{self as store, Summary, TOTAL};
use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::Color;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Paragraph, TableState};

use super::charts::{self, Bucket};
use super::widgets::{self, Col, bold, fg, g1, hint_lines, pal};
use super::{App, Msg, Screen};
use crate::cmd::StateArgs;
use crate::cmd::history::{
    DAY, Frequency, HOUR, duration, first_token, gib_text, label, minute, of_plan, pair,
    percent_text, speed, step,
};

/// The ranges, and their words. The database keeps 90 days.
const RANGES: [(i64, &str); 4] = [
    (DAY, "last 24 hours"),
    (7 * DAY, "last 7 days"),
    (30 * DAY, "last 30 days"),
    (90 * DAY, "last 90 days"),
];
/// The server writes every 10 seconds. What it counted since is added from its live numbers.
const REFRESH: Duration = Duration::from_secs(2);

/// What the chart below the table shows of the selected model.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum View {
    Requests,
    Tokens,
    Memory,
    Fingerprint,
}

const VIEWS: [(View, &str); 4] = [
    (View::Requests, "requests"),
    (View::Tokens, "tokens"),
    (View::Memory, "memory"),
    (View::Fingerprint, "fingerprint"),
];

/// Requests, prompt tokens and generated tokens of each model.
type Counts = HashMap<String, [u64; 3]>;

#[derive(Clone)]
pub(super) struct Data {
    since: i64,
    until: i64,
    path: PathBuf,
    /// The database is there.
    exists: bool,
    all: Vec<Summary>,
    /// Each model by hour or day, and the total.
    periods: HashMap<String, Vec<Summary>>,
    /// What the database has counted from a day before this program started, always the same
    /// start: see [`State::base`].
    counts: Counts,
    /// The model that was asked for, and its events.
    detail: Option<(String, Vec<store::Event>)>,
    /// Who used what, in the order of the projects.
    projects: Vec<ProjectUsage>,
    /// The oldest thing that the database knows.
    known_since: Option<i64>,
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
    view: View,
    /// The projects show in place of the models.
    by_project: bool,
    projects: TableState,
    /// When this program started.
    started: i64,
    /// The database had this before the running server counted anything. The server's own
    /// count, plus this, less what the database has now, is what it did not write yet.
    base: HashMap<String, [i64; 3]>,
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
            view: View::Requests,
            by_project: false,
            projects: TableState::default().with_selected(Some(0)),
            started: now(),
            base: HashMap::new(),
        }
    }
}

impl State {
    /// A new server counts from 0.
    pub(super) fn new_server(&mut self) {
        self.base.clear();
    }
}

fn counts(s: &Summary) -> [u64; 3] {
    [s.requests, s.prompt_tokens, s.gen_tokens]
}

fn add(s: &mut Summary, more: [u64; 3]) {
    s.requests += more[0];
    s.prompt_tokens += more[1];
    s.gen_tokens += more[2];
}

/// The periods of every model together. The memory of the total is measured, not a sum.
fn total(of: &HashMap<String, Vec<Summary>>, measured: Vec<Summary>, step: i64) -> Vec<Summary> {
    let mut out: BTreeMap<i64, Summary> = BTreeMap::new();
    for p in measured {
        out.insert(p.first_hour.div_euclid(step), p);
    }
    for p in of.values().flatten() {
        let at = p.first_hour.div_euclid(step);
        let sum = out.entry(at).or_insert_with(|| Summary {
            first_hour: p.first_hour,
            ..Summary::default()
        });
        add(sum, counts(p));
    }
    out.into_values().collect()
}

fn now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64)
}

fn read(range: i64, model: Option<String>, started: i64) -> anyhow::Result<Data> {
    let until = now();
    let since = until - range;
    let state = StateArgs { state_db: None };
    let mut out = Data {
        since,
        until,
        path: state.path()?,
        exists: false,
        all: Vec::new(),
        periods: HashMap::new(),
        counts: HashMap::new(),
        detail: None,
        projects: Vec::new(),
        known_since: None,
    };
    if let Some(db) = state.open_existing()? {
        out.exists = true;
        out.all = store::summaries(&db, since, until)?;
        out.fill(&db, model)?;
        out.projects = clients::usage(&db, since, until)?;
        out.known_since = store::known_since(&db)?;
        let counted = store::summaries(&db, started - DAY, until)?;
        out.counts = counted
            .iter()
            .map(|s| (s.model.clone(), counts(s)))
            .collect();
    }
    Ok(out)
}

impl Data {
    /// The periods of each model, and the events of the one that is open.
    fn fill(&mut self, db: &Db, open: Option<String>) -> anyhow::Result<()> {
        let step = step(self.since, self.until);
        let periods = |m: &str| store::periods(db, m, self.since, self.until, step);
        let mut all = HashMap::new();
        for s in self.all.iter().filter(|s| s.model != TOTAL) {
            all.insert(s.model.clone(), periods(&s.model)?);
        }
        let sum = total(&all, periods(TOTAL)?, step);
        all.insert(TOTAL.to_owned(), sum);
        self.periods = all;
        if let Some(m) = open {
            let events = store::events(db, &m, self.since, self.until)?;
            self.detail = Some((m, events));
        }
        Ok(())
    }

    /// Add what the server counted and did not write yet: `waiting` by model.
    fn add_live(&mut self, waiting: &Counts) {
        let step = step(self.since, self.until);
        let now = store::hour_of(self.until);
        let sum = waiting
            .values()
            .fold([0; 3], |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]]);
        if sum == [0; 3] {
            return;
        }
        let mut names: Vec<&String> = waiting.keys().filter(|n| waiting[*n] != [0; 3]).collect();
        names.sort();
        let new = |name: &str| Summary {
            model: name.to_owned(),
            first_hour: now,
            last_hour: now,
            ..Summary::default()
        };
        if self.all.first().is_none_or(|s| s.model != TOTAL) {
            self.all.insert(0, new(TOTAL));
        }
        let each = names.into_iter().map(|n| (n.as_str(), waiting[n]));
        for (name, more) in each.chain([(TOTAL, sum)]) {
            match self.all.iter_mut().find(|s| s.model == name) {
                Some(s) => add(s, more),
                None => {
                    let mut s = new(name);
                    add(&mut s, more);
                    self.all.push(s);
                }
            }
            let periods = self.periods.entry(name.to_owned()).or_default();
            let last = periods
                .last_mut()
                .filter(|p| p.first_hour.div_euclid(step) == now.div_euclid(step));
            match last {
                Some(p) => add(p, more),
                None => {
                    let mut p = new(name);
                    add(&mut p, more);
                    periods.push(p);
                }
            }
        }
    }
}

impl App {
    pub(super) fn history_tick(&mut self) {
        // Once also when a server runs: what the database has then is where its count starts.
        let first = self.served_is_up() && self.history.read_at.is_none();
        if !(self.screen == Screen::History || first) || self.history.asked.is_some() {
            return;
        }
        if self.history.read_at.is_some_and(|t| t.elapsed() < REFRESH) {
            return;
        }
        let id = self.id();
        let h = &mut self.history;
        h.asked = Some((id, Instant::now()));
        let (range, model) = (RANGES[h.range].0, h.open.clone());
        let (tx, started) = (self.tx.clone(), h.started);
        std::thread::spawn(move || {
            let r = read(range, model, started).map_err(|e| format!("{e:#}"));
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

    /// The server told its counts, asked for at `asked_at`. Only an answer that is newer than
    /// the last read of the database is compared with it: then the server has counted all
    /// that it wrote, so the difference is never too large.
    pub(super) fn history_counted(&mut self, asked_at: Option<Instant>) {
        let live = self.served_totals();
        let h = &mut self.history;
        let (Some(Ok(d)), Some(read_at), Some(asked_at)) = (&h.data, h.read_at, asked_at) else {
            return;
        };
        if asked_at < read_at {
            return;
        }
        for (name, live) in live {
            let had = d.counts.get(&name).copied().unwrap_or_default();
            let base = h.base.entry(name).or_insert([i64::MIN; 3]);
            for i in 0..3 {
                base[i] = base[i].max(had[i] as i64 - live[i] as i64);
            }
        }
    }

    /// What the server counted and did not write yet.
    fn history_waiting(&self) -> Counts {
        let h = &self.history;
        let Some(Ok(d)) = &h.data else {
            return Counts::new();
        };
        let live = self.served_totals().into_iter();
        live.filter_map(|(name, live)| {
            let base = h.base.get(&name)?;
            let had = d.counts.get(&name).copied().unwrap_or_default();
            let left = |i: usize| (live[i] as i64 + base[i] - had[i] as i64).max(0) as u64;
            Some((name, [left(0), left(1), left(2)]))
        })
        .collect()
    }

    /// The numbers to show: the database, and what is not in it yet.
    fn history_data(&self) -> Option<Data> {
        let Some(Ok(d)) = &self.history.data else {
            return None;
        };
        let mut d = d.clone();
        d.add_live(&self.history_waiting());
        Some(d)
    }

    /// Read again at once, for another range or model. The old answer is dropped.
    fn history_again(&mut self) {
        self.history.asked = None;
        self.history.read_at = None;
        self.history.scroll = 0;
    }

    #[cfg(all(test, unix))]
    pub(super) fn history_open(&self) -> Option<&str> {
        self.history.open.as_deref()
    }

    pub(super) fn history_close(&mut self) -> bool {
        let open = self.history.open.take().is_some();
        if open {
            self.history_again();
        }
        open || std::mem::take(&mut self.history.by_project)
    }

    pub(super) fn history_keys(&self) -> Vec<(&'static str, &'static str)> {
        match self.history.open {
            Some(_) => vec![("Esc", "back"), ("←→", "range"), ("PgUp PgDn", "scroll")],
            None if self.history.by_project => {
                vec![("p", "by model"), ("←→", "range"), ("↑↓", "select")]
            }
            None => vec![
                ("Enter", "open"),
                ("←→", "range"),
                ("v", "next view"),
                ("p", "by project"),
                ("↑↓", "select"),
            ],
        }
    }

    pub(super) fn history_key(&mut self, key: KeyEvent) {
        let models: Vec<String> = self
            .history_data()
            .map_or(Vec::new(), |d| d.all.into_iter().map(|s| s.model).collect());
        let n = models.len();
        let h = &mut self.history;
        if h.by_project && h.open.is_none() {
            let n = match &h.data {
                Some(Ok(d)) => d.projects.len(),
                _ => 0,
            };
            if let Some(by) = widgets::steps(key.code) {
                return widgets::step(&mut h.projects, n, by);
            }
            // These are about the models, which do not show.
            if matches!(key.code, KeyCode::Char('v') | KeyCode::Enter) {
                return;
            }
        }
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
            KeyCode::Char('p') if h.open.is_none() => h.by_project = !h.by_project,
            KeyCode::Char('v') if h.open.is_none() => {
                let i = VIEWS.iter().position(|(v, _)| *v == h.view).unwrap_or(0);
                h.view = VIEWS[(i + 1) % VIEWS.len()].0;
            }
            KeyCode::Enter if h.open.is_none() => {
                let Some(model) = h.table.selected().and_then(|i| models.get(i)) else {
                    return;
                };
                if model == TOTAL {
                    return self.warn("select one model below the total, then press Enter");
                }
                h.open = Some(model.clone());
                self.history_again();
            }
            _ => {}
        }
    }

    pub(super) fn history_draw(&mut self, f: &mut Frame, area: Rect) {
        let shown = self.history_data();
        let h = &mut self.history;
        let range = Line::from(vec![
            Span::styled(" ← ", bold(pal::ACCENT)),
            Span::styled(RANGES[h.range].1, bold(pal::TEXT)),
            Span::styled(" → ", bold(pal::ACCENT)),
        ])
        .right_aligned();
        let title = match &h.open {
            Some(m) => format!(
                "history · {}",
                widgets::cut(m, usize::from(area.width).saturating_sub(40))
            ),
            None if h.by_project => "history · by project".to_owned(),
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
        let d = match (&h.data, &shown) {
            (None, _) | (Some(Ok(_)), None) => {
                let lines = hint_lines("Reading the state database…", &[]);
                return f.render_widget(say(lines).block(block), area);
            }
            (Some(Err(e)), _) => {
                let lines = hint_lines(
                    "The history cannot be read.",
                    &[e, "It is read again every 2 seconds."],
                );
                return f.render_widget(say(lines).block(block), area);
            }
            (Some(Ok(_)), Some(d)) => d,
        };
        if h.by_project && h.open.is_none() && !d.projects.is_empty() {
            if h.projects.selected().is_none_or(|i| i >= d.projects.len()) {
                h.projects.select(Some(d.projects.len() - 1));
            }
            return draw_projects(f, area, block, d, &mut h.projects);
        }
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
        if h.by_project && h.open.is_none() {
            let lines = hint_lines(
                &format!("No project sent a request in the {}.", RANGES[h.range].1),
                &["Press → for a longer range, or p for the models.", LABELS],
            );
            return f.render_widget(say(lines).block(block), area);
        }
        let block = block.title_bottom(Line::from(Span::styled(
            format!(" {} to {} UTC ", minute(d.since), minute(d.until)),
            fg(pal::MUTED),
        )));

        if let Some(open) = &h.open {
            let Some((_, events)) = d.detail.as_ref().filter(|(m, _)| m == open) else {
                let lines = hint_lines("Reading the state database…", &[]);
                return f.render_widget(say(lines).block(block), area);
            };
            let step = step(d.since, d.until);
            let wide = width >= 121;
            let periods = d.periods.get(open).map_or(&[][..], Vec::as_slice);
            let mut lines = vec![Line::from(Span::styled(
                format!(
                    "{:<16} {:>7} {:>5} {:>9} {:>10} {:>6} {:>11}{}",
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
                    "{start:<16} {:>7} {:>5} {:>9} {:>10} {:>6} {:>11}{}",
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
                format!("LOADS AND UNLOADS · {}, the newest first", events.len()),
                bold(pal::MUTED),
            )));
            for e in events.iter().rev() {
                let took = e.load_ms.map_or(String::new(), |ms| {
                    format!("took {:.1} s", ms as f64 / 1000.0)
                });
                lines.push(Line::from(format!(
                    "{:<16} {:<9} {took}",
                    minute(e.at),
                    e.kind.as_str()
                )));
            }
            let lines: Vec<Line> = lines
                .into_iter()
                .map(|l| widgets::cut_line(l, width))
                .collect();
            widgets::scrolled(f, area, block, &lines, &mut h.scroll);
            return;
        }

        // The chart has what the table leaves; both have room for some lines at least.
        let rows = (d.all.len() as u16 + 3).clamp(5, (area.height / 2).max(5));
        let [top, below] =
            Layout::vertical([Constraint::Length(rows), Constraint::Min(6)]).areas(area);
        let rows = d
            .all
            .iter()
            .map(|s| {
                let style = if s.model == TOTAL {
                    bold(pal::ACCENT)
                } else {
                    bold(pal::TEXT)
                };
                vec![
                    Line::from(Span::styled(label(s).to_owned(), style)),
                    Line::from(duration(s.loaded_seconds)),
                    Line::from(s.loads.to_string()),
                    Line::from(s.evictions.to_string()),
                    Line::from(s.requests.to_string()),
                    Line::from(s.prompt_tokens.to_string()),
                    Line::from(s.gen_tokens.to_string()),
                    Line::from(speed(s)),
                ]
            })
            .collect();
        let cols = [
            Col::rest("MODEL", 12),
            Col::right("LOADED", 7),
            Col::right("LOADS", 5),
            Col::right("EVICTED", 7),
            Col::right("REQ", 6),
            Col::right("IN", 9),
            Col::right("OUT", 9),
            Col::right("TOK/S", 6),
        ];
        if h.table.selected().is_some_and(|i| i >= d.all.len()) {
            h.table.select(Some(d.all.len() - 1));
        }
        widgets::table(f, top, block, &cols, rows, &mut h.table);

        let Some(s) = h.table.selected().and_then(|i| d.all.get(i)) else {
            return;
        };
        let wide = below.width >= 130;
        let (chart, facts) = if wide {
            let [a, b] =
                Layout::horizontal([Constraint::Min(80), Constraint::Length(48)]).areas(below);
            (a, Some(b))
        } else {
            (below, (h.view == View::Fingerprint).then_some(below))
        };
        if let Some(area) = facts {
            let lines = widgets::wrap_all(&fingerprint(s), widgets::inside(area), 13);
            let title = format!("fingerprint · {}", label(s));
            let block = if wide {
                widgets::panel(widgets::cut(&title, widgets::inside(area)))
            } else {
                h.panel(s, area, false)
            };
            f.render_widget(Paragraph::new(lines).block(block), area);
            if !wide {
                return;
            }
        }
        // Beside the fingerprint there is always a chart.
        if h.view == View::Fingerprint {
            h.view = View::Requests;
        }
        let w = widgets::inside(chart);
        let room = usize::from(chart.height.saturating_sub(2));
        let lines = h.chart(d, s, w, room);
        f.render_widget(Paragraph::new(lines).block(h.panel(s, chart, wide)), chart);
    }
}

/// How a project gets its name (ADR 0037).
const LABELS: &str = "A client names its project with the header X-Loadmaster-Project, or with the API key lm-<project>. Without one its program name counts.";

/// `history --by project`: who used which model.
fn draw_projects(
    f: &mut Frame,
    area: Rect,
    block: ratatui::widgets::Block<'static>,
    d: &Data,
    table: &mut TableState,
) {
    let wide = area.width >= 100;
    let often = Frequency::new(d.since, d.until, d.known_since, HashMap::new());
    let rows = d
        .projects
        .iter()
        .map(|u| {
            let last = minute(u.last_at);
            let mut cells = vec![
                Line::from(Span::styled(u.project.clone(), bold(pal::TEXT))),
                Line::from(u.model.clone()),
                Line::from(u.requests.to_string()),
                Line::from(format!("{:.1}", often.per_day(u.requests))),
                Line::from(Span::styled(
                    u.errors.to_string(),
                    fg(if u.errors > 0 { pal::BAD } else { pal::MUTED }),
                )),
                Line::from(u.gen_tokens.to_string()),
                Line::from(if wide { last } else { last[5..10].to_owned() }),
            ];
            if wide {
                cells.insert(5, Line::from(u.prompt_tokens.to_string()));
            }
            cells
        })
        .collect();
    let mut cols = vec![
        Col::left("PROJECT", if wide { 22 } else { 16 }),
        Col::rest("MODEL", 12),
        Col::right("REQ", 6),
        Col::right("PER DAY", 7),
        Col::right("ERRORS", 6),
        Col::right("OUT", 9),
        Col::right("LAST", if wide { 16 } else { 5 }),
    ];
    if wide {
        cols.insert(5, Col::right("IN", 9));
    }
    let [top, note] = Layout::vertical([Constraint::Min(5), Constraint::Length(2)]).areas(area);
    widgets::table(f, top, block, &cols, rows, table);
    let line = Line::from(Span::styled(LABELS, fg(pal::MUTED)));
    let lines = widgets::wrap_all(&[line], usize::from(note.width).saturating_sub(4), 0);
    let lines: Vec<Line> = lines
        .into_iter()
        .map(|mut l| {
            l.spans.insert(0, Span::raw("  "));
            l
        })
        .collect();
    f.render_widget(Paragraph::new(lines), note);
}

impl State {
    /// The panel of the views, with the name of the model that they are about.
    fn panel(&self, s: &Summary, area: Rect, beside: bool) -> ratatui::widgets::Block<'static> {
        let names = VIEWS.map(|(_, n)| n);
        let names = if beside { &names[..3] } else { &names[..] };
        let open = VIEWS
            .iter()
            .find(|(v, _)| *v == self.view)
            .map_or("", |v| v.1);
        let name = widgets::cut(label(s), widgets::inside(area));
        widgets::view_panel(names, open).title_bottom(Line::from(vec![
            Span::raw(" "),
            Span::styled(name, bold(pal::TEXT)),
            Span::raw(" "),
        ]))
    }

    /// The open chart of a model: a heading with the units, and columns over time.
    fn chart(&self, d: &Data, s: &Summary, width: usize, height: usize) -> Vec<Line<'static>> {
        const OUT: (char, Color) = ('█', pal::ACCENT);
        const IN: (char, Color) = ('▒', pal::MUTED);
        let step = step(d.since, d.until);
        let periods = d.periods.get(&s.model).map_or(&[][..], Vec::as_slice);
        let gib = |b: f64| b / (1u64 << 30) as f64;
        let memory = |p: &Summary| gib(p.gpu_memory.max.or(p.memory.max).unwrap_or(0.0));
        let gpu = periods.iter().any(|p| p.gpu_memory.max.is_some());
        let value = |p: Option<&Summary>| match self.view {
            View::Tokens => p.map_or(vec![0.0; 2], |p| {
                vec![p.gen_tokens as f64, p.prompt_tokens as f64]
            }),
            View::Memory => vec![p.map_or(0.0, memory)],
            _ => vec![p.map_or(0.0, |p| p.requests as f64)],
        };
        let buckets: Vec<Bucket> = (d.since.div_euclid(step)..=d.until.div_euclid(step))
            .map(|i| {
                let at = minute(i * step);
                let label = if step == HOUR { &at[11..] } else { &at[5..10] };
                let p = periods.iter().find(|p| p.first_hour.div_euclid(step) == i);
                Bucket {
                    label: label.to_owned(),
                    values: value(p),
                }
            })
            .collect();
        let empty = buckets.iter().all(|b| b.values.iter().all(|v| *v == 0.0));
        let join = match self.view {
            View::Memory => f64::max,
            _ => |a, b| a + b,
        };
        let (buckets, k) = charts::squeeze(buckets, width.saturating_sub(charts::AXIS), join);
        let unit = if step == HOUR { "hour" } else { "day" };
        let per = match k {
            1 => format!("per {unit}, UTC"),
            k => format!("per {k} {unit}s, UTC"),
        };
        let mut glyphs = vec![OUT];
        let mut head = Vec::new();
        let text = |t: String| Span::styled(t, fg(pal::MUTED));
        match self.view {
            View::Tokens => {
                glyphs.push(IN);
                head.push(text(format!("tokens {per} · ")));
                head.push(Span::styled(OUT.0.to_string(), fg(OUT.1)));
                head.push(text(" generated  ".to_owned()));
                head.push(Span::styled(IN.0.to_string(), fg(IN.1)));
                head.push(text(" prompt".to_owned()));
            }
            View::Memory => {
                let what = if gpu { "GPU memory" } else { "memory" };
                head.push(text(format!("peak {what} in GiB, {per}")));
                if s.planned_bytes > 0 {
                    head.push(text(format!(" · planned {}", g1(s.planned_bytes))));
                }
            }
            _ => head.push(text(format!("requests {per}"))),
        }
        let mut lines = widgets::wrap_all(&[Line::from(head)], width, 2);
        if empty {
            lines.push(Line::raw(""));
            lines.push(Line::from(match self.view {
                View::Memory => "No memory was measured in this time.",
                _ => "No request in this time.",
            }));
            return lines;
        }
        let left = height.saturating_sub(lines.len());
        lines.extend(charts::columns(&buckets, &glyphs, width, left));
        lines
    }
}

/// What the model used while it was loaded, against its plan.
fn fingerprint(s: &Summary) -> Vec<Line<'static>> {
    let fact = |k: &str, v: String| {
        Line::from(vec![
            Span::styled(format!("{k:<12} "), fg(pal::MUTED)),
            Span::styled(v, bold(pal::TEXT)),
        ])
    };
    let used = |x: &store::Stat, f: &dyn Fn(f64) -> String| match (x.max, x.mean()) {
        (Some(max), Some(mean)) => format!("{} peak, {} mean", f(max), f(mean)),
        _ => "unknown".to_owned(),
    };
    let plan = of_plan(s).map_or("-".to_owned(), |p| {
        format!("{} GiB, the peak was {p:.0}% of it", g1(s.planned_bytes))
    });
    let load = s
        .load_seconds()
        .map_or("-".to_owned(), |t| format!("{t:.1} s"));
    vec![
        fact("memory", used(&s.memory, &gib_text)),
        fact("GPU memory", used(&s.gpu_memory, &gib_text)),
        fact("planned", plan),
        fact("CPU", used(&s.cpu, &percent_text)),
        fact("GPU", used(&s.gpu, &percent_text)),
        fact("load time", load),
        fact("first token", first_token(s)),
    ]
}

#[cfg(test)]
pub(super) mod tests {
    use loadmaster_state::history::{Batch, Event, EventKind, Sample, Usage, record};

    use super::super::tests::{app, at_home, last_said, press, shows, small, wait, wait_for};
    use super::*;

    /// Four days of two models at fixed times, for the captures. `open` shows one model.
    #[cfg(unix)]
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
                let who = |project: &str, requests| ProjectUsage {
                    model: model.into(),
                    project: project.into(),
                    requests,
                    errors: i as u64,
                    prompt_tokens: 1700 * requests,
                    gen_tokens: 570 * requests,
                    gen_seconds: 14.0 * requests as f64,
                    last_at: at,
                };
                let used = [who("shop", 5 * n), who("openai", 2 * n)];
                clients::record(&mut db, at, &used[i..]).unwrap();
            }
        }
        let (since, until) = (NOW - 7 * DAY, NOW);
        a.history.open = open.map(str::to_owned);
        let mut data = Data {
            since,
            until,
            path: "/home/ana/.loadmaster/state.db".into(),
            exists: true,
            all: store::summaries(&db, since, until).unwrap(),
            periods: HashMap::new(),
            counts: Counts::new(),
            detail: None,
            projects: clients::usage(&db, since, until).unwrap(),
            known_since: store::known_since(&db).unwrap(),
        };
        data.fill(&db, open.map(str::to_owned)).unwrap();
        a.history.data = Some(Ok(data));
    }

    /// A range without any use, or no database at all.
    pub(in crate::cmd::tui) fn nothing(a: &mut App, exists: bool) {
        a.history.data = Some(Ok(Data {
            since: 0,
            until: 0,
            path: "/home/ana/.loadmaster/state.db".into(),
            exists,
            all: Vec::new(),
            periods: HashMap::new(),
            counts: Counts::new(),
            detail: None,
            projects: Vec::new(),
            known_since: None,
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
                    &["total", "1234", "last 7 days", "requests per day, UTC"],
                );
                press(&mut a, KeyCode::Enter);
                assert!(last_said(&a).contains("select one model"));
                press(&mut a, KeyCode::Down);
                a.toast = None;
                for unit in [
                    "requests per day",
                    "tokens per day",
                    "memory in GiB, per day",
                ] {
                    shows(&mut a, &[unit, "0 └───"]);
                    press(&mut a, KeyCode::Char('v'));
                }
                let s = small(&mut a);
                for want in ["[fingerprint]", "75% of it", "3.0 GiB peak", "unknown"] {
                    assert!(s.contains(want), "no `{want}` in\n{s}");
                }
                // A wide screen has it beside a chart.
                shows(&mut a, &["75% of it", "alpha"]);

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

    /// What the server counted shows at once, before it is in the database, and only once
    /// when it is there too.
    #[test]
    fn requests_of_the_running_server_show_without_a_wait() {
        let mut a = app("rtx 3090");
        a.screen = Screen::History;
        nothing(&mut a, true);
        let now = now();
        let read = |a: &mut App, counted: u64| {
            let Some(Ok(d)) = &mut a.history.data else {
                panic!("no data");
            };
            (d.since, d.until) = (now - 7 * DAY, now);
            d.counts = [("alpha".to_owned(), [counted, 0, 0])].into();
            a.history.read_at = Some(Instant::now());
        };
        let status = |a: &mut App, total: u64| {
            let model = serde_json::json!({
                "name": "alpha",
                "status": {"value": "loaded"},
                "traffic": {"requests_total": total},
            });
            a.served.asked_now();
            a.served_status(Ok(vec![model]));
        };
        let waiting = |a: &App| a.history_waiting().get("alpha").map_or(0, |w| w[0]);
        // Five from an earlier server are in the database when this one answers first.
        read(&mut a, 5);
        status(&mut a, 0);
        assert_eq!(waiting(&a), 0);
        status(&mut a, 2);
        assert_eq!(waiting(&a), 2);
        shows(&mut a, &["alpha", "total", "requests per day"]);
        // One of the two was written, then both.
        read(&mut a, 6);
        assert_eq!(waiting(&a), 1);
        read(&mut a, 7);
        assert_eq!(waiting(&a), 0);
        // Another server counts from 0.
        a.served_status(Err("refused".into()));
        read(&mut a, 7);
        status(&mut a, 0);
        status(&mut a, 1);
        assert_eq!(waiting(&a), 1);
    }

    #[test]
    fn a_database_that_cannot_be_read_says_so() {
        let mut a = app("rtx 3090");
        a.screen = Screen::History;
        a.history.data = Some(Err("disk error".into()));
        shows(&mut a, &["cannot be read", "disk error"]);
    }
}
