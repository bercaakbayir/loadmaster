//! The Library screen: local models planned at the current settings, and one of them in
//! views: its plan, `--explain`, its layers, its measured speed.

use std::collections::{HashMap, HashSet};

use loadmaster_lock::Lockfile;
use loadmaster_plan::explain::{self, Style};
use loadmaster_plan::{Error, Placement, Plan, PlanRequest};
use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Paragraph, TableState};

use super::widgets::{self, Col, bold, ctx_label, fg, g1, pal};
use super::{App, Model};

/// How a model fits at the current settings.
#[derive(Clone, Copy, PartialEq, Eq, Debug, PartialOrd, Ord)]
pub(super) enum Fit {
    Gpu,
    Offload,
    No,
    Na,
}

impl Fit {
    pub(super) fn badge(self) -> Span<'static> {
        let (s, c) = match self {
            Fit::Gpu => ("● GPU    ", pal::OK),
            Fit::Offload => ("◐ OFFLOAD", pal::WARN),
            Fit::No => ("✗ NO FIT ", pal::BAD),
            Fit::Na => ("· n/a    ", pal::MUTED),
        };
        Span::styled(s, bold(c))
    }
}

/// Why a model has no plan: the text `plan` prints, and the fit it means.
#[derive(Debug)]
pub(super) struct Failure {
    pub(super) text: String,
    fit: Fit,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Sort {
    Fit,
    Name,
    Size,
    Speed,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Show {
    All,
    Runnable,
    GpuOnly,
    /// No request for some weeks.
    Unused,
}

/// What is shown of an open model.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum View {
    Plan,
    Explain,
    Layers,
    Speed,
    Test,
}

const VIEWS: [(View, &str); 5] = [
    (View::Plan, "plan"),
    (View::Explain, "explain"),
    (View::Layers, "layers"),
    (View::Speed, "speed"),
    (View::Test, "test"),
];

pub(super) struct State {
    /// The selected model is open in this view.
    pub(super) open: Option<View>,
    /// The first line of the view that shows.
    pub(super) scroll: usize,
    pub(super) models: Vec<Model>,
    /// Splits chosen by hand in the layers view, by index into `models`.
    pub(super) placements: HashMap<usize, Placement>,
    /// The plan of each model at the current settings, or why there is none (with ANSI
    /// styles, as `plan` prints it).
    pub(super) plans: Vec<Result<Plan, Failure>>,
    pub(super) fits: Vec<Fit>,
    /// `models.lock` sources, to mark the models already in it.
    locked: HashSet<String>,
    sort: Sort,
    show: Show,
    pub(super) filter: String,
    pub(super) filtering: bool,
    table: TableState,
    /// The models of a set, by index into `models`.
    marks: HashSet<usize>,
    /// Files in the stores that are not readable models.
    unreadable: usize,
    pub(super) usage: super::usage::State,
    /// The removal that the open question is about.
    pub(super) removing: Option<crate::cmd::rm::Ready>,
}

impl State {
    pub(super) fn new(models: Vec<Model>) -> Self {
        State {
            open: None,
            scroll: 0,
            models,
            placements: HashMap::new(),
            plans: Vec::new(),
            fits: Vec::new(),
            locked: HashSet::new(),
            sort: Sort::Fit,
            show: Show::All,
            filter: String::new(),
            filtering: false,
            table: TableState::default().with_selected(Some(0)),
            marks: HashSet::new(),
            unreadable: 0,
            usage: super::usage::State::default(),
            removing: None,
        }
    }

    /// The marked models, in the order of `models`.
    pub(super) fn marked(&self) -> Vec<usize> {
        let mut v: Vec<usize> = self.marks.iter().copied().collect();
        v.sort_unstable();
        v
    }

    fn tok_s(&self, i: usize) -> u32 {
        match &self.plans[i] {
            Ok(p) => p
                .speed
                .as_ref()
                .and_then(|s| s.at.first())
                .map_or(0, |a| a.tok_s_x10.0),
            Err(_) => 0,
        }
    }

    /// Indices into `models`: filtered, then sorted.
    pub(super) fn visible(&self) -> Vec<usize> {
        let q = self.filter.to_lowercase();
        let mut v: Vec<usize> = (0..self.models.len())
            .filter(|&i| q.is_empty() || self.models[i].name.to_lowercase().contains(&q))
            .filter(|&i| match self.show {
                Show::All => true,
                Show::Runnable => matches!(self.fits[i], Fit::Gpu | Fit::Offload),
                Show::GpuOnly => self.fits[i] == Fit::Gpu,
                Show::Unused => self.usage.of(&self.models[i]).is_some_and(|u| u.unused),
            })
            .collect();
        let m = &self.models;
        match self.sort {
            Sort::Fit => v.sort_by(|&a, &b| {
                self.fits[a]
                    .cmp(&self.fits[b])
                    .then(m[b].info.n_params.cmp(&m[a].info.n_params))
                    .then(m[a].name.cmp(&m[b].name))
            }),
            Sort::Name => v.sort_by(|&a, &b| m[a].name.cmp(&m[b].name)),
            Sort::Size => v.sort_by_key(|&i| std::cmp::Reverse(m[i].info.weight_bytes)),
            Sort::Speed => v.sort_by_key(|&i| std::cmp::Reverse(self.tok_s(i))),
        }
        v
    }

    pub(super) fn selected(&self) -> Option<usize> {
        self.table
            .selected()
            .and_then(|i| self.visible().get(i).copied())
    }
}

fn color() -> Style {
    Style {
        color: true,
        wrap: false,
    }
}

impl App {
    /// Plan model `i` at the current settings and its hand-set split, if any.
    pub(super) fn plan_one(&self, i: usize) -> Result<Plan, Failure> {
        let m = &self.models.models[i];
        self.plan_at(m, self.models.placements.get(&i).copied())
    }

    pub(super) fn plan_at(&self, m: &Model, placement: Option<Placement>) -> Result<Plan, Failure> {
        let m = &m.info;
        let na = |text: String| Failure { text, fit: Fit::Na };
        let (gpu, extra_gpus) = super::super::pick_gpus(&self.snap, self.settings.gpu())
            .map_err(|e| na(e.to_string()))?;
        let ctx = self.settings.ctx();
        if ctx.is_some_and(|c| c > m.n_ctx_train) {
            return Err(na(format!(
                "Trained for {} tokens of context; pick a shorter one with ←.",
                m.n_ctx_train
            )));
        }
        let req = PlanRequest {
            ctx,
            runtime: self.settings.runtime_for(m),
            extra_gpus,
            placement,
            ..PlanRequest::default()
        };
        loadmaster_plan::plan(m, &self.snap, &gpu, &req).map_err(|e| match e {
            Error::CannotFit(n) => Failure {
                text: explain::no_fit(&n, false, color()),
                fit: Fit::No,
            },
            e => na(e.to_string()),
        })
    }

    pub(super) fn models_replan(&mut self) {
        // Nothing is planned yet on the first call.
        let keep = (self.models.fits.len() == self.models.models.len())
            .then(|| self.models.selected())
            .flatten();
        let plans: Vec<_> = (0..self.models.models.len())
            .map(|i| self.plan_one(i))
            .collect();
        self.models.fits = self
            .models
            .models
            .iter()
            .zip(&plans)
            .map(|(m, p)| match p {
                Ok(p) if p.placement.is_full(m.info.n_layer) => Fit::Gpu,
                Ok(_) => Fit::Offload,
                Err(f) => f.fit,
            })
            .collect();
        self.models.plans = plans;
        self.models_mark_locked();
        if let Some(i) = keep {
            self.models_select_model(i);
        }
    }

    /// Take the models of a new scan. Marks, splits and the selection stay on their models.
    pub(super) fn models_replace(
        &mut self,
        models: Vec<Model>,
        unreadable: Vec<String>,
        select: Option<String>,
    ) {
        let s = &mut self.models;
        let before = s.selected().map(|i| s.models[i].name.clone());
        let place = |m: &Model| {
            models
                .iter()
                .position(|n| n.name == m.name && n.info.path == m.info.path)
        };
        let marks = s.marks.iter().filter_map(|i| place(&s.models[*i]));
        let marks: HashSet<usize> = marks.collect();
        let placements = s.placements.iter();
        let placements: HashMap<usize, Placement> = placements
            .filter_map(|(i, p)| Some((place(&s.models[*i])?, *p)))
            .collect();
        s.models = models;
        s.marks = marks;
        s.placements = placements;
        s.plans.clear();
        s.fits.clear();
        s.unreadable = unreadable.len();
        self.models_replan();
        let s = &mut self.models;
        let target = select
            .clone()
            .and_then(|n| s.models.iter().position(|m| m.name == n))
            .or_else(|| {
                s.models
                    .iter()
                    .position(|m| Some(&m.name) == before.as_ref())
            });
        if select.is_some() && target.is_some_and(|i| !s.visible().contains(&i)) {
            // The new model must show.
            s.filter.clear();
            s.show = Show::All;
        }
        if s.table.selected().is_none() || target.is_none() {
            s.table.select(Some(0));
        }
        if let Some(i) = target {
            self.models_select_model(i);
        }
        for why in unreadable {
            self.said.push(super::Said {
                at: std::time::SystemTime::now(),
                text: format!("not a readable model: {why}"),
                bad: true,
            });
        }
    }

    /// Clear the filter, when there is one.
    pub(super) fn models_unfilter(&mut self) -> bool {
        let s = &mut self.models;
        let any = !s.filter.is_empty();
        s.filter.clear();
        any
    }

    /// Re-plan one model (its split changed in the layers view).
    pub(super) fn models_replan_one(&mut self, i: usize) {
        let p = self.plan_one(i);
        let n = self.models.models[i].info.n_layer;
        self.models.fits[i] = match &p {
            Ok(p) if p.placement.is_full(n) => Fit::Gpu,
            Ok(_) => Fit::Offload,
            Err(f) => f.fit,
        };
        self.models.plans[i] = p;
    }

    /// Select model `i` in the table, wherever sorting put it.
    pub(super) fn models_select_model(&mut self, i: usize) {
        if let Some(row) = self.models.visible().iter().position(|&v| v == i) {
            self.models.table.select(Some(row));
        }
    }

    pub(super) fn models_mark_locked(&mut self) {
        self.models.locked = Lockfile::load(&self.lock_path)
            .map(|l| l.models.into_iter().map(|m| m.source).collect())
            .unwrap_or_default();
    }

    fn in_lock(&self, m: &Model) -> bool {
        self.models.locked.contains(&loadmaster_lock::source_string(
            &m.info.source,
            &m.info.path,
        ))
    }

    fn models_move(&mut self, by: isize) {
        let n = self.models.visible().len();
        widgets::step(&mut self.models.table, n, by);
        self.models.scroll = 0;
    }

    fn models_open(&mut self, view: View) {
        if self.models.selected().is_some() {
            self.models.open = Some(view);
            self.models.scroll = 0;
        }
    }

    pub(super) fn models_keys(&self) -> Vec<(&'static str, &'static str)> {
        let s = &self.models;
        if s.models.is_empty() {
            return vec![("1", "find a model"), ("R", "read the folders again")];
        }
        match s.open {
            Some(View::Layers) => {
                let moe = s.selected().is_some_and(|i| s.models[i].info.is_moe());
                let mut keys = vec![("v", "next view"), ("+ −", "GPU / CPU")];
                if moe {
                    keys.push(("[ ]", "experts"));
                }
                keys.extend([("> <", "all"), ("0", "reset"), ("a", "add to lock")]);
                keys.push(("Esc", "back"));
                keys
            }
            Some(_) => vec![
                ("v", "next view"),
                ("a", "add to lock"),
                ("b", "bench"),
                ("t", "test"),
                ("c", "copy command"),
                ("Esc", "back"),
                ("D", "remove"),
                ("i", "alternatives"),
                ("←→", "ctx"),
                ("↑↓", "other model"),
                ("Q", "print and quit"),
            ],
            None => {
                let mut keys = vec![("Enter", "open")];
                if s.marks.len() > 1 {
                    keys.push(("C", "compare the marked"));
                    keys.push(("P", "plan the marked"));
                }
                keys.extend([("a", "add to lock"), ("t", "test")]);
                keys.extend([
                    ("D", "remove"),
                    ("Space", "mark"),
                    ("b", "bench"),
                    ("c", "copy command"),
                    ("i", "alternatives"),
                    ("U", "clean up"),
                    ("/", "filter"),
                    ("Q", "print and quit"),
                ]);
                keys
            }
        }
    }

    pub(super) fn models_key(&mut self, key: KeyEvent) {
        let s = &mut self.models;
        if s.filtering {
            match key.code {
                KeyCode::Esc => {
                    s.filter.clear();
                    s.filtering = false;
                }
                KeyCode::Enter => s.filtering = false,
                KeyCode::Backspace => {
                    s.filter.pop();
                }
                KeyCode::Char(c) => s.filter.push(c),
                _ => return,
            }
            s.table.select(Some(0));
            return;
        }
        if let Some(view) = s.open {
            match key.code {
                KeyCode::PageUp => s.scroll = s.scroll.saturating_sub(10),
                KeyCode::PageDown => s.scroll += 10,
                KeyCode::Home => s.scroll = 0,
                KeyCode::End => s.scroll = usize::MAX / 2,
                KeyCode::Char('v') => {
                    let i = VIEWS.iter().position(|(v, _)| *v == view).unwrap_or(0);
                    self.models_open(VIEWS[(i + 1) % VIEWS.len()].0);
                }
                // These are about the list, which does not show.
                KeyCode::Char('/' | 's' | 'f' | ' ' | 'P' | 'C' | 'U') | KeyCode::Enter => {}
                _ if view == View::Layers && self.layers_key(key) => {}
                _ => self.models_act(key),
            }
        } else {
            self.models_act(key);
        }
    }

    fn models_act(&mut self, key: KeyEvent) {
        if let Some(by) = widgets::steps(key.code) {
            return self.models_move(by);
        }
        let s = &mut self.models;
        match key.code {
            KeyCode::Char('/') => s.filtering = true,
            KeyCode::Char('s') => {
                s.sort = match s.sort {
                    Sort::Fit => Sort::Name,
                    Sort::Name => Sort::Size,
                    Sort::Size => Sort::Speed,
                    Sort::Speed => Sort::Fit,
                };
                s.table.select(Some(0));
            }
            KeyCode::Char('f') => {
                s.show = match s.show {
                    Show::All => Show::Runnable,
                    Show::Runnable => Show::GpuOnly,
                    Show::GpuOnly => Show::Unused,
                    Show::Unused => Show::All,
                };
                s.table.select(Some(0));
                if s.show == Show::Unused {
                    self.usage_say_unused();
                }
            }
            KeyCode::Char('e') => self.models_open(View::Explain),
            KeyCode::Char('p') => self.models_open(View::Layers),
            KeyCode::Char('c') => match self.models_command() {
                Some(cmd) => {
                    let how = widgets::copy(&cmd);
                    self.say(format!("launch command {how}"));
                }
                None => self.warn("no launch command: the model does not fit at these settings"),
            },
            KeyCode::Char('Q') => match self.models_command() {
                Some(cmd) => self.leave(Some(cmd)),
                None => self.warn("no launch command: the model does not fit at these settings"),
            },
            KeyCode::Enter => self.models_open(View::Plan),
            KeyCode::Char('a') => self.models_add(),
            KeyCode::Char('b') => self.bench_ask(),
            KeyCode::Char('t') => self.test_ask(),
            KeyCode::Char('D') => self.remove_ask(),
            KeyCode::Char(' ') => {
                if let Some(i) = s.selected() {
                    if !s.marks.remove(&i) {
                        s.marks.insert(i);
                    }
                    self.models_move(1);
                }
            }
            KeyCode::Char('i') => {
                if let Some(i) = s.selected() {
                    self.hub_instead(i);
                }
            }
            KeyCode::Char('P') => self.set_open(),
            KeyCode::Char('C') => self.compare_open(),
            KeyCode::Char('U') => self.upkeep.open = true,
            _ => {}
        }
    }

    fn models_command(&self) -> Option<String> {
        let i = self.models.selected()?;
        self.models.plans[i]
            .as_ref()
            .ok()
            .map(loadmaster_plan::emit::command)
    }

    /// Add the selected model to models.lock at the current settings, creating the file.
    fn models_add(&mut self) {
        let Some(i) = self.models.selected() else {
            return;
        };
        let m = &self.models.models[i];
        let plan = match &self.models.plans[i] {
            Ok(p) => p.clone(),
            Err(_) => {
                self.warn(format!(
                    "{} does not fit at these settings; nothing added",
                    m.name
                ));
                return;
            }
        };
        if self.in_lock(m) {
            self.warn(format!(
                "{} is already in {}",
                m.name,
                self.lock_path.display()
            ));
            return;
        }
        match add_to_lock(&self.lock_path, &m.info, &plan) {
            Ok(msg) => {
                self.say(msg);
                self.models_mark_locked();
                self.served_reload();
            }
            Err(e) => self.warn(format!("{e:#}")),
        }
    }

    pub(super) fn models_draw(&mut self, f: &mut Frame, area: Rect) {
        if let (Some(view), Some(i)) = (self.models.open, self.models.selected()) {
            return self.models_draw_open(f, area, view, i);
        }
        // Nothing to open: the filter or a scan took the model away.
        self.models.open = None;
        if self.models.models.is_empty() {
            return self.models_draw_empty(f, area);
        }
        let (table_area, detail_area) = if area.width >= 130 {
            let [a, b] =
                Layout::horizontal([Constraint::Percentage(58), Constraint::Percentage(42)])
                    .areas(area);
            (a, b)
        } else {
            // Room for the table first; the rest of the plan is one Enter away.
            let rows = (self.models.visible().len() as u16 + 3).clamp(6, 16);
            let table = rows.min((area.height / 2).max(6));
            let [a, b] =
                Layout::vertical([Constraint::Length(table), Constraint::Min(4)]).areas(area);
            (a, b)
        };
        self.models_draw_table(f, table_area);
        self.models_draw_detail(f, detail_area);
    }

    fn models_draw_empty(&self, f: &mut Frame, area: Rect) {
        let lines = match self.scanning {
            Some(t) => widgets::hint_lines(
                &format!(
                    "{} reading the model folders · {:.0} s",
                    widgets::spinner(t),
                    t.elapsed().as_secs_f64()
                ),
                &["The HF cache, Ollama, LM Studio and --path directories. Only headers are read."],
            ),
            None => widgets::hint_lines(
                "No model on this machine yet.",
                &[
                    "Press 1 for Find: it shows models that run on this machine, and downloads one.",
                    "Looked in the HF cache, Ollama, LM Studio and --path directories.",
                    "Press R after you put a model there yourself.",
                ],
            ),
        };
        let lines = widgets::wrap_all(&lines, widgets::inside(area), 0);
        f.render_widget(Paragraph::new(lines).block(widgets::panel("models")), area);
    }

    /// One model, in one of its views.
    fn models_draw_open(&mut self, f: &mut Frame, area: Rect, view: View, i: usize) {
        let m = &self.models.models[i];
        let names = VIEWS.map(|(_, n)| n);
        let open = VIEWS.iter().find(|(v, _)| *v == view).map_or("", |v| v.1);
        let block = widgets::view_panel(&names, open);
        let w = widgets::inside(area);
        let mut lines = vec![Line::from(Span::styled(
            widgets::cut(&m.name, w),
            bold(pal::TEXT),
        ))];
        let indent = match view {
            View::Plan => {
                lines.extend(self.models_plan_lines(i, w));
                2
            }
            View::Explain => {
                let text = match &self.models.plans[i] {
                    Ok(p) => explain::explain(p, color()),
                    Err(f) => f.text.clone(),
                };
                lines.push(Line::raw(""));
                lines.extend(widgets::ansi_text(&text).lines);
                4
            }
            View::Layers => {
                lines.extend(self.layers_lines(i, w));
                2
            }
            View::Speed => {
                lines.extend(self.speed_lines(i));
                2
            }
            View::Test => {
                lines.extend(self.sheet_lines(i));
                19
            }
        };
        let lines = widgets::wrap_all(&lines, w, indent);
        widgets::scrolled(f, area, block, &lines, &mut self.models.scroll);
    }

    fn speed_lines(&self, i: usize) -> Vec<Line<'static>> {
        let m = &self.models.models[i];
        let mut lines = vec![Line::raw("")];
        if let Some(sp) = self.models.plans[i]
            .as_ref()
            .ok()
            .and_then(|p| p.speed.as_ref())
        {
            lines.push(Line::from(vec![
                Span::styled("estimated ", fg(pal::MUTED)),
                Span::styled(sp.headline(), bold(pal::OK)),
                Span::styled(" at the settings above", fg(pal::MUTED)),
            ]));
        }
        let measured = self.bench_lines(&m.info);
        if measured.is_empty() {
            lines.extend(widgets::hint_lines(
                "Not measured on this machine yet.",
                &["b runs the model with fixed prompts and stores its real speed. It takes some minutes."],
            ));
        } else {
            lines.push(Line::raw(""));
            lines.extend(measured);
        }
        lines
    }

    fn models_draw_table(&mut self, f: &mut Frame, area: Rect) {
        let s = &self.models;
        let visible = s.visible();
        // Without room for each column, the kind of the model goes first.
        let wide = area.width >= 100;
        let used = (wide || s.show == Show::Unused) && matches!(s.usage.data, Some(Ok(_)));
        let taken = if wide { 62 } else { 55 } + if used { 6 } else { 0 };
        let name_w = usize::from(area.width.saturating_sub(taken));
        let rows = visible
            .iter()
            .map(|&i| {
                let m = &s.models[i];
                let (ctx, mem, speed) = match &s.plans[i] {
                    Ok(p) => (
                        ctx_label(p.ctx),
                        g1(p.footprint.gpu_bytes),
                        p.speed.as_ref().map_or("-".into(), |sp| {
                            sp.headline().trim_end_matches(" tok/s").to_owned()
                        }),
                    ),
                    Err(_) => ("-".into(), "-".into(), "-".into()),
                };
                // The quants of one repo differ at the end of a long name: show the file.
                let marked = if s.marks.contains(&i) { 2 } else { 0 };
                let shown = match m.name.rsplit_once('/') {
                    Some((_, file)) if m.name.chars().count() + marked > name_w => file.to_owned(),
                    _ => m.name.clone(),
                };
                let mut name = vec![Span::styled(shown, bold(pal::TEXT))];
                if s.marks.contains(&i) {
                    name.insert(0, Span::styled("✚ ", bold(pal::ACCENT)));
                }
                let text = |t: String| Line::from(Span::styled(t, fg(pal::TEXT)));
                let mut cells = vec![
                    Line::from(s.fits[i].badge()),
                    Line::from(name),
                    text(m.info.quant.to_string()),
                    text(g1(m.info.weight_bytes)),
                    text(ctx),
                    text(mem),
                    Line::from(Span::styled(speed, fg(pal::OK))),
                    Line::from(if self.in_lock(m) {
                        Span::styled("◆", fg(pal::ACCENT))
                    } else {
                        Span::raw("")
                    }),
                ];
                if used {
                    cells.insert(7, text(s.usage.ago(m)));
                }
                if wide {
                    let kind = Span::styled(m.info.kind_label(), fg(pal::MUTED));
                    cells.insert(2, Line::from(kind));
                }
                cells
            })
            .collect();
        let sort = match s.sort {
            Sort::Fit => "fit",
            Sort::Name => "name",
            Sort::Size => "size",
            Sort::Speed => "speed",
        };
        let show = match s.show {
            Show::All => "all",
            Show::Runnable => "runnable",
            Show::GpuOnly => "on GPU",
            Show::Unused => "unused",
        };
        let title = if s.filtering || !s.filter.is_empty() {
            format!("models · /{}▏", widgets::cut(&s.filter, 24))
        } else {
            format!("models · {} of {}", visible.len(), s.models.len())
        };
        let title = match s.marks.len() {
            0 => title,
            n => format!("{title} · {n} marked"),
        };
        let mut foot = Vec::new();
        if s.show == Show::Unused {
            foot.push(self.usage_unused_foot());
        }
        if let Some(t) = self.scanning {
            foot.push(format!("{} reading the model folders", widgets::spinner(t)));
        }
        if s.unreadable > 0 {
            foot.push(format!("{} not readable (m)", s.unreadable));
        }
        if s.models.iter().any(|m| self.in_lock(m)) {
            foot.push("◆ in models.lock".to_owned());
        }
        foot.push("sizes in GiB".to_owned());
        let foot = widgets::cut(&foot.join(" · "), widgets::inside(area));
        let block = widgets::panel(title)
            .title_bottom(Span::styled(format!(" {foot} "), fg(pal::MUTED)))
            .title_top(
                Line::from(vec![
                    Span::styled(" s", bold(pal::ACCENT)),
                    Span::styled(" sort ", fg(pal::MUTED)),
                    Span::styled(sort, bold(pal::TEXT)),
                    Span::styled(" · ", fg(pal::MUTED)),
                    Span::styled("f", bold(pal::ACCENT)),
                    Span::styled(" show ", fg(pal::MUTED)),
                    Span::styled(show, bold(pal::TEXT)),
                    Span::raw(" "),
                ])
                .right_aligned(),
            );
        let mut cols = vec![
            Col::left("FIT", 9),
            Col::rest("MODEL", 12),
            Col::left("QUANT", 9),
            Col::right("SIZE", 5),
            Col::right("CTX", 5),
            Col::right("GPU", 5),
            Col::right("TOK/S", 9),
            Col::left("", 1),
        ];
        if used {
            cols.insert(7, Col::right("USED", 5));
        }
        if wide {
            cols.insert(2, Col::left("KIND", 6));
        }
        widgets::table(f, area, block, &cols, rows, &mut self.models.table);
    }

    /// The start of the plan of the selected model; Enter shows all of it.
    fn models_draw_detail(&self, f: &mut Frame, area: Rect) {
        let s = &self.models;
        let w = widgets::inside(area);
        let Some(i) = s.selected() else {
            let lines = widgets::hint_lines(
                "No model matches.",
                &["Esc clears the filter, and f shows more models."],
            );
            let lines = widgets::wrap_all(&lines, w, 0);
            return f.render_widget(Paragraph::new(lines).block(widgets::panel("plan")), area);
        };
        let lines = widgets::wrap_all(&self.models_plan_lines(i, w), w, 2);
        let room = usize::from(area.height.saturating_sub(2));
        let note = match lines.len().saturating_sub(room) {
            0 => String::new(),
            n => format!(" {n} more lines · Enter opens it "),
        };
        let block = widgets::panel(widgets::cut(&s.models[i].name, w))
            .title_bottom(Line::from(Span::styled(note, fg(pal::MUTED))));
        let shown: Vec<Line> = lines.into_iter().take(room).collect();
        f.render_widget(Paragraph::new(shown).block(block), area);
    }

    /// The plan of a model: the verdict, the memory, the settings, the command.
    fn models_plan_lines(&self, i: usize, w: usize) -> Vec<Line<'static>> {
        let m = &self.models.models[i];
        let mut lines = Vec::new();
        let about = Line::from(vec![
            Span::styled(m.info.arch.clone(), fg(pal::TEXT)),
            Span::styled(
                format!(
                    " · {:.1}B params · {} · trained ctx {} · {}",
                    m.info.params_b(),
                    m.info.quant,
                    ctx_label(m.info.n_ctx_train),
                    m.source
                ),
                fg(pal::MUTED),
            ),
        ]);
        let p = match &self.models.plans[i] {
            Err(e) => {
                lines.push(about);
                lines.extend(self.usage_lines(i));
                lines.push(Line::raw(""));
                lines.extend(widgets::ansi_text(&e.text).lines);
                return lines;
            }
            Ok(p) => p,
        };
        // The verdict, as `plan` words it.
        let verdict = explain::summary(p, color());
        if let Some(v) = verdict
            .lines()
            .find(|l| l.contains("Fits") || l.contains("fit"))
        {
            lines.push(widgets::ansi_text(v).lines.remove(0));
        }
        lines.push(about);
        let fact = |k: &str, v: String| {
            Line::from(vec![
                Span::styled(format!("{k:<11} "), fg(pal::MUTED)),
                Span::styled(v, fg(pal::TEXT)),
            ])
        };
        lines.push(fact(
            "models.lock",
            if self.in_lock(m) {
                "◆ it is there: 3 serves it".to_owned()
            } else {
                "not there yet: a adds it, then 3 serves it".to_owned()
            },
        ));
        lines.extend(self.usage_lines(i));
        lines.push(Line::raw(""));
        lines.push(Line::from(vec![
            Span::styled("GPU memory  ", bold(pal::TEXT)),
            Span::styled(
                format!(
                    "{} of {} budget",
                    explain::gib1(p.footprint.gpu_bytes),
                    explain::gib1(widgets::gpu_budget(p))
                ),
                fg(pal::MUTED),
            ),
        ]));
        lines.extend(super::charts::plan_bar(p, w));
        if p.footprint.host_bytes > 0 {
            let offload = !p.placement.is_full(m.info.n_layer);
            let host = explain::gib1(p.footprint.host_bytes);
            lines.push(Line::from(vec![
                Span::styled("host RAM    ", bold(pal::TEXT)),
                Span::styled(
                    if offload {
                        format!("{host} offloaded to the CPU")
                    } else {
                        format!("{host} for token embeddings and buffers")
                    },
                    fg(if offload { pal::WARN } else { pal::MUTED }),
                ),
            ]));
        }
        if let Some(sp) = &p.speed {
            lines.push(Line::from(vec![
                Span::styled(format!("{:<11} ", "speed"), fg(pal::MUTED)),
                Span::styled(sp.headline(), bold(pal::OK)),
                Span::styled(
                    match self.bench_line(&m.info) {
                        Some(measured) => format!(" estimated · {measured}"),
                        None => " estimated · b measures it".to_owned(),
                    },
                    fg(pal::MUTED),
                ),
            ]));
        }
        for wn in &p.warnings {
            lines.push(Line::from(vec![
                Span::styled("! ", bold(pal::WARN)),
                Span::styled(wn.short.clone(), fg(pal::WARN)),
            ]));
        }
        lines.push(Line::raw(""));
        let kv = format!("{:?}", p.kv).to_lowercase();
        lines.push(fact("context", format!("{} tokens · KV cache {kv}", p.ctx)));
        lines.push(fact(
            "layers",
            if p.placement.is_full(m.info.n_layer) {
                format!("all {} on the GPU", m.info.n_layer)
            } else {
                format!(
                    "{} of {} on the GPU",
                    p.placement.n_gpu_layers.min(m.info.n_layer),
                    m.info.n_layer
                )
            },
        ));
        lines.push(fact("runtime", p.runtime.name().to_owned()));
        lines.push(Line::raw(""));
        lines.push(Line::from(vec![
            Span::styled("launch command", bold(pal::TEXT)),
            Span::styled(" · c copies it", fg(pal::MUTED)),
        ]));
        lines.push(Line::from(Span::styled(
            loadmaster_plan::emit::command(p),
            fg(pal::ACCENT),
        )));
        lines
    }
}

/// Add a planned model to the lockfile at `path`, creating it for this GPU when missing.
/// The file is not hashed when its store does not already name it by hash (`lm add` does).
pub(super) fn add_to_lock(
    path: &std::path::Path,
    m: &loadmaster_model::ModelInfo,
    p: &Plan,
) -> anyhow::Result<String> {
    use crate::cmd::lock;
    let mut lf = if path.exists() {
        Lockfile::load(path)?
    } else {
        Lockfile::new(lock::host(&p.gpu))
    };
    let name = lock::unique(&lf, lock::default_name(m));
    let source = loadmaster_lock::source_string(&m.source, &m.path);
    let e = loadmaster_lock::Model::from_plan(&name, source, lock::sha256(m, true)?, p);
    lf.models.push(e);
    let problems = lf.problems();
    if !problems.is_empty() {
        anyhow::bail!("{}", problems.join("; "));
    }
    lf.save(path, true)?;
    Ok(format!(
        "added to {}; press 3 to serve it: {name} (ctx {}, {})",
        path.file_name().unwrap_or(path.as_os_str()).display(),
        p.ctx,
        explain::gib1(p.footprint.gpu_bytes),
    ))
}

#[cfg(test)]
mod tests {
    use super::super::tests::{app, app_in, press, screen, shows};
    use super::*;

    #[test]
    fn table_detail_and_memory_bar() {
        let mut a = app("rtx 3090");
        let s = screen(&mut a);
        assert!(s.contains("qwen3-8b") && s.contains("qwen3-30b-a3b"), "{s}");
        assert!(s.contains("● GPU"), "{s}");
        assert!(s.contains("GPU memory") && s.contains("weights"), "{s}");
        assert!(s.contains("llama-server"), "{s}");
        assert_eq!(a.models.fits, vec![Fit::Gpu, Fit::Gpu]);
    }

    #[test]
    fn context_replans_and_show_filters() {
        let mut a = app("8GB");
        let before = a.models.fits.clone();
        for _ in 0..6 {
            press(&mut a, KeyCode::Right);
        }
        assert_ne!(a.models.fits, before);
        press(&mut a, KeyCode::Char('f'));
        press(&mut a, KeyCode::Char('f'));
        assert!(
            a.models
                .visible()
                .iter()
                .all(|&i| a.models.fits[i] == Fit::Gpu)
        );
    }

    #[test]
    fn sort_by_name_and_filter() {
        let mut a = app("rtx 3090");
        press(&mut a, KeyCode::Char('s'));
        assert_eq!(a.models.visible(), vec![1, 0]);
        press(&mut a, KeyCode::Char('/'));
        for c in "8b".chars() {
            press(&mut a, KeyCode::Char(c));
        }
        press(&mut a, KeyCode::Enter);
        assert_eq!(a.models.visible(), vec![0]);
        assert!(screen(&mut a).contains("/8b"));
    }

    #[test]
    fn enter_opens_a_model_and_q_quits_with_its_command() {
        let mut a = app("rtx 3090");
        press(&mut a, KeyCode::Enter);
        assert_eq!((a.models.open, &a.exit), (Some(View::Plan), &None));
        press(&mut a, KeyCode::Esc);
        assert_eq!(a.models.open, None);
        press(&mut a, KeyCode::Char('Q'));
        let cmd = a.exit.clone().flatten().unwrap();
        assert!(cmd.starts_with("llama-server"), "{cmd}");
        assert!(!cmd.contains('\x1b') && !cmd.contains('\n'), "{cmd}");
    }

    #[test]
    fn the_views_of_a_model_follow_each_other() {
        let mut a = app("rtx 3090");
        press(&mut a, KeyCode::Char('e'));
        shows(&mut a, &["[explain]", "GPU total"]);
        press(&mut a, KeyCode::Char('v'));
        shows(&mut a, &["[layers]", "layer map"]);
        press(&mut a, KeyCode::Char('v'));
        shows(&mut a, &["[speed]", "Not measured on this machine yet"]);
        press(&mut a, KeyCode::Char('v'));
        shows(&mut a, &["[test]", "Not tested on this machine yet"]);
        press(&mut a, KeyCode::Char('v'));
        shows(&mut a, &["[plan]", "launch command"]);
        // Another model, in the same view.
        press(&mut a, KeyCode::Down);
        shows(&mut a, &["[plan]", "qwen3-8b"]);
        // A key of the list does nothing here.
        press(&mut a, KeyCode::Char(' '));
        assert!(a.models.marks.is_empty());
    }

    #[test]
    fn add_writes_models_lock_and_marks_the_model() {
        let dir = tempfile::tempdir().unwrap();
        let lock = dir.path().join("models.lock");
        let mut a = app_in("rtx 3090", lock.clone());
        press(&mut a, KeyCode::Char('a'));
        let lf = Lockfile::load(&lock).unwrap();
        assert_eq!(lf.models.len(), 1);
        assert!(screen(&mut a).contains("◆ in models.lock"));
        // Adding it again is refused.
        press(&mut a, KeyCode::Char('a'));
        assert_eq!(Lockfile::load(&lock).unwrap().models.len(), 1);
        assert!(a.toast.as_ref().is_some_and(|t| t.bad));
    }
}
