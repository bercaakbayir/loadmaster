//! The Models screen: local models planned at the current settings.

use std::collections::{HashMap, HashSet};

use loadmaster_lock::Lockfile;
use loadmaster_plan::explain::{self, Style};
use loadmaster_plan::{Error, Placement, Plan, PlanRequest};
use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Cell, Paragraph, Row, Table, TableState};

use super::widgets::{self, bold, ctx_label, fg, g1, pal};
use super::{App, Model, Overlay, truncate};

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
}

pub(super) struct State {
    pub(super) models: Vec<Model>,
    /// Splits chosen by hand on the Layers screen, by index into `models`.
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
}

impl State {
    pub(super) fn new(models: Vec<Model>) -> Self {
        State {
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

    /// Re-plan one model (its split changed on the Layers screen).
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
        if n == 0 {
            return;
        }
        let cur = self.models.table.selected().unwrap_or(0) as isize;
        let next = (cur + by).clamp(0, n as isize - 1) as usize;
        self.models.table.select(Some(next));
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
        match key.code {
            KeyCode::Up | KeyCode::Char('k') => self.models_move(-1),
            KeyCode::Down | KeyCode::Char('j') => self.models_move(1),
            KeyCode::PageUp => self.models_move(-10),
            KeyCode::PageDown => self.models_move(10),
            KeyCode::Home => self.models_move(isize::MIN / 2),
            KeyCode::End => self.models_move(isize::MAX / 2),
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
                    Show::GpuOnly => Show::All,
                };
                s.table.select(Some(0));
            }
            KeyCode::Char('e') => {
                if let Some(i) = s.selected() {
                    let text = match &s.plans[i] {
                        Ok(p) => explain::explain(p, color()),
                        Err(f) => f.text.clone(),
                    };
                    self.overlay = Some(Overlay {
                        title: format!("{} · explain", self.models.models[i].name),
                        text: widgets::ansi_text(&text),
                        scroll: 0,
                    });
                }
            }
            KeyCode::Char('c') => match self.models_command() {
                Some(cmd) => {
                    let how = widgets::copy(&cmd);
                    self.say(format!("launch command {how}"));
                }
                None => self.warn("no launch command: the model does not fit at these settings"),
            },
            KeyCode::Enter => match self.models_command() {
                Some(cmd) => self.leave(Some(cmd)),
                None => self.warn("no launch command: the model does not fit at these settings"),
            },
            KeyCode::Char('a') => self.models_add(),
            KeyCode::Char('p') => self.screen = super::Screen::Layers,
            KeyCode::Char('b') => self.bench_ask(),
            KeyCode::Char(' ') => {
                if let Some(i) = s.selected() {
                    if !s.marks.remove(&i) {
                        s.marks.insert(i);
                    }
                    self.models_move(1);
                }
            }
            KeyCode::Char('P') => self.set_open(),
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
        let (table_area, detail_area) = if area.width >= 130 {
            let [a, b] =
                Layout::horizontal([Constraint::Percentage(58), Constraint::Percentage(42)])
                    .areas(area);
            (a, b)
        } else {
            // Room for the table first; the rest of the plan is one `e` away.
            let rows = (self.models.visible().len() as u16 + 3).clamp(6, 16);
            let table = rows.min((area.height / 2).max(6));
            let [a, b] =
                Layout::vertical([Constraint::Length(table), Constraint::Min(4)]).areas(area);
            (a, b)
        };
        self.models_draw_table(f, table_area);
        self.models_draw_detail(f, detail_area);
    }

    fn models_draw_table(&mut self, f: &mut Frame, area: Rect) {
        let s = &self.models;
        let visible = s.visible();
        // Without room for each column, the kind of the model goes first.
        let wide = area.width >= 100;
        let mut head = vec!["FIT", "MODEL", "QUANT", "SIZE", "CTX", "GPU", "TOK/S", ""];
        if wide {
            head.insert(2, "KIND");
        }
        let header = Row::new(head.into_iter().map(|h| {
            let l = Line::from(Span::styled(h, bold(pal::MUTED)));
            Cell::from(match h {
                "SIZE" | "CTX" | "GPU" | "TOK/S" => l.right_aligned(),
                _ => l,
            })
        }));
        let rows: Vec<Row> = visible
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
                let locked = if self.in_lock(m) {
                    Span::styled("◆", fg(pal::ACCENT))
                } else {
                    Span::raw("")
                };
                // The quants of one repo differ at the end of a long name: show the file.
                let room = usize::from(area.width.saturating_sub(if wide { 60 } else { 53 }));
                let marked = if s.marks.contains(&i) { 2 } else { 0 };
                let shown = match m.name.rsplit_once('/') {
                    Some((_, file)) if m.name.chars().count() + marked > room => file.to_owned(),
                    _ => m.name.clone(),
                };
                let name = if s.marks.contains(&i) {
                    vec![
                        Span::styled("✚ ", bold(pal::ACCENT)),
                        Span::styled(shown.clone(), bold(pal::TEXT)),
                    ]
                } else {
                    vec![Span::styled(shown.clone(), bold(pal::TEXT))]
                };
                let mut cells = vec![
                    Cell::from(s.fits[i].badge()),
                    Cell::from(Line::from(name)),
                    Cell::from(Span::styled(m.info.quant.to_string(), fg(pal::TEXT))),
                    Cell::from(
                        Line::from(Span::styled(g1(m.info.weight_bytes), fg(pal::TEXT)))
                            .right_aligned(),
                    ),
                    Cell::from(Line::from(Span::styled(ctx, fg(pal::TEXT))).right_aligned()),
                    Cell::from(Line::from(Span::styled(mem, fg(pal::TEXT))).right_aligned()),
                    Cell::from(Line::from(Span::styled(speed, fg(pal::OK))).right_aligned()),
                    Cell::from(locked),
                ];
                if wide {
                    let kind = Span::styled(m.info.kind_label(), fg(pal::MUTED));
                    cells.insert(2, Cell::from(kind));
                }
                Row::new(cells)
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
        };
        let title = if s.filtering || !s.filter.is_empty() {
            format!("models · /{}▏", s.filter)
        } else {
            format!("models · {} of {}", visible.len(), s.models.len())
        };
        let title = match s.marks.len() {
            0 => title,
            n => format!("{title} · {n} marked"),
        };
        let mut foot = Vec::new();
        if let Some(t) = self.scanning {
            foot.push(format!("{} reading the model folders", widgets::spinner(t)));
        }
        if s.unreadable > 0 {
            foot.push(format!("{} not readable (m)", s.unreadable));
        }
        if !s.marks.is_empty() {
            foot.push("P plans the marked models together".to_owned());
        }
        if s.models.iter().any(|m| self.in_lock(m)) {
            foot.push("◆ in models.lock".to_owned());
        }
        let foot = match foot.is_empty() {
            true => String::new(),
            false => format!(" {} ", foot.join(" · ")),
        };
        let block = widgets::panel(title)
            .title_bottom(Span::styled(foot, fg(pal::MUTED)))
            .title_top(
                Line::from(vec![
                    Span::styled(" sort ", fg(pal::MUTED)),
                    Span::styled(sort, bold(pal::TEXT)),
                    Span::styled(" · show ", fg(pal::MUTED)),
                    Span::styled(show, bold(pal::TEXT)),
                    Span::raw(" "),
                ])
                .right_aligned(),
            );
        if let (true, Some(t)) = (s.models.is_empty(), self.scanning) {
            let head = format!(
                "{} reading the model folders · {:.0} s",
                widgets::spinner(t),
                t.elapsed().as_secs_f64()
            );
            let lines = widgets::hint_lines(
                &head,
                &["The HF cache, Ollama, LM Studio and --path directories. Only headers are read."],
            );
            f.render_widget(Paragraph::new(lines).block(block), area);
            return;
        }
        if s.models.is_empty() {
            f.render_widget(
                Paragraph::new(vec![
                    Line::raw(""),
                    Line::from(Span::styled("  No local models found.", bold(pal::TEXT))),
                    Line::from(Span::styled(
                        "  Looked in the HF cache, Ollama, LM Studio and --path directories.",
                        fg(pal::MUTED),
                    )),
                    Line::from(Span::styled(
                        "  Press 3 to find models on the Hub that fit this machine.",
                        fg(pal::MUTED),
                    )),
                ])
                .block(block),
                area,
            );
            return;
        }
        let table = Table::new(
            rows,
            [
                Constraint::Length(9),
                Constraint::Min(12),
                Constraint::Length(if wide { 6 } else { 9 }),
                Constraint::Length(if wide { 9 } else { 5 }),
                Constraint::Length(5),
                Constraint::Length(5),
                Constraint::Length(if wide { 5 } else { 9 }),
                Constraint::Length(if wide { 9 } else { 1 }),
                Constraint::Length(u16::from(wide)),
            ]
            .into_iter()
            .take(if wide { 9 } else { 8 }),
        )
        .header(header)
        .block(block)
        .column_spacing(1)
        .row_highlight_style(ratatui::style::Style::default().bg(pal::SEL_BG))
        .highlight_symbol(Span::styled("▌", fg(pal::ACCENT)));
        f.render_stateful_widget(table, area, &mut self.models.table);
    }

    fn models_draw_detail(&self, f: &mut Frame, area: Rect) {
        let s = &self.models;
        let Some(i) = s.selected() else {
            f.render_widget(
                Paragraph::new(Span::styled(" nothing selected", fg(pal::MUTED)))
                    .block(widgets::panel("plan")),
                area,
            );
            return;
        };
        let m = &s.models[i];
        let block = widgets::panel(truncate(&m.name, 60));
        let inner = block.inner(area);
        f.render_widget(block, area);
        let w = inner.width.saturating_sub(2).max(10);

        let mut lines = vec![Line::from(vec![
            Span::styled(format!(" {}", m.info.arch), fg(pal::TEXT)),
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
        ])];
        lines.push(Line::raw(""));
        match &s.plans[i] {
            Err(e) => {
                lines.extend(widgets::ansi_text(&e.text).lines.into_iter().map(|l| {
                    let mut spans = vec![Span::raw(" ")];
                    spans.extend(l.spans);
                    Line::from(spans)
                }));
            }
            Ok(p) => {
                // The verdict, as `plan` words it.
                let verdict = explain::summary(p, color());
                if let Some(v) = verdict
                    .lines()
                    .find(|l| l.contains("Fits") || l.contains("fit"))
                {
                    let mut spans = vec![Span::raw(" ")];
                    spans.extend(widgets::ansi_text(v).lines.remove(0).spans);
                    lines.push(Line::from(spans));
                }
                lines.push(Line::raw(""));
                lines.push(Line::from(vec![
                    Span::styled(" GPU memory ", bold(pal::TEXT)),
                    Span::styled(
                        format!(
                            "{} of {} budget",
                            explain::gib1(p.footprint.gpu_bytes),
                            explain::gib1(widgets::gpu_budget(p))
                        ),
                        fg(pal::MUTED),
                    ),
                ]));
                for mut l in widgets::memory_bar(p, w) {
                    l.spans.insert(0, Span::raw(" "));
                    lines.push(l);
                }
                if p.footprint.host_bytes > 0 {
                    let offload = !p.placement.is_full(m.info.n_layer);
                    lines.push(Line::from(vec![
                        Span::styled(" host RAM   ", bold(pal::TEXT)),
                        Span::styled(
                            if offload {
                                format!(
                                    "{} offloaded to the CPU",
                                    explain::gib1(p.footprint.host_bytes)
                                )
                            } else {
                                format!(
                                    "{} (token embeddings and buffers)",
                                    explain::gib1(p.footprint.host_bytes)
                                )
                            },
                            fg(if offload { pal::WARN } else { pal::MUTED }),
                        ),
                    ]));
                }
                lines.push(Line::raw(""));
                let fact = |k: &str, v: String| {
                    Line::from(vec![
                        Span::styled(format!(" {k:<11}"), fg(pal::MUTED)),
                        Span::styled(v, fg(pal::TEXT)),
                    ])
                };
                lines.push(fact("context", format!("{} tokens", p.ctx)));
                lines.push(fact(
                    "layers",
                    if p.placement.is_full(m.info.n_layer) {
                        format!("all {} on GPU", m.info.n_layer)
                    } else {
                        format!(
                            "{} of {} on GPU",
                            p.placement.n_gpu_layers.min(m.info.n_layer),
                            m.info.n_layer
                        )
                    },
                ));
                lines.push(fact("KV cache", format!("{:?}", p.kv).to_lowercase()));
                lines.push(fact("runtime", p.runtime.name().to_owned()));
                if let Some(sp) = &p.speed {
                    lines.push(Line::from(vec![
                        Span::styled(format!(" {:<11}", "speed"), fg(pal::MUTED)),
                        Span::styled(sp.headline(), bold(pal::OK)),
                        Span::styled(" estimated", fg(pal::MUTED)),
                    ]));
                }
                lines.extend(self.bench_lines(&m.info));
                for wn in &p.warnings {
                    lines.push(Line::from(vec![
                        Span::styled(" ! ", bold(pal::WARN)),
                        Span::styled(wn.short.clone(), fg(pal::WARN)),
                    ]));
                }
                lines.push(Line::raw(""));
                lines.push(Line::from(Span::styled(" launch", bold(pal::TEXT))));
                lines.push(Line::from(vec![
                    Span::raw(" "),
                    Span::styled(loadmaster_plan::emit::command(p), fg(pal::ACCENT)),
                ]));
                if self.in_lock(m) {
                    lines.push(Line::raw(""));
                    lines.push(Line::from(Span::styled(
                        " ◆ in models.lock",
                        fg(pal::ACCENT),
                    )));
                }
            }
        }
        let lines: Vec<Line> = lines
            .iter()
            .flat_map(|l| widgets::wrap(l, inner.width.into(), 3))
            .collect();
        f.render_widget(Paragraph::new(lines), inner);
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
        "added {name} (ctx {}, {}) to {}",
        p.ctx,
        explain::gib1(p.footprint.gpu_bytes),
        path.display()
    ))
}

#[cfg(test)]
mod tests {
    use super::super::tests::{app, app_in, press, screen};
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
    fn enter_quits_with_the_launch_command() {
        let mut a = app("rtx 3090");
        press(&mut a, KeyCode::Enter);
        let cmd = a.exit.clone().flatten().unwrap();
        assert!(cmd.starts_with("llama-server"), "{cmd}");
        assert!(!cmd.contains('\x1b') && !cmd.contains('\n'), "{cmd}");
    }

    #[test]
    fn explain_opens_an_overlay() {
        let mut a = app("rtx 3090");
        press(&mut a, KeyCode::Char('e'));
        assert!(a.overlay.is_some());
        assert!(screen(&mut a).contains("explain"));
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
