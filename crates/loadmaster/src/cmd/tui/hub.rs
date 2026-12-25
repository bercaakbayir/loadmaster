//! The Find screen: `suggest` in the background.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Paragraph, TableState};

use loadmaster_plan::alternatives::Instead;
use loadmaster_plan::explain;
use loadmaster_plan::score::Goal;
use loadmaster_plan::speed::Source;

use super::super::suggest::{self, Suggestion};
use super::widgets::{self, Col, bold, ctx_label, fg, g1, pal};
use super::{App, Msg, Screen, charts};
use crate::cmd::measured::speed_cell;
use crate::cmd::pull::size;

/// What the score favours, in the order of `s`: the weights of `suggest --for` (ADR 0035).
/// One search ranks the models for each of them.
pub(super) const GOALS: [Goal; 3] = [Goal::Balanced, Goal::Speed, Goal::Capability];

/// What the screen shows of a finished search.
pub(super) struct Found {
    /// The ranked models for each of [`GOALS`].
    pub(super) lists: [Vec<Suggestion>; 3],
    pub(super) searched: usize,
    pub(super) rate_limited: bool,
    /// What the model costs that the results are to replace.
    pub(super) given: Option<String>,
    /// These are from the cache, and the Hub gave them this long ago.
    pub(super) cached: Option<Duration>,
    /// The search has not ended: these are the models that it read until now.
    pub(super) partial: bool,
}

impl From<suggest::Found> for Found {
    fn from(f: suggest::Found) -> Self {
        let given = f.given_line();
        let mut lists = std::iter::once(f.results).chain(f.others);
        Found {
            given,
            lists: std::array::from_fn(|_| lists.next().unwrap_or_default()),
            searched: f.searched,
            rate_limited: f.rate_limited,
            cached: f.age,
            partial: false,
        }
    }
}

/// Rows of a list: `suggest` has more only with `--limit`.
const ROWS: usize = 25;

#[derive(Default)]
pub(super) struct State {
    /// The text in the search box.
    query: String,
    /// The text of the last search: what the list is for. Empty: the popular models.
    asked: String,
    pub(super) editing: bool,
    /// Look for lighter and stronger models than this one: its name and its file.
    pub(super) instead: Option<(String, String)>,
    /// The search running now: its id (older results are dropped) and start.
    pub(super) running: Option<(u64, Instant)>,
    /// Ends the thread of that search.
    stop: Arc<AtomicBool>,
    /// The user stopped the search, so it does not start again by itself.
    stopped: bool,
    pub(super) found: Option<Found>,
    /// The list that the alternatives to one model replaced: `Esc` shows it again.
    before: Option<Found>,
    error: Option<String>,
    /// Index into [`GOALS`].
    goal: usize,
    table: TableState,
}

impl State {
    fn rows(&self) -> &[Suggestion] {
        self.found.as_ref().map_or(&[], |f| &f.lists[self.goal])
    }

    pub(super) fn has_results(&self) -> bool {
        !self.rows().is_empty()
    }

    pub(super) fn failed(&self) -> bool {
        self.error.is_some()
    }

    fn select_first(&mut self) {
        let first = self.has_results().then_some(0);
        self.table = TableState::default().with_selected(first);
    }

    /// The model that the user has gone down to: its repo and quant.
    fn on(&self) -> Option<(String, String)> {
        let at = self.table.selected().filter(|&i| i > 0);
        let s = self.rows().get(at?)?;
        Some((s.repo.clone(), s.quant.clone()))
    }

    /// Show `found` with the model `on` selected, or else the best one.
    fn show(&mut self, found: Found, on: Option<(String, String)>) {
        self.found = Some(found);
        let Some((repo, quant)) = on else {
            return self.select_first();
        };
        let rows = self.rows();
        let same = rows.iter().position(|s| s.repo == repo && s.quant == quant);
        match same.or_else(|| rows.iter().position(|s| s.repo == repo)) {
            Some(i) => self.table.select(Some(i)),
            None => self.select_first(),
        }
    }

    /// Drop the search that runs. Its thread ends after the headers that it reads now.
    fn end_search(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        self.running = None;
    }
}

/// `5 min`, `3 h`, `2 days`.
fn age_text(age: Duration) -> String {
    match age.as_secs() / 60 {
        0 => "less than 1 min".to_owned(),
        m @ 1..60 => format!("{m} min"),
        m @ 60..2880 => format!("{} h", m / 60),
        m => format!("{} days", m / 1440),
    }
}

/// The model that a typed name means: `hf://org/repo` (a file in it does not matter: the
/// list shows each one) or `ollama://name`.
pub(super) fn named(query: &str) -> Option<String> {
    use loadmaster_store::{remote, remote_ollama};
    let q = query.trim();
    if remote_ollama::Spec::parse(q).is_some() {
        return Some(q.to_owned());
    }
    remote::Spec::parse(q).map(|s| match s.rev.as_str() {
        "main" => format!("hf://{}", s.repo),
        rev => format!("hf://{}@{rev}", s.repo),
    })
}

impl App {
    /// The runtime to search models for: none for exl3.
    fn hub_runtime(&self) -> Option<crate::Runtime> {
        match self.settings.runtime.map(|i| super::RUNTIMES[i]) {
            Some(loadmaster_plan::Runtime::Vllm) => Some(crate::Runtime::Vllm),
            Some(loadmaster_plan::Runtime::Exl3) => None,
            _ => Some(crate::Runtime::LlamaCpp),
        }
    }

    /// Find opens with the popular models that fit: the user presses nothing for them.
    pub(super) fn hub_tick(&mut self) {
        let h = &self.hub;
        let nothing = h.found.is_none() && h.error.is_none() && h.running.is_none();
        if self.screen == Screen::Find
            && self.get.is_none()
            && nothing
            && !h.stopped
            && self.hub_runtime().is_some()
        {
            self.hub_search();
        }
    }

    /// `R`: the same search again. What is on the screen stays until the answer.
    pub(super) fn hub_refresh(&mut self) {
        if self.hub.running.is_none() {
            self.hub_search();
        }
    }

    /// `K`: nothing is lost, so there is no question. False when no search runs.
    pub(super) fn hub_stop(&mut self) -> bool {
        let runs = self.hub.running.is_some();
        if runs {
            self.hub.end_search();
            self.hub.stopped = true;
            self.say("the search was stopped");
        }
        runs
    }

    fn hub_search(&mut self) {
        let Some(runtime) = self.hub_runtime() else {
            self.warn("the Hub search covers llama.cpp and vLLM; press r to change runtime");
            return;
        };
        let instead_of = self.hub.instead.as_ref().map(|(_, file)| file.clone());
        let q = match instead_of {
            Some(_) => "",
            None => self.hub.asked.as_str(),
        };
        let mut args = crate::SuggestArgs {
            query: (!q.is_empty()).then(|| q.to_owned()),
            kind: crate::SuggestKind::Chat,
            runtime,
            ctx: self.settings.ctx(),
            gpu: self.settings.gpu().to_owned(),
            sort: crate::SuggestSort::Trending,
            goal: crate::For::Balanced,
            explain: false,
            limit: ROWS,
            candidates: 40,
            // An alternative that does not run here is none.
            all: instead_of.is_none(),
            any_publisher: false,
            offline: false,
            json: false,
            speed: Default::default(),
            fits_disk: false,
            instead_of,
            hw: self.hw.clone(),
        };
        let id = self.id();
        self.hub.end_search();
        self.hub.running = Some((id, Instant::now()));
        self.hub.error = None;
        self.hub.stopped = false;
        let stop = Arc::new(AtomicBool::new(false));
        self.hub.stop = Arc::clone(&stop);
        if self.hub.found.as_ref().is_some_and(|f| f.partial) {
            self.hub.found = None;
        }
        let nothing_shown = self.hub.found.is_none();
        // The alternatives to a model come in two groups, so only all of them together.
        let one_by_one = args.instead_of.is_none();
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            if nothing_shown {
                // What an earlier search left on disk shows at once.
                args.offline = true;
                if let Ok(f) = suggest::find_for(&args, &GOALS[1..], &stop, &|_| ())
                    && !f.results.is_empty()
                {
                    let _ = tx.send(Msg::Hub(id, Ok(f.into())));
                }
                args.offline = false;
            }
            let seen = |rows: &[Vec<Suggestion>]| {
                if one_by_one {
                    let _ = tx.send(Msg::HubRows(id, rows.to_vec()));
                }
            };
            let r = suggest::find_for(&args, &GOALS[1..], &stop, &seen)
                .map(Found::from)
                .map_err(|e| format!("{e:#}"));
            let _ = tx.send(Msg::Hub(id, r));
        });
    }

    /// Look for lighter and stronger models than model `i` of the Library.
    pub(super) fn hub_instead(&mut self, i: usize) {
        let m = &self.models.models[i];
        if m.info.format != loadmaster_model::Format::Gguf {
            let text = format!("{}: only GGUF models are compared with others", m.name);
            return self.warn(text);
        }
        let of = (m.name.clone(), m.info.path.display().to_string());
        self.get = None;
        let shown = self.hub.found.take();
        if self.hub.instead.replace(of).is_none() {
            self.hub.before = shown;
        }
        self.screen = Screen::Find;
        self.hub_search();
    }

    /// Back to the model in the Library, when the results are for one.
    pub(super) fn hub_leave_instead(&mut self) -> bool {
        let any = self.hub.instead.take().is_some();
        if any {
            self.hub.end_search();
            self.hub.found = self.hub.before.take();
            self.hub.error = None;
            self.hub.stopped = false;
            self.hub.select_first();
            self.screen = Screen::Library;
        }
        any
    }

    /// The search has planned one more repo: its rows for each of [`GOALS`].
    pub(super) fn hub_rows(&mut self, id: u64, rows: Vec<Vec<Suggestion>>) {
        if self.hub.running.map(|(i, _)| i) != Some(id) {
            return;
        }
        let on = self.hub.on();
        let mut found = match self.hub.found.take() {
            None => Found {
                lists: Default::default(),
                searched: 0,
                rate_limited: false,
                given: None,
                cached: None,
                partial: true,
            },
            Some(f) if f.partial || f.cached.is_some() => f,
            // A whole list stays until the new one is whole: it may have other settings.
            whole => {
                self.hub.found = whole;
                return;
            }
        };
        for (list, rows) in found.lists.iter_mut().zip(rows) {
            list.retain(|s| rows.iter().all(|r| r.repo != s.repo));
            list.extend(rows);
            suggest::rank(list);
            list.truncate(ROWS);
        }
        self.hub.show(found, on);
    }

    pub(super) fn hub_done(&mut self, id: u64, r: Result<Found, String>) {
        if self.hub.running.map(|(i, _)| i) != Some(id) {
            return;
        }
        // After results from the cache the search goes on.
        if !matches!(&r, Ok(f) if f.cached.is_some()) {
            self.hub.running = None;
        }
        match r {
            Ok(f) => {
                let on = self.hub.on();
                self.hub.show(f, on);
            }
            Err(e) => {
                if self.hub.found.is_some() {
                    self.warn(format!("the search failed, R tries it again: {e}"));
                }
                self.hub.error = Some(e);
            }
        }
    }

    fn hub_selected(&self) -> Option<&Suggestion> {
        self.hub.rows().get(self.hub.table.selected()?)
    }

    pub(super) fn hub_key(&mut self, key: KeyEvent) {
        if self.hub.editing {
            match key.code {
                KeyCode::Esc => {
                    self.hub.editing = false;
                    // The box says what the list is for.
                    self.hub.query = self.hub.asked.clone();
                }
                KeyCode::Enter => {
                    self.hub.editing = false;
                    if self.hub.instead.take().is_some() {
                        self.hub.end_search();
                        self.hub.found = self.hub.before.take();
                        self.hub.select_first();
                    }
                    let query = self.hub.query.trim().to_owned();
                    if let Some(model) = named(&query) {
                        self.hub.query = self.hub.asked.clone();
                        return self.get_open(model);
                    }
                    if query != self.hub.asked {
                        self.hub.found = None;
                    }
                    self.hub.asked = query;
                    self.hub_search();
                }
                KeyCode::Backspace => {
                    self.hub.query.pop();
                }
                KeyCode::Char(c) => self.hub.query.push(c),
                _ => {}
            }
            return;
        }
        if let Some(by) = widgets::steps(key.code) {
            let n = self.hub.rows().len();
            return widgets::step(&mut self.hub.table, n, by);
        }
        match key.code {
            KeyCode::Char('s') => {
                self.hub.goal = (self.hub.goal + 1) % GOALS.len();
                self.hub.select_first();
            }
            KeyCode::Char('/') => self.hub.editing = true,
            KeyCode::Enter => match self.hub_selected() {
                Some(s) if s.file.is_some() => {
                    let model = format!("hf://{}", s.repo);
                    self.get_open(model);
                }
                Some(s) => {
                    let text = format!(
                        "{} has no GGUF file, and loadmaster downloads those only: `hf download {}` gets it",
                        s.repo, s.repo
                    );
                    self.warn(text);
                }
                None if self.hub.running.is_none() => self.hub_search(),
                None => {}
            },
            KeyCode::Char('c') => {
                let Some(s) = self.hub_selected() else { return };
                let cmd = match &s.file {
                    Some(file) => format!("loadmaster pull hf://{}/{file}", s.repo),
                    None => format!("hf download {}", s.repo),
                };
                let how = widgets::copy(&cmd);
                self.say(format!("`{cmd}` {how}"));
            }
            KeyCode::Char('C') => {
                let Some(s) = self.hub_selected() else { return };
                let cmd = s.plan.clone();
                let how = widgets::copy(&cmd);
                self.say(format!("`{cmd}` {how}"));
            }
            _ => {}
        }
    }

    pub(super) fn hub_draw(&mut self, f: &mut Frame, area: Rect) {
        let [search, body] =
            Layout::vertical([Constraint::Length(3), Constraint::Min(5)]).areas(area);
        let h = &self.hub;
        let mut spans = vec![Span::styled("/ ", fg(pal::ACCENT))];
        let mut title = "search the Hub";
        if let Some((name, _)) = h.instead.as_ref().filter(|_| !h.editing) {
            title = "lighter and stronger models than";
            let given = h.found.as_ref().and_then(|f| f.given.clone());
            spans = vec![Span::styled(
                given.unwrap_or_else(|| name.clone()),
                bold(pal::TEXT),
            )];
        } else if h.query.is_empty() && !h.editing {
            spans.push(Span::styled(
                "press / and type a name, hf://org/repo or ollama://name",
                fg(pal::MUTED),
            ));
        } else {
            spans.push(Span::styled(h.query.clone(), bold(pal::TEXT)));
        }
        if h.editing {
            spans.push(Span::styled("▏", fg(pal::ACCENT)));
        }
        let border = if h.editing { pal::ACCENT } else { pal::FAINT };
        let line = widgets::cut_line(Line::from(spans), widgets::inside(search));
        f.render_widget(
            Paragraph::new(line).block(widgets::panel(title).border_style(fg(border))),
            search,
        );

        let block = widgets::panel("models that run here").title(
            Line::from(vec![
                Span::styled(" s", bold(pal::ACCENT)),
                Span::styled(" best for: ", fg(pal::MUTED)),
                Span::styled(format!("{} ", GOALS[h.goal].name()), bold(pal::TEXT)),
            ])
            .right_aligned(),
        );
        let w = widgets::inside(body);
        let say = |lines: Vec<Line<'static>>| Paragraph::new(widgets::wrap_all(&lines, w, 0));
        if let Some((_, t)) = h.running
            && h.found.is_none()
        {
            let lines = widgets::hint_lines(
                &format!(
                    "{} searching and reading headers · {:.0} s",
                    widgets::spinner(t),
                    t.elapsed().as_secs_f64()
                ),
                &[
                    "The models that fit this machine show here, the best score first.",
                    "It reads only the header of each repo, about 5 MB. The next search is faster.",
                    "K stops the search.",
                ],
            );
            return f.render_widget(say(lines).block(block), body);
        }
        if let Some(e) = &h.error
            && h.found.is_none()
        {
            let mut lines = widgets::hint_lines(
                "The search failed.",
                &["Enter tries it again. / searches by name."],
            );
            lines.push(Line::from(Span::styled(e.clone(), fg(pal::BAD))));
            return f.render_widget(say(lines).block(block), body);
        }
        let Some(found) = &h.found else {
            let first = match self.hub_runtime() {
                Some(_) => "Enter lists the models that fit this machine, the best score first.",
                None => "The search covers llama.cpp and vLLM. r changes the runtime.",
            };
            let lines = widgets::hint_lines(
                "No model is listed yet.",
                &[
                    first,
                    "/ searches by name. A name like ollama://llama3.2 opens an Ollama model.",
                    "Then Enter on a model shows its quants, and Enter on a quant downloads it.",
                ],
            );
            return f.render_widget(say(lines).block(block), body);
        };
        let results = h.rows();
        if results.is_empty() {
            let lines = match h.instead {
                Some(_) => widgets::hint_lines(
                    "No lighter or stronger model among the popular ones.",
                    &["Esc goes back to the Library. / searches by name."],
                ),
                None => widgets::hint_lines(
                    if h.asked.is_empty() {
                        "No popular model runs on this machine."
                    } else {
                        "No model for this name runs on this machine."
                    },
                    &[
                        "/ changes the search. ← plans with a shorter context, then Enter searches again.",
                    ],
                ),
            };
            return f.render_widget(say(lines).block(block), body);
        }

        let selected = h.table.selected().and_then(|i| results.get(i));
        let wide = body.width >= 130;
        let (list, detail) = if wide {
            let [a, b] =
                Layout::horizontal([Constraint::Percentage(62), Constraint::Percentage(38)])
                    .areas(body);
            (a, Some(b))
        } else {
            // The list comes first in a low terminal.
            let lines = selected.map_or(0, |s| detail_lines(s, w).len()) as u16 + 2;
            let height = lines.min(body.height.saturating_sub(7));
            let [a, b] =
                Layout::vertical([Constraint::Min(5), Constraint::Length(height)]).areas(body);
            (a, (height > 3).then_some(b))
        };
        if let (Some(s), Some(area)) = (selected, detail) {
            let title = match &s.score {
                Some(score) => format!("score {} of 100", score.total),
                None => "no score".to_owned(),
            };
            let room = usize::from(area.height.saturating_sub(2));
            let mut lines = detail_lines(s, widgets::inside(area));
            lines.truncate(room);
            f.render_widget(Paragraph::new(lines).block(widgets::panel(title)), area);
        }

        let instead = h.instead.is_some();
        let rows = results
            .iter()
            .map(|s| {
                let text = |t: String| Line::from(Span::styled(t, fg(pal::TEXT)));
                // The panel next to it has the publisher.
                let name = s.repo.split_once('/').map_or(s.repo.as_str(), |(_, n)| n);
                let name = name.trim_end_matches("-GGUF").to_owned();
                let score = s.score.as_ref().map_or("-".into(), |s| s.total.to_string());
                let params = s.params_cell().replace(", ", "/").replace(" active", "");
                let mut cells = vec![
                    Line::from(badge(s)),
                    Line::from(Span::styled(score, bold(pal::ACCENT))),
                    Line::from(Span::styled(name, bold(pal::TEXT))),
                    text(format!("{}{}", s.quant, if s.exact { "" } else { "~" })),
                    text(params),
                    if instead {
                        Line::from(match s.change.map(|c| c.why) {
                            Some(Instead::Stronger) => Span::styled("stronger", fg(pal::KV)),
                            _ => Span::styled("lighter", fg(pal::OK)),
                        })
                    } else {
                        text(g1(s.size_bytes))
                    },
                    Line::from(Span::styled(
                        speed_cell(s.tok_s_x10, s.speed_source),
                        fg(pal::OK),
                    )),
                ];
                if list.width >= 100 {
                    cells.insert(6, text(ctx_label(s.ctx)));
                }
                cells
            })
            .collect();
        let mut note = Vec::new();
        if let Some((_, t)) = h.running {
            let what = if found.partial {
                "searching"
            } else {
                "searching again"
            };
            let text = format!(" {} {what} ·", widgets::spinner(t));
            note.push(Span::styled(text, bold(pal::ACCENT)));
        } else if h.error.is_some() {
            note.push(Span::styled(" the last search failed ·", fg(pal::WARN)));
        } else if found.partial {
            let text = " stopped, R searches again ·";
            note.push(Span::styled(text, fg(pal::WARN)));
        }
        if let Some(age) = found.cached {
            let text = format!(" from the cache, {} old ·", age_text(age));
            note.push(Span::styled(text, fg(pal::WARN)));
        }
        let mut foot = match found.partial {
            true => format!(" {} so far", results.len()),
            false => format!(" {} of {} repos", results.len(), found.searched),
        };
        if let Some(free) = results.iter().find_map(|r| r.disk.free) {
            foot.push_str(&format!(" · disk: {} free", size(free)));
        }
        note.push(Span::styled(foot, fg(pal::MUTED)));
        if found.rate_limited {
            note.push(Span::styled(
                " · rate limited: HF_TOKEN gives more",
                fg(pal::WARN),
            ));
        }
        note.push(Span::styled(" · sizes in GiB ", fg(pal::MUTED)));
        let mut cols = vec![
            Col::left("FIT", 9),
            Col::right("SCORE", 5),
            Col::rest("MODEL", 16),
            Col::left("QUANT", if list.width < 100 { 9 } else { 12 }),
            Col::right("PARAMS", 12),
            if instead {
                Col::left("IS", 8)
            } else {
                Col::right("SIZE", 5)
            },
            Col::right("TOK/S", 9),
        ];
        if list.width >= 100 {
            cols.insert(6, Col::right("CTX", 5));
        }
        let block = block.title_bottom(widgets::note(note, list));
        widgets::table(f, list, block, &cols, rows, &mut self.hub.table);
    }
}

fn badge(s: &Suggestion) -> Span<'static> {
    use super::models::Fit;
    match s.fit {
        "gpu" | "offload" if s.disk.too_large() => Span::styled("✗ DISK   ", bold(pal::BAD)),
        "gpu" => Fit::Gpu.badge(),
        "offload" => Fit::Offload.badge(),
        _ => Fit::No.badge(),
    }
}

/// The selected result: why it has its score, and what the table has no room for.
fn detail_lines(s: &Suggestion, w: usize) -> Vec<Line<'static>> {
    let mut lines = vec![Line::from(Span::styled(s.repo.clone(), bold(pal::TEXT)))];
    let fit = s.fit_cell();
    if fit.starts_with('✗') {
        lines.push(Line::from(Span::styled(fit, fg(pal::BAD))));
    }
    if let Some(c) = &s.change {
        lines.push(Line::from(Span::styled(c.line(), fg(pal::TEXT))));
    }
    if let Some(score) = &s.score {
        lines.extend(charts::score_lines(score, w));
    }
    let params = explain::params(s.params_active.and(s.params), s.params_active);
    let params = params.map_or_else(
        || format!("{} parameters", s.params_cell()),
        |p| format!("mixture of experts: {p}"),
    );
    lines.push(Line::from(Span::styled(params, fg(pal::TEXT))));
    if s.tok_s_x10.is_some() {
        let cell = speed_cell(s.tok_s_x10, s.speed_source);
        let (c, from) = match s.speed_source {
            Source::Measured => (pal::OK, "measured on this machine"),
            Source::Calibrated => (pal::TEXT, "estimated, corrected by the benches here"),
            Source::Estimated => (pal::TEXT, "estimated"),
        };
        lines.push(Line::from(vec![
            Span::styled(format!("{cell} tok/s "), bold(c)),
            Span::styled(from, fg(pal::MUTED)),
        ]));
    }
    let mut facts = format!(
        "{} to download · {} of GPU memory · ctx {}",
        size(s.size_bytes),
        explain::gib1(s.gpu_bytes),
        ctx_label(s.ctx)
    );
    if let Some(n) = s.n_cpu_moe {
        facts.push_str(&format!(" · experts of {n} layers on the CPU"));
    }
    lines.push(Line::from(Span::styled(facts, fg(pal::MUTED))));
    widgets::wrap_all(&lines, w, 2)
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::tests::fake_hub::{self, Hub, Repo, fixture};
    use super::super::tests::{
        app, at_home, last_said, model, press, screen, shows, wait, wait_for,
    };
    use super::*;

    /// `i` on a model of the Library: lighter and stronger ones, and Esc goes back to it.
    #[test]
    fn a_model_of_the_library_finds_its_alternatives() {
        let test = "hub::tests::a_model_of_the_library_finds_its_alternatives";
        let hub = |_: &std::path::Path| {
            let mut hub = Hub::default();
            for (repo, file) in [
                (
                    "google/gemma-3-12b-GGUF",
                    "gemma-3-12b/gemma-3-12b-it-Q4_K_M.gguf",
                ),
                ("Qwen/Qwen3-8B-GGUF", "qwen3-8b/Qwen3-8B-Q4_K_M.gguf"),
                (
                    "Qwen/Qwen3.5-0.8B-GGUF",
                    "qwen3.5-0.8b/Qwen3.5-0.8B-Q4_K_M.gguf",
                ),
            ] {
                let name = file.split_once('/').unwrap().1;
                hub.repos.insert(
                    repo.into(),
                    Repo {
                        files: vec![(name.into(), fixture(file))],
                        tags: vec!["gguf".into()],
                        ..Repo::default()
                    },
                );
            }
            vec![("HF_ENDPOINT", fake_hub::serve(hub).0)]
        };
        at_home(test, hub, |_| {
            let mut a = app("rtx 3090");
            let gemma = model("gemma-3-12b/gemma-3-12b-it-Q4_K_M.gguf");
            a.models_replace(vec![gemma], Vec::new(), None);
            press(&mut a, KeyCode::Char('i'));
            assert_eq!(a.screen, Screen::Find);
            shows(&mut a, &["lighter and stronger models than", "gemma-3-12b"]);
            wait_for(&mut a, "GiB of memory,");
            shows(
                &mut a,
                &[
                    "11.8B parameters",
                    "Qwen/Qwen3-8B-GGUF",
                    "lighter",
                    "capability",
                ],
            );
            assert!(!screen(&mut a).contains("google/gemma"));
            press(&mut a, KeyCode::Esc);
            assert_eq!(a.screen, Screen::Library);
            // The popular models come now, without the first one of the Library.
            press(&mut a, KeyCode::Char('1'));
            wait_for(&mut a, "3 of 3 repos");
            // They are still there after the alternatives to a model.
            press(&mut a, KeyCode::Char('2'));
            press(&mut a, KeyCode::Char('i'));
            assert!(!screen(&mut a).contains("3 of 3 repos"));
            press(&mut a, KeyCode::Esc);
            press(&mut a, KeyCode::Char('1'));
            a.tick();
            assert!(a.hub.running.is_none());
            shows(&mut a, &["3 of 3 repos"]);
        });
    }

    /// Three models of known publishers.
    pub(in super::super) fn popular() -> Hub {
        let mut hub = Hub::default();
        for (repo, file) in [
            (
                "unsloth/Qwen3-30B-A3B-GGUF",
                "qwen3-30b-a3b/Qwen3-30B-A3B-Q4_K_M.gguf",
            ),
            (
                "google/gemma-3-12b-GGUF",
                "gemma-3-12b/gemma-3-12b-it-Q4_K_M.gguf",
            ),
            (
                "Qwen/Qwen3.5-0.8B-GGUF",
                "qwen3.5-0.8b/Qwen3.5-0.8B-Q4_K_M.gguf",
            ),
        ] {
            let name = file.split_once('/').unwrap().1;
            let repo_of = Repo {
                files: vec![(name.into(), fixture(file))],
                tags: vec!["gguf".into()],
                ..Repo::default()
            };
            hub.repos.insert(repo.into(), repo_of);
        }
        hub
    }

    /// The models on the screen, from the top.
    fn repos(a: &App) -> Vec<String> {
        a.hub.rows().iter().map(|s| s.repo.clone()).collect()
    }

    fn loaded(a: &mut App) {
        wait(a, "end of the search", |a| {
            a.hub.running.is_none() && (a.hub.found.is_some() || a.hub.failed())
        });
    }

    #[test]
    fn find_opens_with_models_and_keeps_them_for_the_session() {
        let test = "hub::tests::find_opens_with_models_and_keeps_them_for_the_session";
        // The Hub runs in the process that starts the test again, and is counted there.
        let mut served = None;
        let hub = |_: &std::path::Path| {
            let (url, hub) = fake_hub::serve(popular());
            served = Some(hub);
            vec![("HF_ENDPOINT", url)]
        };
        at_home(test, hub, |home| {
            let mut a = app("rtx 3090");
            a.tick();
            assert!(a.hub.running.is_none(), "Library searches nothing");
            press(&mut a, KeyCode::Char('1'));
            a.tick();
            assert!(a.hub.running.is_some());
            shows(
                &mut a,
                &["searching and reading headers", "K stops", "K stop"],
            );
            loaded(&mut a);
            shows(
                &mut a,
                &["SCORE", "3 of 3 repos", "score", "best for: balanced"],
            );

            // Without the cache on disk another search would go to the Hub.
            let forget = || std::fs::remove_dir_all(home.join("state/hf")).unwrap();
            forget();
            press(&mut a, KeyCode::Down);
            for key in ['2', '1', '4', '1'] {
                press(&mut a, KeyCode::Char(key));
                a.tick();
                assert!(a.hub.running.is_none());
            }
            assert_eq!(a.hub.table.selected(), Some(1));
            shows(&mut a, &["3 of 3 repos"]);
            // A new context does not change the list, `R` does. The list stays until then.
            let ctx = |a: &App| a.hub.rows()[1].ctx;
            let was = ctx(&a);
            press(&mut a, KeyCode::Right);
            a.tick();
            assert!(a.hub.running.is_none() && ctx(&a) == was);
            press(&mut a, KeyCode::Char('R'));
            assert!(a.hub.running.is_some());
            shows(&mut a, &["searching again", "SCORE"]);
            loaded(&mut a);
            assert_eq!((ctx(&a), a.hub.table.selected()), (4096, Some(1)));
            // So does an empty search.
            forget();
            press(&mut a, KeyCode::Char('/'));
            press(&mut a, KeyCode::Enter);
            shows(&mut a, &["searching again", "SCORE"]);
            loaded(&mut a);
        });
        if let Some(hub) = served {
            assert_eq!(hub.searched(), 3, "the first one, R, and the empty search");
        }
    }

    #[test]
    fn s_ranks_the_list_for_another_goal_as_suggest_does() {
        let test = "hub::tests::s_ranks_the_list_for_another_goal_as_suggest_does";
        let mut served = None;
        let hub = |_: &std::path::Path| {
            let (url, hub) = fake_hub::serve(popular());
            served = Some(hub);
            vec![("HF_ENDPOINT", url)]
        };
        at_home(test, hub, |_| {
            use clap::Parser;
            let mut a = app("m4 pro 48gb");
            press(&mut a, KeyCode::Char('1'));
            a.tick();
            loaded(&mut a);
            let mut orders = Vec::new();
            for goal in ["balanced", "speed", "capability"] {
                shows(&mut a, &[&format!("best for: {goal}")]);
                let cli = [
                    "loadmaster",
                    "suggest",
                    "--offline",
                    "--for",
                    goal,
                    "--pretend",
                    "m4 pro 48gb",
                ];
                let crate::Command::Suggest(args) = crate::Cli::parse_from(cli).command else {
                    panic!("not suggest")
                };
                let of = suggest::find(&args).unwrap();
                let row = |s: &Suggestion| {
                    let score = s.score.as_ref().unwrap();
                    (s.repo.clone(), s.quant.clone(), score.total, score.goal)
                };
                let want: Vec<_> = of.results.iter().map(row).collect();
                assert_eq!(a.hub.rows().iter().map(row).collect::<Vec<_>>(), want);
                assert_eq!(want.len(), 3);
                orders.push(repos(&a));
                press(&mut a, KeyCode::Down);
                press(&mut a, KeyCode::Char('s'));
                assert!(a.hub.running.is_none());
                assert_eq!(a.hub.table.selected(), Some(0), "the best one");
            }
            assert_ne!(orders[1], orders[2], "{orders:?}");
            assert_eq!(repos(&a), orders[0], "round again");
        });
        if let Some(hub) = served {
            assert_eq!(hub.searched(), 1);
        }
    }

    /// A list from the cache shows with its age, and stays when the Hub does not answer.
    #[test]
    fn an_old_list_shows_from_the_cache_until_the_hub_answers() {
        let test = "hub::tests::an_old_list_shows_from_the_cache_until_the_hub_answers";
        let hub = |_: &std::path::Path| {
            let hub = Hub {
                searches: Some(2),
                ..popular()
            };
            vec![("HF_ENDPOINT", fake_hub::serve(hub).0)]
        };
        at_home(test, hub, |home| {
            let open = || {
                let mut a = app("rtx 3090");
                press(&mut a, KeyCode::Char('1'));
                a.tick();
                loaded(&mut a);
                a
            };
            let three_hours_later = || {
                for f in std::fs::read_dir(home.join("state/hf/.search")).unwrap() {
                    let f = std::fs::File::options()
                        .write(true)
                        .open(f.unwrap().path())
                        .unwrap();
                    let then = std::time::SystemTime::now() - Duration::from_secs(3 * 3600 + 60);
                    f.set_modified(then).unwrap();
                }
            };
            let first = repos(&open());
            three_hours_later();
            // The answer of the Hub replaced the one of the cache.
            let mut a = open();
            assert!(!screen(&mut a).contains("from the cache"));
            three_hours_later();
            let mut a = open();
            assert_eq!(repos(&a), first);
            shows(
                &mut a,
                &["from the cache, 3 h old", "the last search failed"],
            );
            assert!(last_said(&a).contains("R tries it again") && last_said(&a).contains("503"));
        });
    }

    #[test]
    fn a_failed_search_says_why_and_does_not_start_again_by_itself() {
        let test = "hub::tests::a_failed_search_says_why_and_does_not_start_again_by_itself";
        // Nobody listens at the address of the Hub.
        at_home(
            test,
            |_| Vec::new(),
            |_| {
                let mut a = app("rtx 3090");
                press(&mut a, KeyCode::Char('1'));
                a.tick();
                loaded(&mut a);
                shows(
                    &mut a,
                    &["The search failed.", "Enter tries it again", "127.0.0.1:9"],
                );
                for key in ['2', '1'] {
                    press(&mut a, KeyCode::Char(key));
                    a.tick();
                    assert!(a.hub.running.is_none());
                }
                press(&mut a, KeyCode::Enter);
                assert!(a.hub.running.is_some());
            },
        );
    }

    #[test]
    fn k_stops_the_search_and_exl3_starts_none() {
        let test = "hub::tests::k_stops_the_search_and_exl3_starts_none";
        // It takes the connection and never answers.
        let silent = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", silent.local_addr().unwrap());
        at_home(
            test,
            |_| vec![("HF_ENDPOINT", url)],
            |_| {
                let mut a = app("rtx 3090");
                press(&mut a, KeyCode::Char('1'));
                a.tick();
                press(&mut a, KeyCode::Char('K'));
                a.tick();
                assert!(a.hub.running.is_none() && a.dialog.is_none());
                shows(
                    &mut a,
                    &[
                        "No model is listed yet",
                        "the search was stopped",
                        "Enter lists",
                    ],
                );
                press(&mut a, KeyCode::Enter);
                assert!(a.hub.running.is_some());

                let mut a = app("rtx 3090");
                a.settings.runtime = Some(2);
                press(&mut a, KeyCode::Char('1'));
                a.tick();
                assert!(a.hub.running.is_none() && a.said.is_empty());
                shows(&mut a, &["r changes the runtime"]);
                press(&mut a, KeyCode::Char('r'));
                a.tick();
                assert!(a.hub.running.is_some());
            },
        );
    }

    /// The models show one by one, before the search ends.
    #[test]
    fn each_model_shows_when_its_header_is_read() {
        let mut a = app("rtx 3090");
        super::super::captures::results(&mut a);
        let whole = a.hub.found.take().unwrap();
        let of = |i: usize| -> Vec<Vec<Suggestion>> {
            whole.lists.iter().map(|l| vec![l[i].clone()]).collect()
        };
        press(&mut a, KeyCode::Char('1'));
        a.hub.running = Some((9, Instant::now()));
        a.hub_rows(8, of(0));
        assert!(!a.hub.has_results(), "an older search");
        a.hub_rows(9, of(2));
        shows(&mut a, &["Qwen3-8B", "searching ·", "1 so far", "K stop"]);
        // A better one goes above it, and the best one is selected.
        a.hub_rows(9, of(0));
        assert_eq!(a.hub.table.selected(), Some(0));
        assert_eq!(a.hub.rows()[0].repo, whole.lists[0][0].repo);
        // The selection of the user stays on its model.
        press(&mut a, KeyCode::Down);
        a.hub_rows(9, of(1));
        a.hub_rows(9, of(1));
        assert_eq!((a.hub.table.selected(), a.hub.rows().len()), (Some(2), 3));
        assert_eq!(a.hub_selected().unwrap().repo, "Qwen/Qwen3-8B-GGUF");
        press(&mut a, KeyCode::Char('K'));
        shows(&mut a, &["stopped, R searches again", "3 so far"]);
        a.tick();
        assert!(a.hub.running.is_none());
        // A whole list does not take rows of the next search, which may have another context.
        a.hub.found = Some(whole);
        a.hub.running = Some((10, Instant::now()));
        let row = a.hub.rows()[0].clone();
        a.hub_rows(10, vec![vec![Suggestion { ctx: 4096, ..row }]; 3]);
        assert!(a.hub.rows().iter().all(|s| s.ctx == 32768));
    }

    #[test]
    fn ages() {
        let text = |m: u64| age_text(Duration::from_secs(m * 60));
        assert_eq!(
            [0, 1, 59, 60, 2879, 2880].map(text),
            [
                "less than 1 min",
                "1 min",
                "59 min",
                "1 h",
                "47 h",
                "2 days"
            ]
        );
    }

    #[test]
    fn typing_a_query_and_stale_results_are_dropped() {
        let mut a = app("rtx 3090");
        press(&mut a, KeyCode::Char('1'));
        assert!(screen(&mut a).contains("No model is listed yet"));
        press(&mut a, KeyCode::Char('/'));
        for c in "qwen".chars() {
            press(&mut a, KeyCode::Char(c));
        }
        // Typing `q` while editing does not quit.
        assert!(a.exit.is_none());
        assert!(screen(&mut a).contains("qwen"));
        // A result for a search that is no longer running is ignored.
        a.hub.running = Some((7, Instant::now()));
        a.hub_done(6, Err("old".into()));
        assert!(a.hub.error.is_none());
        a.hub_done(7, Err("offline".into()));
        assert_eq!(a.hub.error.as_deref(), Some("offline"));
    }
}
