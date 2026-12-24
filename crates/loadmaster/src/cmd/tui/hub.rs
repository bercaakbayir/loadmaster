//! The Find screen: `suggest` in the background.

use std::time::Instant;

use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Paragraph, TableState};

use loadmaster_plan::alternatives::Instead;
use loadmaster_plan::explain;
use loadmaster_plan::speed::Source;

use super::super::suggest::{self, Suggestion};
use super::widgets::{self, Col, bold, ctx_label, fg, g1, pal};
use super::{App, Msg, Screen, charts};
use crate::cmd::measured::speed_cell;
use crate::cmd::pull::size;

/// What the screen shows of a finished search.
pub(super) struct Found {
    pub(super) results: Vec<Suggestion>,
    pub(super) searched: usize,
    pub(super) rate_limited: bool,
    /// What the model costs that the results are to replace.
    pub(super) given: Option<String>,
}

impl From<suggest::Found> for Found {
    fn from(f: suggest::Found) -> Self {
        Found {
            given: f.given_line(),
            results: f.results,
            searched: f.searched,
            rate_limited: f.rate_limited,
        }
    }
}

#[derive(Default)]
pub(super) struct State {
    query: String,
    pub(super) editing: bool,
    /// Look for lighter and stronger models than this one: its name and its file.
    pub(super) instead: Option<(String, String)>,
    /// The search running now: its id (older results are dropped) and start.
    pub(super) running: Option<(u64, Instant)>,
    found: Option<Found>,
    error: Option<String>,
    table: TableState,
}

impl State {
    pub(super) fn has_results(&self) -> bool {
        self.found.as_ref().is_some_and(|f| !f.results.is_empty())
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
    fn hub_search(&mut self) {
        let runtime = match self.settings.runtime.map(|i| super::RUNTIMES[i]) {
            Some(loadmaster_plan::Runtime::Vllm) => crate::Runtime::Vllm,
            Some(loadmaster_plan::Runtime::Exl3) => {
                self.warn("the Hub search covers llama.cpp and vLLM; press r to change runtime");
                return;
            }
            _ => crate::Runtime::LlamaCpp,
        };
        let instead_of = self.hub.instead.as_ref().map(|(_, file)| file.clone());
        let q = match instead_of {
            Some(_) => "",
            None => self.hub.query.trim(),
        };
        let args = crate::SuggestArgs {
            query: (!q.is_empty()).then(|| q.to_owned()),
            kind: crate::SuggestKind::Chat,
            runtime,
            ctx: self.settings.ctx(),
            gpu: self.settings.gpu().to_owned(),
            sort: crate::SuggestSort::Trending,
            goal: crate::For::Balanced,
            explain: false,
            limit: 25,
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
        self.hub.running = Some((id, Instant::now()));
        self.hub.error = None;
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let r = suggest::find(&args)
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
        self.hub.instead = Some(of);
        self.hub.found = None;
        self.screen = Screen::Find;
        self.hub_search();
    }

    /// Back to the model in the Library, when the results are for one.
    pub(super) fn hub_leave_instead(&mut self) -> bool {
        let any = self.hub.instead.take().is_some();
        if any {
            self.hub.running = None;
            self.hub.found = None;
            self.hub.error = None;
            self.screen = Screen::Library;
        }
        any
    }

    pub(super) fn hub_done(&mut self, id: u64, r: Result<Found, String>) {
        if self.hub.running.map(|(i, _)| i) != Some(id) {
            return;
        }
        self.hub.running = None;
        match r {
            Ok(f) => {
                self.hub.table.select((!f.results.is_empty()).then_some(0));
                self.hub.found = Some(f);
            }
            Err(e) => self.hub.error = Some(e),
        }
    }

    fn hub_selected(&self) -> Option<&Suggestion> {
        self.hub
            .found
            .as_ref()?
            .results
            .get(self.hub.table.selected()?)
    }

    pub(super) fn hub_key(&mut self, key: KeyEvent) {
        if self.hub.editing {
            match key.code {
                KeyCode::Esc => self.hub.editing = false,
                KeyCode::Enter => {
                    self.hub.editing = false;
                    self.hub.instead = None;
                    match named(&self.hub.query) {
                        Some(model) => self.get_open(model),
                        None => self.hub_search(),
                    }
                }
                KeyCode::Backspace => {
                    self.hub.query.pop();
                }
                KeyCode::Char(c) => self.hub.query.push(c),
                _ => {}
            }
            return;
        }
        let n = self.hub.found.as_ref().map_or(0, |f| f.results.len());
        let mut mv = |by: isize| {
            if n > 0 {
                let cur = self.hub.table.selected().unwrap_or(0) as isize;
                self.hub
                    .table
                    .select(Some((cur + by).clamp(0, n as isize - 1) as usize));
            }
        };
        match key.code {
            KeyCode::Up | KeyCode::Char('k') => mv(-1),
            KeyCode::Down | KeyCode::Char('j') => mv(1),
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

        let block = widgets::panel("models that run here");
        let w = widgets::inside(body);
        let say = |lines: Vec<Line<'static>>| Paragraph::new(widgets::wrap_all(&lines, w, 0));
        if let Some((_, t)) = h.running {
            let lines = widgets::hint_lines(
                &format!(
                    "{} searching and reading headers · {:.0} s",
                    widgets::spinner(t),
                    t.elapsed().as_secs_f64()
                ),
                &["Each repo is planned from its header (a few MB). Nothing is downloaded."],
            );
            return f.render_widget(say(lines).block(block), body);
        }
        if let Some(e) = &h.error {
            let mut lines = widgets::hint_lines("The search failed.", &["Enter tries it again."]);
            lines.push(Line::from(Span::styled(e.clone(), fg(pal::BAD))));
            return f.render_widget(say(lines).block(block), body);
        }
        let Some(found) = &h.found else {
            let lines = widgets::hint_lines(
                "Find models that run on this machine.",
                &[
                    "Enter shows popular models that fit, the best score first.",
                    "/ searches by name. A name like ollama://llama3.2 opens an Ollama model.",
                    "Then Enter on a model shows its quants, and Enter on a quant downloads it.",
                ],
            );
            return f.render_widget(say(lines).block(block), body);
        };
        if found.results.is_empty() {
            let lines = match h.instead {
                Some(_) => widgets::hint_lines(
                    "No lighter or stronger model among the popular ones.",
                    &["Esc goes back to the Library. / searches by name."],
                ),
                None => widgets::hint_lines(
                    "No model for this name runs on this machine.",
                    &[
                        "/ changes the search. ← plans with a shorter context, then Enter searches again.",
                    ],
                ),
            };
            return f.render_widget(say(lines).block(block), body);
        }

        let selected = h.table.selected().and_then(|i| found.results.get(i));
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
        let rows = found
            .results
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
        let mut foot = format!(" {} of {} repos", found.results.len(), found.searched);
        if let Some(free) = found.results.iter().find_map(|r| r.disk.free) {
            foot.push_str(&format!(" · disk: {} free", size(free)));
        }
        let mut note = vec![Span::styled(foot, fg(pal::MUTED))];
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
mod tests {
    use super::super::tests::{app, press, screen};
    use super::*;

    /// `i` on a model of the Library: lighter and stronger ones, and Esc goes back to it.
    #[test]
    fn a_model_of_the_library_finds_its_alternatives() {
        use super::super::tests::fake_hub::{self, Hub, Repo, fixture};
        use super::super::tests::{at_home, model, shows, wait_for};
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
            press(&mut a, KeyCode::Char('1'));
            assert!(screen(&mut a).contains("Find models that run"));
        });
    }

    #[test]
    fn typing_a_query_and_stale_results_are_dropped() {
        let mut a = app("rtx 3090");
        press(&mut a, KeyCode::Char('1'));
        assert!(screen(&mut a).contains("Find models that run"));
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
