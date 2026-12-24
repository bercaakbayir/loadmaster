//! The Hub screen: `suggest` in the background.

use std::time::Instant;

use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Cell, Paragraph, Row, Table, TableState};

use super::super::suggest::{self, Suggestion};
use super::widgets::{self, bold, ctx_label, fg, g1, pal};
use super::{App, Msg};

/// What the screen shows of a finished search.
pub(super) struct Found {
    pub(super) results: Vec<Suggestion>,
    pub(super) searched: usize,
    pub(super) hw: String,
    pub(super) rate_limited: bool,
}

impl From<suggest::Found> for Found {
    fn from(f: suggest::Found) -> Self {
        Found {
            results: f.results,
            searched: f.searched,
            hw: f.hw,
            rate_limited: f.rate_limited,
        }
    }
}

#[derive(Default)]
pub(super) struct State {
    query: String,
    pub(super) editing: bool,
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
        let q = self.hub.query.trim();
        let args = crate::SuggestArgs {
            query: (!q.is_empty()).then(|| q.to_owned()),
            kind: crate::SuggestKind::Chat,
            runtime,
            ctx: self.settings.ctx(),
            gpu: self.settings.gpu().to_owned(),
            sort: crate::SuggestSort::Trending,
            limit: 25,
            candidates: 40,
            all: true,
            any_publisher: false,
            offline: false,
            json: false,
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
            KeyCode::Char('/') | KeyCode::Char('i') => self.hub.editing = true,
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
            KeyCode::Char('p') => {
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
        let mut spans = vec![Span::styled(" / ", fg(pal::ACCENT))];
        if h.query.is_empty() && !h.editing {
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
        if let Some((_, t)) = h.running {
            spans.push(Span::styled(
                format!(
                    "   {} searching and reading headers · {:.0} s",
                    widgets::spinner(t),
                    t.elapsed().as_secs_f64()
                ),
                fg(pal::WARN),
            ));
        }
        let border = if h.editing { pal::ACCENT } else { pal::FAINT };
        f.render_widget(
            Paragraph::new(Line::from(spans))
                .block(widgets::panel("hub search").border_style(fg(border))),
            search,
        );

        let Some(found) = &h.found else {
            let mut lines = vec![Line::raw("")];
            match &h.error {
                Some(e) => {
                    lines.push(Line::from(Span::styled(
                        "  The search failed. Press Enter to try again.",
                        bold(pal::TEXT),
                    )));
                    lines.push(Line::from(Span::styled(format!("  {e}"), fg(pal::BAD))));
                }
                None => {
                    lines.push(Line::from(Span::styled(
                        "  Find models on the Hub that run on this machine, best fit first.",
                        bold(pal::TEXT),
                    )));
                    lines.push(Line::from(Span::styled(
                        "  Each repo is planned from its header (a few MB), at the context, runtime and GPUs set above.",
                        fg(pal::MUTED),
                    )));
                    lines.push(Line::from(Span::styled(
                        "  Press Enter for trending models, or / to search by name.",
                        fg(pal::MUTED),
                    )));
                    lines.push(Line::from(Span::styled(
                        "  A name like ollama://llama3.2 opens the tags of an Ollama model.",
                        fg(pal::MUTED),
                    )));
                }
            }
            let w = usize::from(body.width.saturating_sub(2));
            let lines: Vec<Line> = lines.iter().flat_map(|l| widgets::wrap(l, w, 2)).collect();
            f.render_widget(Paragraph::new(lines).block(widgets::panel("results")), body);
            return;
        };
        if found.results.is_empty() {
            let lines = widgets::hint_lines(
                "No model for this name runs on this machine.",
                &["Press / to change the search, or ← for a shorter context."],
            );
            f.render_widget(Paragraph::new(lines).block(widgets::panel("results")), body);
            return;
        }

        let header = Row::new(
            [
                "FIT", "REPO", "QUANT", "PARAMS", "SIZE", "CTX", "GPU", "TOK/S",
            ]
            .map(|h| Cell::from(Span::styled(h, bold(pal::MUTED)))),
        );
        let rows: Vec<Row> = found
            .results
            .iter()
            .map(|s| {
                let fit = match s.fit {
                    "gpu" => super::models::Fit::Gpu,
                    "offload" => super::models::Fit::Offload,
                    _ => super::models::Fit::No,
                };
                Row::new(vec![
                    Cell::from(fit.badge()),
                    Cell::from(Span::styled(s.repo.clone(), bold(pal::TEXT))),
                    Cell::from(Span::styled(
                        format!("{}{}", s.quant, if s.exact { "" } else { "~" }),
                        fg(pal::TEXT),
                    )),
                    Cell::from(
                        Line::from(
                            s.params
                                .map_or("-".into(), |p| format!("{:.1}B", p as f64 / 1e9)),
                        )
                        .right_aligned(),
                    ),
                    Cell::from(Line::from(g1(s.size_bytes)).right_aligned()),
                    Cell::from(Line::from(ctx_label(s.ctx)).right_aligned()),
                    Cell::from(Line::from(g1(s.gpu_bytes)).right_aligned()),
                    Cell::from(
                        Line::from(Span::styled(
                            s.tok_s_x10.map_or("-".into(), |b| {
                                loadmaster_plan::speed::band_text(b)
                                    .trim_end_matches(" tok/s")
                                    .to_owned()
                            }),
                            fg(pal::OK),
                        ))
                        .right_aligned(),
                    ),
                ])
            })
            .collect();
        let note = format!(
            " {} results · {} repos searched on {}{} ",
            found.results.len(),
            found.searched,
            found.hw,
            if found.rate_limited {
                " · rate limited: set HF_TOKEN"
            } else {
                ""
            }
        );
        let table = Table::new(
            rows,
            [
                Constraint::Length(9),
                Constraint::Min(16),
                Constraint::Length(if body.width < 100 { 9 } else { 12 }),
                Constraint::Length(6),
                Constraint::Length(5),
                Constraint::Length(5),
                Constraint::Length(5),
                Constraint::Length(9),
            ],
        )
        .header(header)
        .block(
            widgets::panel("results").title_bottom(Line::from(Span::styled(note, fg(pal::MUTED)))),
        )
        .row_highlight_style(ratatui::style::Style::default().bg(pal::SEL_BG))
        .highlight_symbol(Span::styled("▌", fg(pal::ACCENT)));
        f.render_stateful_widget(table, body, &mut self.hub.table);
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{app, press, screen};
    use super::*;

    #[test]
    fn typing_a_query_and_stale_results_are_dropped() {
        let mut a = app("rtx 3090");
        press(&mut a, KeyCode::Char('3'));
        assert!(screen(&mut a).contains("Find models on the Hub"));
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
