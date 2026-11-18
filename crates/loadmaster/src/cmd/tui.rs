//! `loadmaster tui`: the scanned models on the left, the plan for the selected one on the
//! right, re-planned as the context, runtime or GPUs change (ADR 0017).
//!
//! The plan pane is the same text `loadmaster plan` and `plan --explain` print; nothing
//! here computes a number of its own.

use std::io::IsTerminal;
use std::path::PathBuf;
use std::process::ExitCode;

use loadmaster_hw::HwSnapshot;
use loadmaster_model::ModelInfo;
use loadmaster_plan::explain::{self, Style};
use loadmaster_plan::{Error, Plan, PlanRequest, Runtime};
use ratatui::Frame;
use ratatui::crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style as TStyle};
use ratatui::text::{Line, Span, Text};
use ratatui::widgets::{Block, List, ListItem, ListState, Paragraph, Wrap};

/// Context lengths `←`/`→` step through; `None` is the planner's choice (the largest that
/// fits on the GPU).
const CTXS: [Option<u32>; 9] = [
    None,
    Some(4096),
    Some(8192),
    Some(16384),
    Some(32768),
    Some(65536),
    Some(131072),
    Some(262144),
    Some(1048576),
];

const RUNTIMES: [Runtime; 3] = [Runtime::LlamaCpp, Runtime::Vllm, Runtime::Exl3];

pub fn run(path: Vec<PathBuf>, hw: &crate::HwArgs) -> anyhow::Result<ExitCode> {
    if !std::io::stdout().is_terminal() || !std::io::stdin().is_terminal() {
        anyhow::bail!(
            "`loadmaster tui` needs a terminal; for scripts use `loadmaster scan --json` and `loadmaster plan --json`"
        );
    }
    let scan = loadmaster_store::scan(&super::roots(path));
    let snap = super::snapshot(hw)?;
    let models: Vec<Model> = scan
        .entries
        .into_iter()
        .filter_map(|e| e.info.ok().map(|info| Model { name: e.name, info }))
        .collect();
    if models.is_empty() {
        println!("no models found (looked in the HF cache, Ollama, LM Studio and --path dirs)");
        return Ok(ExitCode::SUCCESS);
    }

    let mut app = App::new(models, snap);
    let mut terminal = ratatui::init();
    let result = (|| -> anyhow::Result<Option<String>> {
        loop {
            terminal.draw(|f| app.draw(f))?;
            if let Event::Key(key) = event::read()?
                && key.kind != KeyEventKind::Release
                && let Some(exit) = app.key(key)
            {
                return Ok(exit);
            }
        }
    })();
    ratatui::restore();
    // Enter quits with the launch command on stdout, so `$(lm tui)` or a pipe can use it.
    if let Some(command) = result? {
        println!("{command}");
    }
    Ok(ExitCode::SUCCESS)
}

pub(crate) struct Model {
    pub(crate) name: String,
    pub(crate) info: Box<ModelInfo>,
}

/// How a model fits at the current settings: the list's marker.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fit {
    Gpu,
    Offload,
    No,
    Na,
}

impl Fit {
    fn marker(self) -> Span<'static> {
        let (s, c) = match self {
            Fit::Gpu => ("●", Color::Green),
            Fit::Offload => ("◐", Color::Yellow),
            Fit::No => ("✗", Color::Red),
            Fit::Na => ("·", Color::DarkGray),
        };
        Span::styled(s, TStyle::default().fg(c))
    }
}

pub(crate) struct App {
    models: Vec<Model>,
    snap: HwSnapshot,
    /// `auto`, then each GPU by index.
    gpu_choices: Vec<String>,
    gpu: usize,
    ctx: usize,
    /// `None`: the model's natural runtime (llama.cpp for GGUF, vLLM or exl3 otherwise).
    runtime: Option<usize>,
    explain: bool,
    filter: String,
    filtering: bool,
    list: ListState,
    scroll: u16,
    /// Fit of every model at the current settings, by index into `models`.
    fits: Vec<Fit>,
    /// The selected model's plan, as text with ANSI styles, and its launch command.
    detail: (String, Option<String>),
}

impl App {
    pub(crate) fn new(models: Vec<Model>, snap: HwSnapshot) -> Self {
        let mut gpu_choices = vec!["auto".to_owned()];
        gpu_choices.extend(snap.gpus.iter().map(|g| g.index.to_string()));
        let mut app = App {
            models,
            snap,
            gpu_choices,
            gpu: 0,
            ctx: 0,
            runtime: None,
            explain: false,
            filter: String::new(),
            filtering: false,
            list: ListState::default().with_selected(Some(0)),
            scroll: 0,
            fits: Vec::new(),
            detail: (String::new(), None),
        };
        app.refresh_all();
        app
    }

    /// Indices into `models` that match the filter.
    fn visible(&self) -> Vec<usize> {
        let q = self.filter.to_lowercase();
        (0..self.models.len())
            .filter(|&i| q.is_empty() || self.models[i].name.to_lowercase().contains(&q))
            .collect()
    }

    fn selected(&self) -> Option<usize> {
        self.list
            .selected()
            .and_then(|i| self.visible().get(i).copied())
    }

    fn runtime_for(&self, m: &ModelInfo) -> Runtime {
        match self.runtime {
            Some(i) => RUNTIMES[i],
            None => super::default_runtime(m),
        }
    }

    fn plan(&self, m: &ModelInfo) -> Result<Plan, String> {
        let (gpu, extra_gpus) =
            super::pick_gpus(&self.snap, &self.gpu_choices[self.gpu]).map_err(|e| e.to_string())?;
        let ctx = CTXS[self.ctx];
        let req = PlanRequest {
            ctx,
            runtime: self.runtime_for(m),
            extra_gpus,
            ..PlanRequest::default()
        };
        if ctx.is_some_and(|c| c > m.n_ctx_train) {
            return Err(format!(
                "trained for {} tokens of context; pick a shorter one with ←",
                m.n_ctx_train
            ));
        }
        loadmaster_plan::plan(m, &self.snap, &gpu, &req).map_err(|e| match e {
            Error::CannotFit(n) => explain::no_fit(&n, self.explain, color()),
            e => e.to_string(),
        })
    }

    /// Re-plan every model (the settings changed), then the selection.
    fn refresh_all(&mut self) {
        self.fits = self
            .models
            .iter()
            .map(|m| match self.plan(&m.info) {
                Ok(p) if p.placement.is_full(m.info.n_layer) => Fit::Gpu,
                Ok(_) => Fit::Offload,
                Err(_) if CTXS[self.ctx].is_some_and(|c| c > m.info.n_ctx_train) => Fit::Na,
                Err(_) if self.snap.gpus.is_empty() => Fit::Na,
                Err(_) => Fit::No,
            })
            .collect();
        self.refresh_detail();
    }

    fn refresh_detail(&mut self) {
        self.scroll = 0;
        self.detail = match self.selected() {
            None => ("no model matches the filter".to_owned(), None),
            Some(i) => match self.plan(&self.models[i].info) {
                Ok(p) => {
                    let text = if self.explain {
                        explain::explain(&p, color())
                    } else {
                        explain::summary(&p, color())
                    };
                    (text, Some(loadmaster_plan::emit::command(&p)))
                }
                Err(text) => (text, None),
            },
        };
    }

    fn move_selection(&mut self, by: isize) {
        let n = self.visible().len();
        if n == 0 {
            return;
        }
        let cur = self.list.selected().unwrap_or(0) as isize;
        let next = (cur + by).clamp(0, n as isize - 1) as usize;
        if Some(next) != self.list.selected() {
            self.list.select(Some(next));
            self.refresh_detail();
        }
    }

    /// Handle a key. `Some(exit)` quits, with the launch command to print for `Enter`.
    pub(crate) fn key(&mut self, key: KeyEvent) -> Option<Option<String>> {
        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
            return Some(None);
        }
        if self.filtering {
            match key.code {
                KeyCode::Esc => {
                    self.filter.clear();
                    self.filtering = false;
                }
                KeyCode::Enter => self.filtering = false,
                KeyCode::Backspace => {
                    self.filter.pop();
                }
                KeyCode::Char(c) => self.filter.push(c),
                _ => return None,
            }
            self.list.select(Some(0));
            self.refresh_detail();
            return None;
        }
        match key.code {
            KeyCode::Char('q') | KeyCode::Esc => return Some(None),
            KeyCode::Enter => {
                if let Some(cmd) = &self.detail.1 {
                    return Some(Some(cmd.clone()));
                }
            }
            KeyCode::Up | KeyCode::Char('k') => self.move_selection(-1),
            KeyCode::Down | KeyCode::Char('j') => self.move_selection(1),
            KeyCode::Home => self.move_selection(isize::MIN / 2),
            KeyCode::End => self.move_selection(isize::MAX / 2),
            KeyCode::Left | KeyCode::Char('h') if self.ctx > 0 => {
                self.ctx -= 1;
                self.refresh_all();
            }
            KeyCode::Right | KeyCode::Char('l') if self.ctx + 1 < CTXS.len() => {
                self.ctx += 1;
                self.refresh_all();
            }
            KeyCode::Char('r') => {
                self.runtime = match self.runtime {
                    None => Some(0),
                    Some(i) if i + 1 < RUNTIMES.len() => Some(i + 1),
                    Some(_) => None,
                };
                self.refresh_all();
            }
            KeyCode::Char('g') => {
                self.gpu = (self.gpu + 1) % self.gpu_choices.len();
                self.refresh_all();
            }
            KeyCode::Char('e') => {
                self.explain = !self.explain;
                self.refresh_detail();
            }
            KeyCode::Char('/') => self.filtering = true,
            KeyCode::PageDown | KeyCode::Char('J') => self.scroll = self.scroll.saturating_add(10),
            KeyCode::PageUp | KeyCode::Char('K') => self.scroll = self.scroll.saturating_sub(10),
            _ => {}
        }
        None
    }

    pub(crate) fn draw(&mut self, f: &mut Frame) {
        let [top, body, bottom] = Layout::vertical([
            Constraint::Length(1),
            Constraint::Min(3),
            Constraint::Length(1),
        ])
        .areas(f.area());
        self.draw_top(f, top);
        let name_w = self
            .models
            .iter()
            .map(|m| m.name.chars().count())
            .max()
            .unwrap_or(10)
            .clamp(16, 48) as u16
            + 6;
        let [left, right] =
            Layout::horizontal([Constraint::Length(name_w), Constraint::Min(20)]).areas(body);
        self.draw_list(f, left);
        self.draw_detail(f, right);
        self.draw_help(f, bottom);
    }

    fn draw_top(&self, f: &mut Frame, area: Rect) {
        let gpus: Vec<&loadmaster_hw::Gpu> = self.snap.gpus.iter().collect();
        let hw = if gpus.is_empty() {
            "no GPU".to_owned()
        } else {
            explain::hw_label(&gpus)
        };
        let dim = TStyle::default().fg(Color::DarkGray);
        let bold = TStyle::default().add_modifier(Modifier::BOLD);
        let ctx = match CTXS[self.ctx] {
            None => "auto".to_owned(),
            Some(c) if c >= 1024 * 1024 => format!("{}M", c / (1024 * 1024)),
            Some(c) => format!("{}k", c / 1024),
        };
        let runtime = match self.runtime {
            None => "auto".to_owned(),
            Some(i) => RUNTIMES[i].name().to_owned(),
        };
        let line = Line::from(vec![
            Span::styled(" loadmaster ", bold.fg(Color::Cyan)),
            Span::raw(hw),
            Span::styled(
                format!(
                    " · {} RAM available",
                    explain::gib1(self.snap.host.available_bytes)
                ),
                dim,
            ),
            Span::styled("   ctx ", dim),
            Span::styled(ctx, bold),
            Span::styled("  runtime ", dim),
            Span::styled(runtime, bold),
            Span::styled("  gpu ", dim),
            Span::styled(self.gpu_choices[self.gpu].clone(), bold),
        ]);
        f.render_widget(Paragraph::new(line), area);
    }

    fn draw_list(&mut self, f: &mut Frame, area: Rect) {
        let items: Vec<ListItem> = self
            .visible()
            .into_iter()
            .map(|i| {
                ListItem::new(Line::from(vec![
                    self.fits[i].marker(),
                    Span::raw(" "),
                    Span::raw(self.models[i].name.clone()),
                ]))
            })
            .collect();
        let title = if self.filtering || !self.filter.is_empty() {
            format!(" models /{} ", self.filter)
        } else {
            format!(" models ({}) ", self.models.len())
        };
        let list = List::new(items)
            .block(Block::bordered().title(title))
            .highlight_style(TStyle::default().add_modifier(Modifier::REVERSED));
        f.render_stateful_widget(list, area, &mut self.list);
    }

    fn draw_detail(&self, f: &mut Frame, area: Rect) {
        let title = if self.explain { " explain " } else { " plan " };
        let p = Paragraph::new(ansi_text(&self.detail.0))
            .block(Block::bordered().title(title))
            .wrap(Wrap { trim: false })
            .scroll((self.scroll, 0));
        f.render_widget(p, area);
    }

    fn draw_help(&self, f: &mut Frame, area: Rect) {
        let keys: &[(&str, &str)] = if self.filtering {
            &[("type", "filter"), ("enter", "keep"), ("esc", "clear")]
        } else {
            &[
                ("↑↓", "model"),
                ("←→", "context"),
                ("r", "runtime"),
                ("g", "gpu"),
                ("e", "explain"),
                ("/", "filter"),
                ("PgUp/PgDn", "scroll"),
                ("enter", "print command & quit"),
                ("q", "quit"),
            ]
        };
        let mut spans = Vec::new();
        for (k, what) in keys {
            spans.push(Span::styled(
                format!(" {k} "),
                TStyle::default().add_modifier(Modifier::BOLD),
            ));
            spans.push(Span::styled(
                format!("{what} "),
                TStyle::default().fg(Color::DarkGray),
            ));
        }
        f.render_widget(Paragraph::new(Line::from(spans)), area);
    }
}

/// The plan crate's styles; the pane wraps lines itself, so the command stays one line
/// that copies whole.
fn color() -> Style {
    Style {
        color: true,
        wrap: false,
    }
}

/// The plan crate's ANSI styles (`explain::Style`: bold, dim, bold green, yellow, red) as
/// ratatui spans.
fn ansi_text(s: &str) -> Text<'static> {
    let lines = s.lines().map(|line| {
        let mut spans = Vec::new();
        let mut style = TStyle::default();
        let mut rest = line;
        while let Some(start) = rest.find("\x1b[") {
            if start > 0 {
                spans.push(Span::styled(rest[..start].to_owned(), style));
            }
            let after = &rest[start + 2..];
            let Some(end) = after.find('m') else {
                rest = after;
                break;
            };
            style = TStyle::default();
            for code in after[..end].split(';') {
                style = match code {
                    "1" => style.add_modifier(Modifier::BOLD),
                    "2" => style.add_modifier(Modifier::DIM),
                    "31" => style.fg(Color::Red),
                    "32" => style.fg(Color::Green),
                    "33" => style.fg(Color::Yellow),
                    _ => style,
                };
            }
            rest = &after[end + 1..];
        }
        if !rest.is_empty() {
            spans.push(Span::styled(rest.to_owned(), style));
        }
        Line::from(spans)
    });
    Text::from(lines.collect::<Vec<_>>())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    fn workspace() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    fn app(pretend: &str) -> App {
        let models = [
            "qwen3-8b/Qwen3-8B-Q4_K_M.gguf",
            "qwen3-30b-a3b/Qwen3-30B-A3B-Q4_K_M.gguf",
        ]
        .iter()
        .map(|f| {
            let path = workspace().join("fixtures/gguf").join(f);
            Model {
                name: f.split('/').next().unwrap().to_owned(),
                info: Box::new(ModelInfo::open(&path).unwrap()),
            }
        })
        .collect();
        App::new(models, loadmaster_hw::pretend(pretend).unwrap())
    }

    fn screen(app: &mut App) -> String {
        let mut t = Terminal::new(TestBackend::new(140, 40)).unwrap();
        t.draw(|f| app.draw(f)).unwrap();
        let buf = t.backend().buffer();
        (0..buf.area.height)
            .map(|y| {
                (0..buf.area.width)
                    .map(|x| buf[(x, y)].symbol())
                    .collect::<String>()
                    .trim_end()
                    .to_owned()
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn press(app: &mut App, code: KeyCode) -> Option<Option<String>> {
        app.key(KeyEvent::new(code, KeyModifiers::NONE))
    }

    #[test]
    fn shows_models_and_the_selected_plan() {
        let mut a = app("rtx 3090");
        let s = screen(&mut a);
        assert!(s.contains("RTX 3090"), "{s}");
        assert!(s.contains("qwen3-8b") && s.contains("qwen3-30b-a3b"), "{s}");
        assert!(s.contains("Fits on"), "{s}");
        assert!(s.contains("llama-server"), "{s}");
        assert_eq!(a.fits, vec![Fit::Gpu, Fit::Gpu]);
    }

    #[test]
    fn context_changes_replan_every_model() {
        let mut a = app("8GB");
        let before = a.fits.clone();
        for _ in 0..6 {
            press(&mut a, KeyCode::Right);
        }
        assert_eq!(CTXS[a.ctx], Some(131072));
        assert_ne!(a.fits, before);
        assert!(screen(&mut a).contains("ctx 128k"));
    }

    #[test]
    fn enter_quits_with_the_launch_command() {
        let mut a = app("rtx 3090");
        let cmd = press(&mut a, KeyCode::Enter).flatten().unwrap();
        assert!(cmd.starts_with("llama-server"), "{cmd}");
        assert!(!cmd.contains('\x1b') && !cmd.contains('\n'), "{cmd}");
        assert_eq!(press(&mut app("rtx 3090"), KeyCode::Char('q')), Some(None));
    }

    #[test]
    fn filter_narrows_the_list() {
        let mut a = app("rtx 3090");
        press(&mut a, KeyCode::Char('/'));
        for c in "30b".chars() {
            press(&mut a, KeyCode::Char(c));
        }
        press(&mut a, KeyCode::Enter);
        assert_eq!(a.visible(), vec![1]);
        assert_eq!(a.selected(), Some(1));
        assert!(screen(&mut a).contains("models /30b"));
    }

    #[test]
    fn ansi_styles_become_spans() {
        let t = ansi_text("\x1b[1;32m✓ Fits\x1b[0m on GPU");
        let spans = &t.lines[0].spans;
        assert_eq!(spans[0].content, "✓ Fits");
        assert_eq!(spans[0].style.fg, Some(Color::Green));
        assert_eq!(spans[1].content, " on GPU");
        assert_eq!(spans[1].style.fg, None);
    }
}
