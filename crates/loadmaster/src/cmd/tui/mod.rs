//! `loadmaster tui`: one screen to see what runs on this machine and manage it (ADR 0017).
//!
//! - **Models**: every model `scan` finds, planned at the current context, runtime and
//!   GPUs, with the footprint drawn against the budget. Add one to `models.lock`, copy or
//!   print its launch command.
//! - **Served**: the `models.lock` entries with what the `up` supervisor has loaded, live.
//!   Start `up`, load a model, stop the server, read a model's log.
//! - **Hub**: the `suggest` search, run in the background.
//!
//! Every number comes from the planner, as `plan` and `suggest` print it.

mod hub;
mod layers;
mod live;
mod models;
mod served;
mod widgets;

use std::io::IsTerminal;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

use loadmaster_hw::HwSnapshot;
use loadmaster_model::ModelInfo;
use loadmaster_plan::Runtime;
use ratatui::Frame;
use ratatui::crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::text::{Line, Span, Text};
use ratatui::widgets::{Clear, Paragraph, Wrap};

use widgets::{bold, ctx_label, fg, pal};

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

pub fn run(path: Vec<PathBuf>, lock: PathBuf, hw: &crate::HwArgs) -> anyhow::Result<ExitCode> {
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
        .filter_map(|e| {
            let source = e.source_kind();
            e.info.ok().map(|info| Model {
                name: e.name,
                source,
                info,
            })
        })
        .collect();

    let mut app = App::new(models, snap, lock, hw.clone());
    let mut terminal = ratatui::init();
    let result = (|| -> anyhow::Result<Option<String>> {
        loop {
            app.tick();
            terminal.draw(|f| app.draw(f))?;
            if event::poll(Duration::from_millis(150))?
                && let Event::Key(key) = event::read()?
                && key.kind != KeyEventKind::Release
            {
                app.key(key);
            }
            if let Some(exit) = app.exit.take() {
                return Ok(exit);
            }
        }
    })();
    ratatui::restore();
    // Enter on a model quits with its launch command on stdout, so `$(lm tui)` works.
    if let Some(command) = result? {
        println!("{command}");
    }
    Ok(ExitCode::SUCCESS)
}

pub(crate) struct Model {
    pub(crate) name: String,
    /// `hf`, `ollama`, `lmstudio`, `path`.
    pub(crate) source: &'static str,
    pub(crate) info: Box<ModelInfo>,
}

trait SourceKind {
    fn source_kind(&self) -> &'static str;
}

impl SourceKind for loadmaster_store::Entry {
    fn source_kind(&self) -> &'static str {
        use loadmaster_model::Source;
        match self.source {
            Source::HfCache { .. } => "hf",
            Source::Ollama { .. } => "ollama",
            Source::LmStudio { .. } => "lmstudio",
            Source::Loose => "path",
            Source::HfRemote { .. } => "hub",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Screen {
    Models,
    Served,
    Hub,
    Layers,
}

const SCREENS: [(Screen, &str); 4] = [
    (Screen::Models, "Models"),
    (Screen::Served, "Served"),
    (Screen::Hub, "Hub"),
    (Screen::Layers, "Layers"),
];

/// Settings every screen plans with.
struct Settings {
    ctx: usize,
    /// `None`: the model's natural runtime (llama.cpp for GGUF, vLLM or exl3 otherwise).
    runtime: Option<usize>,
    /// `auto`, then each GPU by index.
    gpu_choices: Vec<String>,
    gpu: usize,
}

impl Settings {
    fn ctx(&self) -> Option<u32> {
        CTXS[self.ctx]
    }
    fn gpu(&self) -> &str {
        &self.gpu_choices[self.gpu]
    }
    fn runtime_for(&self, m: &ModelInfo) -> Runtime {
        self.runtime
            .map_or_else(|| super::default_runtime(m), |i| RUNTIMES[i])
    }
}

/// Results from background threads.
enum Msg {
    Status(Result<Vec<serde_json::Value>, String>),
    Hub(u64, Result<super::suggest::Found, String>),
    /// Running processes by pid, and what each model's log says it allocated.
    Live(
        std::collections::HashMap<u32, live::Live>,
        std::collections::HashMap<String, super::report::llama_log::LoadLog>,
    ),
    /// An action finished: what to tell the user, and whether it went wrong.
    Done(Result<String, String>),
}

struct Overlay {
    title: String,
    text: Text<'static>,
    scroll: u16,
}

struct Toast {
    text: String,
    bad: bool,
    at: Instant,
}

pub(crate) struct App {
    snap: HwSnapshot,
    hw: crate::HwArgs,
    lock_path: PathBuf,
    settings: Settings,
    screen: Screen,
    models: models::State,
    served: served::State,
    hub: hub::State,
    overlay: Option<Overlay>,
    toast: Option<Toast>,
    tx: Sender<Msg>,
    rx: Receiver<Msg>,
    /// Set to quit: with the launch command to print, or not.
    exit: Option<Option<String>>,
}

impl App {
    pub(crate) fn new(
        models: Vec<Model>,
        snap: HwSnapshot,
        lock_path: PathBuf,
        hw: crate::HwArgs,
    ) -> Self {
        let mut gpu_choices = vec!["auto".to_owned()];
        gpu_choices.extend(snap.gpus.iter().map(|g| g.index.to_string()));
        let (tx, rx) = channel();
        let mut app = App {
            snap,
            hw,
            lock_path,
            settings: Settings {
                ctx: 0,
                runtime: None,
                gpu_choices,
                gpu: 0,
            },
            screen: Screen::Models,
            models: models::State::new(models),
            served: served::State::default(),
            hub: hub::State::default(),
            overlay: None,
            toast: None,
            tx,
            rx,
            exit: None,
        };
        app.served_reload();
        app.replan();
        app
    }

    /// Re-plan after a setting changed.
    fn replan(&mut self) {
        self.models_replan();
    }

    fn say(&mut self, text: impl Into<String>) {
        self.toast = Some(Toast {
            text: text.into(),
            bad: false,
            at: Instant::now(),
        });
    }

    fn warn(&mut self, text: impl Into<String>) {
        self.toast = Some(Toast {
            text: text.into(),
            bad: true,
            at: Instant::now(),
        });
    }

    /// Take results from background work, poll the supervisor.
    fn tick(&mut self) {
        while let Ok(msg) = self.rx.try_recv() {
            match msg {
                Msg::Status(s) => self.served_status(s),
                Msg::Live(procs, logs) => self.served_live(procs, logs),
                Msg::Hub(id, r) => self.hub_done(id, r),
                Msg::Done(Ok(s)) => {
                    self.say(s);
                    self.served_reload();
                    self.models_mark_locked();
                }
                Msg::Done(Err(e)) => self.warn(e),
            }
        }
        self.served_poll();
        if self
            .toast
            .as_ref()
            .is_some_and(|t| t.at.elapsed() > Duration::from_secs(6))
        {
            self.toast = None;
        }
    }

    pub(crate) fn key(&mut self, key: KeyEvent) {
        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
            self.exit = Some(None);
            return;
        }
        if let Some(o) = &mut self.overlay {
            match key.code {
                KeyCode::Esc | KeyCode::Char('q') | KeyCode::Enter | KeyCode::Char('e') => {
                    self.overlay = None;
                }
                KeyCode::Down | KeyCode::Char('j') => o.scroll = o.scroll.saturating_add(1),
                KeyCode::Up | KeyCode::Char('k') => o.scroll = o.scroll.saturating_sub(1),
                KeyCode::PageDown | KeyCode::Char(' ') => o.scroll = o.scroll.saturating_add(15),
                KeyCode::PageUp => o.scroll = o.scroll.saturating_sub(15),
                _ => {}
            }
            return;
        }
        // Text entry owns the keyboard.
        if self.models.filtering || self.hub.editing {
            match self.screen {
                Screen::Models => self.models_key(key),
                Screen::Hub => self.hub_key(key),
                Screen::Served | Screen::Layers => {}
            }
            return;
        }
        match key.code {
            KeyCode::Char('q') | KeyCode::Esc => self.exit = Some(None),
            KeyCode::Tab => self.switch(1),
            KeyCode::BackTab => self.switch(SCREENS.len() - 1),
            KeyCode::Char('1') => self.screen = Screen::Models,
            KeyCode::Char('2') => self.screen = Screen::Served,
            KeyCode::Char('3') => self.screen = Screen::Hub,
            KeyCode::Char('4') => self.screen = Screen::Layers,
            KeyCode::Char('?') => self.help(),
            KeyCode::Left | KeyCode::Char('h') if self.settings.ctx > 0 => {
                self.settings.ctx -= 1;
                self.replan();
            }
            KeyCode::Right | KeyCode::Char('l') if self.settings.ctx + 1 < CTXS.len() => {
                self.settings.ctx += 1;
                self.replan();
            }
            KeyCode::Char('r') => {
                self.settings.runtime = match self.settings.runtime {
                    None => Some(0),
                    Some(i) if i + 1 < RUNTIMES.len() => Some(i + 1),
                    Some(_) => None,
                };
                self.replan();
            }
            KeyCode::Char('g') => {
                self.settings.gpu = (self.settings.gpu + 1) % self.settings.gpu_choices.len();
                self.replan();
            }
            _ => match self.screen {
                Screen::Models => self.models_key(key),
                Screen::Served => self.served_key(key),
                Screen::Hub => self.hub_key(key),
                Screen::Layers => self.layers_key(key),
            },
        }
    }

    fn switch(&mut self, by: usize) {
        let i = SCREENS
            .iter()
            .position(|(s, _)| *s == self.screen)
            .unwrap_or(0);
        self.screen = SCREENS[(i + by) % SCREENS.len()].0;
    }

    fn help(&mut self) {
        let rows: &[(&str, &str)] = &[
            ("", "Everywhere"),
            ("1 2 3 4 / Tab", "Models, Served, Hub, Layers"),
            ("← →", "context length (auto, 4k … 1M)"),
            ("r", "runtime: auto, llama.cpp, vLLM, exl3"),
            ("g", "GPU: auto (all NVIDIA), or one by index"),
            ("q / Esc", "quit"),
            ("", "Models"),
            ("↑ ↓", "select"),
            ("s", "sort: fit, name, size, speed"),
            ("f", "show: all, runnable, on GPU only"),
            ("/", "filter by name"),
            ("e", "the full plan (--explain)"),
            ("a", "add to models.lock at this context"),
            ("c", "copy the launch command"),
            ("p", "the layer map: where each layer runs"),
            ("Enter", "quit and print the launch command"),
            ("", "Served"),
            ("u", "start `loadmaster up` in the background"),
            ("Enter", "load the model now (swap)"),
            ("L", "the model's log"),
            ("x x", "remove from models.lock"),
            ("d", "stop the server"),
            ("", "Layers (the selected model)"),
            ("+ −", "move one layer onto the GPU / onto the CPU"),
            ("[ ]", "MoE: experts of one more layer back on GPU / on CPU"),
            ("G C", "everything on the GPU / on the CPU"),
            ("0", "back to the planner's split"),
            ("a", "add to models.lock with this split"),
            ("", "Hub"),
            ("/", "search (Enter runs it)"),
            ("c", "copy the download command"),
            ("p", "copy the `loadmaster plan` command"),
        ];
        let lines = rows
            .iter()
            .map(|(k, v)| {
                if k.is_empty() {
                    Line::from(Span::styled(format!("\n{v}"), bold(pal::ACCENT)))
                } else {
                    Line::from(vec![
                        Span::styled(format!("  {k:<14}"), bold(pal::TEXT)),
                        Span::styled(*v, fg(pal::MUTED)),
                    ])
                }
            })
            .collect::<Vec<_>>();
        self.overlay = Some(Overlay {
            title: "keys".into(),
            text: Text::from(lines),
            scroll: 0,
        });
    }

    pub(crate) fn draw(&mut self, f: &mut Frame) {
        let gpus = self.snap.gpus.len().max(1) as u16;
        let [head, tabs, body, foot] = Layout::vertical([
            Constraint::Length(gpus + 3),
            Constraint::Length(1),
            Constraint::Min(6),
            Constraint::Length(1),
        ])
        .areas(f.area());
        self.draw_hardware(f, head);
        self.draw_tabs(f, tabs);
        match self.screen {
            Screen::Models => self.models_draw(f, body),
            Screen::Served => self.served_draw(f, body),
            Screen::Hub => self.hub_draw(f, body),
            Screen::Layers => self.layers_draw(f, body),
        }
        self.draw_footer(f, foot);
        if let Some(o) = &self.overlay {
            let area = widgets::centered(f.area(), 80, 80);
            f.render_widget(Clear, area);
            f.render_widget(
                Paragraph::new(o.text.clone())
                    .block(
                        widgets::panel(&o.title).title_bottom(Line::from(Span::styled(
                            " ↑↓ scroll · Esc close ",
                            fg(pal::MUTED),
                        ))),
                    )
                    .wrap(Wrap { trim: false })
                    .scroll((o.scroll, 0)),
                area,
            );
        }
    }

    fn draw_hardware(&self, f: &mut Frame, area: Rect) {
        let block = widgets::panel("loadmaster").title_top(
            Line::from(Span::styled(
                format!(" v{} ", env!("CARGO_PKG_VERSION")),
                fg(pal::MUTED),
            ))
            .right_aligned(),
        );
        let inner = block.inner(area);
        f.render_widget(block, area);
        let meter_w = inner.width.saturating_sub(64).clamp(10, 40);
        let mut lines = Vec::new();
        if self.snap.gpus.is_empty() {
            lines.push(Line::from(Span::styled(
                "no GPU detected (NVIDIA needs a driver with NVML; Apple needs Apple Silicon)",
                fg(pal::WARN),
            )));
        }
        for g in &self.snap.gpus {
            let kind = match g.memory {
                loadmaster_hw::MemoryKind::Dedicated => "VRAM",
                loadmaster_hw::MemoryKind::Unified => "unified",
            };
            let in_use = g.total_bytes.saturating_sub(g.usable_bytes);
            let mut spans = vec![
                Span::styled(format!(" GPU{} ", g.index), bold(pal::ACCENT)),
                Span::styled(
                    format!(
                        "{:<29} ",
                        truncate(g.name.trim_start_matches("NVIDIA "), 29)
                    ),
                    bold(pal::TEXT),
                ),
                Span::styled(format!("{kind:<8}"), fg(pal::MUTED)),
            ];
            spans.extend(widgets::meter(
                meter_w,
                in_use as f64 / g.total_bytes.max(1) as f64,
            ));
            spans.push(Span::styled(
                format!(
                    "  {} usable of {}",
                    widgets::g1(g.usable_bytes),
                    loadmaster_plan::explain::gib1(g.total_bytes)
                ),
                fg(pal::TEXT),
            ));
            if let Some(bw) = g.bandwidth_bytes_s {
                spans.push(Span::styled(
                    format!(" · {} GB/s", bw / 1_000_000_000),
                    fg(pal::MUTED),
                ));
            }
            lines.push(Line::from(spans));
        }
        let h = &self.snap.host;
        let mut spans = vec![
            Span::styled(" RAM  ", bold(pal::ACCENT)),
            Span::styled(format!("{:<29} ", "host memory"), bold(pal::TEXT)),
            Span::styled(format!("{:<8}", ""), fg(pal::MUTED)),
        ];
        spans.extend(widgets::meter(
            meter_w,
            h.total_bytes.saturating_sub(h.available_bytes) as f64 / h.total_bytes.max(1) as f64,
        ));
        spans.push(Span::styled(
            format!(
                "  {} free of {}",
                widgets::g1(h.available_bytes),
                loadmaster_plan::explain::gib1(h.total_bytes)
            ),
            fg(pal::TEXT),
        ));
        lines.push(Line::from(spans));
        f.render_widget(Paragraph::new(lines), inner);
    }

    fn draw_tabs(&self, f: &mut Frame, area: Rect) {
        let mut spans = vec![Span::raw(" ")];
        for (i, (s, name)) in SCREENS.iter().enumerate() {
            let label = format!(" {} {name} ", i + 1);
            if *s == self.screen {
                spans.push(Span::styled(
                    label,
                    bold(ratatui::style::Color::Black).bg(pal::ACCENT),
                ));
            } else {
                spans.push(Span::styled(label, fg(pal::MUTED)));
            }
            spans.push(Span::raw(" "));
        }
        let s = &self.settings;
        let setting = |k: &str, v: String| {
            [
                Span::styled(format!("  {k} "), fg(pal::MUTED)),
                Span::styled(v, bold(pal::TEXT)),
            ]
        };
        let mut right = Vec::new();
        right.extend(setting("ctx", s.ctx().map_or("auto".into(), ctx_label)));
        right.extend(setting(
            "runtime",
            s.runtime
                .map_or("auto".into(), |i| RUNTIMES[i].name().to_owned()),
        ));
        right.extend(setting("gpu", s.gpu().to_owned()));
        right.push(Span::raw(" "));
        let [l, r] = Layout::horizontal([Constraint::Min(30), Constraint::Length(48)]).areas(area);
        f.render_widget(Paragraph::new(Line::from(spans)), l);
        f.render_widget(Paragraph::new(Line::from(right).right_aligned()), r);
    }

    fn draw_footer(&self, f: &mut Frame, area: Rect) {
        if let Some(t) = &self.toast {
            let (icon, c) = if t.bad {
                ("✗ ", pal::BAD)
            } else {
                ("✓ ", pal::OK)
            };
            f.render_widget(
                Paragraph::new(Line::from(vec![
                    Span::styled(format!(" {icon}"), bold(c)),
                    Span::styled(t.text.clone(), fg(pal::TEXT)),
                ])),
                area,
            );
            return;
        }
        let keys: Vec<(&str, &str)> = match self.screen {
            _ if self.models.filtering || self.hub.editing => {
                vec![("type", "text"), ("Enter", "done"), ("Esc", "clear")]
            }
            Screen::Models => vec![
                ("↑↓", "select"),
                ("←→", "ctx"),
                ("s", "sort"),
                ("f", "show"),
                ("/", "filter"),
                ("e", "explain"),
                ("a", "add to lock"),
                ("c", "copy cmd"),
                ("p", "layers"),
                ("⏎", "print & quit"),
                ("?", "keys"),
            ],
            Screen::Served => vec![
                ("↑↓", "select"),
                ("u", "start up"),
                ("⏎", "load"),
                ("L", "log"),
                ("x", "remove"),
                ("d", "stop"),
                ("?", "keys"),
            ],
            Screen::Layers => vec![("↑↓", "model"), ("⏎", "print & quit"), ("?", "keys")],
            Screen::Hub => vec![
                ("/", "search"),
                ("↑↓", "select"),
                ("c", "copy download"),
                ("p", "copy plan cmd"),
                ("?", "keys"),
            ],
        };
        let mut spans = Vec::new();
        for (k, what) in keys {
            spans.push(Span::styled(format!(" {k} "), bold(pal::ACCENT)));
            spans.push(Span::styled(format!("{what} "), fg(pal::MUTED)));
        }
        f.render_widget(Paragraph::new(Line::from(spans)), area);
    }
}

fn truncate(s: &str, w: usize) -> String {
    if s.chars().count() <= w {
        s.to_owned()
    } else {
        let keep: String = s.chars().take(w.saturating_sub(1)).collect();
        format!("{keep}…")
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    fn workspace() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    pub(crate) fn app_in(pretend: &str, lock: PathBuf) -> App {
        let models = [
            "qwen3-8b/Qwen3-8B-Q4_K_M.gguf",
            "qwen3-30b-a3b/Qwen3-30B-A3B-Q4_K_M.gguf",
        ]
        .iter()
        .map(|f| {
            let path = workspace().join("fixtures/gguf").join(f);
            Model {
                name: f.split('/').next().unwrap().to_owned(),
                source: "path",
                info: Box::new(ModelInfo::open(&path).unwrap()),
            }
        })
        .collect();
        let hw = crate::HwArgs {
            pretend: Some(pretend.to_owned()),
            hw_file: None,
        };
        App::new(models, loadmaster_hw::pretend(pretend).unwrap(), lock, hw)
    }

    pub(crate) fn app(pretend: &str) -> App {
        app_in(pretend, PathBuf::from("/nonexistent/models.lock"))
    }

    pub(crate) fn screen(app: &mut App) -> String {
        let mut t = Terminal::new(TestBackend::new(150, 44)).unwrap();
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

    pub(crate) fn press(app: &mut App, code: KeyCode) {
        app.key(KeyEvent::new(code, KeyModifiers::NONE));
    }

    #[test]
    fn header_shows_hardware_and_settings() {
        let mut a = app("rtx 3090");
        let s = screen(&mut a);
        assert!(s.contains("GPU0") && s.contains("RTX 3090"), "{s}");
        assert!(s.contains("RAM") && s.contains("1 Models"), "{s}");
        assert!(s.contains("ctx auto"), "{s}");
        press(&mut a, KeyCode::Right);
        press(&mut a, KeyCode::Char('r'));
        let s = screen(&mut a);
        assert!(
            s.contains("ctx 4k") && s.contains("runtime llama.cpp"),
            "{s}"
        );
    }

    #[test]
    fn tabs_switch_screens_and_help_opens() {
        let mut a = app("rtx 3090");
        press(&mut a, KeyCode::Tab);
        assert_eq!(a.screen, Screen::Served);
        press(&mut a, KeyCode::Char('3'));
        assert_eq!(a.screen, Screen::Hub);
        press(&mut a, KeyCode::Char('?'));
        assert!(screen(&mut a).contains("remove from models.lock"));
        press(&mut a, KeyCode::Esc);
        assert!(a.overlay.is_none());
        press(&mut a, KeyCode::Char('q'));
        assert_eq!(a.exit, Some(None));
    }
}

#[cfg(test)]
mod preview {
    //! `LM_TUI_PREVIEW=dir cargo test -p loadmaster --lib preview` writes each screen as
    //! HTML with its colours, for reviewing the look.
    use super::tests::press;
    use super::*;
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;
    use ratatui::style::Color;

    fn css(c: Color, default: &str) -> String {
        match c {
            Color::Rgb(r, g, b) => format!("rgb({r},{g},{b})"),
            Color::Black => "#000".into(),
            Color::Reset => default.into(),
            other => format!("{other:?}").to_lowercase(),
        }
    }

    fn html(app: &mut App) -> String {
        let mut t = Terminal::new(TestBackend::new(150, 40)).unwrap();
        t.draw(|f| app.draw(f)).unwrap();
        let buf = t.backend().buffer();
        let mut out = String::from(
            "<html><body style='background:#14161b;margin:0;padding:16px'><pre style='font:13px/1.25 Menlo,monospace;color:#dce0e6'>",
        );
        for y in 0..buf.area.height {
            for x in 0..buf.area.width {
                let c = &buf[(x, y)];
                let bold = c.modifier.contains(ratatui::style::Modifier::BOLD);
                let sym = c.symbol().replace('&', "&amp;").replace('<', "&lt;");
                out.push_str(&format!(
                    "<span style='color:{};background:{};font-weight:{}'>{}</span>",
                    css(c.fg, "#dce0e6"),
                    css(c.bg, "transparent"),
                    if bold { 700 } else { 400 },
                    sym
                ));
            }
            out.push('\n');
        }
        out.push_str("</pre></body></html>");
        out
    }

    #[test]
    fn write_previews() {
        let Some(dir) = std::env::var_os("LM_TUI_PREVIEW") else {
            return;
        };
        let dir = std::path::PathBuf::from(dir);
        let tmp = tempfile::tempdir().unwrap();
        let mut a = super::tests::app_in("2x rtx 3090", tmp.path().join("models.lock"));
        std::fs::write(dir.join("models.html"), html(&mut a)).unwrap();
        press(&mut a, KeyCode::Char('a'));
        press(&mut a, KeyCode::Down);
        press(&mut a, KeyCode::Right);
        press(&mut a, KeyCode::Right);
        press(&mut a, KeyCode::Right);
        press(&mut a, KeyCode::Right);
        std::fs::write(dir.join("models-32k.html"), html(&mut a)).unwrap();
        press(&mut a, KeyCode::Char('a'));
        press(&mut a, KeyCode::Char('2'));
        let names: Vec<String> = a.served_names();
        a.served_status(Ok(vec![serde_json::json!({
            "name": names[0], "state": "ready", "port": 41001,
            "resident_bytes": 13u64 << 30, "restarts": 0
        })]));
        a.toast = None;
        std::fs::write(dir.join("served.html"), html(&mut a)).unwrap();
        press(&mut a, KeyCode::Char('3'));
        std::fs::write(dir.join("hub.html"), html(&mut a)).unwrap();
    }
}
