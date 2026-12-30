//! `loadmaster tui`: one screen to manage the models on this machine (ADR 0033, 0042).
//!
//! Four screens, in the order of the work:
//!
//! - **Find**: the `suggest` search, the quant list of a repo and its download.
//! - **Library**: every model `scan` finds, planned at the current context, runtime and GPUs.
//!   One model opens in views: its plan, `--explain`, which layers run where, the measured
//!   speed. Several models planned together. The clean-up: `outdated` and `gc`.
//! - **Serve**: the server, live: its address, each model's speed and load, the events that
//!   `up` prints, and the memory.
//! - **History**: what `history` prints.
//!
//! Every number comes from the code behind the command of the same name. Whatever can take
//! longer than a key press runs on a thread and comes back as a [`Msg`].

mod bench;
mod charts;
mod compare;
#[cfg(all(test, unix))]
mod cuts;
mod dialog;
mod get;
mod history;
mod hub;
mod jobs;
mod layers;
mod live;
mod models;
mod remove;
mod served;
mod set;
mod sheet;
mod upkeep;
mod usage;
mod widgets;

use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant, SystemTime};

use loadmaster_hw::HwSnapshot;
use loadmaster_model::ModelInfo;
use loadmaster_plan::{Runtime, explain};
use loadmaster_state::clock::LocalClock;
use ratatui::Frame;
use ratatui::crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::text::{Line, Span, Text};
use ratatui::widgets::{Clear, Paragraph};

use dialog::{Act, Dialog};
use widgets::{Colors, bold, ctx_label, fg, pal};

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

/// How long quitting waits for a cancelled job to end by itself.
const QUIT_GRACE: Duration = Duration::from_secs(10);

/// The same after a signal, or when the terminal is gone: together with giving the terminal
/// back it is less than a second.
const SIGNAL_GRACE: Duration = Duration::from_millis(300);

/// A signal or a closed terminal ends the program now.
static ENDS: AtomicBool = AtomicBool::new(false);

/// It ends without the UI thread.
static ENDS_NOW: AtomicBool = AtomicBool::new(false);

/// Then the UI thread writes no more to the terminal.
static UI_STAYS: AtomicBool = AtomicBool::new(false);

/// The terminal in the state for a full-screen program. Dropping it gives the terminal back.
struct Screenful(ratatui::DefaultTerminal);

impl Screenful {
    fn open() -> anyhow::Result<Self> {
        use ratatui::crossterm::{execute, terminal};
        // Before the change: a failure half way must be undone too.
        let guard = |e: std::io::Error| {
            let _ = ratatui::try_restore();
            anyhow::Error::from(e).context("this terminal cannot show a full-screen program")
        };
        // `ratatui::init` would give the terminal back when any thread panics. Only a panic
        // of this thread ends the program; one in a job becomes that job's error.
        let ui = std::thread::current().id();
        let before = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if std::thread::current().id() == ui {
                let _ = ratatui::try_restore();
                before(info);
            } else {
                tracing::error!("{info}");
            }
        }));
        terminal::enable_raw_mode().map_err(guard)?;
        execute!(std::io::stdout(), terminal::EnterAlternateScreen).map_err(guard)?;
        let backend = ratatui::backend::CrosstermBackend::new(std::io::stdout());
        Ok(Screenful(ratatui::Terminal::new(backend).map_err(guard)?))
    }
}

impl Drop for Screenful {
    fn drop(&mut self) {
        stay_if_it_ends_now();
        // The terminal can be gone: then there is nothing to tell, and nobody to tell it.
        let _ = ratatui::try_restore();
    }
}

/// End the program on a signal, or when its terminal closes: within a second, whatever the
/// UI thread does. That thread gives the terminal back by itself when it can. It cannot when
/// it waits for a terminal that takes no text, or for a key from one that is gone: crossterm
/// 0.29 then reads for ever, so the message to quit is never seen.
#[cfg(unix)]
fn watch_signals(tx: Sender<Msg>) {
    use tokio::signal::unix::{SignalKind, signal};
    std::thread::spawn(move || {
        let Ok(rt) = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
        else {
            return;
        };
        rt.block_on(async {
            let (Ok(mut int), Ok(mut term), Ok(mut hup)) = (
                signal(SignalKind::interrupt()),
                signal(SignalKind::terminate()),
                signal(SignalKind::hangup()),
            ) else {
                return;
            };
            let closed = async {
                while !terminal_is_gone() {
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
            };
            tokio::select! {
                _ = int.recv() => {}
                _ = term.recv() => {}
                _ = hup.recv() => {}
                _ = closed => {}
            }
        });
        ENDS.store(true, Ordering::SeqCst);
        let _ = tx.send(Msg::Quit);
        if !terminal_is_gone() {
            std::thread::sleep(SIGNAL_GRACE + Duration::from_millis(100));
        }
        end_now();
    });
}

/// The other end of the terminal has closed, so nobody sees the screen.
#[cfg(unix)]
fn terminal_is_gone() -> bool {
    use rustix::event::{PollFd, PollFlags, Timespec, poll};
    let input = std::io::stdin();
    let mut fds = [PollFd::new(&input, PollFlags::IN)];
    let now = Timespec::default();
    poll(&mut fds, Some(&now)).is_ok()
        && fds[0]
            .revents()
            .intersects(PollFlags::HUP | PollFlags::ERR | PollFlags::NVAL)
}

/// Give the terminal back and end, without the UI thread.
#[cfg(unix)]
fn end_now() -> ! {
    ENDS_NOW.store(true, Ordering::SeqCst);
    super::report::end_runs();
    let (tx, done) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        // The UI thread can be in the middle of a long text: each time this makes room for a
        // part of it, until that thread has written all and stays. By the clock and not by
        // rounds: on Linux a round takes several times longer than on macOS.
        let start = Instant::now();
        while start.elapsed() < Duration::from_millis(150) {
            drop_text();
            if UI_STAYS.load(Ordering::SeqCst) {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        let _ = ratatui::crossterm::terminal::disable_raw_mode();
        // Not through `Stdout`: the UI thread may hold its lock. The first screen and the
        // cursor.
        let _ = rustix::io::write(std::io::stdout(), b"\x1b[0m\x1b[?1049l\x1b[?25h");
        std::thread::sleep(Duration::from_millis(50));
        drop_text();
        let _ = tx.send(());
    });
    let _ = done.recv_timeout(Duration::from_millis(300));
    std::process::exit(0);
}

/// Drop the text that the terminal did not take: the system waits for it when the process
/// ends.
#[cfg(unix)]
fn drop_text() {
    let _ = rustix::termios::tcflush(std::io::stdout(), rustix::termios::QueueSelector::OFlush);
}

/// Another thread gives the terminal back and ends the program: this one writes no more.
fn stay_if_it_ends_now() {
    while ENDS_NOW.load(Ordering::SeqCst) {
        UI_STAYS.store(true, Ordering::SeqCst);
        std::thread::park();
    }
}

#[cfg(not(unix))]
fn watch_signals(_tx: Sender<Msg>) {}

/// Read the memory of the machine every few seconds, so the memory view follows what loads
/// and unloads.
fn watch_memory(tx: Sender<Msg>, hw: crate::HwArgs) {
    std::thread::spawn(move || {
        loop {
            std::thread::sleep(Duration::from_secs(3));
            if let Ok(snap) = super::snapshot(&hw)
                && tx.send(Msg::Now(Box::new(snap))).is_err()
            {
                return;
            }
        }
    });
}

pub fn run(path: Vec<PathBuf>, lock: PathBuf, hw: &crate::HwArgs) -> anyhow::Result<ExitCode> {
    if !std::io::stdout().is_terminal() || !std::io::stdin().is_terminal() {
        anyhow::bail!(
            "`loadmaster tui` needs a terminal; for scripts use `loadmaster scan --json` and `loadmaster plan --json`"
        );
    }
    let snap = super::snapshot(hw)?;
    let mut app = App::new(Vec::new(), snap, lock, hw.clone());
    app.path = path;
    app.colors = Colors::of_terminal();
    app.rescan(None);

    // Log lines go to the messages (`m`): on stderr they would break the screen.
    let logs = app.tx.clone();
    crate::ui::redirect_logs(Some(Box::new(move |line| {
        let _ = logs.send(Msg::Log(line));
    })));
    let mut terminal = Screenful::open()?;
    watch_signals(app.tx.clone());
    watch_memory(app.tx.clone(), hw.clone());
    let result = (|| -> anyhow::Result<Option<String>> {
        loop {
            app.tick();
            if let Some(exit) = app.exit.take() {
                return Ok(exit);
            }
            stay_if_it_ends_now();
            let drawn = terminal.0.draw(|f| app.draw(f)).map(|_| ());
            stay_if_it_ends_now();
            drawn?;
            if event::poll(Duration::from_millis(100))?
                && let Event::Key(key) = event::read()?
                && key.kind != KeyEventKind::Release
            {
                app.key(key);
            }
        }
    })();
    drop(terminal);
    crate::ui::redirect_logs(None);
    // After an error of the terminal nobody has told the jobs to stop.
    app.cancel_all();
    app.end_jobs();
    super::report::end_runs();
    if let Some(url) = app.served_stays() {
        let _ = writeln!(
            std::io::stderr(),
            "the server still runs on {url}; `loadmaster down` stops it"
        );
    }
    // Q on a model quits with its launch command on stdout, so `$(lm tui)` works.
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

/// What a scan of the stores found.
struct Scanned {
    models: Vec<Model>,
    /// Files that are not readable models: name and reason.
    unreadable: Vec<String>,
    snap: Option<HwSnapshot>,
    /// Select this model.
    select: Option<String>,
}

fn source_kind(e: &loadmaster_store::Entry) -> &'static str {
    use loadmaster_model::Source;
    match e.source {
        Source::HfCache { .. } => "hf",
        Source::Ollama { .. } => "ollama",
        Source::LmStudio { .. } => "lmstudio",
        Source::Loose => "path",
        Source::HfRemote { .. } => "hub",
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Screen {
    Find,
    Library,
    Serve,
    History,
}

const SCREENS: [(Screen, &str); 4] = [
    (Screen::Find, "Find"),
    (Screen::Library, "Library"),
    (Screen::Serve, "Serve"),
    (Screen::History, "History"),
];

/// Settings that Find and Library plan with.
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
    Scan(Box<Scanned>),
    Job(u64, jobs::JobMsg),
    /// The hardware now, for the memory view.
    Now(Box<HwSnapshot>),
    Status(Result<Vec<serde_json::Value>, String>),
    /// From the reader of the server's events with this number.
    Event(u64, Box<loadmaster_serve::event_log::Logged>),
    /// That reader ended: the server stopped, or why it could not read.
    EventsEnd(u64, Option<String>),
    /// What each loaded model's log says it allocated.
    Logs(std::collections::HashMap<String, super::report::llama_log::LoadLog>),
    Hub(u64, Result<hub::Answer, String>),
    /// A search that goes on has read one more repo: its name, and the models in it.
    HubRepo(u64, String, Option<Box<super::suggest::Repo>>),
    Quants(u64, Result<super::pull::Listing, String>),
    Prepared(u64, Result<Box<super::pull::Download>, String>),
    History(u64, Result<history::Data, String>),
    Benches(Vec<loadmaster_state::bench::Run>),
    Compared(u64, Result<Box<super::compare::Compared>, String>),
    /// The stores of the last scan, with the sizes of the models.
    Disk(Box<usage::Disk>),
    /// The use and the tests of the local models.
    Usage(Result<usage::Data, String>),
    /// An action finished: what to tell the user, and whether it went wrong.
    Done(Result<String, String>),
    /// A log line of this program.
    Log(String),
    /// A signal, or a terminal that closed.
    #[cfg(unix)]
    Quit,
}

struct Overlay {
    title: String,
    text: Text<'static>,
    scroll: usize,
}

struct Toast {
    text: String,
    bad: bool,
    at: Instant,
}

/// A message that was shown, for `m`.
struct Said {
    at: SystemTime,
    text: String,
    bad: bool,
}

/// Messages that are kept.
const MESSAGES: usize = 100;

pub(crate) struct App {
    /// The hardware that every plan uses, until the next scan.
    snap: HwSnapshot,
    /// The hardware now. Only the memory view shows it: a plan does not change by itself.
    now: HwSnapshot,
    hw: crate::HwArgs,
    lock_path: PathBuf,
    /// Extra directories to scan.
    path: Vec<PathBuf>,
    /// The program that `up` starts with.
    program: PathBuf,
    /// The llama-server that a bench runs.
    runtime_bin: String,
    colors: Colors,
    clock: LocalClock,
    settings: Settings,
    screen: Screen,
    /// When the scan that runs now began.
    scanning: Option<Instant>,
    models: models::State,
    set: Option<set::State>,
    compare: Option<compare::State>,
    served: served::State,
    hub: hub::State,
    get: Option<get::State>,
    /// Numbers the requests to background threads, so an old answer is dropped.
    next_id: u64,
    history: history::State,
    upkeep: upkeep::State,
    benches: Vec<loadmaster_state::bench::Run>,
    jobs: Vec<jobs::Job>,
    next_job: u64,
    failed_job: Option<String>,
    dialog: Option<Dialog>,
    overlay: Option<Overlay>,
    toast: Option<Toast>,
    said: Vec<Said>,
    tx: Sender<Msg>,
    rx: Receiver<Msg>,
    /// What to print after the question before quitting.
    leaving: Option<String>,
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
            now: snap.clone(),
            snap,
            hw,
            lock_path,
            path: Vec::new(),
            program: std::env::current_exe().unwrap_or_else(|_| "loadmaster".into()),
            runtime_bin: "llama-server".to_owned(),
            colors: Colors::Rgb,
            clock: LocalClock::new(),
            settings: Settings {
                ctx: 0,
                runtime: None,
                gpu_choices,
                gpu: 0,
            },
            screen: Screen::Library,
            scanning: None,
            models: models::State::new(models),
            set: None,
            compare: None,
            served: served::State::default(),
            hub: hub::State::default(),
            get: None,
            next_id: 0,
            history: history::State::default(),
            upkeep: upkeep::State::default(),
            benches: Vec::new(),
            jobs: Vec::new(),
            next_job: 0,
            failed_job: None,
            dialog: None,
            overlay: None,
            toast: None,
            said: Vec::new(),
            tx,
            rx,
            leaving: None,
            exit: None,
        };
        app.served_reload();
        app.replan();
        app
    }

    /// A number for a request to a background thread.
    fn id(&mut self) -> u64 {
        self.next_id += 1;
        self.next_id
    }

    /// Refuse an action that needs this machine's real hardware, and say so.
    fn refuse_pretend(&mut self, what: &str) -> bool {
        let pretend = self.hw.pretend.is_some();
        if pretend {
            self.warn(format!(
                "{what} needs this machine's real hardware: start the TUI without --pretend"
            ));
        }
        pretend
    }

    /// Read the stores again, on a thread. `select` is the name of a model to go to.
    fn rescan(&mut self, select: Option<String>) {
        self.scanning = Some(Instant::now());
        let (tx, path, hw) = (self.tx.clone(), self.path.clone(), self.hw.clone());
        std::thread::spawn(move || {
            let roots = super::roots(path);
            let scan = loadmaster_store::scan(&roots);
            let mut out = Scanned {
                models: Vec::new(),
                unreadable: scan
                    .issues
                    .iter()
                    .map(|i| format!("{}: {}", i.path.display(), i.problem))
                    .collect(),
                snap: super::snapshot(&hw).ok(),
                select,
            };
            for e in &scan.entries {
                match &e.info {
                    Ok(info) => out.models.push(Model {
                        name: e.name.clone(),
                        source: source_kind(e),
                        info: info.clone(),
                    }),
                    Err(why) => out.unreadable.push(format!("{}: {why}", e.name)),
                }
            }
            let _ = tx.send(Msg::Scan(Box::new(out)));
            // The sizes take longer, and no plan waits for them.
            let disk = usage::Disk::new(roots, scan);
            let _ = tx.send(Msg::Disk(Box::new(disk)));
        });
        self.load_benches();
    }

    fn scanned(&mut self, s: Scanned) {
        self.scanning = None;
        if let Some(snap) = s.snap {
            self.now = snap.clone();
            self.snap = snap;
        }
        self.models_replace(s.models, s.unreadable, s.select);
        self.replan();
    }

    /// Re-plan after a setting changed.
    fn replan(&mut self) {
        self.models_replan();
        self.set_replan();
        self.compare_again();
        self.get_again();
    }

    fn tell(&mut self, text: String, bad: bool) {
        if self.said.len() == MESSAGES {
            self.said.remove(0);
        }
        self.said.push(Said {
            at: SystemTime::now(),
            text: text.clone(),
            bad,
        });
        self.toast = Some(Toast {
            text,
            bad,
            at: Instant::now(),
        });
    }

    fn say(&mut self, text: impl Into<String>) {
        self.tell(text.into(), false);
    }

    fn warn(&mut self, text: impl Into<String>) {
        self.tell(text.into(), true);
    }

    /// Take results from background work, poll the supervisor.
    fn tick(&mut self) {
        while let Ok(msg) = self.rx.try_recv() {
            match msg {
                Msg::Scan(s) => self.scanned(*s),
                Msg::Job(id, m) => self.job_msg(id, m),
                Msg::Now(snap) => self.now = *snap,
                Msg::Status(s) => self.served_status(s),
                Msg::Event(reader, e) => self.served_event(reader, *e),
                Msg::EventsEnd(reader, why) => self.served_events_end(reader, why),
                Msg::Logs(logs) => self.served_logs(logs),
                Msg::Hub(id, r) => self.hub_done(id, r),
                Msg::HubRepo(id, name, repo) => self.hub_repo(id, &name, repo.map(|r| *r)),
                Msg::Quants(id, r) => self.get_listed(id, r),
                Msg::Prepared(id, r) => self.get_prepared(id, r),
                Msg::History(id, r) => self.history_read(id, r),
                Msg::Benches(b) => self.benches = b,
                Msg::Compared(id, r) => self.compare_read(id, r),
                Msg::Disk(d) => self.usage_disk(*d),
                Msg::Usage(r) => self.usage_read(r),
                Msg::Done(Ok(s)) => {
                    self.say(s);
                    self.served_poll_now();
                }
                Msg::Done(Err(e)) => self.warn(e),
                Msg::Log(line) => {
                    let bad = line.contains("ERROR") || line.contains("WARN");
                    let line = widgets::ansi_text(line.trim_end());
                    let text: Vec<String> = line.lines.iter().map(Line::to_string).collect();
                    if self.said.len() == MESSAGES {
                        self.said.remove(0);
                    }
                    self.said.push(Said {
                        at: SystemTime::now(),
                        text: text.join(" "),
                        bad,
                    });
                }
                #[cfg(unix)]
                Msg::Quit => self.leave_now(),
            }
        }
        self.served_tick();
        self.hub_tick();
        self.get_tick();
        self.history_tick();
        self.usage_tick();
        if self
            .toast
            .as_ref()
            .is_some_and(|t| t.at.elapsed() > Duration::from_secs(8))
        {
            self.toast = None;
        }
    }

    /// Quit and print `out`, but ask first when that would break a job.
    fn leave(&mut self, out: Option<String>) {
        self.leaving = out;
        if self.jobs_to_keep() {
            self.dialog = Some(Dialog::confirm(
                "quit while work is running?",
                self.quit_question(),
                Act::Quit,
            ));
        } else {
            self.leave_now();
        }
    }

    fn leave_now(&mut self) {
        self.cancel_all();
        self.exit = Some(self.leaving.take());
    }

    /// Wait for the jobs after the last screen: a bench stops its runtime, a clean-up ends.
    fn end_jobs(&mut self) {
        if !self.jobs_to_keep() {
            return;
        }
        let _ = writeln!(std::io::stderr(), "ending the work in the background…");
        let start = Instant::now();
        let waits = |a: &App| {
            if ENDS.load(Ordering::SeqCst) {
                return start.elapsed() < SIGNAL_GRACE;
            }
            a.jobs_unstoppable() || start.elapsed() < QUIT_GRACE
        };
        while self.jobs_to_keep() && waits(self) {
            std::thread::sleep(Duration::from_millis(50));
            while let Ok(msg) = self.rx.try_recv() {
                if let Msg::Job(id, m) = msg {
                    self.job_msg(id, m);
                }
            }
        }
        if let Some(t) = &self.toast {
            let _ = writeln!(std::io::stderr(), "{}", t.text);
        }
    }

    pub(crate) fn key(&mut self, key: KeyEvent) {
        if key.modifiers.contains(KeyModifiers::CONTROL) {
            if key.code == KeyCode::Char('c') {
                match self.dialog {
                    // A second Ctrl-C is an answer.
                    Some(Dialog::Confirm { act: Act::Quit, .. }) => self.leave_now(),
                    _ => self.leave(None),
                }
            }
            return;
        }
        if self.dialog.is_some() {
            return self.dialog_key(key);
        }
        if let Some(o) = &mut self.overlay {
            match key.code {
                KeyCode::Esc | KeyCode::Char('q') | KeyCode::Enter | KeyCode::Char('e') => {
                    self.overlay = None;
                }
                KeyCode::Down | KeyCode::Char('j') => o.scroll += 1,
                KeyCode::Up | KeyCode::Char('k') => o.scroll = o.scroll.saturating_sub(1),
                KeyCode::PageDown | KeyCode::Char(' ') => o.scroll += 15,
                KeyCode::PageUp => o.scroll = o.scroll.saturating_sub(15),
                KeyCode::Home => o.scroll = 0,
                KeyCode::End => o.scroll = usize::MAX / 2,
                _ => {}
            }
            return;
        }
        // Text entry owns the keyboard, and so does the filter panel.
        if self.models.filtering || self.hub.owns_keys(self.screen) {
            match self.screen {
                Screen::Find => self.hub_key(key),
                _ => self.models_key(key),
            }
            return;
        }
        match key.code {
            KeyCode::Char('q') => self.leave(None),
            KeyCode::Esc => self.back(),
            KeyCode::Tab => self.switch(1),
            KeyCode::BackTab => self.switch(SCREENS.len() - 1),
            KeyCode::Char(c @ '1'..='4') => self.go(SCREENS[c as usize - '1' as usize].0),
            KeyCode::Char('?') => self.help(),
            KeyCode::Char('m') => self.messages(),
            KeyCode::Char('K') => {
                // The search on the screen goes before a job, and one on another screen after.
                let seen = self.screen == Screen::Find && self.get.is_none();
                if !((seen || self.jobs.is_empty()) && self.hub_stop()) {
                    self.ask_cancel();
                }
            }
            KeyCode::Char('R') => {
                if self.scanning.is_none() {
                    self.rescan(None);
                }
                if self.screen == Screen::Find && self.get.is_none() {
                    self.hub_refresh();
                }
            }
            // The settings are only for the screens that plan.
            _ if !self.plans_here() => self.screen_key(key),
            KeyCode::Left | KeyCode::Char('h') => {
                if self.settings.ctx > 0 {
                    self.settings.ctx -= 1;
                    self.replan();
                }
            }
            KeyCode::Right | KeyCode::Char('l') => {
                if self.settings.ctx + 1 < CTXS.len() {
                    self.settings.ctx += 1;
                    self.replan();
                }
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
            _ => self.screen_key(key),
        }
    }

    /// The open screen uses the settings of the plan line.
    fn plans_here(&self) -> bool {
        match self.screen {
            Screen::Find => true,
            Screen::Library => !self.upkeep.open,
            Screen::Serve | Screen::History => false,
        }
    }

    fn screen_key(&mut self, key: KeyEvent) {
        match self.screen {
            Screen::Find if self.get.is_some() => self.get_key(key),
            Screen::Find => self.hub_key(key),
            Screen::Library if self.set.is_some() => self.set_key(key),
            Screen::Library if self.compare.is_some() => self.compare_key(key),
            Screen::Library if self.upkeep.open => self.upkeep_key(key),
            Screen::Library => self.models_key(key),
            Screen::Serve => self.served_key(key),
            Screen::History => self.history_key(key),
        }
    }

    /// `Esc`: close what is open here. It does not quit: `q` does.
    fn back(&mut self) {
        let told = self.toast.take().is_some() | self.failed_job.take().is_some();
        let closed = match self.screen {
            Screen::Library => {
                self.set.take().is_some()
                    || self.compare.take().is_some()
                    || std::mem::take(&mut self.upkeep.open)
                    || self.models.open.take().is_some()
                    || self.models_unfilter()
            }
            Screen::Find => self.get.take().is_some() || self.hub_leave_instead(),
            Screen::History => self.history_close(),
            _ => false,
        };
        if !closed && !told {
            self.say("q quits");
        }
    }

    /// Whether a result that arrives now may open over `screen`. Over another screen, a
    /// question or a text field it would take the user's next key.
    fn may_open_on(&self, screen: Screen) -> bool {
        self.screen == screen
            && self.dialog.is_none()
            && self.overlay.is_none()
            && !self.models.filtering
            && !self.hub.owns_keys(screen)
    }

    fn go(&mut self, screen: Screen) {
        self.screen = screen;
        if screen == Screen::Serve {
            // `lm add` or `lm init` in another terminal may have changed the file.
            self.served_reload();
            self.served_poll_now();
        }
    }

    fn switch(&mut self, by: usize) {
        let i = SCREENS
            .iter()
            .position(|(s, _)| *s == self.screen)
            .unwrap_or(0);
        self.go(SCREENS[(i + by) % SCREENS.len()].0);
    }

    /// `m`: every message of this session, the newest first.
    fn messages(&mut self) {
        let mut lines: Vec<Line> = self
            .said
            .iter()
            .rev()
            .map(|s| {
                let (icon, c) = if s.bad {
                    ("✗ ", pal::BAD)
                } else {
                    ("✓ ", pal::OK)
                };
                Line::from(vec![
                    Span::styled(format!("{}  ", self.clock.hms(s.at)), fg(pal::MUTED)),
                    Span::styled(icon, bold(c)),
                    Span::styled(s.text.clone(), fg(pal::TEXT)),
                ])
            })
            .collect();
        if lines.is_empty() {
            lines.push(Line::from("nothing happened yet"));
        }
        self.failed_job = None;
        self.overlay = Some(Overlay {
            title: "messages".into(),
            text: Text::from(lines),
            scroll: 0,
        });
    }

    /// `?`: the keys of the open screen first, then the ones of every screen.
    fn help(&mut self) {
        let (name, here) = self.screen_help();
        let everywhere: &[(&str, &str)] = &[
            ("1 … 4, Tab", "Find, Library, Serve, History"),
            ("↑ ↓", "select; PgUp and PgDn go faster, or scroll"),
            ("Esc", "back; it never quits"),
            ("R", "read the model folders and the hardware again"),
            ("K", "stop a download, a bench, a test or a search"),
            ("m", "all messages of this session"),
            ("q, Ctrl-C", "quit; it asks first when work is running"),
        ];
        let command_line: &[(&str, &str)] = &[
            ("lm import", "take over a llama-swap configuration"),
            ("lm probe", "check that a model really emits tool calls"),
            ("lm report", "compare a plan with a real load, for an issue"),
        ];
        let mut lines: Vec<Line> = Vec::new();
        for (head, rows) in [
            (name, here),
            ("Every screen", everywhere),
            ("Only on the command line", command_line),
        ] {
            if !lines.is_empty() {
                lines.push(Line::raw(""));
            }
            lines.push(Line::from(Span::styled(head, bold(pal::ACCENT))));
            lines.extend(rows.iter().map(|(k, v)| {
                Line::from(vec![
                    Span::styled(format!("  {k:<12}"), bold(pal::TEXT)),
                    Span::styled(*v, fg(pal::MUTED)),
                ])
            }));
        }
        self.overlay = Some(Overlay {
            title: "keys".into(),
            text: Text::from(lines),
            scroll: 0,
        });
    }

    /// The name of what is open, and each of its keys.
    fn screen_help(&self) -> (&'static str, &'static [(&'static str, &'static str)]) {
        match self.screen {
            Screen::Find if self.get.is_some() => (
                "Find: the quants of one model",
                &[
                    ("Enter", "download the quant (asks first)"),
                    ("c", "copy the command that does the same"),
                    ("/", "another search"),
                    ("← →", "context length to plan with (auto, 4k … 1M)"),
                    ("r", "runtime: auto, llama.cpp, vLLM, exl3"),
                    ("g", "GPU: auto (all NVIDIA), or one by index"),
                ],
            ),
            Screen::Find => (
                "Find",
                &[
                    ("/", "search, or type hf://org/repo or ollama://name"),
                    ("Enter", "the quants of the model; with no list: search"),
                    ("v", "type: all, chat, vision, audio, embed"),
                    (
                        "f",
                        "filters: size, fit, disk, quants, MoE, speed, publisher, order",
                    ),
                    ("0", "clear all filters"),
                    ("s", "best for: balanced, speed, capability"),
                    ("↓", "at the end of the list: read more models"),
                    ("R", "search again; it also reads the hardware again"),
                    ("c", "copy the pull command"),
                    ("C", "copy the `loadmaster plan` command"),
                    ("← →", "context length to plan with (auto, 4k … 1M)"),
                    ("r", "runtime: auto, llama.cpp, vLLM, exl3"),
                    ("g", "GPU: auto (all NVIDIA), or one by index"),
                ],
            ),
            Screen::Library if self.set.is_some() => (
                "Library: a set of marked models",
                &[
                    ("w", "write the set to models.lock as a group"),
                    ("O", "may a model move layers to the CPU"),
                    ("← →", "context length (auto, 4k … 1M)"),
                    ("g", "GPU: auto (all NVIDIA), or one by index"),
                    ("PgUp PgDn", "scroll"),
                ],
            ),
            Screen::Library if self.compare.is_some() => (
                "Library: compare the marked models",
                &[
                    ("↑ ↓", "scroll the table"),
                    ("← →", "context length to compare at (auto, 4k … 1M)"),
                    ("g", "GPU: auto (all NVIDIA), or one by index"),
                    ("Esc", "back to the list"),
                ],
            ),
            Screen::Library if self.upkeep.open => (
                "Library: clean up",
                &[
                    ("n", "are there newer files of the models in models.lock"),
                    ("Enter", "on a changed model: its quants, to download"),
                    ("e", "the details of a changed model"),
                    ("i", "find identical model files, on disk twice"),
                    ("Space, A", "choose one extra copy, or all of them"),
                    (
                        "H",
                        "replace the chosen copies with hard links (asks first)",
                    ),
                    ("D", "delete the chosen copies (asks first)"),
                ],
            ),
            Screen::Library if self.models.open.is_some() => (
                "Library: one model",
                &[
                    ("v", "next view: plan, explain, layers, speed, test"),
                    ("a", "add to models.lock, with this context and split"),
                    ("c", "copy the launch command"),
                    ("b", "bench: measure the real speed (asks first)"),
                    ("t", "test: load, speed, tool calls, output (asks first)"),
                    ("D", "remove the files of the model (asks first)"),
                    ("i", "find lighter and stronger models than this one"),
                    ("Q", "quit and print the launch command"),
                    ("← →", "context length (auto, 4k … 1M)"),
                    ("r", "runtime: auto, llama.cpp, vLLM, exl3"),
                    ("g", "GPU: auto (all NVIDIA), or one by index"),
                    ("+ −", "layers: move one onto the GPU / onto the CPU"),
                    (
                        "[ ]",
                        "layers, MoE: experts of one more back on GPU / on CPU",
                    ),
                    ("> <", "layers: everything on the GPU / on the CPU"),
                    ("0", "layers: back to the planner's split"),
                ],
            ),
            Screen::Library => (
                "Library",
                &[
                    (
                        "Enter",
                        "open the model: plan, explain, layers, speed, test",
                    ),
                    ("a", "add to models.lock at this context"),
                    ("b", "bench: measure the real speed (asks first)"),
                    ("t", "test: load, speed, tool calls, output (asks first)"),
                    ("D", "remove the files of the model (asks first)"),
                    ("i", "find lighter and stronger models than this one"),
                    ("c", "copy the launch command"),
                    ("Q", "quit and print the launch command"),
                    ("e", "the full plan (--explain)"),
                    ("p", "the layer map: where each layer runs"),
                    ("Space", "mark a model, to compare or plan it with others"),
                    ("C", "compare the marked models, with a chart"),
                    ("P", "plan the marked models together"),
                    ("U", "clean up: newer files, identical files"),
                    ("/", "filter by name"),
                    ("s", "sort: fit, name, size, speed"),
                    ("f", "show: all, runnable, on GPU only, unused"),
                    ("← →", "context length (auto, 4k … 1M)"),
                    ("r", "runtime: auto, llama.cpp, vLLM, exl3"),
                    ("g", "GPU: auto (all NVIDIA), or one by index"),
                ],
            ),
            Screen::Serve => (
                "Serve",
                &[
                    ("u", "start the server; it keeps running after you quit"),
                    ("Enter", "load the model now"),
                    ("o", "unload the model (asks when it is answering)"),
                    ("d", "stop the server (asks first); again: at once"),
                    ("v", "the next view: activity, memory, entry, projects"),
                    ("PgUp PgDn", "older and newer activity; End: the newest"),
                    ("L", "the model's log"),
                    ("x x", "remove from models.lock; the file stays on disk"),
                ],
            ),
            Screen::History => (
                "History",
                &[
                    ("← →", "the last 24 hours, 7, 30 or 90 days"),
                    ("Enter", "one model by hour or day, and its loads"),
                    ("v", "next view: requests, tokens, memory, fingerprint"),
                    ("p", "by project: who used which model; again: by model"),
                ],
            ),
        }
    }

    /// The keys of the open screen for the line at the bottom, the important ones first.
    fn screen_keys(&self) -> Vec<(&'static str, &'static str)> {
        let mut keys: Vec<(&str, &str)> = match self.screen {
            _ if self.hub.editing => return vec![("Enter", "search"), ("Esc", "stop typing")],
            Screen::Find if self.hub.panel.is_some() => {
                return vec![
                    ("↑↓", "filter"),
                    ("←→", "change"),
                    ("0", "clear all"),
                    ("Esc", "close"),
                ];
            }
            _ if self.models.filtering => return vec![("Enter", "done"), ("Esc", "clear")],
            Screen::Find if self.get.is_some() => vec![
                ("Enter", "download"),
                ("c", "copy command"),
                ("/", "search"),
                ("Esc", "back"),
            ],
            Screen::Find => {
                let results = self.hub.has_results();
                let mut keys = Vec::new();
                if results {
                    keys.push(("Enter", "quants"));
                } else if self.hub.failed() {
                    keys.push(("Enter", "try again"));
                } else if self.hub.running.is_none() && self.hub.list.is_none() {
                    keys.push(("Enter", "list models"));
                }
                keys.push(("/", "search"));
                if self.hub.running.is_some() {
                    keys.push(("K", "stop"));
                }
                if self.hub.instead.is_none() {
                    keys.push(("v", "type"));
                }
                keys.push(("f", "filters"));
                if self.hub.filtered() {
                    keys.push(("0", "clear"));
                }
                if results {
                    keys.extend([("s", "best for"), ("c", "copy pull"), ("C", "copy plan")]);
                }
                keys
            }
            Screen::Library if self.set.is_some() => self.set_keys(),
            Screen::Library if self.compare.is_some() => {
                vec![("←→", "ctx"), ("↑↓", "scroll"), ("Esc", "back")]
            }
            Screen::Library if self.upkeep.open => self.upkeep_keys(),
            Screen::Library => self.models_keys(),
            Screen::Serve => self.served_keys(),
            Screen::History => self.history_keys(),
        };
        keys.push(("?", "all keys"));
        keys
    }

    pub(crate) fn draw(&mut self, f: &mut Frame) {
        let area = f.area();
        if area.width < 60 || area.height < 16 {
            f.render_widget(
                Paragraph::new(format!(
                    "This terminal is {}x{}. loadmaster needs 60x16, and 80x24 to read well.",
                    area.width, area.height
                ))
                .wrap(ratatui::widgets::Wrap { trim: true }),
                area,
            );
            return;
        }
        let mut strip = self.job_lines(usize::from(area.width));
        // Above the keys, so what to press next always shows.
        strip.extend(self.message_line(usize::from(area.width)));
        let [head, plan, body, work, foot] = Layout::vertical([
            Constraint::Length(1),
            Constraint::Length(u16::from(self.plans_here())),
            Constraint::Min(6),
            Constraint::Length(strip.len() as u16),
            Constraint::Length(1),
        ])
        .areas(area);
        self.draw_header(f, head);
        if self.plans_here() {
            f.render_widget(Paragraph::new(self.plan_line(area.width.into())), plan);
        }
        match self.screen {
            Screen::Find if self.get.is_some() => self.get_draw(f, body),
            Screen::Find => self.hub_draw(f, body),
            Screen::Library if self.set.is_some() => self.set_draw(f, body),
            Screen::Library if self.compare.is_some() => self.compare_draw(f, body),
            Screen::Library if self.upkeep.open => self.upkeep_draw(f, body),
            Screen::Library => self.models_draw(f, body),
            Screen::Serve => self.served_draw(f, body),
            Screen::History => self.history_draw(f, body),
        }
        f.render_widget(Paragraph::new(strip), work);
        let keys = widgets::keys_line(&self.screen_keys(), area.width.into());
        f.render_widget(Paragraph::new(keys), foot);
        if let Some(o) = &mut self.overlay {
            let area = widgets::centered(f.area(), if area.width < 110 { 96 } else { 80 }, 90);
            let lines = widgets::wrap_all(&o.text.lines, widgets::inside(area), 4);
            let room = usize::from(area.height.saturating_sub(2));
            o.scroll = o.scroll.min(lines.len().saturating_sub(room));
            let end = (o.scroll + room).min(lines.len());
            let place = if lines.len() > room {
                format!(
                    " {end} of {} lines · ↑↓ PgDn scroll · Esc close ",
                    lines.len()
                )
            } else {
                " Esc close ".to_owned()
            };
            let shown: Vec<Line> = lines[o.scroll..end].to_vec();
            f.render_widget(Clear, area);
            f.render_widget(
                Paragraph::new(shown).block(
                    widgets::panel(widgets::cut(&o.title, widgets::inside(area)))
                        .title_bottom(Line::from(Span::styled(place, fg(pal::MUTED)))),
                ),
                area,
            );
        }
        self.dialog_draw(f);
        self.colors.apply(f.buffer_mut());
    }

    /// The program, the screens, and what the server does: it goes on while another screen
    /// is open.
    fn draw_header(&self, f: &mut Frame, area: Rect) {
        // The state of the server says more than the name of the program.
        let name = if area.width < 74 {
            " "
        } else {
            " loadmaster  "
        };
        let mut spans = vec![Span::styled(name, bold(pal::ACCENT))];
        for (i, (s, name)) in SCREENS.iter().enumerate() {
            if *s == self.screen {
                spans.push(Span::styled(
                    format!("[{} {name}]", i + 1),
                    bold(ratatui::style::Color::Black).bg(pal::ACCENT),
                ));
            } else {
                spans.push(Span::styled(format!(" {} {name} ", i + 1), fg(pal::MUTED)));
            }
            spans.push(Span::raw(" "));
        }
        let tabs = Line::from(spans);
        let room = usize::from(area.width).saturating_sub(tabs.width() + 1);
        f.render_widget(Paragraph::new(tabs), area);
        let state = self.served_state(room);
        f.render_widget(Paragraph::new(state.right_aligned()), area);
    }

    /// What every plan uses: the hardware on the left, the settings with their keys on the
    /// right.
    fn plan_line(&self, width: usize) -> Line<'static> {
        let s = &self.settings;
        let mut right = Vec::new();
        for (key, what, value) in [
            ("←→", "ctx", s.ctx().map_or("auto".into(), ctx_label)),
            (
                "r",
                "runtime",
                s.runtime
                    .map_or("auto".into(), |i| RUNTIMES[i].name().to_owned()),
            ),
            ("g", "GPU", s.gpu().to_owned()),
        ] {
            right.push(Span::styled(format!(" {key}"), bold(pal::ACCENT)));
            right.push(Span::styled(format!(" {what} "), fg(pal::MUTED)));
            right.push(Span::styled(format!("{value} "), bold(pal::TEXT)));
        }
        let room = width.saturating_sub(right.iter().map(Span::width).sum());
        let (name, facts) = match super::pick_gpus(&self.snap, s.gpu()) {
            Ok((gpu, extra)) => {
                let bytes = gpu.usable_bytes + extra.iter().map(|g| g.usable_bytes).sum::<u64>();
                let name = gpu.name.trim_start_matches("NVIDIA ");
                let name = name.trim_start_matches("GeForce ");
                let name = match extra.len() {
                    0 => name.to_owned(),
                    n => format!("{}x {name}", n + 1),
                };
                (name, format!(" · {} usable", explain::gib1(bytes)))
            }
            Err(_) => ("no GPU found".to_owned(), String::new()),
        };
        // Plans for other hardware must not pass for plans for this machine.
        let (head, name) = match name.strip_suffix(" (pretend)") {
            Some(n) => (" pretend ", n.to_owned()),
            None => (" plan for ", name),
        };
        let used = |facts: &str| head.len() + facts.chars().count() + 1;
        let facts = if used(&facts) + name.chars().count() > room {
            facts.trim_end_matches(" usable").to_owned()
        } else {
            facts
        };
        let facts = if used(&facts) + name.chars().count() > room {
            String::new()
        } else {
            facts
        };
        let left = room.saturating_sub(used(&facts));
        let mut spans = vec![
            Span::styled(head, fg(pal::MUTED)),
            Span::styled(truncate(&name, left), bold(pal::TEXT)),
            Span::styled(facts, fg(pal::MUTED)),
        ];
        let used: usize = spans.iter().map(Span::width).sum();
        spans.push(Span::raw(" ".repeat(room.saturating_sub(used))));
        spans.extend(right);
        Line::from(spans)
    }

    /// The newest message, for some seconds.
    fn message_line(&self, width: usize) -> Option<Line<'static>> {
        let t = self.toast.as_ref()?;
        let (icon, c) = if t.bad {
            (" ✗ ", pal::BAD)
        } else {
            (" ✓ ", pal::OK)
        };
        let more = " · m shows it all";
        let mut text = t.text.replace('\n', " ");
        let mut tail = "";
        if text.chars().count() + 3 > width {
            text = truncate(&text, width.saturating_sub(3 + more.chars().count()));
            tail = more;
        }
        Some(Line::from(vec![
            Span::styled(icon, bold(c)),
            Span::styled(text, fg(pal::TEXT)),
            Span::styled(tail, fg(pal::MUTED)),
        ]))
    }
}

fn truncate(s: &str, w: usize) -> String {
    widgets::cut(s, w)
}

/// A path in at most `w` columns, with the home directory as `~`. The end of a path tells
/// more than its start, so a long one loses that.
fn short_path(path: &Path, w: usize) -> String {
    let p = crate::ui::tilde(&path.display().to_string());
    let n = p.chars().count();
    if n <= w {
        return p;
    }
    let end: String = p.chars().skip(n + 1 - w.max(1)).collect();
    format!("…{end}")
}

#[cfg(all(test, unix))]
mod captures;
#[cfg(all(test, unix))]
mod old_keys;
#[cfg(test)]
mod tests;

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
        press(&mut a, KeyCode::Char('3'));
        let names: Vec<String> = a.served_names();
        a.served_status(Ok(vec![serde_json::json!({
            "name": names[0], "state": "ready", "port": 41001,
            "resident_bytes": 13u64 << 30, "restarts": 0
        })]));
        a.toast = None;
        std::fs::write(dir.join("served.html"), html(&mut a)).unwrap();
        press(&mut a, KeyCode::Char('1'));
        std::fs::write(dir.join("hub.html"), html(&mut a)).unwrap();
    }
}
