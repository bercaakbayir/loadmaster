//! What `up` shows while it runs (ADR 0030): event lines, and on a terminal one live status
//! line under them.
//!
//! One thread owns stderr. Everything else hands it lines over a bounded queue and never
//! waits: when the terminal is slow or stopped (Ctrl-S), the queue fills and lines are
//! dropped and counted, and serving goes on.

pub mod text;

use std::io::{IsTerminal, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, sync_channel};
use std::time::{Duration, SystemTime};

use loadmaster_serve::events::{Activity, Event};
use loadmaster_state::clock::LocalClock;

use crate::ui::{self, Style};

/// Lines that may wait for a slow terminal.
const QUEUE: usize = 1024;
/// How often the live line is brought up to date.
const TICK: Duration = Duration::from_millis(200);
/// How long the end of `up` waits for a terminal that takes no output.
const LAST_WORDS: Duration = Duration::from_secs(1);
/// Go to the first column and clear the line.
const ERASE: &str = "\r\x1b[2K";

enum Msg {
    Event(SystemTime, Box<Event>),
    /// Whole lines, as they are.
    Text(String),
    /// Nothing more comes: look at the stop flag.
    Wake,
}

/// Hands lines to the console. Never blocks.
#[derive(Clone)]
pub struct Reporter {
    tx: SyncSender<Msg>,
    dropped: Arc<AtomicU64>,
}

impl Reporter {
    fn send(&self, m: Msg) {
        if self.tx.try_send(m).is_err() {
            self.dropped.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn event(&self, e: Event) {
        self.send(Msg::Event(SystemTime::now(), Box::new(e)));
    }

    /// Whole lines, each with its newline.
    pub fn text(&self, s: impl Into<String>) {
        self.send(Msg::Text(s.into()));
    }
}

/// How the console looks.
pub struct Look {
    pub quiet: bool,
    /// The address in the live line.
    pub url: String,
    /// The width of the model column.
    pub names: usize,
}

pub struct Console {
    reporter: Reporter,
    stop: Arc<AtomicBool>,
    done: Receiver<()>,
}

/// The width of the terminal on stderr.
#[cfg(unix)]
fn columns() -> usize {
    rustix::termios::tcgetwinsize(std::io::stderr())
        .ok()
        .map(|w| usize::from(w.ws_col))
        .filter(|w| *w > 0)
        .unwrap_or(80)
}

/// Not read on Windows: the width of a new console window.
#[cfg(not(unix))]
fn columns() -> usize {
    80
}

/// Is this process in front? A job in the background (`up &`) shares its terminal with the
/// shell, and a live line would write over the prompt.
#[cfg(unix)]
fn in_front() -> bool {
    match rustix::termios::tcgetpgrp(std::io::stderr()) {
        Ok(front) => front == rustix::process::getpgrp(),
        // Not our controlling terminal, so no shell shares it.
        Err(_) => true,
    }
}

#[cfg(not(unix))]
fn in_front() -> bool {
    true
}

/// May the live line use cursor codes? Only on a terminal that knows them.
fn can_draw(color: bool) -> bool {
    if !std::io::stderr().is_terminal() {
        return false;
    }
    if cfg!(windows) {
        // Turns the escape codes on in the console; `color` says that it knows them.
        let _ = anstream::AutoStream::always_ansi(std::io::stderr());
        return color;
    }
    std::env::var_os("TERM").is_some_and(|t| !t.is_empty() && t != "dumb")
}

/// Put `lines` above the live line. `drawn` is the live line on the screen now, and becomes
/// `live`. `None`: nothing to write.
fn frame(lines: &str, live: Option<String>, drawn: &mut Option<String>) -> Option<String> {
    if lines.is_empty() && *drawn == live {
        return None;
    }
    let mut o = String::new();
    if drawn.is_some() {
        o.push_str(ERASE);
    }
    o.push_str(lines);
    if let Some(l) = &live {
        o.push_str(l);
    }
    *drawn = live;
    Some(o)
}

impl Console {
    /// Start the console thread. `activity` is asked for the live line.
    pub fn start(look: Look, activity: impl Fn() -> Activity + Send + 'static) -> Console {
        let (tx, rx) = sync_channel(QUEUE);
        let (finished, done) = sync_channel(1);
        let reporter = Reporter {
            tx,
            dropped: Arc::default(),
        };
        let stop = Arc::new(AtomicBool::new(false));
        let style = ui::stderr_style();
        let live = !look.quiet && can_draw(style.color);
        {
            let (dropped, stop) = (Arc::clone(&reporter.dropped), Arc::clone(&stop));
            std::thread::spawn(move || {
                let screen = Screen {
                    clock: LocalClock::new(),
                    look,
                    style,
                    live,
                };
                screen.run(&rx, &dropped, &stop, &activity);
                let _ = finished.send(());
            });
        }
        // Log lines (`-v`) go through here too, so they do not land in the live line.
        let logs = reporter.clone();
        ui::redirect_logs(Some(Box::new(move |s| logs.text(s))));
        Console {
            reporter,
            stop,
            done,
        }
    }

    pub fn reporter(&self) -> Reporter {
        self.reporter.clone()
    }

    /// Write what is left and clear the live line. Gives up on a terminal that is stopped.
    pub fn finish(self) {
        self.stop.store(true, Ordering::SeqCst);
        self.reporter.send(Msg::Wake);
        if self.done.recv_timeout(LAST_WORDS).is_ok() {
            ui::redirect_logs(None);
        }
    }
}

struct Screen {
    clock: LocalClock,
    look: Look,
    style: Style,
    live: bool,
}

impl Screen {
    fn lines(&self, m: Msg) -> String {
        match m {
            Msg::Event(_, e) if self.look.quiet && !text::is_problem(&e) => String::new(),
            Msg::Event(at, e) => text::event_line(
                &self.clock.hms(at),
                &e,
                self.look.names,
                self.style,
                &ui::tilde,
            ),
            Msg::Text(s) => s,
            Msg::Wake => String::new(),
        }
    }

    fn run(
        &self,
        rx: &Receiver<Msg>,
        dropped: &AtomicU64,
        stop: &AtomicBool,
        activity: &dyn Fn() -> Activity,
    ) {
        let mut drawn = None;
        loop {
            // Read before the queue: what was sent before the stop is still written.
            let last = stop.load(Ordering::SeqCst);
            let first = match rx.recv_timeout(if last { Duration::ZERO } else { TICK }) {
                Ok(m) => Some(m),
                Err(RecvTimeoutError::Timeout) => None,
                Err(RecvTimeoutError::Disconnected) => return,
            };
            let more = std::iter::from_fn(|| rx.try_recv().ok()).take(QUEUE);
            let mut lines: String = first
                .into_iter()
                .chain(more)
                .map(|m| self.lines(m))
                .collect();
            match dropped.swap(0, Ordering::Relaxed) {
                0 => {}
                n => {
                    lines.push_str(&format!(
                        "warning: {} not shown: the terminal was too slow\n",
                        text::plural(n as usize, "line")
                    ));
                }
            }
            let live = (self.live && !last && in_front()).then(|| {
                let line = text::live_line(&activity(), &self.look.url);
                // One column stays free: a full line would wrap on some terminals.
                self.style
                    .bold(&text::cut(&line, columns().saturating_sub(1)))
            });
            if let Some(out) = frame(&lines, live, &mut drawn) {
                // A closed terminal is no reason to stop serving.
                let mut err = std::io::stderr().lock();
                let _ = err.write_all(out.as_bytes()).and_then(|()| err.flush());
            }
            if last {
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_lines_scroll_above_the_live_line() {
        let mut drawn = None;
        let live = |s: &str| Some(s.to_owned());
        assert_eq!(frame("", live("idle"), &mut drawn).unwrap(), "idle");
        // Nothing changed: nothing is written.
        assert_eq!(frame("", live("idle"), &mut drawn), None);
        assert_eq!(
            frame("event\n", live("loading"), &mut drawn).unwrap(),
            "\r\x1b[2Kevent\nloading"
        );
        // The end: the live line is gone and the cursor is at the start of its line.
        assert_eq!(frame("", None, &mut drawn).unwrap(), "\r\x1b[2K");
        // Without a live line there are only the lines.
        assert_eq!(frame("event\n", None, &mut drawn).unwrap(), "event\n");
    }

    #[test]
    fn a_stopped_terminal_never_blocks_the_sender() {
        // Nobody reads the queue: the lines after it is full are counted and dropped.
        let (tx, _rx) = sync_channel(2);
        let r = Reporter {
            tx,
            dropped: Arc::default(),
        };
        for _ in 0..5 {
            r.text("line\n");
        }
        assert_eq!(r.dropped.load(Ordering::Relaxed), 3);
    }
}
