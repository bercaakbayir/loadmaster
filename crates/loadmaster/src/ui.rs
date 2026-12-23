//! Terminal output. Styled text goes through `anstream`, which drops the styles when
//! stdout is not a colour terminal, under `NO_COLOR` or `CLICOLOR=0`, and with
//! `--color never`; the launch command is wrapped only when stdout is a terminal.

use std::io::{IsTerminal, Write};
use std::sync::RwLock;

pub use loadmaster_plan::explain::Style;

/// The style for stdout.
pub fn style() -> Style {
    Style {
        color: true,
        wrap: std::io::stdout().is_terminal(),
    }
}

/// Print to stdout, keeping styles only where they display.
pub fn print(s: &str) {
    let mut out = anstream::stdout();
    // A closed pipe (`lm plan … | head`) is not an error worth reporting.
    let _ = out.write_all(s.as_bytes());
}

/// The width of the terminal behind `stream`; `None` when it is not a terminal, or on Windows.
#[cfg(unix)]
pub fn columns(stream: impl std::os::fd::AsFd) -> Option<usize> {
    rustix::termios::tcgetwinsize(stream)
        .ok()
        .map(|w| usize::from(w.ws_col))
        .filter(|w| *w > 0)
}

#[cfg(not(unix))]
pub fn columns<T>(_stream: T) -> Option<usize> {
    None
}

/// The style for text that is written straight to stderr. Follows `--color`, `NO_COLOR` and
/// `TERM=dumb`.
pub fn stderr_style() -> Style {
    let choice = anstream::AutoStream::choice(&std::io::stderr());
    Style {
        color: choice != anstream::ColorChoice::Never,
        wrap: false,
    }
}

/// A path with the home directory as `~`.
pub fn tilde(path: &str) -> String {
    let home = std::env::var("HOME").unwrap_or_default();
    match path.strip_prefix(&home) {
        Some(rest) if !home.is_empty() && rest.starts_with('/') => format!("~{rest}"),
        _ => path.to_owned(),
    }
}

type LogSink = Box<dyn Fn(String) + Send + Sync>;

static LOGS: RwLock<Option<LogSink>> = RwLock::new(None);

/// Give the log lines (`-v`) to `sink` instead of stderr; `None` for stderr again.
pub fn redirect_logs(sink: Option<LogSink>) {
    *LOGS.write().unwrap() = sink;
}

/// Where the log lines go. Each `write` is one whole line.
pub struct LogWriter;

impl Write for LogWriter {
    fn write(&mut self, line: &[u8]) -> std::io::Result<usize> {
        match &*LOGS.read().unwrap() {
            Some(sink) => sink(String::from_utf8_lossy(line).into_owned()),
            None => std::io::stderr().write_all(line)?,
        }
        Ok(line.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}
