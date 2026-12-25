//! The signals that stop the server (ADR 0031).

use crate::events::StopReason;

/// Listens from [`Signals::install`] on, so no signal is lost between two waits.
#[cfg(unix)]
pub(crate) struct Signals {
    interrupt: tokio::signal::unix::Signal,
    terminate: tokio::signal::unix::Signal,
    quit: tokio::signal::unix::Signal,
    /// `None` under `nohup`: a closed terminal must not stop the server.
    hangup: Option<tokio::signal::unix::Signal>,
}

#[cfg(unix)]
impl Signals {
    pub(crate) fn install() -> std::io::Result<Self> {
        use tokio::signal::unix::{SignalKind, signal};
        // First: a handler hides what the parent process set.
        let ignored = hangup_ignored();
        Ok(Signals {
            interrupt: signal(SignalKind::interrupt())?,
            terminate: signal(SignalKind::terminate())?,
            quit: signal(SignalKind::quit())?,
            hangup: match ignored {
                true => None,
                false => Some(signal(SignalKind::hangup())?),
            },
        })
    }

    /// The next signal.
    pub(crate) async fn next(&mut self) -> StopReason {
        let hangup = async {
            match &mut self.hangup {
                Some(s) => s.recv().await,
                None => std::future::pending().await,
            }
        };
        tokio::select! {
            _ = self.interrupt.recv() => StopReason::Interrupt,
            _ = self.terminate.recv() => StopReason::Terminate,
            _ = self.quit.recv() => StopReason::Quit,
            _ = hangup => StopReason::Hangup,
        }
    }
}

/// Did the parent process tell us to ignore SIGHUP, as `nohup` does? The setting is only
/// readable with `unsafe` code, but a child inherits it: a shell that sends itself SIGHUP
/// lives on only when the signal is ignored.
#[cfg(unix)]
fn hangup_ignored() -> bool {
    use std::process::{Command, Stdio};
    Command::new("sh")
        .args(["-c", "kill -HUP $$"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

#[cfg(windows)]
pub(crate) struct Signals {
    interrupt: tokio::signal::windows::CtrlC,
}

#[cfg(windows)]
impl Signals {
    pub(crate) fn install() -> std::io::Result<Self> {
        Ok(Signals {
            interrupt: tokio::signal::windows::ctrl_c()?,
        })
    }

    /// The next Ctrl-C.
    pub(crate) async fn next(&mut self) -> StopReason {
        self.interrupt.recv().await;
        StopReason::Interrupt
    }
}

impl Signals {
    /// The next signal that means "stop at once" while the server is stopping already. A
    /// hangup does not: a terminal that closes can send it twice.
    pub(crate) async fn again(&mut self) -> StopReason {
        loop {
            let why = self.next().await;
            if why != StopReason::Hangup {
                return why;
            }
        }
    }
}
