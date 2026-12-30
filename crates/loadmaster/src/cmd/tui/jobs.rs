//! Work that takes longer than a key press: downloads, bench runs, hashing, checks against
//! the network. Each job is a thread that reports back over the app's channel, says what it
//! does, and can be cancelled. The strip above the footer shows every job on every screen.

use std::ops::ControlFlow;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::time::{Duration, Instant};

use ratatui::text::{Line, Span};

use super::dialog::{Act, Dialog};
use super::widgets::{self, bold, fg, pal};
use super::{App, Msg};
use crate::cmd::pull;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Kind {
    Download,
    Bench,
    Group,
    Outdated,
    Duplicates,
    Reclaim,
    Test,
    /// What a removal would delete, and whether it may.
    Look,
    Remove,
}

impl Kind {
    /// The user loses work when this job ends early, so quitting asks first.
    fn worth_keeping(self) -> bool {
        matches!(
            self,
            Kind::Download | Kind::Bench | Kind::Test | Kind::Group | Kind::Reclaim | Kind::Remove
        )
    }

    /// Changing files on disk goes on to its end.
    fn can_cancel(self) -> bool {
        !matches!(self, Kind::Group | Kind::Reclaim | Kind::Remove)
    }

    fn what(self) -> &'static str {
        match self {
            Kind::Download => "download",
            Kind::Bench => "bench",
            Kind::Group => "group",
            Kind::Outdated => "update check",
            Kind::Duplicates => "duplicate search",
            Kind::Reclaim => "clean-up",
            Kind::Test => "test",
            Kind::Look => "file list",
            Kind::Remove => "removal",
        }
    }

    /// What is left after it was stopped.
    fn after_stop(self) -> &'static str {
        match self {
            Kind::Download => {
                "the part on disk stays; download the same quant again and it resumes"
            }
            Kind::Bench | Kind::Test => "the runtime is stopped and nothing is stored",
            _ => "nothing was changed",
        }
    }
}

/// What a finished job hands back.
pub(super) enum Outcome {
    Downloaded {
        name: String,
        scan_name: String,
    },
    Measured(Box<crate::cmd::bench::Report>),
    Group(String),
    Outdated(Vec<crate::cmd::outdated::Row>),
    Duplicates(loadmaster_store::gc::Report),
    Reclaimed(Vec<loadmaster_store::gc::Outcome>),
    Tested(Box<loadmaster_state::tests::Record>),
    Removable(Box<crate::cmd::rm::Ready>),
    /// Why a model is not removed.
    Stays(String),
    Removed(crate::cmd::rm::Removed),
}

pub(super) enum JobMsg {
    Say(String),
    At(u64, u64),
    End(Result<Outcome, String>),
}

/// The file of `hf://org/repo/file`: the strip is one line, and the numbers must fit on it.
fn short(name: &str) -> &str {
    name.rsplit('/').next().unwrap_or(name)
}

pub(super) struct Job {
    id: u64,
    pub(super) kind: Kind,
    title: String,
    /// What it does now.
    doing: String,
    /// Bytes done, and all of them.
    at: Option<(u64, u64)>,
    /// When the first progress came, and the bytes then: the speed counts this run alone.
    base: Option<(Instant, u64)>,
    started: Instant,
    cancel: Arc<AtomicBool>,
}

/// A job's side of the channel.
pub(super) struct Cx {
    id: u64,
    tx: Sender<Msg>,
    cancel: Arc<AtomicBool>,
    sent: Option<Instant>,
}

impl Cx {
    fn send(&self, m: JobMsg) {
        let _ = self.tx.send(Msg::Job(self.id, m));
    }

    pub(super) fn say(&self, text: impl Into<String>) {
        self.send(JobMsg::Say(text.into()));
    }

    /// Progress in bytes. Says whether to go on.
    pub(super) fn at(&mut self, done: u64, total: u64) -> ControlFlow<()> {
        let due = self
            .sent
            .is_none_or(|t| t.elapsed() > Duration::from_millis(100));
        if due || done == total {
            self.sent = Some(Instant::now());
            self.send(JobMsg::At(done, total));
        }
        if self.cancelled() {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    }

    pub(super) fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::SeqCst)
    }
}

/// `0:48`, `12:05`, `1:02:03`.
fn clock(d: Duration) -> String {
    let s = d.as_secs();
    match s {
        0..=3599 => format!("{}:{:02}", s / 60, s % 60),
        _ => format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60),
    }
}

impl Job {
    /// One line: what, how far, how fast.
    fn line(&self) -> Line<'static> {
        let mut spans = vec![
            Span::styled(
                format!(" {} ", widgets::spinner(self.started)),
                bold(pal::ACCENT),
            ),
            Span::styled(self.kind.what(), bold(pal::TEXT)),
            Span::styled(format!(" {}", short(&self.title)), fg(pal::TEXT)),
        ];
        let mut facts = Vec::new();
        if self.cancel.load(Ordering::SeqCst) {
            facts.push("stopping…".to_owned());
        } else {
            if let Some((done, total)) = self.at {
                facts.push(format!(
                    "{:.0}% of {}",
                    done as f64 * 100.0 / total.max(1) as f64,
                    pull::size(total)
                ));
                if let Some((since, from)) = self.base {
                    let secs = since.elapsed().as_secs_f64();
                    let speed = (done - from.min(done)) as f64 / secs.max(0.001);
                    if secs > 0.5 && speed > 0.0 {
                        facts.push(format!("{:.1} MiB/s", speed / f64::from(1u32 << 20)));
                        let left = (total - done.min(total)) as f64 / speed;
                        facts.push(format!(
                            "{} left",
                            clock(Duration::from_secs_f64(left.min(359_999.0)))
                        ));
                    }
                }
            }
            if !self.doing.is_empty() {
                facts.push(self.doing.clone());
            }
            if self.at.is_none() {
                facts.push(clock(self.started.elapsed()));
            }
            if self.kind.can_cancel() {
                facts.push("K stops it".to_owned());
            }
        }
        for f in facts {
            spans.push(Span::styled(format!(" · {f}"), fg(pal::MUTED)));
        }
        Line::from(spans)
    }
}

impl App {
    /// Run `work` on a thread. One job of a kind at a time.
    pub(super) fn start_job(
        &mut self,
        kind: Kind,
        title: impl Into<String>,
        work: impl FnOnce(&mut Cx) -> anyhow::Result<Outcome> + Send + 'static,
    ) -> bool {
        if self.job_runs(kind) {
            self.warn(format!(
                "a {} runs already: wait for it, or stop it with K",
                kind.what()
            ));
            return false;
        }
        self.next_job += 1;
        let id = self.next_job;
        let cancel = Arc::new(AtomicBool::new(false));
        self.jobs.push(Job {
            id,
            kind,
            title: title.into(),
            doing: String::new(),
            at: None,
            base: None,
            started: Instant::now(),
            cancel: Arc::clone(&cancel),
        });
        let mut cx = Cx {
            id,
            tx: self.tx.clone(),
            cancel,
            sent: None,
        };
        std::thread::spawn(move || {
            // A job that panics must still end, or its line would stay for ever.
            let done = catch_unwind(AssertUnwindSafe(|| work(&mut cx)));
            cx.send(JobMsg::End(match done {
                Ok(r) => r.map_err(|e| format!("{e:#}")),
                Err(_) => Err("an internal error; please report it".to_owned()),
            }));
        });
        true
    }

    pub(super) fn job_runs(&self, kind: Kind) -> bool {
        self.jobs.iter().any(|j| j.kind == kind)
    }

    /// A bench or a test runs the model `name`.
    pub(super) fn job_uses(&self, name: &str) -> bool {
        self.jobs
            .iter()
            .any(|j| matches!(j.kind, Kind::Bench | Kind::Test) && j.title == name)
    }

    /// A job that quitting would break.
    pub(super) fn jobs_to_keep(&self) -> bool {
        self.jobs.iter().any(|j| j.kind.worth_keeping())
    }

    /// A job that is changing files and goes on to its end.
    pub(super) fn jobs_unstoppable(&self) -> bool {
        self.jobs.iter().any(|j| !j.kind.can_cancel())
    }

    pub(super) fn job_msg(&mut self, id: u64, m: JobMsg) {
        let Some(i) = self.jobs.iter().position(|j| j.id == id) else {
            return;
        };
        let job = &mut self.jobs[i];
        match m {
            JobMsg::Say(s) => job.doing = s,
            JobMsg::At(done, total) => {
                // The next file: its speed counts from its own start.
                if job.at.is_some_and(|(before, _)| done < before) {
                    job.base = None;
                }
                job.at = Some((done, total));
                job.base.get_or_insert((Instant::now(), done));
            }
            JobMsg::End(r) => {
                let job = self.jobs.remove(i);
                let stopped = job.cancel.load(Ordering::SeqCst);
                match r {
                    Ok(done) => self.job_done(done),
                    Err(_) if stopped => self.say(format!(
                        "{} stopped: {}",
                        job.kind.what(),
                        job.kind.after_stop()
                    )),
                    Err(e) => {
                        self.warn(format!("{} {} failed: {e}", job.kind.what(), job.title));
                        // Not lost with the next message.
                        self.failed_job = Some(format!("{} {}", job.kind.what(), job.title));
                    }
                }
            }
        }
    }

    fn job_done(&mut self, done: Outcome) {
        self.failed_job = None;
        match done {
            Outcome::Downloaded { name, scan_name } => {
                self.say(format!(
                    "downloaded; press 2 for Library to use it: {}",
                    short(&name)
                ));
                self.rescan(Some(scan_name));
                self.get_downloaded();
            }
            Outcome::Measured(r) => self.bench_done(*r),
            Outcome::Group(text) => {
                self.say(text);
                self.served_reload();
                self.models_mark_locked();
            }
            Outcome::Outdated(rows) => self.upkeep_outdated(rows),
            Outcome::Duplicates(r) => self.upkeep_duplicates(r),
            Outcome::Reclaimed(r) => self.upkeep_reclaimed(&r),
            Outcome::Tested(r) => self.test_done(&r),
            Outcome::Removable(r) => self.remove_question(*r),
            Outcome::Stays(why) => self.remove_stays(&why),
            Outcome::Removed(r) => self.remove_done(&r),
        }
    }

    /// `K`: ask which job to stop, or whether to stop the only one.
    pub(super) fn ask_cancel(&mut self) {
        let jobs: Vec<&Job> = self.jobs.iter().filter(|j| j.kind.can_cancel()).collect();
        self.dialog = match jobs.as_slice() {
            [] => {
                let text = if self.jobs.is_empty() {
                    "nothing runs in the background"
                } else {
                    "it changes files now and cannot be stopped half way"
                };
                return self.warn(text);
            }
            [j] => Some(Dialog::confirm(
                format!("stop the {}?", j.kind.what()),
                vec![
                    Line::from(j.title.clone()),
                    Line::from(format!("After that: {}.", j.kind.after_stop())),
                ],
                Act::Cancel(j.id),
            )),
            several => Some(Dialog::pick(
                "stop which one?",
                several
                    .iter()
                    .map(|j| (format!("{} {}", j.kind.what(), j.title), Act::Cancel(j.id)))
                    .collect(),
            )),
        };
    }

    pub(super) fn cancel_job(&mut self, id: u64) {
        if let Some(j) = self.jobs.iter().find(|j| j.id == id) {
            j.cancel.store(true, Ordering::SeqCst);
        }
    }

    pub(super) fn cancel_all(&mut self) {
        for j in self.jobs.iter().filter(|j| j.kind.can_cancel()) {
            j.cancel.store(true, Ordering::SeqCst);
        }
    }

    /// What quitting would do to the jobs, for the question before it.
    pub(super) fn quit_question(&self) -> Vec<Line<'static>> {
        let mut out = Vec::new();
        for j in self.jobs.iter().filter(|j| j.kind.worth_keeping()) {
            out.push(j.line());
            out.push(Line::from(if j.kind.can_cancel() {
                format!("   Quitting stops it: {}.", j.kind.after_stop())
            } else {
                "   Quitting waits until it is done.".to_owned()
            }));
        }
        out
    }

    /// The strip above the footer: a line per job, or the job that failed last.
    pub(super) fn job_lines(&self, width: usize) -> Vec<Line<'static>> {
        let mut out: Vec<Line> = self.jobs.iter().map(Job::line).collect();
        if out.is_empty()
            && let Some(what) = &self.failed_job
        {
            out.push(Line::from(vec![
                Span::styled(" ✗ ", bold(pal::BAD)),
                Span::styled(format!("{what} failed"), bold(pal::TEXT)),
                Span::styled(" · m shows why · Esc hides this", fg(pal::MUTED)),
            ]));
        }
        out.into_iter()
            .map(|l| widgets::cut_line(l, width))
            .collect()
    }
}
