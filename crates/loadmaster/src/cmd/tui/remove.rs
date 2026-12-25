//! `D` in the Library: remove the files of a model, under the rules of `loadmaster rm`
//! (ADR 0038). The question has each file with its size.

use ratatui::text::{Line, Span};

use super::dialog::{Act, Dialog};
use super::jobs::{Kind, Outcome};
use super::widgets::{ansi_text, fg, pal};
use super::{App, Screen};
use crate::cmd::gc::size;
use crate::cmd::rm;

const ANSI: crate::ui::Style = crate::ui::Style {
    color: true,
    wrap: false,
};

impl App {
    /// Look at the disk, the lockfile and the server first: a model that must stay gets no
    /// question.
    pub(super) fn remove_ask(&mut self) {
        let Some(i) = self.models.selected() else {
            return;
        };
        let m = &self.models.models[i];
        let (name, path) = (m.name.clone(), m.info.path.clone());
        if self.job_uses(&name) {
            return self.warn(format!("{name} runs in the background now: K stops that"));
        }
        let (dirs, lock) = (self.path.clone(), self.lock_path.clone());
        self.start_job(Kind::Look, name.clone(), move |cx| {
            cx.say("reading the model folders");
            Ok(match rm::Ready::new(name, path, dirs, lock) {
                Ok(r) => Outcome::Removable(Box::new(r)),
                // This is an answer, not a failure of the work.
                Err(e) => Outcome::Stays(format!("{e:#}")),
            })
        });
    }

    pub(super) fn remove_stays(&mut self, why: &str) {
        self.warn(why.replace(
            "; --force removes it anyway",
            "; take it out there first: 3, then x twice",
        ));
    }

    pub(super) fn remove_question(&mut self, r: rm::Ready) {
        if !self.may_open_on(Screen::Library) {
            return self.say(format!(
                "{} can be removed: press D on it in Library (2)",
                r.name()
            ));
        }
        let mut lines = ansi_text(&r.text(ANSI)).lines;
        lines.push(Line::from(Span::styled(
            "There is no undo. To have the model again, download it again.",
            fg(pal::WARN),
        )));
        self.dialog = Some(Dialog::confirm("remove these files?", lines, Act::Remove));
        self.models.removing = Some(r);
    }

    pub(super) fn remove_start(&mut self) {
        let Some(r) = self.models.removing.take() else {
            return;
        };
        self.start_job(Kind::Remove, r.name().to_owned(), move |_| {
            Ok(Outcome::Removed(r.apply()?))
        });
    }

    pub(super) fn remove_done(&mut self, r: &rm::Removed) {
        let freed = format!("freed {}", size(r.freed_bytes));
        match r.failed.as_slice() {
            [] => self.say(format!("removed {}: {freed}", r.name)),
            some => self.warn(format!(
                "{freed}, but some files of {} stay: {}",
                r.name,
                some.join("; ")
            )),
        }
        // Another model would open in its place.
        self.models.open = None;
        self.rescan(None);
    }
}
