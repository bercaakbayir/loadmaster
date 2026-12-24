//! `t` in the Library: `loadmaster test` in the background, and the sheet of the last test
//! as a view of the model (ADR 0040).

use loadmaster_state::tests::Record;
use ratatui::text::{Line, Span, Text};

use super::dialog::{Act, Dialog};
use super::jobs::{Kind, Outcome};
use super::widgets::{self, ansi_text, fg, pal};
use super::{App, Overlay, Screen};
use crate::cmd::test;

const ANSI: crate::ui::Style = crate::ui::Style {
    color: true,
    wrap: false,
};

impl App {
    pub(super) fn test_ask(&mut self) {
        if self.refuse_pretend("a test") {
            return;
        }
        let Some(i) = self.models.selected() else {
            return;
        };
        let m = &self.models.models[i];
        if m.info.format != loadmaster_model::Format::Gguf {
            return self.warn("test runs llama.cpp, and this is not a GGUF model");
        }
        if self.job_runs(Kind::Bench) {
            return self.warn("a bench runs now, and a test beside it gives wrong numbers");
        }
        let mut lines = vec![
            Line::from(m.name.clone()),
            Line::from(format!(
                "Starts it once with {} and tests load, speed, tool calls and structured \
                 output. This takes some minutes and keeps the GPU busy.",
                self.runtime_bin
            )),
            Line::from("The result goes to the state database, where the test view shows it."),
        ];
        let loaded = self.served_loaded();
        if !loaded.is_empty() {
            lines.push(Line::from(Span::styled(
                format!(
                    "The server has {} loaded. They share the memory and the GPU, so the \
                     test can fail. Unload them first (3, then o).",
                    loaded.join(", ")
                ),
                fg(pal::WARN),
            )));
        }
        self.dialog = Some(Dialog::confirm("test the model?", lines, Act::Test(i)));
    }

    pub(super) fn test_start(&mut self, i: usize) {
        let Some(m) = self.models.models.get(i) else {
            return;
        };
        let (title, info) = (m.name.clone(), m.info.clone());
        let args = test::Args::for_screen(self.runtime_bin.clone(), self.hw.clone());
        self.start_job(Kind::Test, title, move |cx| {
            let cx = &*cx;
            let r = test::measure(&args, &info, &mut |s| cx.say(s), &|| cx.cancelled())?;
            Ok(Outcome::Tested(Box::new(r)))
        });
    }

    pub(super) fn test_done(&mut self, r: &Record) {
        // A test stores its speed as a bench too.
        self.load_benches();
        self.models.usage.again();
        let said = format!("test of {} is done: {}", r.model, r.verdict);
        if !self.may_open_on(Screen::Library) || self.set.is_some() {
            return self.say(format!("{said}; its test view in Library (2) shows it"));
        }
        self.say(said);
        self.overlay = Some(Overlay {
            title: "test".into(),
            text: Text::from(ansi_text(&test::render(r, ANSI)).lines),
            scroll: 0,
        });
    }

    /// The test view of model `i`.
    pub(super) fn sheet_lines(&self, i: usize) -> Vec<Line<'static>> {
        let Some(r) = self.models.usage.test_of(&self.models.models[i]) else {
            return widgets::hint_lines(
                "Not tested on this machine yet.",
                &[
                    "t starts the model once and tests load, speed, tool calls and structured output. It takes some minutes.",
                ],
            );
        };
        let mut lines = vec![Line::raw("")];
        lines.extend(ansi_text(&test::render(r, ANSI)).lines);
        lines.push(Line::raw(""));
        lines.push(Line::from(Span::styled("t tests it again", fg(pal::MUTED))));
        lines
    }
}
