//! Several models planned to live together on this machine, as `loadmaster plan A B` does,
//! and written to models.lock as a group (ADR 0029).

use loadmaster_lock::Lockfile;
use loadmaster_model::ModelInfo;
use loadmaster_plan::explain::{self, Style};
use loadmaster_plan::set::{Input, SetOutcome, SetRequest, plan_set};
use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent};
use ratatui::layout::Rect;
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;

use super::dialog::Dialog;
use super::jobs::{Kind, Outcome};
use super::widgets::{self, bold, fg, pal};
use super::{App, Screen};
use crate::cmd::plan_set;

const ANSI: Style = Style {
    color: true,
    wrap: false,
};

pub(super) struct State {
    /// The members' names here and their files, in the order of the Models table.
    models: Vec<(String, ModelInfo)>,
    /// A model may move layers to the CPU to make room.
    offload: bool,
    outcome: Result<SetOutcome, String>,
    scroll: usize,
}

impl App {
    /// `P`: plan the marked models together.
    pub(super) fn set_open(&mut self) {
        let models: Vec<(String, ModelInfo)> = self
            .models
            .marked()
            .into_iter()
            .map(|i| {
                let m = &self.models.models[i];
                (m.name.clone(), (*m.info).clone())
            })
            .collect();
        if models.len() < 2 {
            return self
                .warn("mark two or more models with Space, then press P to plan them together");
        }
        self.set = Some(State {
            models,
            offload: false,
            outcome: Err(String::new()),
            scroll: 0,
        });
        self.set_replan();
    }

    pub(super) fn set_replan(&mut self) {
        let Some(s) = &self.set else { return };
        let outcome = self.set_plan(s).map_err(|e| format!("{e:#}"));
        if let Some(s) = &mut self.set {
            s.outcome = outcome;
            s.scroll = 0;
        }
    }

    fn set_plan(&self, s: &State) -> anyhow::Result<SetOutcome> {
        let lock = Lockfile::load(&self.lock_path).ok();
        let members: Vec<(Option<String>, ModelInfo)> =
            s.models.iter().map(|(_, m)| (None, m.clone())).collect();
        let names = plan_set::names(lock.as_ref(), &members);
        let (gpu, extra) = super::super::pick_gpus(&self.snap, self.settings.gpu())?;
        let gpus: Vec<_> = std::iter::once(gpu).chain(extra).collect();
        let inputs: Vec<Input> = names
            .iter()
            .zip(&members)
            .map(|(name, (_, model))| Input { name, model })
            .collect();
        let req = SetRequest {
            ctx: self.settings.ctx(),
            mmproj_offload: true,
            parallel: Default::default(),
            offload: s.offload,
        };
        Ok(plan_set(&inputs, &self.snap, &gpus, &req)?)
    }

    pub(super) fn set_keys(&self) -> Vec<(&'static str, &'static str)> {
        let fits = self
            .set
            .as_ref()
            .is_some_and(|s| matches!(s.outcome, Ok(SetOutcome::Fits { .. })));
        let mut keys = Vec::new();
        if fits {
            keys.push(("w", "save as a group"));
        }
        keys.extend([
            ("←→", "ctx"),
            ("o", "CPU offload"),
            ("↑↓", "scroll"),
            ("Esc", "back"),
            ("?", "keys"),
        ]);
        keys
    }

    pub(super) fn set_key(&mut self, key: KeyEvent) {
        let Some(s) = &mut self.set else { return };
        match key.code {
            KeyCode::Down | KeyCode::Char('j') => s.scroll += 1,
            KeyCode::Up | KeyCode::Char('k') => s.scroll = s.scroll.saturating_sub(1),
            KeyCode::PageDown => s.scroll += 10,
            KeyCode::PageUp => s.scroll = s.scroll.saturating_sub(10),
            KeyCode::Char('o') => {
                s.offload = !s.offload;
                self.set_replan();
            }
            KeyCode::Char('w') => {
                if !matches!(s.outcome, Ok(SetOutcome::Fits { .. })) {
                    return self.warn("the set does not fit, so there is nothing to save");
                }
                if self.refuse_pretend("saving a group") {
                    return;
                }
                self.dialog = Some(Dialog::GroupName {
                    text: String::new(),
                });
            }
            _ => {}
        }
    }

    /// Write the set to models.lock. A new entry is hashed, which reads the whole file, so
    /// this is a job.
    pub(super) fn set_save(&mut self, group: String) {
        let Some(State {
            models,
            outcome: Ok(SetOutcome::Fits { set }),
            ..
        }) = &self.set
        else {
            return;
        };
        let models: Vec<ModelInfo> = models.iter().map(|(_, m)| m.clone()).collect();
        let (set, path) = (set.clone(), self.lock_path.clone());
        self.start_job(Kind::Group, group.clone(), move |cx| {
            cx.say("reads each new model file once, for its hash");
            let lock = path.exists().then(|| Lockfile::load(&path)).transpose()?;
            let changes = plan_set::save_group(&path, lock, &group, &set, &models)?;
            Ok(Outcome::Group(if changes.is_empty() {
                format!("group {group} is up to date")
            } else {
                format!("wrote group {group}: on Served (2), u starts the server with it")
            }))
        });
    }

    pub(super) fn set_draw(&mut self, f: &mut Frame, area: Rect) {
        debug_assert_eq!(self.screen, Screen::Models);
        let Some(s) = &mut self.set else { return };
        let width = usize::from(area.width.saturating_sub(2));
        let text = match &s.outcome {
            Ok(SetOutcome::Fits { set }) => explain::set_summary(set, ANSI),
            Ok(SetOutcome::CannotFit { no_fit }) => explain::set_no_fit(no_fit, false, ANSI),
            Err(e) => e.clone(),
        };
        let mut lines: Vec<Line> = widgets::ansi_text(text.trim_end())
            .lines
            .iter()
            .flat_map(|l| widgets::wrap(l, width, 6))
            .collect();
        if s.outcome.is_err() {
            lines.push(Line::raw(""));
            lines.push(Line::from(Span::styled(
                "Only GGUF models can be planned together, for llama.cpp. Esc goes back.",
                fg(pal::MUTED),
            )));
        }
        let room = usize::from(area.height.saturating_sub(2));
        s.scroll = s.scroll.min(lines.len().saturating_sub(room));
        let more = lines.len().saturating_sub(s.scroll + room);
        let mut block = widgets::panel(format!("a set of {} models", s.models.len())).title_top(
            Line::from(vec![
                Span::styled(" CPU offload ", fg(pal::MUTED)),
                Span::styled(if s.offload { "allowed " } else { "off " }, bold(pal::TEXT)),
            ])
            .right_aligned(),
        );
        if more > 0 {
            block = block.title_bottom(Line::from(Span::styled(
                format!(" {more} more lines · ↓ "),
                fg(pal::MUTED),
            )));
        }
        f.render_widget(
            Paragraph::new(lines)
                .block(block)
                .scroll((s.scroll as u16, 0)),
            area,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{app, app_in, last_said, press, shows, small};
    use super::*;

    fn mark_both(a: &mut App) {
        press(a, KeyCode::Char(' '));
        press(a, KeyCode::Char(' '));
    }

    #[test]
    fn marked_models_are_planned_together() {
        let mut a = app("16GB");
        press(&mut a, KeyCode::Char('P'));
        assert!(last_said(&a).contains("mark two or more models with Space"));
        mark_both(&mut a);
        a.toast = None;
        shows(&mut a, &["2 marked", "✚", "P plans the marked models"]);
        press(&mut a, KeyCode::Right);
        press(&mut a, KeyCode::Char('P'));
        shows(&mut a, &["a set of 2 models", "CPU offload off"]);
        let with = |a: &App| match &a.set.as_ref().unwrap().outcome {
            Ok(SetOutcome::Fits { .. }) => "fits",
            Ok(SetOutcome::CannotFit { .. }) => "no",
            Err(_) => "error",
        };
        assert_eq!(with(&a), "no");
        press(&mut a, KeyCode::Char('w'));
        assert!(last_said(&a).contains("does not fit"));
        // The set changes with the settings.
        press(&mut a, KeyCode::Char('o'));
        assert_eq!(with(&a), "fits");
        a.toast = None;
        shows(&mut a, &["CPU offload allowed", "save as a group"]);
        press(&mut a, KeyCode::Char('w'));
        assert!(last_said(&a).contains("real hardware"));
        // One key goes back, also while a message shows.
        press(&mut a, KeyCode::Esc);
        assert!(a.set.is_none() && small(&mut a).contains("FIT"));
    }

    #[test]
    fn a_set_is_saved_as_a_group() {
        let dir = tempfile::tempdir().unwrap();
        let mut a = app_in("2x rtx 4090", dir.path().join("models.lock"));
        // As on real hardware; nothing here starts a model.
        a.hw.pretend = None;
        press(&mut a, KeyCode::Right);
        mark_both(&mut a);
        press(&mut a, KeyCode::Char('P'));
        press(&mut a, KeyCode::Char('w'));
        // `q` is a letter here.
        super::super::tests::keys(&mut a, "desq");
        press(&mut a, KeyCode::Backspace);
        super::super::tests::keys(&mut a, "k");
        shows(&mut a, &["save the set as a group", "desk"]);
        press(&mut a, KeyCode::Enter);
        super::super::tests::wait(&mut a, "group", |a| a.jobs.is_empty());
        assert!(
            last_said(&a).starts_with("wrote group desk"),
            "{}",
            last_said(&a)
        );
        let lock = Lockfile::load(&dir.path().join("models.lock")).unwrap();
        assert_eq!(lock.groups[0].name, "desk");
        assert_eq!(lock.groups[0].models.len(), 2);
        press(&mut a, KeyCode::Char('2'));
        assert_eq!(a.served_names().len(), 2);
    }
}
