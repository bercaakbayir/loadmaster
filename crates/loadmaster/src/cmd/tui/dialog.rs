//! Questions in front of a screen. Anything that deletes, stops or downloads asks here first
//! and needs a `y`: no such action is on one key press.

use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent};
use ratatui::layout::Rect;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Clear, Paragraph};

use super::App;
use super::widgets::{self, bold, fg, pal};

/// What a yes does.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Act {
    Quit,
    /// Start `up`, with this group.
    Start(Option<String>),
    StopServer,
    StopNow,
    /// Unload a model that is answering.
    Unload(String),
    Download,
    /// Measure the model at this position.
    Bench(usize),
    /// Test the model at this position.
    Test(usize),
    /// Delete the files of the model that was asked for.
    Remove,
    /// Link or delete the copies that are chosen.
    Reclaim(loadmaster_store::gc::Action),
    /// Stop a job.
    Cancel(u64),
}

pub(super) enum Dialog {
    Confirm {
        title: String,
        lines: Vec<Line<'static>>,
        scroll: usize,
        act: Act,
    },
    Pick {
        title: String,
        items: Vec<(String, Act)>,
        at: usize,
    },
    /// The name of a group to save.
    GroupName { text: String },
}

impl Dialog {
    pub(super) fn confirm(title: impl Into<String>, lines: Vec<Line<'static>>, act: Act) -> Self {
        Dialog::Confirm {
            title: title.into(),
            lines,
            scroll: 0,
            act,
        }
    }

    pub(super) fn pick(title: impl Into<String>, items: Vec<(String, Act)>) -> Self {
        Dialog::Pick {
            title: title.into(),
            items,
            at: 0,
        }
    }
}

impl App {
    pub(super) fn dialog_key(&mut self, key: KeyEvent) {
        let Some(mut d) = self.dialog.take() else {
            return;
        };
        match (&mut d, key.code) {
            (Dialog::Confirm { act, .. }, KeyCode::Char('y' | 'Y')) => {
                let act = act.clone();
                return self.act(act);
            }
            (Dialog::Confirm { .. }, KeyCode::Char('n' | 'N' | 'q')) | (_, KeyCode::Esc) => return,
            (Dialog::Confirm { scroll, .. }, KeyCode::Down | KeyCode::Char('j')) => *scroll += 1,
            (Dialog::Confirm { scroll, .. }, KeyCode::Up | KeyCode::Char('k')) => {
                *scroll = scroll.saturating_sub(1);
            }
            (Dialog::Pick { items, at, .. }, code) => match code {
                KeyCode::Down | KeyCode::Char('j') => *at = (*at + 1).min(items.len() - 1),
                KeyCode::Up | KeyCode::Char('k') => *at = at.saturating_sub(1),
                KeyCode::Enter => {
                    let act = items[*at].1.clone();
                    return self.act(act);
                }
                KeyCode::Char('q') => return,
                _ => {}
            },
            (Dialog::GroupName { text }, code) => match code {
                KeyCode::Enter if !text.trim().is_empty() => {
                    let name = text.trim().to_owned();
                    return self.set_save(name);
                }
                KeyCode::Backspace => {
                    text.pop();
                }
                KeyCode::Char(c) => text.push(c),
                _ => {}
            },
            _ => {}
        }
        self.dialog = Some(d);
    }

    fn act(&mut self, act: Act) {
        match act {
            Act::Quit => self.leave_now(),
            Act::Start(group) => self.served_up(group),
            Act::StopServer => self.served_down(),
            Act::StopNow => self.served_stop_now(),
            Act::Unload(name) => self.served_unload(&name),
            Act::Download => self.get_download(),
            Act::Bench(i) => self.bench_start(i),
            Act::Test(i) => self.test_start(i),
            Act::Remove => self.remove_start(),
            Act::Reclaim(a) => self.upkeep_reclaim(a),
            Act::Cancel(id) => self.cancel_job(id),
        }
    }

    pub(super) fn dialog_draw(&mut self, f: &mut Frame) {
        let screen = f.area();
        let width = screen.width.saturating_sub(4).min(92);
        let inner_w = usize::from(width.saturating_sub(4));
        let wrap = |lines: &[Line<'static>]| -> Vec<Line<'static>> {
            lines
                .iter()
                .flat_map(|l| widgets::wrap(l, inner_w, 2))
                .collect()
        };
        let (title, body, keys, top) = match &mut self.dialog {
            None => return,
            Some(Dialog::Confirm {
                title,
                lines,
                scroll,
                ..
            }) => {
                let body = wrap(lines);
                let room = usize::from(screen.height.saturating_sub(8)).max(1);
                *scroll = (*scroll).min(body.len().saturating_sub(room));
                let more = body.len() > room;
                let keys: &[(&str, &str)] = if more {
                    &[("y", "yes"), ("n / Esc", "no"), ("↑↓", "see it all")]
                } else {
                    &[("y", "yes"), ("n / Esc", "no")]
                };
                (title.clone(), body, keys, *scroll)
            }
            Some(Dialog::Pick { title, items, at }) => {
                let body = items
                    .iter()
                    .enumerate()
                    .map(|(i, (text, _))| {
                        let text = widgets::cut(text, inner_w.saturating_sub(1));
                        if i == *at {
                            Line::from(Span::styled(format!("▌{text}"), bold(pal::TEXT)))
                                .style(ratatui::style::Style::default().bg(pal::SEL_BG))
                        } else {
                            Line::from(Span::styled(format!(" {text}"), fg(pal::MUTED)))
                        }
                    })
                    .collect();
                let keys: &[(&str, &str)] = &[("↑↓", "select"), ("Enter", "go"), ("Esc", "back")];
                (title.clone(), body, keys, 0)
            }
            Some(Dialog::GroupName { text }) => (
                "save the set as a group".to_owned(),
                wrap(&[
                    Line::from(vec![
                        Span::styled("name  ", fg(pal::MUTED)),
                        Span::styled(text.clone(), bold(pal::TEXT)),
                        Span::styled("▏", fg(pal::ACCENT)),
                    ]),
                    Line::raw(""),
                    Line::from(Span::styled(
                        format!(
                            "It goes to {}. A name that is there already is replaced.",
                            self.lock_path.display()
                        ),
                        fg(pal::MUTED),
                    )),
                ]),
                &[("Enter", "save"), ("Esc", "back")] as &[_],
                0,
            ),
        };
        let height = (body.len() as u16 + 4).min(screen.height.saturating_sub(2));
        let area = Rect {
            x: (screen.width - width.min(screen.width)) / 2,
            y: (screen.height - height.min(screen.height)) / 2,
            width: width.min(screen.width),
            height: height.min(screen.height),
        };
        let block = widgets::panel(widgets::cut(&title, inner_w))
            .border_style(fg(pal::WARN))
            .title_bottom(widgets::keys_line(keys, inner_w))
            .padding(ratatui::widgets::Padding::uniform(1));
        f.render_widget(Clear, area);
        f.render_widget(
            Paragraph::new(body).block(block).scroll((top as u16, 0)),
            area,
        );
    }
}
