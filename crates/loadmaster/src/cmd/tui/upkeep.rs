//! The clean-up of the Library: `outdated` and `gc`. A copy is linked or deleted only when the user
//! chose it and said yes to its name, under the rules of `gc` (ADR 0024, 0025).

use std::collections::HashSet;
use std::ops::ControlFlow;
use std::path::PathBuf;

use loadmaster_lock::Lockfile;
use loadmaster_store::gc::{self, Action, Report};
use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::text::{Line, Span, Text};
use ratatui::widgets::Paragraph;

use super::dialog::{Act, Dialog};
use super::jobs::{Kind, Outcome};
use super::widgets::{self, bold, fg, hint_lines, pal};
use super::{App, Overlay};
use crate::cmd::gc::size;
use crate::cmd::outdated::{self, Status};
use crate::ui::tilde;

#[derive(Default)]
pub(super) struct State {
    /// The clean-up shows in place of the models.
    pub(super) open: bool,
    /// The last check; `None` before the first.
    updates: Option<Vec<outdated::Row>>,
    copies: Option<Report>,
    /// The extra copies to link or delete.
    chosen: HashSet<PathBuf>,
    /// The selected row: the updates, then every copy.
    at: usize,
}

/// What a row of the screen is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Item {
    Update(usize),
    /// A group and a copy in it.
    Copy(usize, usize),
}

impl State {
    fn items(&self) -> Vec<Item> {
        let updates = self.updates.iter().flatten().enumerate();
        let groups = self.copies.iter().flat_map(|r| &r.duplicates).enumerate();
        updates
            .map(|(i, _)| Item::Update(i))
            .chain(groups.flat_map(|(g, d)| (0..d.copies.len()).map(move |c| Item::Copy(g, c))))
            .collect()
    }

    fn selected(&self) -> Option<Item> {
        self.items().get(self.at).copied()
    }

    /// The groups with their kept copy and only the chosen ones of the others.
    fn chosen_groups(&self) -> Vec<gc::Group> {
        let groups = self.copies.iter().flat_map(|r| &r.duplicates);
        groups
            .filter_map(|g| {
                let mut g = g.clone();
                g.copies.retain(|c| c.keep || self.chosen.contains(&c.path));
                (g.copies.len() > 1).then_some(g)
            })
            .collect()
    }
}

/// The lines of a panel that fit, with the selected one among them.
fn window(lines: Vec<Line<'static>>, at: Option<usize>, room: usize) -> Vec<Line<'static>> {
    let from = at.map_or(0, |i| (i + 2).saturating_sub(room));
    let from = from.min(lines.len().saturating_sub(room));
    lines.into_iter().skip(from).take(room).collect()
}

impl App {
    fn upkeep_check(&mut self) {
        let lock = match Lockfile::load(&self.lock_path) {
            Ok(l) if l.models.is_empty() => {
                return self.warn("models.lock has no model to check");
            }
            Ok(l) => l,
            Err(_) if !self.lock_path.exists() => {
                return self.warn(
                    "no models.lock yet: only its models are checked. Esc goes back, and a adds one",
                );
            }
            Err(e) => return self.warn(e.to_string()),
        };
        self.start_job(Kind::Outdated, "of models.lock", move |cx| {
            let rows = outdated::check_all(&lock, &[], &mut |i, n, name| {
                cx.say(format!("{} of {n}: {name}", i + 1));
                if cx.cancelled() {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            });
            if cx.cancelled() {
                anyhow::bail!("cancelled");
            }
            Ok(Outcome::Outdated(rows))
        });
    }

    fn upkeep_find(&mut self) {
        let path = self.path.clone();
        self.start_job(Kind::Duplicates, "on this disk", move |cx| {
            cx.say("reading the model folders");
            let scan = loadmaster_store::scan(&super::super::roots(path));
            let found = gc::find(&scan, &[], &mut |path, done, bytes| {
                if done == 0 {
                    let name = path.file_name().unwrap_or(path.as_os_str());
                    cx.say(format!("hashing {}", name.to_string_lossy()));
                }
                cx.at(done, bytes)
            });
            match found {
                Some(r) => Ok(Outcome::Duplicates(r)),
                None => anyhow::bail!("cancelled"),
            }
        });
    }

    pub(super) fn upkeep_outdated(&mut self, rows: Vec<outdated::Row>) {
        let changed = rows.iter().filter(|r| r.status.changed()).count();
        let failed = rows.iter().filter(|r| r.status == Status::Error).count();
        let text = match (changed, failed) {
            (0, 0) => "nothing changed upstream".to_owned(),
            (c, 0) => format!("{c} of {} changed upstream", rows.len()),
            (c, f) => format!("{c} changed upstream, {f} could not be checked"),
        };
        if failed > 0 {
            self.warn(text);
        } else {
            self.say(text);
        }
        self.upkeep.updates = Some(rows);
        self.upkeep.at = 0;
    }

    pub(super) fn upkeep_duplicates(&mut self, r: Report) {
        self.say(match r.duplicates.len() {
            0 => "no model file is on disk twice".to_owned(),
            n => format!(
                "{n} files are on disk twice or more: {} wasted",
                size(r.wasted_bytes)
            ),
        });
        for (path, why) in &r.unreadable {
            self.warn(format!("could not read {}: {why}", path.display()));
        }
        self.upkeep.chosen.clear();
        self.upkeep.copies = Some(r);
        self.upkeep.at = self.upkeep.updates.as_ref().map_or(0, Vec::len);
    }

    pub(super) fn upkeep_reclaimed(&mut self, done: &[gc::Outcome]) {
        let freed: u64 = done.iter().map(|o| o.freed_bytes).sum();
        for o in done {
            if let Some(why) = &o.error {
                self.warn(format!("left as it was: {}: {why}", o.path.display()));
            }
        }
        let failed = done.iter().filter(|o| o.error.is_some()).count();
        let text = format!("freed {} in {} files", size(freed), done.len() - failed);
        if failed > 0 {
            self.warn(format!("{text}; {failed} left as they were"));
        } else {
            self.say(text);
        }
        // What is done is no duplicate any more.
        let gone: HashSet<&PathBuf> = done
            .iter()
            .filter(|o| o.error.is_none())
            .map(|o| &o.path)
            .collect();
        if let Some(r) = &mut self.upkeep.copies {
            for g in &mut r.duplicates {
                g.copies.retain(|c| !gone.contains(&c.path));
                g.wasted_bytes = g.size_bytes * (g.copies.len() as u64 - 1);
            }
            r.duplicates.retain(|g| g.copies.len() > 1);
            r.wasted_bytes = r.duplicates.iter().map(|g| g.wasted_bytes).sum();
        }
        self.upkeep.chosen.clear();
        self.upkeep.at = 0;
        self.rescan(None);
    }

    pub(super) fn upkeep_keys(&self) -> Vec<(&'static str, &'static str)> {
        let u = &self.upkeep;
        let mut keys = Vec::new();
        match u.selected() {
            Some(Item::Update(_)) => keys.extend([("Enter", "its quants"), ("e", "details")]),
            Some(Item::Copy(..)) => keys.extend([("Space", "choose"), ("A", "all")]),
            None => {}
        }
        if !u.chosen.is_empty() {
            keys.extend([("H", "hard links"), ("D", "delete")]);
        }
        keys.extend([
            ("n", "newer files"),
            ("i", "identical files"),
            ("Esc", "back"),
        ]);
        keys
    }

    pub(super) fn upkeep_key(&mut self, key: KeyEvent) {
        let u = &mut self.upkeep;
        let items = u.items();
        let last = items.len().saturating_sub(1);
        match key.code {
            code if widgets::steps(code).is_some() => {
                let by = widgets::steps(code).unwrap_or(0);
                u.at = u.at.saturating_add_signed(by).min(last);
            }
            KeyCode::Char('n') => self.upkeep_check(),
            KeyCode::Char('i') => self.upkeep_find(),
            KeyCode::Char(' ') => {
                let (Some(Item::Copy(g, c)), Some(r)) = (u.selected(), &u.copies) else {
                    return self.warn("Space chooses an extra copy; i finds the copies");
                };
                let copy = &r.duplicates[g].copies[c];
                if copy.keep {
                    return self.warn("this copy stays: choose the extra copies below it");
                }
                if !u.chosen.remove(&copy.path) {
                    u.chosen.insert(copy.path.clone());
                }
                u.at = (u.at + 1).min(last);
            }
            KeyCode::Char('A') => {
                let extra: HashSet<PathBuf> = u
                    .copies
                    .iter()
                    .flat_map(|r| &r.duplicates)
                    .flat_map(|g| &g.copies)
                    .filter(|c| !c.keep)
                    .map(|c| c.path.clone())
                    .collect();
                // All of them, or none when all are chosen.
                u.chosen = if u.chosen == extra {
                    HashSet::new()
                } else {
                    extra
                };
            }
            KeyCode::Char('H') => self.upkeep_ask(Action::Link),
            KeyCode::Char('D') => self.upkeep_ask(Action::Delete),
            KeyCode::Enter => match u.selected() {
                Some(Item::Update(i)) => {
                    let row = &u.updates.as_ref().expect("a row is selected")[i];
                    match row.status {
                        Status::FileChanged | Status::TemplateChanged => {
                            if let Some(source) = super::hub::named(&row.source) {
                                self.get_open(source);
                            }
                        }
                        s => {
                            let text = format!("{}: {}", row.name, s.text());
                            self.warn(text);
                        }
                    }
                }
                _ => self.warn("select a changed model, then Enter shows its quants to download"),
            },
            KeyCode::Char('e') => {
                let Some(Item::Update(i)) = u.selected() else {
                    return;
                };
                let row = &u.updates.as_ref().expect("a row is selected")[i];
                let mut lines = vec![
                    Line::from(format!("{} · {}", row.source, row.status.text())),
                    Line::raw(""),
                ];
                lines.extend(row.details().into_iter().map(Line::from));
                self.overlay = Some(Overlay {
                    title: row.name.clone(),
                    text: Text::from(lines),
                    scroll: 0,
                });
            }
            _ => {}
        }
    }

    fn upkeep_ask(&mut self, action: Action) {
        let groups = self.upkeep.chosen_groups();
        if groups.is_empty() {
            return self.warn(if self.upkeep.copies.is_none() {
                "find the identical files first with i"
            } else {
                "choose extra copies first: Space for one, A for all"
            });
        }
        let extra: Vec<(&gc::Copy, u64)> = groups
            .iter()
            .flat_map(|g| g.copies.iter().map(|c| (c, g.size_bytes)))
            .filter(|(c, _)| !c.keep)
            .collect();
        let bytes: u64 = extra.iter().map(|(_, b)| b).sum();
        let mut lines = vec![Line::from(match action {
            Action::Link => format!(
                "Replaces {} with hard links to the copy that stays, and frees {}. \
                 Every store keeps its model.",
                crate::cmd::console::text::plural(extra.len(), "file"),
                size(bytes)
            ),
            Action::Delete => format!(
                "Deletes {} and frees {}. The stores they are in lose the model.",
                crate::cmd::console::text::plural(extra.len(), "file"),
                size(bytes)
            ),
        })];
        let lock = Lockfile::load(&self.lock_path).ok();
        for g in &groups {
            lines.push(Line::raw(""));
            for c in &g.copies {
                let (word, style) = match (c.keep, action) {
                    (true, _) => ("stays ", fg(pal::MUTED)),
                    (false, Action::Link) => ("link  ", bold(pal::WARN)),
                    (false, Action::Delete) => ("delete", bold(pal::BAD)),
                };
                lines.push(Line::from(vec![
                    Span::styled(format!("{word} "), style),
                    Span::styled(
                        format!(
                            "{} · {} · {}",
                            size(g.size_bytes),
                            c.store.name(),
                            tilde(&c.path.display().to_string())
                        ),
                        fg(pal::TEXT),
                    ),
                ]));
                let entry = (!c.keep && action == Action::Delete)
                    .then(|| self.upkeep_entry(lock.as_ref()?, c))
                    .flatten();
                if let Some(name) = entry {
                    lines.push(Line::from(Span::styled(
                        format!("       ! {name} in models.lock uses this file"),
                        bold(pal::BAD),
                    )));
                }
            }
        }
        let title = match action {
            Action::Link => "replace these files with hard links?",
            Action::Delete => "delete these files?",
        };
        self.dialog = Some(Dialog::confirm(title, lines, Act::Reclaim(action)));
    }

    /// The models.lock entry that runs from this copy.
    fn upkeep_entry(&self, lock: &Lockfile, c: &gc::Copy) -> Option<String> {
        let real = |p: &PathBuf| p.canonicalize().ok();
        let uses = |m: &&super::Model| {
            m.info
                .files
                .iter()
                .any(|f| real(f).as_ref() == Some(&c.real))
        };
        self.models.models.iter().filter(uses).find_map(|m| {
            let source = loadmaster_lock::source_string(&m.info.source, &m.info.path);
            let e = lock.models.iter().find(|e| e.source == source)?;
            Some(e.name.clone())
        })
    }

    pub(super) fn upkeep_reclaim(&mut self, action: Action) {
        let groups = self.upkeep.chosen_groups();
        let title = match action {
            Action::Link => "linking",
            Action::Delete => "deleting",
        };
        self.start_job(Kind::Reclaim, title, move |cx| {
            let mut out = Vec::new();
            for g in &groups {
                cx.say(g.copies[0].model.clone());
                out.extend(gc::reclaim(g, action));
            }
            Ok(Outcome::Reclaimed(out))
        });
    }

    pub(super) fn upkeep_draw(&mut self, f: &mut Frame, area: Rect) {
        let u = &self.upkeep;
        let selected = u.selected();
        let width = widgets::inside(area);
        let mark = |here: bool, spans: Vec<Span<'static>>| {
            let mut all = vec![if here {
                Span::styled("▌", fg(pal::ACCENT))
            } else {
                Span::raw(" ")
            }];
            all.extend(spans);
            let line = Line::from(all);
            if here {
                line.style(ratatui::style::Style::default().bg(pal::SEL_BG))
            } else {
                line
            }
        };

        // The models upstream.
        let mut lines = Vec::new();
        let mut at = None;
        match &u.updates {
            None => {
                lines = hint_lines(
                    "Is there a newer file of the models in models.lock?",
                    &["Press n to compare them with their source. It downloads no model."],
                )
            }
            Some(rows) => {
                let w = rows
                    .iter()
                    .map(|r| r.name.chars().count())
                    .max()
                    .unwrap_or(0);
                for (i, r) in rows.iter().enumerate() {
                    let here = selected == Some(Item::Update(i));
                    let (icon, c) = match r.status {
                        Status::Unchanged => ("✓", pal::OK),
                        Status::NotCheckable => ("·", pal::MUTED),
                        Status::FileChanged | Status::TemplateChanged => ("↑", pal::WARN),
                        Status::Gone | Status::Error => ("✗", pal::BAD),
                    };
                    if here {
                        at = Some(lines.len());
                    }
                    let line = mark(
                        here,
                        vec![
                            Span::styled(format!("{icon} {:<16} ", r.status.text()), bold(c)),
                            Span::styled(format!("{:<w$}  ", r.name), bold(pal::TEXT)),
                            Span::styled(r.source.clone(), fg(pal::MUTED)),
                        ],
                    );
                    lines.push(widgets::cut_line(line, width));
                    if here {
                        let details = r.details();
                        let more = details.len().saturating_sub(3);
                        let shown = details.into_iter().take(3).map(|d| format!("     {d}"));
                        lines.extend(shown.map(|d| {
                            let d = widgets::cut(&d, width);
                            Line::from(Span::styled(d, fg(pal::TEXT)))
                        }));
                        let next = match r.status {
                            Status::FileChanged | Status::TemplateChanged => {
                                "Enter: its quants; then `loadmaster plan --update` takes the new file"
                            }
                            _ => "",
                        };
                        let e = if more > 0 {
                            format!("e: {more} more lines")
                        } else {
                            String::new()
                        };
                        let hint: Vec<&str> =
                            [next, &e].into_iter().filter(|s| !s.is_empty()).collect();
                        if !hint.is_empty() {
                            lines.push(Line::from(Span::styled(
                                widgets::cut(&format!("     {}", hint.join(" · ")), width),
                                fg(pal::ACCENT),
                            )));
                        }
                    }
                }
            }
        }
        if u.updates.is_none() {
            lines = widgets::wrap_all(&lines, width, 0);
        }
        let room = area.height.saturating_sub(6).max(3);
        let height = (lines.len() as u16 + 2).clamp(5, (room / 2 + 2).max(5));
        let [top, below] =
            Layout::vertical([Constraint::Length(height), Constraint::Min(5)]).areas(area);
        let lines = window(lines, at, usize::from(top.height.saturating_sub(2)));
        let mut block = widgets::panel("newer files");
        if u.updates.is_some() {
            block = block.title_top(
                Line::from(Span::styled(" n checks again ", fg(pal::MUTED))).right_aligned(),
            );
        }
        f.render_widget(Paragraph::new(lines).block(block), top);

        // The files that are there more than once.
        let mut lines = Vec::new();
        let mut at = None;
        let mut title = "identical files".to_owned();
        match &u.copies {
            None => {
                lines = hint_lines(
                    "Is a model file on disk twice, in two stores?",
                    &[
                        "Press i to find out. It hashes the files of equal size, which takes a while.",
                        "It changes nothing: you choose what to link or delete after that.",
                    ],
                )
            }
            Some(r) if r.duplicates.is_empty() => {
                lines = hint_lines(
                    "No model file is on disk twice.",
                    &["There is nothing to clean up. i searches again."],
                )
            }
            Some(r) => {
                title = format!("identical files · {} wasted", size(r.wasted_bytes));
                for (gi, g) in r.duplicates.iter().enumerate() {
                    let line = Line::from(vec![
                        Span::styled(g.copies[0].model.clone(), bold(pal::TEXT)),
                        Span::styled(
                            format!(
                                " · {} each · {} wasted",
                                size(g.size_bytes),
                                size(g.wasted_bytes)
                            ),
                            fg(pal::MUTED),
                        ),
                    ]);
                    lines.push(widgets::cut_line(line, width));
                    for (ci, c) in g.copies.iter().enumerate() {
                        let here = selected == Some(Item::Copy(gi, ci));
                        if here {
                            at = Some(lines.len());
                        }
                        let (word, style) = match (c.keep, u.chosen.contains(&c.path)) {
                            (true, _) => (" stays ", fg(pal::MUTED)),
                            (_, true) => ("  [x]  ", bold(pal::WARN)),
                            (_, false) => ("  [ ]  ", bold(pal::TEXT)),
                        };
                        let path = super::short_path(&c.path, width.saturating_sub(18));
                        lines.push(mark(
                            here,
                            vec![
                                Span::styled(word, style),
                                Span::styled(format!("{:<8} ", c.store.name()), fg(pal::MUTED)),
                                Span::styled(path, fg(pal::TEXT)),
                            ],
                        ));
                    }
                }
            }
        }
        let mut block = widgets::panel(title);
        if !u.chosen.is_empty() {
            let bytes: u64 = u
                .chosen_groups()
                .iter()
                .map(|g| g.size_bytes * (g.copies.len() as u64 - 1))
                .sum();
            block = block.title_bottom(Line::from(Span::styled(
                format!(
                    " {} chosen, {} · H links · D deletes ",
                    u.chosen.len(),
                    size(bytes)
                ),
                bold(pal::WARN),
            )));
        }
        if at.is_none() {
            lines = widgets::wrap_all(&lines, width, 0);
        }
        let lines = window(lines, at, usize::from(below.height.saturating_sub(2)));
        f.render_widget(Paragraph::new(lines).block(block), below);
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::super::tests::{
        app, app_in, at_home, fake_hub, last_said, press, shows, small, wait, wait_for, workspace,
    };
    use super::*;

    #[test]
    fn an_empty_screen_says_what_each_key_does() {
        let mut a = app("rtx 3090");
        press(&mut a, KeyCode::Char('U'));
        shows(&mut a, &["Press n", "Press i", "It changes nothing"]);
        press(&mut a, KeyCode::Char('D'));
        assert!(a.dialog.is_none() && last_said(&a).contains("first with i"));
        press(&mut a, KeyCode::Char('n'));
        assert!(last_said(&a).contains("no models.lock yet"));
        a.upkeep_duplicates(Report::default());
        shows(&mut a, &["No model file is on disk twice"]);
    }

    /// The same model file in the HF cache and in a loose directory, twice.
    fn copies(home: &Path) -> Vec<PathBuf> {
        let bytes = std::fs::read(workspace().join("fixtures/gguf/qwen3-8b/Qwen3-8B-Q4_K_M.gguf"));
        let bytes = bytes.unwrap();
        let files = [
            home.join("hub/models--fx--q/snapshots/c1/Qwen3-8B-Q4_K_M.gguf"),
            home.join("loose/one.gguf"),
            home.join("loose/two.gguf"),
        ];
        for f in &files {
            std::fs::create_dir_all(f.parent().unwrap()).unwrap();
            std::fs::write(f, &bytes).unwrap();
        }
        files.to_vec()
    }

    #[test]
    fn only_the_chosen_copy_goes_after_a_yes_to_its_name() {
        let test = "upkeep::tests::only_the_chosen_copy_goes_after_a_yes_to_its_name";
        at_home(
            test,
            |_| Vec::new(),
            |home| {
                let files = copies(home);
                let mut a = app("rtx 3090");
                a.path = vec![home.join("loose")];
                press(&mut a, KeyCode::Char('U'));
                press(&mut a, KeyCode::Char('i'));
                wait_for(&mut a, "wasted");
                a.toast = None;
                shows(&mut a, &["stays", "[ ]", "one.gguf", "two.gguf"]);
                // Nothing chosen, nothing asked; the kept copy cannot be chosen.
                press(&mut a, KeyCode::Char('D'));
                assert!(a.dialog.is_none());
                press(&mut a, KeyCode::Char(' '));
                assert!(a.upkeep.chosen.is_empty() && last_said(&a).contains("this copy stays"));

                press(&mut a, KeyCode::Down);
                press(&mut a, KeyCode::Char(' '));
                a.toast = None;
                shows(&mut a, &["[x]", "1 chosen"]);
                press(&mut a, KeyCode::Char('D'));
                shows(
                    &mut a,
                    &["delete these files?", "Deletes 1 file", "one.gguf", "stays"],
                );
                assert!(
                    !small(&mut a)
                        .split("delete these")
                        .nth(1)
                        .unwrap()
                        .contains("delete 1")
                );
                press(&mut a, KeyCode::Char('n'));
                assert!(files.iter().all(|f| f.exists()));
                press(&mut a, KeyCode::Char('D'));
                press(&mut a, KeyCode::Char('y'));
                wait(&mut a, "end", |a| a.jobs.is_empty());
                assert!(last_said(&a).starts_with("freed"), "{}", last_said(&a));
                assert!(files[0].exists() && !files[1].exists() && files[2].exists());

                // The rest as links: all of them with A.
                press(&mut a, KeyCode::Char('A'));
                press(&mut a, KeyCode::Char('H'));
                shows(&mut a, &["hard links?", "two.gguf"]);
                press(&mut a, KeyCode::Char('y'));
                wait(&mut a, "end", |a| a.jobs.is_empty());
                assert!(files[2].exists());
                a.toast = None;
                shows(&mut a, &["No model file is on disk twice"]);
            },
        );
    }

    #[test]
    fn a_newer_file_upstream_leads_to_its_quants() {
        let test = "upkeep::tests::a_newer_file_upstream_leads_to_its_quants";
        let hub = |_: &Path| {
            let mut hub = fake_hub::Hub::default();
            // Other bytes than the ones that the lockfile has.
            let mut new = fake_hub::fixture("qwen3-8b/Qwen3-8B-Q4_K_M.gguf");
            new.extend([0; 64]);
            hub.repos.insert(
                "fx/q".into(),
                fake_hub::Repo {
                    files: vec![("Qwen3-8B-Q4_K_M.gguf".into(), new)],
                    ..Default::default()
                },
            );
            vec![("HF_ENDPOINT", fake_hub::serve(hub).0)]
        };
        at_home(test, hub, |home| {
            copies(home);
            let path = home.join("models.lock");
            let mut a = app_in("rtx 3090", path.clone());
            press(&mut a, KeyCode::Char('a'));
            let mut lock = Lockfile::load(&path).unwrap();
            lock.models[0].source = "hf://fx/q/Qwen3-8B-Q4_K_M.gguf".into();
            lock.models[0].sha256 = Some("0".repeat(64));
            lock.save(&path, true).unwrap();
            press(&mut a, KeyCode::Char('U'));
            press(&mut a, KeyCode::Char('n'));
            wait(&mut a, "check", |a| a.jobs.is_empty());
            assert_eq!(last_said(&a), "1 of 1 changed upstream");
            a.toast = None;
            shows(
                &mut a,
                &["changed", "file: sha256 000000000000", "Enter: its quants"],
            );
            press(&mut a, KeyCode::Char('e'));
            shows(&mut a, &["hf://fx/q/"]);
            press(&mut a, KeyCode::Esc);
            press(&mut a, KeyCode::Enter);
            wait_for(&mut a, "← recommended");
            shows(&mut a, &["hf://fx/q · 1 quants"]);
        });
    }
}
