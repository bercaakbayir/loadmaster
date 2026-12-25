//! The quant list of one model on the Hub or in the Ollama registry, as `pull --list` shows
//! it, and the download of one of them (ADR 0022, 0023).

use std::time::{Duration, Instant};

use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent};
use ratatui::layout::{Constraint, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Paragraph, TableState};

use super::dialog::{Act, Dialog};
use super::jobs::{Kind, Outcome};
use super::widgets::{self, Col, bold, fg, hint_lines, pal};
use super::{App, Msg, Screen};
use crate::cmd::disk_fit::Disk;
use crate::cmd::pull::{self, Download, Listing};
use crate::ui;

/// Before a list is made again after a setting changed: a held key asks the network once.
const SETTLE: Duration = Duration::from_millis(500);

pub(super) struct State {
    /// `hf://org/repo` or `ollama://name`.
    model: String,
    /// The request whose answer is waited for, and since when.
    asked: Option<(u64, Instant)>,
    /// Ask again once this long ago passes [`SETTLE`].
    again: Option<Instant>,
    list: Option<Listing>,
    error: Option<String>,
    table: TableState,
    /// The quant whose headers are read before the question, and since when.
    preparing: Option<(u64, String, Instant)>,
    /// What the question on the screen is about.
    ready: Option<Box<Download>>,
}

impl App {
    /// Open the quant list of `model` on the Find screen.
    pub(super) fn get_open(&mut self, model: String) {
        self.screen = Screen::Find;
        self.get = Some(State {
            model,
            asked: None,
            again: None,
            list: None,
            error: None,
            table: TableState::default(),
            preparing: None,
            ready: None,
        });
        self.get_ask();
    }

    fn get_args(&self, model: &str) -> pull::Args {
        pull::Args::for_screen(
            model.to_owned(),
            self.settings.gpu().to_owned(),
            self.settings.ctx(),
            self.hw.clone(),
        )
    }

    fn get_ask(&mut self) {
        let id = self.id();
        let Some(model) = self.get.as_ref().map(|g| g.model.clone()) else {
            return;
        };
        let args = self.get_args(&model);
        if let Some(g) = &mut self.get {
            g.asked = Some((id, Instant::now()));
            g.again = None;
        }
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let r = pull::listing(&args).map_err(|e| format!("{e:#}"));
            let _ = tx.send(Msg::Quants(id, r));
        });
    }

    /// A setting changed: the fit of each quant is another one.
    pub(super) fn get_again(&mut self) {
        if let Some(g) = &mut self.get {
            g.again = Some(Instant::now());
        }
    }

    pub(super) fn get_tick(&mut self) {
        if self
            .get
            .as_ref()
            .and_then(|g| g.again)
            .is_some_and(|t| t.elapsed() > SETTLE)
        {
            self.get_ask();
        }
    }

    pub(super) fn get_listed(&mut self, id: u64, r: Result<Listing, String>) {
        let Some(g) = &mut self.get else { return };
        if g.asked.map(|(i, _)| i) != Some(id) {
            return;
        }
        g.asked = None;
        match r {
            Ok(l) => {
                // The recommended one, unless a row was chosen already.
                let first = l.rows.iter().position(|r| r.recommended).unwrap_or(0);
                let row = g.table.selected().filter(|i| *i < l.rows.len());
                g.table
                    .select((!l.rows.is_empty()).then_some(row.unwrap_or(first)));
                g.list = Some(l);
                g.error = None;
            }
            Err(e) => {
                g.list = None;
                g.error = Some(e);
            }
        }
    }

    pub(super) fn get_key(&mut self, key: KeyEvent) {
        let Some(g) = &mut self.get else { return };
        if let Some(by) = widgets::steps(key.code) {
            let n = g.list.as_ref().map_or(0, |l| l.rows.len());
            return widgets::step(&mut g.table, n, by);
        }
        match key.code {
            KeyCode::Enter if g.error.is_some() && g.asked.is_none() => self.get_ask(),
            KeyCode::Enter => self.get_prepare(),
            KeyCode::Char('/') => {
                self.get = None;
                self.hub.editing = true;
            }
            KeyCode::Char('c') => {
                let Some(row) = g
                    .table
                    .selected()
                    .and_then(|i| g.list.as_ref()?.rows.get(i))
                else {
                    return;
                };
                let cmd = match g.model.starts_with("ollama://") {
                    true => format!("loadmaster pull ollama://{}:{}", row.repo, row.file),
                    false => format!("loadmaster pull hf://{}/{}", row.repo, row.file),
                };
                let how = widgets::copy(&cmd);
                self.say(format!("`{cmd}` {how}"));
            }
            _ => {}
        }
    }

    /// Read what a download of the selected quant needs (headers, sizes), then ask.
    fn get_prepare(&mut self) {
        let id = self.id();
        let Some(g) = &mut self.get else { return };
        if g.preparing.is_some() {
            return;
        }
        let Some((i, row)) = g
            .table
            .selected()
            .and_then(|i| Some((i, g.list.as_ref()?.rows.get(i)?.clone())))
        else {
            return;
        };
        let name = g
            .list
            .as_ref()
            .map_or(String::new(), |l| l.names[i].clone());
        g.preparing = Some((id, name, Instant::now()));
        let model = g.model.clone();
        let args = self.get_args(&model);
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let r = Download::open(&args, &row)
                .map(Box::new)
                .map_err(|e| format!("{e:#}"));
            let _ = tx.send(Msg::Prepared(id, r));
        });
    }

    pub(super) fn get_prepared(&mut self, id: u64, r: Result<Box<Download>, String>) {
        let may_ask = self.may_open_on(Screen::Find);
        let Some(g) = &mut self.get else { return };
        if g.preparing.as_ref().map(|p| p.0) != Some(id) {
            return;
        }
        g.preparing = None;
        let d = match r {
            Ok(d) => d,
            Err(e) => return self.warn(e),
        };
        if !may_ask {
            let ready = format!(
                "{} can be downloaded: press Enter on it in Find (1)",
                d.name
            );
            return self.say(ready);
        }
        let (total, have) = (d.total_bytes(), d.have_bytes());
        let row = g
            .table
            .selected()
            .and_then(|i| g.list.as_ref()?.rows.get(i));
        if have >= total && row.is_some_and(|r| r.on_disk) {
            return self.say(format!(
                "{} is on disk already: press 2 for Library",
                d.name
            ));
        }
        let fact = |k: &str, v: String| {
            Line::from(vec![
                Span::styled(format!("{k:<9}"), fg(pal::MUTED)),
                Span::styled(v, bold(pal::TEXT)),
            ])
        };
        let mut lines = vec![
            fact("model", d.name.clone()),
            fact("to", ui::tilde(&d.dest.display().to_string())),
            fact(
                "download",
                match have {
                    0 => pull::size(total),
                    _ => format!(
                        "{} · {} of {} is on disk, so it resumes",
                        pull::size(total - have.min(total)),
                        pull::size(have),
                        pull::size(total)
                    ),
                },
            ),
        ];
        let left = total - have.min(total);
        let free = Disk::at(d.dest.clone()).free;
        let full = free.is_some_and(|f| f < left);
        match free {
            Some(free) if free < left => lines.push(Line::from(Span::styled(
                format!(
                    "! The disk has {} free: that is not enough.",
                    pull::size(free)
                ),
                bold(pal::BAD),
            ))),
            Some(free) => lines.push(fact(
                "disk",
                format!(
                    "{} free, {} after it",
                    pull::size(free),
                    pull::size(free - left)
                ),
            )),
            None => {}
        }
        for w in &d.warnings {
            lines.push(Line::from(Span::styled(format!("! {w}"), fg(pal::WARN))));
        }
        if d.files.len() > 1 {
            lines.push(Line::raw(""));
            for (name, size) in &d.files {
                lines.push(Line::from(format!("{:>10}  {name}", pull::size(*size))));
            }
        }
        let title = match (d.fit == "no", full) {
            (true, true) => "download it? It does not fit this machine, nor its disk",
            (true, false) => "download it? It does not fit this machine",
            (false, true) => "download it? It does not fit on the disk",
            (false, false) => "download it?",
        };
        g.ready = Some(d);
        self.dialog = Some(Dialog::confirm(title, lines, Act::Download));
    }

    pub(super) fn get_download(&mut self) {
        let Some(d) = self.get.as_mut().and_then(|g| g.ready.take()) else {
            return;
        };
        self.start_job(Kind::Download, d.name.clone(), move |cx| {
            let total = d.total_bytes();
            let mut done = vec![0u64; d.files.len()];
            let mut at = usize::MAX;
            cx.say("connecting");
            let r = d.fetch(&mut |i, bytes| {
                if at != i {
                    at = i;
                    cx.say(match d.files.len() {
                        1 => String::new(),
                        n => format!("file {} of {n}", i + 1),
                    });
                }
                done[i] = bytes;
                cx.at(done.iter().sum(), total)
            });
            match r {
                Ok(()) => Ok(Outcome::Downloaded {
                    name: d.name.clone(),
                    scan_name: d.scan_name.clone(),
                }),
                Err(e) => Err(e.into()),
            }
        });
    }

    /// A download ended: the list marks what is on disk.
    pub(super) fn get_downloaded(&mut self) {
        if self.get.is_some() {
            self.get_ask();
        }
    }

    pub(super) fn get_draw(&mut self, f: &mut Frame, area: Rect) {
        let Some(g) = &mut self.get else { return };
        let width = widgets::inside(area);
        let title = match &g.list {
            Some(l) => format!("{} · {}", g.model, l.count),
            None => g.model.clone(),
        };
        let mut block = widgets::panel(widgets::cut(&title, width));
        let mut notes: Vec<Line> = Vec::new();
        if let Some((_, name, t)) = &g.preparing {
            notes.push(Line::from(vec![
                Span::styled(format!("{} ", widgets::spinner(*t)), bold(pal::ACCENT)),
                Span::styled(
                    format!("reading the sizes and the header of {name}…"),
                    fg(pal::TEXT),
                ),
            ]));
        } else if let (Some((_, t)), Some(_)) = (g.asked, &g.list) {
            notes.push(Line::from(vec![
                Span::styled(format!("{} ", widgets::spinner(t)), bold(pal::ACCENT)),
                Span::styled("planning again with the new settings…", fg(pal::TEXT)),
            ]));
        }
        let Some(l) = &g.list else {
            let lines = match (&g.error, g.asked) {
                (_, Some((_, t))) => {
                    let head = format!(
                        "{} reading the list of quants · {:.0} s",
                        widgets::spinner(t),
                        t.elapsed().as_secs_f64()
                    );
                    hint_lines(
                        &head,
                        &["Each is planned from its header (some MB). Nothing is downloaded yet."],
                    )
                }
                (Some(e), None) => {
                    let mut lines = hint_lines("The list cannot be made.", &[e]);
                    lines.push(Line::from(Span::styled(
                        "Enter tries again · / types another name · Esc goes back",
                        fg(pal::MUTED),
                    )));
                    lines
                }
                (None, None) => Vec::new(),
            };
            let lines = widgets::wrap_all(&lines, width, 0);
            f.render_widget(Paragraph::new(lines).block(block), area);
            return;
        };

        if let Some(base) = &l.estimated_from {
            notes.push(Line::from(Span::styled(
                format!("~ planned from the {base} header, scaled to that file's size"),
                fg(pal::MUTED),
            )));
        }
        for w in &l.warnings {
            notes.push(Line::from(Span::styled(format!("! {w}"), fg(pal::WARN))));
        }
        for (repo, why) in &l.skipped {
            notes.push(Line::from(Span::styled(
                format!("! skipped {repo}: {why}"),
                fg(pal::WARN),
            )));
        }
        if let Some(free) = l.rows.iter().find_map(|r| r.disk.free) {
            notes.push(Line::from(Span::styled(
                format!("disk: {} free", pull::size(free)),
                fg(pal::MUTED),
            )));
        }
        // Why the selected quant has its score.
        let selected = g.table.selected().and_then(|i| l.rows.get(i));
        if let Some(score) = selected.and_then(|r| r.score.as_ref()) {
            notes.splice(0..0, super::charts::score_lines(score, width));
        }
        let mut notes: Vec<Line> = notes
            .iter()
            .flat_map(|l| widgets::wrap(l, width, 2))
            .collect();
        notes.truncate(usize::from(area.height / 3));
        block = block.title_bottom(Line::from(Span::styled(
            format!(" {} ", widgets::cut(&l.hw, width)),
            fg(pal::MUTED),
        )));
        let inner = block.inner(area);
        f.render_widget(block, area);
        let [body, foot] = ratatui::layout::Layout::vertical([
            Constraint::Min(3),
            Constraint::Length(notes.len() as u16),
        ])
        .areas(inner);
        f.render_widget(Paragraph::new(notes), foot);

        let max =
            |it: &mut dyn Iterator<Item = usize>, least: usize| it.max().unwrap_or(0).max(least);
        let fit_w = max(&mut l.rows.iter().map(|r| r.fit_text().chars().count()), 3);
        let speed_w = max(
            &mut l.rows.iter().map(|r| r.speed_text().chars().count()),
            5,
        );
        let mark_w = if area.width < 100 { 13 } else { 22 };
        let rows = l
            .rows
            .iter()
            .zip(&l.names)
            .map(|(r, name)| {
                let c = match r.fit {
                    "gpu" => pal::OK,
                    "offload" => pal::WARN,
                    _ => pal::BAD,
                };
                let mark = match (r.recommended, r.on_disk) {
                    // Room for one of the two: what is here needs no download.
                    (true, true) if mark_w < 22 => "on disk",
                    (true, true) => "← recommended, on disk",
                    (true, false) => "← recommended",
                    (false, true) => "on disk",
                    (false, false) => "",
                };
                let name = if r.tags.len() > 1 {
                    format!("{name} (+{} tags)", r.tags.len() - 1)
                } else {
                    name.clone()
                };
                vec![
                    Line::from(Span::styled(name, bold(pal::TEXT))),
                    Line::from(Span::styled(
                        r.score.as_ref().map_or("-".into(), |s| s.total.to_string()),
                        bold(pal::ACCENT),
                    )),
                    Line::from(pull::size(r.size_bytes)),
                    Line::from(Span::styled(r.fit_text(), fg(c))),
                    Line::from(Span::styled(r.speed_text(), fg(pal::OK))),
                    Line::from(Span::styled(mark, bold(pal::ACCENT))),
                ]
            })
            .collect();
        // A long reason why a quant does not fit leaves room for its name.
        let fit_w = fit_w.min(width.saturating_sub(12 + 5 + 9 + speed_w + mark_w + 6));
        let cols = [
            Col::rest(l.column, 12),
            Col::right("SCORE", 5),
            Col::right("SIZE", 9),
            Col::left("FIT", fit_w as u16),
            Col::right("TOK/S", speed_w as u16),
            Col::left("", mark_w as u16),
        ];
        let block = ratatui::widgets::Block::default();
        widgets::table(f, body, block, &cols, rows, &mut g.table);
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::fake_hub::{self, Hub, Repo, fixture};
    use super::super::tests::{
        app, at_home, fake_registry, keys, last_said, press, shows, small, wait, wait_for,
    };
    use super::*;

    /// The app of these tests: no model on disk yet, and a real lookup of the stores.
    fn empty_app() -> App {
        let mut a = app("rtx 3090");
        a.models_replace(Vec::new(), Vec::new(), None);
        a
    }

    fn open(a: &mut App, name: &str) {
        press(a, KeyCode::Char('1'));
        press(a, KeyCode::Char('/'));
        keys(a, name);
        press(a, KeyCode::Enter);
    }

    #[test]
    fn a_quant_is_downloaded_after_a_yes_and_resumes_after_a_break() {
        let test = "get::tests::a_quant_is_downloaded_after_a_yes_and_resumes_after_a_break";
        let hub = |_: &std::path::Path| {
            let q4 = fixture("qwen3-8b/Qwen3-8B-Q4_K_M.gguf");
            let mut hub = Hub::default();
            hub.repos.insert(
                "fx/qwen3-8b-GGUF".into(),
                Repo {
                    files: vec![("Qwen3-8B-Q4_K_M.gguf".into(), q4)],
                    ..Repo::default()
                },
            );
            hub.cut
                .lock()
                .unwrap()
                .insert("fx/qwen3-8b-GGUF/Qwen3-8B-Q4_K_M.gguf".into());
            vec![
                ("HF_ENDPOINT", fake_hub::serve(hub).0),
                // Windows does not say how much is free.
                ("LOADMASTER_TEST_DISK_FREE", (1u64 << 40).to_string()),
            ]
        };
        at_home(test, hub, |home| {
            let mut a = empty_app();
            open(&mut a, "hf://fx/qwen3-8b-GGUF");
            shows(&mut a, &["reading the list of quants"]);
            wait_for(&mut a, "← recommended");
            shows(&mut a, &["Qwen3-8B-Q4_K_M.gguf", "✓ gpu", "SIZE", "TOK/S"]);

            press(&mut a, KeyCode::Enter);
            wait_for(&mut a, "download it?");
            shows(&mut a, &["free,", "to  ", "hf://fx/qwen3-8b-GGUF/"]);
            press(&mut a, KeyCode::Char('n'));
            assert!(
                a.jobs.is_empty()
                    && !home
                        .join("hub")
                        .join("models--fx--qwen3-8b-GGUF/blobs")
                        .exists()
            );

            // Yes, and go on until it is there: the first answer breaks off.
            for _ in 0..3 {
                press(&mut a, KeyCode::Enter);
                wait(&mut a, "question", |a| a.dialog.is_some());
                press(&mut a, KeyCode::Char('y'));
                wait(&mut a, "end", |a| a.jobs.is_empty() && a.scanning.is_none());
                if !a.models.models.is_empty() {
                    break;
                }
                assert!(last_said(&a).contains("failed"), "{}", last_said(&a));
            }
            assert_eq!(a.models.models.len(), 1);
            wait_for(&mut a, "on disk");
            press(&mut a, KeyCode::Enter);
            wait(&mut a, "answer", |a| {
                last_said(a).contains("on disk already")
            });
            press(&mut a, KeyCode::Char('2'));
            assert!(small(&mut a).contains("Qwen3-8B-Q4_K_M"));
        });
    }

    /// A quant that is larger than the free space says so in the list and in the question,
    /// and nothing starts without a yes.
    #[test]
    fn a_quant_with_no_room_on_the_disk_needs_a_yes() {
        let test = "get::tests::a_quant_with_no_room_on_the_disk_needs_a_yes";
        let hub = |_: &std::path::Path| {
            let mut hub = Hub::default();
            let q4 = fixture("qwen3-8b/Qwen3-8B-Q4_K_M.gguf");
            hub.repos.insert(
                "fx/qwen3-8b-GGUF".into(),
                Repo {
                    files: vec![("Qwen3-8B-Q4_K_M.gguf".into(), q4)],
                    ..Repo::default()
                },
            );
            vec![
                ("HF_ENDPOINT", fake_hub::serve(hub).0),
                ("LOADMASTER_TEST_DISK_FREE", "1024".into()),
            ]
        };
        at_home(test, hub, |home| {
            let mut a = empty_app();
            open(&mut a, "hf://fx/qwen3-8b-GGUF");
            wait_for(&mut a, "disk: 1.0 KiB free");
            shows(&mut a, &["✗ disk: needs"]);
            press(&mut a, KeyCode::Enter);
            wait_for(&mut a, "It does not fit on the disk");
            shows(&mut a, &["that is not enough"]);
            press(&mut a, KeyCode::Enter);
            press(&mut a, KeyCode::Esc);
            assert!(a.jobs.is_empty());
            assert!(!home.join("hub/models--fx--qwen3-8b-GGUF/blobs").exists());
        });
    }

    #[test]
    fn an_ollama_tag_goes_into_the_ollama_store() {
        let test = "get::tests::an_ollama_tag_goes_into_the_ollama_store";
        let registry = |_: &std::path::Path| {
            let (url, _) = fake_registry::serve(fake_registry::registry());
            vec![("LOADMASTER_OLLAMA_REGISTRY", url)]
        };
        at_home(test, registry, |home| {
            let mut a = empty_app();
            open(&mut a, "ollama://qwen3");
            wait_for(&mut a, "✓ gpu");
            press(&mut a, KeyCode::Enter);
            wait_for(&mut a, "download it?");
            shows(&mut a, &["ollama://qwen3:"]);
            press(&mut a, KeyCode::Char('y'));
            wait(&mut a, "model", |a| !a.models.models.is_empty());
            assert!(home.join("ollama/blobs").exists());
            assert_eq!(a.models.models[0].source, "ollama");
        });
    }

    #[test]
    fn a_list_that_fails_says_why_and_what_to_press() {
        let test = "get::tests::a_list_that_fails_says_why_and_what_to_press";
        let hub = |_: &std::path::Path| vec![("HF_ENDPOINT", fake_hub::serve(Hub::default()).0)];
        at_home(test, hub, |_| {
            let mut a = empty_app();
            open(&mut a, "hf://fx/nothing");
            wait_for(&mut a, "The list cannot be made");
            shows(&mut a, &["Enter tries again", "fx/nothing"]);
            press(&mut a, KeyCode::Esc);
            // Find has its own list, from its own search.
            wait_for(&mut a, "No popular model runs");
        });
    }
}
