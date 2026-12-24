//! `C` in the Library: two to four marked models side by side, as `loadmaster compare`
//! (ADR 0041), and a spider chart of its axes. Each model has a letter and a line of its own,
//! so they differ without colour too.

use loadmaster_model::ModelInfo;
use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::Color;
use ratatui::symbols::Marker;
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use ratatui::widgets::canvas::{Canvas, Points};

use super::widgets::{self, bold, ctx_label, fg, hint_lines, pal};
use super::{App, Msg};
use crate::cmd::StateArgs;
use crate::cmd::compare::{self, Cell, Compared, Place, Row, Source};

/// More lines than this do not read well in one chart.
const MOST: usize = 4;
/// The smallest room for the chart: the terminal is 100x24 then.
const CHART: (u16, u16) = (100, 21);

/// The axes, clockwise from the top: the name in `compare`, and on the chart.
const SPOKES: [(&str, &str); 6] = [
    ("speed", "speed"),
    ("memory", "memory"),
    ("size", "file size"),
    ("context", "context"),
    ("capability", "capability"),
    ("tools", "tool calls"),
];

/// How a model is drawn: the colour, the dots that are on and off in turn, and the same line
/// in the legend.
const LINES: [(Color, [usize; 4], &str); MOST] = [
    (pal::ACCENT, [1, 0, 1, 0], "─────"),
    (pal::WARN, [5, 4, 5, 4], "── ──"),
    (pal::OK, [1, 2, 1, 2], "·····"),
    (pal::MMPROJ, [6, 3, 1, 3], "──·──"),
];

pub(super) struct State {
    models: Vec<(String, ModelInfo)>,
    /// The number of the request that runs.
    asked: u64,
    data: Option<Result<Compared, String>>,
    scroll: usize,
}

fn letter(i: usize) -> char {
    char::from(b'A' + i as u8)
}

impl App {
    pub(super) fn compare_open(&mut self) {
        let marked = self.models.marked();
        if !(2..=MOST).contains(&marked.len()) {
            return self.warn("mark two to four models with Space, then press C to compare them");
        }
        let model = |i: usize| {
            let m = &self.models.models[i];
            (m.name.clone(), (*m.info).clone())
        };
        self.compare = Some(State {
            models: marked.into_iter().map(model).collect(),
            asked: 0,
            data: None,
            scroll: 0,
        });
        self.compare_again();
    }

    /// Compare again, at other settings: the plans and the database are read on a thread.
    pub(super) fn compare_again(&mut self) {
        if self.compare.is_none() {
            return;
        }
        let id = self.id();
        let at = super::super::pick_gpus(&self.snap, self.settings.gpu()).map(|(gpu, extra)| {
            let pretend = self.hw.pretend.is_some() || gpu.name.contains("(pretend)");
            Place {
                snap: self.snap.clone(),
                gpu,
                extra_gpus: extra,
                pretend,
                ctx: self.settings.ctx(),
                lock: self.lock_path.clone(),
                state: StateArgs { state_db: None },
            }
        });
        let Some(s) = &mut self.compare else { return };
        s.asked = id;
        let models = s.models.clone();
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let r = at
                .and_then(|at| compare::compare(models, &at))
                .map_err(|e| format!("{e:#}"));
            let _ = tx.send(Msg::Compared(id, r.map(Box::new)));
        });
    }

    pub(super) fn compare_read(&mut self, id: u64, r: Result<Box<Compared>, String>) {
        if let Some(s) = self.compare.as_mut().filter(|s| s.asked == id) {
            s.data = Some(r.map(|c| *c));
        }
    }

    pub(super) fn compare_key(&mut self, key: KeyEvent) {
        let Some(s) = &mut self.compare else { return };
        if let Some(by) = widgets::steps(key.code) {
            s.scroll = s.scroll.saturating_add_signed(by);
        } else if key.code == KeyCode::Home {
            s.scroll = 0;
        }
    }

    pub(super) fn compare_draw(&mut self, f: &mut Frame, area: Rect) {
        let Some(s) = &mut self.compare else { return };
        let title = format!("compare · {} models", s.models.len());
        let c = match &s.data {
            None => {
                let lines = hint_lines("Comparing the models…", &[]);
                return f.render_widget(Paragraph::new(lines).block(widgets::panel(title)), area);
            }
            Some(Err(e)) => {
                let lines = hint_lines("The models cannot be compared.", &[e, "Esc goes back."]);
                let lines = widgets::wrap_all(&lines, widgets::inside(area), 0);
                return f.render_widget(Paragraph::new(lines).block(widgets::panel(title)), area);
            }
            Some(Ok(c)) => c,
        };
        let block = widgets::panel(title).title_top(
            Line::from(vec![
                Span::styled(" at ctx ", fg(pal::MUTED)),
                Span::styled(ctx_label(c.ctx), bold(pal::TEXT)),
                Span::raw(" "),
            ])
            .right_aligned(),
        );
        if area.width < CHART.0 || area.height < CHART.1 {
            let w = widgets::inside(area);
            let note = "The spider chart needs a terminal of 100x24 or more.";
            let mut lines = vec![Line::from(Span::styled(note, fg(pal::MUTED)))];
            lines.extend(table(c, w));
            lines.push(Line::raw(""));
            lines.extend(legend(c));
            lines.extend(notes(c));
            let lines = widgets::wrap_all(&lines, w, 2);
            return widgets::scrolled(f, area, block, &lines, &mut s.scroll);
        }
        // The chart is about as wide as it is high, and the table has the rest.
        let chart = (area.width * 2 / 5).max(40);
        let [left, right] =
            Layout::horizontal([Constraint::Min(56), Constraint::Length(chart)]).areas(area);
        let w = widgets::inside(left);
        let mut lines = table(c, w);
        lines.push(Line::raw(""));
        lines.extend(notes(c));
        let lines = widgets::wrap_all(&lines, w, 2);
        widgets::scrolled(f, left, block, &lines, &mut s.scroll);
        spider(f, right, c);
    }
}

/// A cell in at most ten characters: the unit is in the name of its row.
fn short(row: &Row, c: &Cell) -> String {
    let t = c.text.as_str();
    let t = match row.row {
        "quant" => t.split(" (").next().unwrap_or(t),
        "speed" => t
            .split(' ')
            .next()
            .filter(|_| c.source != Source::NotTested)
            .unwrap_or(t),
        "fit" => t.split(',').next().unwrap_or(t),
        _ => t,
    };
    t.replace("partial", "part")
}

fn label(row: &Row) -> &'static str {
    match row.row {
        "params" => "parameters",
        "active_params" => "active",
        "trained_ctx" => "trained ctx",
        "size" => "file size",
        "gpu_memory" => " on the GPU",
        "speed" => row.unit.unwrap_or("speed"),
        "first_token" => "first token",
        "load_time" => "load time",
        "tools" => "tool calls",
        "output" => "structured",
        "requests" => "requests 30d",
        other => other,
    }
}

/// The rows of `compare`, a column per model.
fn table(c: &Compared, width: usize) -> Vec<Line<'static>> {
    const LABEL: usize = 12;
    let n = c.names.len().max(1);
    let longest = c.names.iter().map(|n| n.chars().count() + 2).max();
    let column = ((width.saturating_sub(LABEL)) / n).min(longest.unwrap_or(0).max(12) + 2);
    let mut head = vec![Span::raw(" ".repeat(LABEL))];
    for (i, name) in c.names.iter().enumerate() {
        // One column stays empty between two models.
        let name = widgets::cut(&format!("{} {name}", letter(i)), column - 1);
        head.push(Span::styled(
            format!(" {name:<w$}", w = column - 1),
            bold(LINES[i % MOST].0),
        ));
    }
    let mut out = vec![Line::from(head)];
    for r in &c.rows {
        let mut line = vec![Span::styled(
            format!("{:<LABEL$}", label(r)),
            fg(pal::MUTED),
        )];
        for v in &r.values {
            let mut text = short(r, v);
            let style = if v.best {
                text.push_str(" ✓");
                bold(pal::OK)
            } else if v.source == Source::NotTested {
                fg(pal::MUTED)
            } else {
                fg(pal::TEXT)
            };
            line.push(Span::styled(
                format!(" {:<w$}", widgets::cut(&text, column - 1), w = column - 1),
                style,
            ));
        }
        out.push(Line::from(line));
    }
    out
}

/// The axes that model `i` has no value on, by the reason.
fn gaps(c: &Compared, i: usize) -> Vec<String> {
    let mut untested = Vec::new();
    let mut none = Vec::new();
    for (axis, name) in SPOKES {
        if value(c, axis, i).is_some() {
            continue;
        }
        let row = c.rows.iter().find(|r| r.row == axis);
        match row.map(|r| r.values[i].source) {
            Some(Source::NotTested) => untested.push(name),
            _ => none.push(name),
        }
    }
    let say = |what: &str, names: Vec<&str>| {
        (!names.is_empty()).then(|| format!("{what}: {}", names.join(", ")))
    };
    [say("not tested", untested), say("no value", none)]
        .into_iter()
        .flatten()
        .collect()
}

/// A line per model: its letter, its line, its name, and what it has no value for.
fn legend(c: &Compared) -> Vec<Line<'static>> {
    let one = |(i, name): (usize, &String)| {
        let (color, _, line) = LINES[i % MOST];
        let mut spans = vec![
            Span::styled(format!("{} {line} ", letter(i)), bold(color)),
            Span::styled(name.clone(), bold(pal::TEXT)),
        ];
        for g in gaps(c, i) {
            spans.push(Span::styled(format!(" · {g}"), fg(pal::WARN)));
        }
        Line::from(spans)
    };
    c.names.iter().enumerate().map(one).collect()
}

fn notes(c: &Compared) -> Vec<Line<'static>> {
    let muted = |t: String| Line::from(Span::styled(t, fg(pal::MUTED)));
    let mut out = vec![muted("✓ is the better value · ~ is an estimate".to_owned())];
    out.extend(c.notes.iter().cloned().map(muted));
    let untested: Vec<String> = (0..c.names.len())
        .filter(|&i| {
            let mut rows = c.rows.iter();
            rows.any(|r| r.values[i].source == Source::NotTested)
        })
        .map(|i| letter(i).to_string())
        .collect();
    if !untested.is_empty() {
        out.push(muted(format!(
            "not tested: {} · Esc goes back, and t tests the selected model",
            untested.join(", ")
        )));
    }
    out
}

fn value(c: &Compared, axis: &str, i: usize) -> Option<f64> {
    c.axes.iter().find(|a| a.axis == axis)?.values[i]
}

/// The dots of a line from `a` to `b`. `on` says how many are drawn and left out in turn.
fn dots(a: (f64, f64), b: (f64, f64), on: [usize; 4]) -> Vec<(f64, f64)> {
    let steps = (b.0 - a.0).abs().max((b.1 - a.1).abs()).ceil().max(1.0);
    let whole: usize = on.iter().sum();
    let drawn = |i: usize| {
        let at = i % whole;
        at < on[0] || (on[0] + on[1]..on[0] + on[1] + on[2]).contains(&at)
    };
    (0..=steps as usize)
        .filter(|i| drawn(*i))
        .map(|i| {
            let t = i as f64 / steps;
            (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t)
        })
        .collect()
}

/// The letters of the models that are at one place on the chart.
struct Letters {
    at: (f64, f64),
    models: Vec<usize>,
}

/// The chart: 0 in the middle, 100 at the end of each axis, and more is better on each. A
/// model has no line to an axis that it has no value on.
fn spider(f: &mut Frame, area: Rect, c: &Compared) {
    let block = widgets::panel("chart").title_bottom(widgets::note(
        Span::styled("further out is better", fg(pal::MUTED)),
        area,
    ));
    let inner = block.inner(area);
    f.render_widget(block, area);
    let below = widgets::wrap_all(&legend(c), usize::from(inner.width), 8);
    let [plot, names] =
        Layout::vertical([Constraint::Min(8), Constraint::Length(below.len() as u16)]).areas(inner);
    f.render_widget(Paragraph::new(below), names);

    // In dots of a braille character, which is two wide and four high: they are square.
    let (columns, rows) = (f64::from(plot.width), f64::from(plot.height));
    let (w, h) = (columns * 2.0, rows * 4.0);
    // A line for a name above and below; the slanted axes reach cos 30° of the radius.
    let radius = ((rows - 2.0) * 2.0 - 1.0).min((columns - 2.0) / 3f64.sqrt() * 2.0);
    let centre = (w / 2.0, h / 2.0);
    let at = |spoke: usize, share: f64| {
        let angle = (90.0 - 60.0 * spoke as f64).to_radians();
        let r = radius * share / 100.0;
        (centre.0 + r * angle.cos(), centre.1 + r * angle.sin())
    };
    let n = SPOKES.len();
    let mut grid = Vec::new();
    for i in 0..n {
        grid.extend(dots(centre, at(i, 100.0), [1, 3, 1, 3]));
        grid.extend(dots(at(i, 100.0), at((i + 1) % n, 100.0), [1, 3, 1, 3]));
    }
    // Where each letter goes. Two models can have the same value.
    let cell = |(x, y): (f64, f64)| ((x / 2.0) as usize, ((h - y) / 4.0) as usize);
    let mut letters: Vec<Letters> = Vec::new();
    for m in 0..c.names.len() {
        for (i, (axis, _)) in SPOKES.iter().enumerate() {
            let Some(p) = value(c, axis, m).map(|v| at(i, v)) else {
                continue;
            };
            match letters.iter_mut().find(|l| cell(l.at) == cell(p)) {
                Some(l) => l.models.push(m),
                None => letters.push(Letters {
                    at: p,
                    models: vec![m],
                }),
            }
        }
    }
    let canvas = Canvas::default()
        .marker(Marker::Braille)
        .x_bounds([0.0, w])
        .y_bounds([0.0, h])
        .paint(|cx| {
            cx.draw(&Points::new(&grid, pal::FAINT));
            // The last one is on top: the first model is the one to see best.
            for m in (0..c.names.len()).rev() {
                cx.layer();
                let (color, on, _) = LINES[m % MOST];
                for (i, (axis, _)) in SPOKES.iter().enumerate() {
                    let to = (i + 1) % n;
                    let ends = value(c, axis, m).zip(value(c, SPOKES[to].0, m));
                    if let Some((a, b)) = ends {
                        let line = dots(at(i, a), at(to, b), on);
                        cx.draw(&Points::new(&line, color));
                    }
                }
            }
            for l in &letters {
                let text: String = l.models.iter().map(|m| letter(*m)).collect();
                let color = LINES[l.models[0] % MOST].0;
                cx.print(l.at.0, l.at.1, Line::from(Span::styled(text, bold(color))));
            }
            for (i, (_, name)) in SPOKES.iter().enumerate() {
                let wide = name.chars().count() as f64 * 2.0;
                let end = at(i, 100.0);
                // Three lines past the end of a slanted axis its outline is narrow.
                let (x, y) = match i {
                    0 => (centre.0 - wide / 2.0, end.1 + 4.0),
                    3 => (centre.0 - wide / 2.0, end.1 - 4.0),
                    1 => (w - wide, end.1 + 12.0),
                    2 => (w - wide, end.1 - 12.0),
                    4 => (0.0, end.1 - 12.0),
                    _ => (0.0, end.1 + 12.0),
                };
                let name = Span::styled(*name, fg(pal::TEXT));
                cx.print(x, y, Line::from(name));
            }
        });
    f.render_widget(canvas, plot);
}

#[cfg(all(test, unix))]
pub(super) mod tests {
    use loadmaster_state::{bench, tests as store};

    use super::super::tests::{at_home, press, real_app, screen_at, shows, small, wait_for};
    use super::*;

    /// Store a bench run and a test of model `i`, as `loadmaster test` does.
    pub(in crate::cmd::tui) fn measured(a: &App, i: usize) {
        let gpu = loadmaster_plan::explain::hw_label(&[&a.snap.gpus[0]]);
        let path = crate::cmd::model_key(&a.models.models[i].info.path);
        let mut db = (StateArgs { state_db: None }).open().unwrap();
        let mut record = super::super::usage::tests::tested(&path, 1_797_940_800);
        record.gpu.clone_from(&gpu);
        store::insert(&mut db, &record).unwrap();
        let row = |prompt: &str| bench::Row {
            ctx: 40960,
            prompt: prompt.into(),
            load_ms: 3200,
            prompt_tokens: Some(512),
            planned_gpu_bytes: 0,
            source: "backend".into(),
            gen_tokens: Some(128),
            ttft_ms: 48.0,
            prompt_tok_s: Some(1830.0),
            gen_tok_s: Some(112.0),
            estimate_x10: None,
        };
        let run = bench::Run {
            at: record.at,
            model: record.model,
            quant: record.quant,
            path,
            gpu,
            runtime: "llama.cpp".into(),
            runtime_build: None,
            prompt_set: 1,
            prompt_digest: String::new(),
            repeat: 3,
            rows: vec![row("short"), row("long")],
        };
        bench::insert(&mut db, &run).unwrap();
    }

    #[test]
    fn a_model_without_a_test_has_a_gap_and_says_so() {
        at_home(
            "compare::tests::a_model_without_a_test_has_a_gap_and_says_so",
            |_| Vec::new(),
            |home| {
                let mut a = real_app(home);
                measured(&a, 0);
                press(&mut a, KeyCode::Home);
                super::super::tests::keys(&mut a, "  C");
                wait_for(&mut a, "structured");
                shows(
                    &mut a,
                    &["part 5/6", "112", "not tested: tool calls", "file size"],
                );
                // The chart needs room; the table and its legend do not.
                let s = small(&mut a);
                assert!(!s.contains("further out"), "{s}");
                for (w, h) in [(80, 24), (99, 40), (130, 23)] {
                    let s = screen_at(&mut a, w, h);
                    assert!(s.contains("The spider chart needs"), "{s}");
                }
                let s = screen_at(&mut a, 100, 24);
                for (_, name) in SPOKES {
                    assert!(s.contains(name), "no {name} in\n{s}");
                }
                assert!(s.contains("further out"), "{s}");
                let c = a.compare.as_ref().unwrap().data.as_ref().unwrap().as_ref();
                let c = c.ok().unwrap();
                assert_eq!(value(c, "tools", 1), None);
                assert_eq!(gaps(c, 1), ["not tested: tool calls"]);
                assert!(gaps(c, 0).is_empty());

                // Another context: compared again. Esc closes only this.
                press(&mut a, KeyCode::Right);
                wait_for(&mut a, "at ctx 4k");
                press(&mut a, KeyCode::Esc);
                assert!(a.compare.is_none() && a.models.marked().len() == 2);
            },
        );
    }

    #[test]
    fn a_line_has_the_dots_of_its_style() {
        let xs = |on| -> Vec<usize> {
            let all = dots((0.0, 0.0), (11.0, 3.0), on);
            all.iter().map(|p| p.0.round() as usize).collect()
        };
        assert_eq!(xs(LINES[0].1).len(), 12);
        assert_eq!(xs(LINES[1].1), [0, 1, 2, 3, 4, 9, 10, 11]);
        assert_eq!(xs(LINES[2].1), [0, 3, 6, 9]);
        assert_eq!(xs(LINES[3].1), [0, 1, 2, 3, 4, 5, 9]);
    }
}
