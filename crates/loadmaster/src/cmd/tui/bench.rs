//! `bench` from the Library: ask, measure on a thread, and show the measured speed
//! next to the estimate. The numbers are stored as `loadmaster bench` stores them.

use loadmaster_plan::speed::band_text;
use loadmaster_state::bench as store;
use ratatui::text::{Line, Span, Text};

use super::dialog::{Act, Dialog};
use super::jobs::{Kind, Outcome};
use super::widgets::{bold, fg, pal};
use super::{App, Msg, Overlay};
use crate::cmd::StateArgs;
use crate::cmd::bench::{self, Report};

/// Runs that are read from the state database.
const RUNS: u32 = 500;

/// One measured prompt.
struct Measured<'a> {
    ctx: u32,
    prompt: &'a str,
    ttft_ms: f64,
    tok_s: Option<f64>,
    estimate_x10: Option<(u32, u32)>,
}

fn table(rows: &[Measured]) -> Vec<Line<'static>> {
    let mut out = vec![Line::from(Span::styled(
        format!(
            "{:>7} {:<9} {:>11} {:>8} {:>12}",
            "CTX", "PROMPT", "FIRST TOKEN", "TOK/S", "ESTIMATE"
        ),
        fg(pal::MUTED),
    ))];
    for r in rows {
        let estimate = r
            .estimate_x10
            .map(|(lo, hi)| [f64::from(lo) / 10.0, f64::from(hi) / 10.0]);
        let verdict = bench::against(r.tok_s, estimate);
        out.push(Line::from(vec![
            Span::styled(
                format!(
                    "{:>7} {:<9} {:>11}",
                    r.ctx,
                    r.prompt,
                    format!("{:.0} ms", r.ttft_ms)
                ),
                fg(pal::TEXT),
            ),
            Span::styled(
                format!(" {:>8}", r.tok_s.map_or("-".into(), |x| format!("{x:.1}"))),
                bold(pal::OK),
            ),
            Span::styled(
                format!(
                    " {:>12}",
                    r.estimate_x10.map_or("-".into(), |b| band_text(b)
                        .trim_end_matches(" tok/s")
                        .to_owned())
                ),
                fg(pal::MUTED),
            ),
            Span::styled(
                format!("  {verdict}"),
                bold(if verdict == "below" {
                    pal::WARN
                } else {
                    pal::OK
                }),
            ),
        ]));
    }
    out
}

impl App {
    /// Read the stored runs on a thread, for the speed view.
    pub(super) fn load_benches(&self) {
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let read = || -> anyhow::Result<Vec<store::Run>> {
                Ok(match (StateArgs { state_db: None }).open_existing()? {
                    Some(db) => store::runs(&db, RUNS)?,
                    None => Vec::new(),
                })
            };
            // Without the database there is nothing to compare with; `history` tells why.
            let _ = tx.send(Msg::Benches(read().unwrap_or_default()));
        });
    }

    /// The newest stored run of a model file.
    pub(super) fn bench_lines(&self, m: &loadmaster_model::ModelInfo) -> Vec<Line<'static>> {
        let path = crate::cmd::model_key(&m.path);
        let Some(run) = self.benches.iter().find(|r| r.path == path) else {
            return Vec::new();
        };
        let mut out = vec![Line::from(vec![
            Span::styled("measured ", bold(pal::TEXT)),
            Span::styled(
                format!(
                    "by bench on {} · {} UTC",
                    run.gpu,
                    crate::cmd::history::minute(run.at)
                ),
                fg(pal::MUTED),
            ),
        ])];
        let rows: Vec<Measured> = run
            .rows
            .iter()
            .map(|r| Measured {
                ctx: r.ctx,
                prompt: &r.prompt,
                ttft_ms: r.ttft_ms,
                tok_s: r.gen_tok_s,
                estimate_x10: r.estimate_x10,
            })
            .collect();
        out.extend(table(&rows));
        out
    }

    /// The measured speed of the newest run, short: for the line of the estimate.
    pub(super) fn bench_line(&self, m: &loadmaster_model::ModelInfo) -> Option<String> {
        let path = m.path.display().to_string();
        let run = self.benches.iter().find(|r| r.path == path)?;
        let speeds = run.rows.iter().filter_map(|r| r.gen_tok_s);
        let (lo, hi) = speeds.fold((f64::MAX, f64::MIN), |(a, b), x| (a.min(x), b.max(x)));
        (lo <= hi).then(|| {
            if format!("{lo:.0}") == format!("{hi:.0}") {
                format!("{lo:.0} tok/s measured")
            } else {
                format!("{lo:.0}-{hi:.0} tok/s measured")
            }
        })
    }

    pub(super) fn bench_ask(&mut self) {
        if self.refuse_pretend("a bench") {
            return;
        }
        let Some(i) = self.models.selected() else {
            return;
        };
        let m = &self.models.models[i];
        if m.info.format != loadmaster_model::Format::Gguf {
            return self.warn("bench runs llama.cpp, and this is not a GGUF model");
        }
        if self.job_runs(Kind::Test) {
            return self.warn("a test runs now, and a bench beside it gives wrong numbers");
        }
        let mut lines = vec![
            Line::from(m.name.clone()),
            Line::from(format!(
                "Runs it with {} at two context sizes and sends a fixed set of prompts. \
                 This takes some minutes and keeps the GPU busy.",
                self.runtime_bin
            )),
            Line::from("The numbers go to the state database. No prompt or answer is stored."),
        ];
        let loaded = self.served_loaded();
        if !loaded.is_empty() {
            lines.push(Line::from(Span::styled(
                format!(
                    "The server has {} loaded. They share the memory and the GPU, so the \
                     numbers can be too low. Unload them first (3, then o).",
                    loaded.join(", ")
                ),
                fg(pal::WARN),
            )));
        }
        self.dialog = Some(Dialog::confirm("measure the speed?", lines, Act::Bench(i)));
    }

    pub(super) fn bench_start(&mut self, i: usize) {
        let Some(m) = self.models.models.get(i) else {
            return;
        };
        let (title, info) = (m.name.clone(), m.info.clone());
        let args = bench::Args::for_screen(self.runtime_bin.clone(), self.hw.clone());
        self.start_job(Kind::Bench, title, move |cx| {
            let cx = &*cx;
            let report = bench::measure(&args, &info, &mut |s| cx.say(s), &|| cx.cancelled())?;
            Ok(Outcome::Measured(Box::new(report)))
        });
    }

    pub(super) fn bench_done(&mut self, r: Report) {
        self.load_benches();
        let mut lines = vec![
            Line::from(vec![
                Span::styled(
                    format!("{} {}", r.model.name, r.model.quant),
                    bold(pal::TEXT),
                ),
                Span::styled(
                    format!(" · {} · {} · median of {}", r.gpu, r.runtime, r.repeat),
                    fg(pal::MUTED),
                ),
            ]),
            Line::raw(""),
        ];
        let rows: Vec<Measured> = r
            .contexts
            .iter()
            .flat_map(|c| {
                c.results.iter().map(|x| Measured {
                    ctx: c.ctx,
                    prompt: &x.prompt,
                    ttft_ms: x.ttft_ms,
                    tok_s: x.gen_tok_s,
                    estimate_x10: c.plan.tok_s_x10,
                })
            })
            .collect();
        lines.extend(table(&rows));
        lines.push(Line::raw(""));
        for c in &r.contexts {
            lines.push(Line::from(Span::styled(
                format!("ctx {} loaded in {:.1} s", c.ctx, c.load_seconds),
                fg(pal::MUTED),
            )));
        }
        lines.push(Line::from(Span::styled(
            "below, within, above: where the measured speed is against the estimate of the plan",
            fg(pal::MUTED),
        )));
        if let Some(db) = &r.stored {
            lines.push(Line::from(Span::styled(
                format!("stored in {db}; the speed view of the model shows it from now on"),
                fg(pal::MUTED),
            )));
        }
        if !self.may_open_on(super::Screen::Library) || self.set.is_some() {
            return self.say(format!(
                "bench of {} is done: its speed view in Library (2) shows the measured speed",
                r.model.name
            ));
        }
        self.say(format!("bench of {} is done", r.model.name));
        self.overlay = Some(Overlay {
            title: "measured against the plan".into(),
            text: Text::from(lines),
            scroll: 0,
        });
    }
}

#[cfg(all(test, unix))]
mod tests {
    use ratatui::crossterm::event::KeyCode;

    use super::super::tests::{app, at_home, last_said, press, real_app, shows, wait, wait_for};

    #[test]
    fn a_bench_asks_runs_and_stays_next_to_the_estimate() {
        at_home(
            "bench::tests::a_bench_asks_runs_and_stays_next_to_the_estimate",
            |_| Vec::new(),
            |home| {
                let mut a = real_app(home);
                press(&mut a, KeyCode::Char('b'));
                shows(&mut a, &["measure the speed?", "takes some minutes"]);
                assert!(a.jobs.is_empty());
                press(&mut a, KeyCode::Char('y'));
                wait_for(&mut a, "measured against the plan");
                shows(&mut a, &["FIRST TOKEN", "ESTIMATE", "41.2", "stored in"]);
                press(&mut a, KeyCode::Esc);
                wait(&mut a, "stored runs", |a| !a.benches.is_empty());
                shows(&mut a, &["41 tok/s measured"]);
                press(&mut a, KeyCode::Char('e'));
                press(&mut a, KeyCode::Char('v'));
                press(&mut a, KeyCode::Char('v'));
                shows(&mut a, &["measured by bench on", "41.2"]);
            },
        );
    }

    #[test]
    fn a_result_does_not_take_a_key_from_someone_who_types() {
        at_home(
            "bench::tests::a_result_does_not_take_a_key_from_someone_who_types",
            |_| Vec::new(),
            |home| {
                let mut a = real_app(home);
                press(&mut a, KeyCode::Char('b'));
                press(&mut a, KeyCode::Char('y'));
                press(&mut a, KeyCode::Char('/'));
                wait(&mut a, "end", |a| a.jobs.is_empty());
                assert!(last_said(&a).contains("Library (2) shows the measured speed"));
                press(&mut a, KeyCode::Char('q'));
                assert!(a.overlay.is_none() && a.models.filtering && a.exit.is_none());
            },
        );
    }

    #[test]
    fn a_bench_that_cannot_run_says_why() {
        let mut a = app("rtx 3090");
        press(&mut a, KeyCode::Char('b'));
        assert!(a.dialog.is_none() && last_said(&a).contains("real hardware"));
        at_home(
            "bench::tests::a_bench_that_cannot_run_says_why",
            |_| Vec::new(),
            |home| {
                let mut a = real_app(home);
                a.runtime_bin = home.join("nothing").display().to_string();
                press(&mut a, KeyCode::Char('b'));
                press(&mut a, KeyCode::Char('y'));
                wait(&mut a, "end", |a| a.jobs.is_empty());
                assert!(last_said(&a).contains("failed"), "{}", last_said(&a));
            },
        );
    }
}
