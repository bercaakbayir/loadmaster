//! `loadmaster test`: start a model once, run every test loadmaster has on it, print one
//! sheet with a verdict per part, and keep the result in the state database (ADR 0040).

use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use anyhow::{Context, bail};
use loadmaster_hw::MemoryKind;
use loadmaster_model::ModelInfo;
use loadmaster_plan::{Plan, UNIFIED_RAM_MARGIN_PCT, explain::gib1};
use loadmaster_probe::detect::Detected;
use loadmaster_probe::fixture::{self, Fixture};
use loadmaster_probe::run::{Outcome, run_fixture};
use loadmaster_probe::{Client, Options, embed};
use loadmaster_state::tests::{self as store, Check, Part, Record};
use serde_json::{Value, json};

use super::bench::{self, Bed, or_cancelled};
use super::report::llama_log::{self, Kind, LoadLog};
use super::report::{Launch, launch};

/// The version of the `--json` shape.
const FORMAT: u32 = 1;
/// Timed requests per prompt, as in `loadmaster bench`.
const REPEAT: u32 = 3;
/// How far the real GPU buffers can go over the planned ones and still pass, in percent.
const MEMORY_TOLERANCE_PCT: f64 = 5.0;

/// The parts of a test, in the order they run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum PartName {
    /// Load time, and the real GPU memory against the plan.
    Load,
    /// Time to first token, prompt and generation tok/s, against the plan's estimate.
    Speed,
    /// Tool calls: the tool, streaming and reasoning fixtures of `loadmaster probe`.
    Tools,
    /// Structured output: the schema fixtures of `loadmaster probe`.
    Output,
}

impl PartName {
    const ALL: [PartName; 4] = [Self::Load, Self::Speed, Self::Tools, Self::Output];

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Load => "load",
            Self::Speed => "speed",
            Self::Tools => "tools",
            Self::Output => "output",
        }
    }

    /// The part that runs the fixture `id`.
    fn of_fixture(id: &str) -> Self {
        if id.starts_with("schema.") {
            Self::Output
        } else {
            Self::Tools
        }
    }
}

/// Test a model on this machine: load, speed, tool calls and structured output. It starts
/// the model once with llama-server, prints a verdict per part and keeps the result.
/// Exit codes: 0 pass, 1 partial, 2 fail, 3 when the test could not run.
#[derive(clap::Args)]
pub struct Args {
    /// A .gguf file or a name from `loadmaster scan`.
    model: String,
    /// Run only these parts, for example `speed,tools`.
    #[arg(long, value_delimiter = ',', value_name = "PART,PART")]
    only: Vec<PartName>,
    /// Show the newest stored result. The model is not started.
    #[arg(long, conflicts_with_all = ["only", "ctx", "no_store"])]
    last: bool,
    /// The context size to test at (default: what `plan` picks).
    #[arg(long)]
    ctx: Option<u32>,
    /// The llama-server to run.
    #[arg(long, default_value = "llama-server")]
    runtime_bin: String,
    /// On unified memory (Apple Silicon), also run plans under the free-RAM safety margin.
    #[arg(long)]
    unsafe_unified: bool,
    /// Seconds to wait for the model to load.
    #[arg(long, default_value_t = 600)]
    timeout: u64,
    /// Print the result as JSON.
    #[arg(long)]
    json: bool,
    /// Do not store the result in the state database.
    #[arg(long)]
    no_store: bool,
    #[command(flatten)]
    state: super::StateArgs,
    #[command(flatten)]
    hw: crate::HwArgs,
}

impl Args {
    /// The arguments of `loadmaster test MODEL`, for the TUI.
    pub(crate) fn for_screen(runtime_bin: String, hw: crate::HwArgs) -> Self {
        Args {
            model: String::new(),
            only: Vec::new(),
            last: false,
            ctx: None,
            runtime_bin,
            unsafe_unified: false,
            timeout: 600,
            json: false,
            no_store: false,
            state: super::StateArgs { state_db: None },
            hw,
        }
    }
}

fn part(name: PartName, verdict: &str, reason: Option<String>) -> Part {
    Part {
        part: name.as_str().to_owned(),
        verdict: verdict.to_owned(),
        reason,
        numbers: Vec::new(),
        checks: Vec::new(),
    }
}

/// The buffers that `plan` expects on the GPU: its footprint without the headroom, which is
/// spare room and not a buffer.
fn planned_buffers(p: &Plan) -> u64 {
    p.footprint
        .gpu
        .iter()
        .filter(|t| t.key != "headroom")
        .map(|t| t.bytes)
        .sum()
}

/// The buffers that the runtime put on the GPU, from its log. `None` when it named none.
fn real_buffers(log: &LoadLog) -> Option<u64> {
    let devices = log.devices();
    if log.buffers.is_empty() {
        return None;
    }
    let kinds = [
        Kind::Model,
        Kind::Kv,
        Kind::Rs,
        Kind::Compute,
        Kind::Output,
        Kind::VisionCompute,
    ];
    let mut mib: f64 = devices
        .iter()
        .flat_map(|d| kinds.map(|k| log.mib(d, k)))
        .sum();
    // The projector's weights have a line of their own that names no device. They are on
    // the GPU when its compute buffer is.
    if devices
        .iter()
        .any(|d| log.mib(d, Kind::VisionCompute) > 0.0)
    {
        mib += log.vision_model_mib.unwrap_or(0.0);
    }
    Some((mib * f64::from(1u32 << 20)).round() as u64)
}

/// Percent that `real` is over (+) or under (-) `planned`.
fn over_pct(real: f64, planned: f64) -> f64 {
    (real / planned - 1.0) * 100.0
}

fn load_part(seconds: f64, planned: u64, real: Option<u64>) -> Part {
    let mut p = part(PartName::Load, "pass", None);
    p.numbers = vec![
        ("seconds".into(), (seconds * 1000.0).round() / 1000.0),
        ("planned_gpu_bytes".into(), planned as f64),
    ];
    match real {
        Some(real) => {
            p.numbers.push(("real_gpu_bytes".into(), real as f64));
            let limit = planned as f64 * (1.0 + MEMORY_TOLERANCE_PCT / 100.0);
            if real as f64 > limit {
                p.verdict = "partial".into();
                p.reason = Some("it uses more GPU memory than planned".into());
            }
        }
        None => {
            p.verdict = "partial".into();
            p.reason =
                Some("the runtime did not report its memory, so the plan is not checked".into());
        }
    }
    p
}

fn speed_part(context: &bench::ContextPart) -> Part {
    let mut p = part(PartName::Speed, "pass", None);
    let of = |id: &str| context.results.iter().find(|r| r.prompt == id);
    // `short` is a chat turn, so it gives the latency. `long` has enough prompt tokens for a
    // stable prompt speed (ADR 0018).
    let (short, long) = (of("short"), of("long"));
    let generated = long.and_then(|r| r.gen_tok_s);
    let mut push = |name: &str, v: Option<f64>| {
        p.numbers.extend(v.map(|v| (name.to_owned(), v)));
    };
    push("gen_tok_s", generated);
    push("prompt_tok_s", long.and_then(|r| r.prompt_tok_s));
    push("ttft_ms", short.map(|r| r.ttft_ms));
    let estimate = context.plan.tok_s;
    push("estimate_lo_tok_s", estimate.map(|e| e[0]));
    push("estimate_hi_tok_s", estimate.map(|e| e[1]));
    if generated.is_none() {
        p.verdict = "partial".into();
        p.reason = Some("the runtime gave no generation speed".into());
    } else if bench::against(generated, estimate) == "below" {
        p.verdict = "partial".into();
        p.reason = Some("slower than the plan's estimate".into());
    }
    p
}

fn embed_speed_part(r: Result<embed::Speed, String>) -> Part {
    match r {
        Ok(s) => {
            let mut p = part(PartName::Speed, "pass", None);
            p.numbers = vec![
                ("texts_s".into(), s.texts_s),
                ("latency_ms".into(), s.latency_ms),
            ];
            p.numbers
                .extend(s.tok_s.map(|t| ("prompt_tok_s".into(), t)));
            p
        }
        Err(class) => part(PartName::Speed, "fail", Some(class)),
    }
}

/// Run the fixtures of one part. The verdict rules are the ones of `probe`.
async fn probe_part(
    name: PartName,
    c: &Client,
    fixtures: &[Fixture],
    opts: &Options,
    detected: &Detected,
) -> Part {
    let mut results = Vec::new();
    for f in fixtures {
        if PartName::of_fixture(&f.id) == name {
            results.push(run_fixture(c, f, opts, detected).await);
        }
    }
    let failed: Vec<String> = results
        .iter()
        .filter_map(|r| match &r.outcome {
            Outcome::Fail(class) => Some(format!("{}: {class}", r.id)),
            _ => None,
        })
        .collect();
    let mut p = part(
        name,
        loadmaster_probe::run::verdict(&results),
        (!failed.is_empty()).then(|| failed.join(", ")),
    );
    p.checks = results
        .into_iter()
        .map(|r| {
            let (outcome, detail) = match r.outcome {
                Outcome::Pass => ("pass", None),
                Outcome::Fail(class) => ("fail", Some(class)),
                Outcome::Skip(why) => ("skip", Some(why)),
            };
            Check {
                id: r.id,
                core: r.core,
                outcome: outcome.into(),
                detail,
            }
        })
        .collect();
    let count = |o: &str| p.checks.iter().filter(|c| c.outcome == o).count() as f64;
    let (passed, skipped) = (count("pass"), count("skip"));
    p.numbers = vec![
        ("passed".into(), passed),
        ("checks".into(), p.checks.len() as f64 - skipped),
    ];
    p
}

/// The worst verdict of `parts`.
fn overall(parts: &[Part]) -> &'static str {
    let any = |v: &str| parts.iter().any(|p| p.verdict == v);
    if any("fail") {
        "fail"
    } else if any("partial") {
        "partial"
    } else {
        "pass"
    }
}

fn exit_code(verdict: &str) -> ExitCode {
    ExitCode::from(match verdict {
        "pass" => 0,
        "partial" => 1,
        _ => 2,
    })
}

/// The parts to run: the ones asked for, without the ones that `model` cannot have.
fn selected(only: &[PartName], model: &ModelInfo) -> anyhow::Result<Vec<PartName>> {
    let can = |p: &PartName| !model.is_embedding() || matches!(p, PartName::Load | PartName::Speed);
    if let Some(p) = only.iter().find(|p| !can(p)) {
        bail!(
            "an embedding model writes no text, so it has no `{}` part; it has `load` and `speed`",
            p.as_str()
        );
    }
    Ok(PartName::ALL
        .into_iter()
        .filter(|p| can(p) && (only.is_empty() || only.contains(p)))
        .collect())
}

/// Set on Ctrl-C or on a request to end, from [`Stop::listen`] on. Without it those signals
/// would end this process at once and leave the model running.
struct Stop {
    flag: Arc<AtomicBool>,
    /// It waits for the signals.
    _rt: tokio::runtime::Runtime,
}

impl Stop {
    fn listen() -> anyhow::Result<Self> {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()?;
        let flag = Arc::new(AtomicBool::new(false));
        #[cfg(unix)]
        {
            use tokio::signal::unix::{SignalKind, signal};
            let _in_rt = rt.enter();
            for kind in [
                SignalKind::interrupt(),
                SignalKind::terminate(),
                SignalKind::hangup(),
            ] {
                let mut s = signal(kind)?;
                let flag = flag.clone();
                rt.spawn(async move {
                    s.recv().await;
                    flag.store(true, Ordering::Relaxed);
                });
            }
        }
        #[cfg(not(unix))]
        {
            let flag = flag.clone();
            rt.spawn(async move {
                if tokio::signal::ctrl_c().await.is_ok() {
                    flag.store(true, Ordering::Relaxed);
                }
            });
        }
        Ok(Stop { flag, _rt: rt })
    }

    fn asked(&self) -> bool {
        self.flag.load(Ordering::Relaxed)
    }
}

/// Whether a failure is the end of a Ctrl-C: the terminal sends it to the runtime too, and the
/// runtime can be gone before this process sees its own signal.
fn cancelled_by_now(cancelled: &dyn Fn() -> bool) -> bool {
    if !cancelled() {
        std::thread::sleep(Duration::from_millis(200));
    }
    cancelled()
}

const CANCELLED: &str = "cancelled; the model is stopped and nothing was stored";

/// What a run measured: the record, and the speed part as a bench report.
pub(crate) struct Tested {
    pub(crate) record: Record,
    bench: Option<bench::Report>,
}

/// Every part that `model` can have, and the result stored, as `loadmaster test MODEL` does.
pub(crate) fn measure(
    a: &Args,
    model: &ModelInfo,
    say: &mut dyn FnMut(String),
    cancelled: &dyn Fn() -> bool,
) -> anyhow::Result<Record> {
    let done = run_parts(a, model, &selected(&[], model)?, say, cancelled)?;
    done.store(&mut a.state.open()?)?;
    Ok(done.record)
}

impl Tested {
    fn store(&self, db: &mut loadmaster_state::Db) -> anyhow::Result<()> {
        store::insert(db, &self.record)?;
        // Also where `bench` keeps its results, so that everything that reads a measured
        // speed finds this one.
        if let Some(b) = &self.bench {
            loadmaster_state::bench::insert(db, &bench::stored_run(b, self.record.at))?;
        }
        Ok(())
    }
}

fn run_parts(
    a: &Args,
    model: &ModelInfo,
    parts: &[PartName],
    say: &mut dyn FnMut(String),
    cancelled: &dyn Fn() -> bool,
) -> anyhow::Result<Tested> {
    let bed = Bed::new("test", model, &a.hw, a.unsafe_unified)?;
    let plan = bed.plan(model, a.ctx)?;
    bed.check_safe(&plan)?;
    let name = bench::model_name(model);
    let mut record = Record {
        at: bench::unix_now(),
        model: name.clone(),
        quant: model.quant.to_string(),
        path: super::model_key(&model.path),
        gpu: loadmaster_plan::explain::hw_label(&[&bed.gpu]),
        runtime: "llama.cpp".into(),
        runtime_build: None,
        ctx: plan.ctx,
        verdict: String::new(),
        parts: Vec::new(),
    };

    let mut argv = plan.argv.clone();
    argv[0] = a.runtime_bin.clone();
    // llama-server prints its buffer sizes only at this verbosity (ADR 0010).
    argv.extend(["-lv".into(), "4".into()]);
    let dir = super::state_dir().join("test");
    std::fs::create_dir_all(&dir)?;
    let stamp = loadmaster_probe::time::now().replace([':', '-'], "");
    let log_path = dir.join(format!("{stamp}-ctx{}.log", plan.ctx));
    // On unified memory, stop the load if free RAM falls below the planner's margin.
    let watch = (a.hw.hw_file.is_none() && bed.gpu.memory == MemoryKind::Unified)
        .then(|| bed.snap.host.available_bytes / 100 * UNIFIED_RAM_MARGIN_PCT);

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    let cancelled = &|| cancelled();
    say(format!("load: starting {name} at ctx {}", plan.ctx));
    let timeout = Duration::from_secs(a.timeout);
    let running = match launch(&argv, &log_path, timeout, watch, cancelled)? {
        Launch::Ready(r) => r,
        Launch::Ended { .. } if cancelled_by_now(cancelled) => bail!(CANCELLED),
        Launch::Ended { observed, reason } => {
            let why = reason.map_or(String::new(), |r| format!(": {r}"));
            record.parts = vec![part(
                PartName::Load,
                "fail",
                Some(format!("the model did not load ({observed}{why})")),
            )];
            record.verdict = "fail".into();
            say(format!("runtime log: {}", log_path.display()));
            return Ok(Tested {
                record,
                bench: None,
            });
        }
    };

    let client = super::probe::client(&running.base, None);
    let detected = or_cancelled(&rt, cancelled, loadmaster_probe::detect::detect(&client))
        .context(CANCELLED)?;
    record.runtime.clone_from(&detected.runtime);
    record.runtime_build.clone_from(&detected.version);
    // llama-server serves one model and answers to any name.
    let served = detected.models.first().cloned().unwrap_or(name);
    let captures = super::probe::capture_dir(&served);
    let opts = Options {
        model: served.clone(),
        expect_template: model.chat_template.as_ref().map(|t| t.blake3.clone()),
        capture_dir: Some(captures.clone()),
        quant: Some(record.quant.clone()),
        ..Options::default()
    };
    let fixtures = fixture::builtin();
    let mut bench_report = None;
    for &p in parts {
        if p != PartName::Load {
            say(format!("{}: testing", p.as_str()));
        }
        let done = match p {
            PartName::Load => {
                let log = std::fs::read(&log_path).unwrap_or_default();
                let log = llama_log::parse(&String::from_utf8_lossy(&log));
                load_part(
                    running.load_seconds,
                    planned_buffers(&plan),
                    real_buffers(&log),
                )
            }
            PartName::Speed if model.is_embedding() => embed_speed_part(
                or_cancelled(&rt, cancelled, embed::speed(&client, &served, REPEAT))
                    .context(CANCELLED)?,
            ),
            PartName::Speed => {
                let set = loadmaster_probe::bench::builtin();
                let work = loadmaster_probe::bench::run(&client, &served, &set, REPEAT as usize);
                match or_cancelled(&rt, cancelled, work).context(CANCELLED)? {
                    Ok(results) => {
                        let context = bench::context_part(&plan, running.load_seconds, results);
                        let done = speed_part(&context);
                        bench_report = Some(bench::report(
                            model,
                            &bed.gpu,
                            &detected,
                            &set,
                            REPEAT,
                            vec![context],
                        ));
                        done
                    }
                    Err(e) => part(p, "fail", Some(e)),
                }
            }
            PartName::Tools | PartName::Output => or_cancelled(
                &rt,
                cancelled,
                probe_part(p, &client, &fixtures, &opts, &detected),
            )
            .context(CANCELLED)?,
        };
        if done.verdict == "fail" && cancelled_by_now(cancelled) {
            bail!(CANCELLED);
        }
        record.parts.push(done);
    }
    // Stop the model before anything is printed or stored.
    drop(running);
    if cancelled() {
        bail!(CANCELLED);
    }
    record.verdict = overall(&record.parts).into();
    if record
        .parts
        .iter()
        .any(|p| p.checks.iter().any(|c| c.outcome == "fail"))
    {
        say(format!(
            "requests and answers of the checks: {}",
            captures.display()
        ));
    }
    if record.verdict != "pass" {
        say(format!("runtime log: {}", log_path.display()));
    }
    Ok(Tested {
        record,
        bench: bench_report,
    })
}

pub(crate) fn num(v: f64) -> String {
    if v >= 100.0 {
        format!("{v:.0}")
    } else {
        format!("{v:.1}")
    }
}

/// The numbers of a part, in one line.
fn numbers(p: &Part) -> String {
    let n = |k: &str| p.number(k);
    let mut out: Vec<String> = Vec::new();
    match p.part.as_str() {
        "load" => {
            out.extend(n("seconds").map(|s| format!("ready in {s:.1} s")));
            if let Some(planned) = n("planned_gpu_bytes") {
                let plan = gib1(planned as u64);
                out.push(match n("real_gpu_bytes") {
                    Some(real) if planned > 0.0 => format!(
                        "{} on the GPU, plan {plan} ({:+.0}%)",
                        gib1(real as u64),
                        // `+ 0.0`: no `-0%`.
                        over_pct(real, planned).round() + 0.0
                    ),
                    Some(real) => format!("{} on the GPU, plan {plan}", gib1(real as u64)),
                    None => format!("GPU memory not measured, plan {plan}"),
                });
            }
        }
        "speed" => {
            if let Some(g) = n("gen_tok_s") {
                let estimate = n("estimate_lo_tok_s").zip(n("estimate_hi_tok_s")).map_or(
                    "no plan estimate".into(),
                    |(lo, hi)| {
                        let x10 = |v: f64| (v * 10.0).round() as u32;
                        let band = loadmaster_plan::speed::band_text((x10(lo), x10(hi)));
                        format!("plan {}", band.trim_end_matches(" tok/s"))
                    },
                );
                out.push(format!("{} tok/s ({estimate})", num(g)));
            }
            out.extend(n("texts_s").map(|t| format!("{} texts/s", num(t))));
            out.extend(n("prompt_tok_s").map(|t| format!("prompt {} tok/s", num(t))));
            out.extend(n("ttft_ms").map(|t| format!("first token {t:.0} ms")));
            out.extend(n("latency_ms").map(|t| format!("one text {t:.0} ms")));
        }
        _ => {
            if let Some((passed, checks)) = n("passed").zip(n("checks")) {
                out.push(format!("{passed} of {checks} checks"));
            }
        }
    }
    out.join(", ")
}

/// The sheet: a line per part, and the verdict.
pub(crate) fn render(r: &Record, style: crate::ui::Style) -> String {
    use std::fmt::Write;
    let paint = |verdict: &str, text: &str| match verdict {
        "pass" => style.green(text),
        "partial" => style.yellow(text),
        _ => style.red(text),
    };
    let date = loadmaster_probe::time::rfc3339(r.at.max(0) as u64);
    let mut o = String::new();
    writeln!(
        o,
        "loadmaster test · {} {} · {} · {}{} · ctx {} · {} UTC",
        r.model,
        r.quant,
        r.gpu,
        r.runtime,
        r.runtime_build
            .as_ref()
            .map_or(String::new(), |b| format!(" {b}")),
        r.ctx,
        date[..16].replace('T', " "),
    )
    .unwrap();
    for p in &r.parts {
        let word = paint(&p.verdict, &format!("{:<7}", p.verdict));
        let line = format!("  {:<7} {word}  {}", p.part, numbers(p));
        writeln!(o, "{}", line.trim_end()).unwrap();
        if let Some(why) = &p.reason {
            writeln!(o, "  {:<7} {:<7}  {}", "", "", style.dim(why)).unwrap();
        }
    }
    let not_pass: Vec<&str> = r
        .parts
        .iter()
        .filter(|p| p.verdict != "pass")
        .map(|p| p.part.as_str())
        .collect();
    let why = if not_pass.is_empty() {
        "every part passed".to_owned()
    } else {
        format!("look at: {}", not_pass.join(", "))
    };
    writeln!(o, "verdict: {} ({why})", paint(&r.verdict, &r.verdict)).unwrap();
    o
}

/// Counts and bytes without a `.0`.
fn number(v: f64) -> Value {
    if v.fract() == 0.0 && v.abs() < 9e15 {
        json!(v as i64)
    } else {
        json!(v)
    }
}

/// The `--json` shape. It has every part: one that did not run has the verdict `not_run`.
fn to_json(r: &Record, stored: Option<&str>) -> Value {
    let parts: Vec<Value> = PartName::ALL
        .iter()
        .map(|name| match r.part(name.as_str()) {
            Some(p) => json!({
                "part": p.part,
                "verdict": p.verdict,
                "reason": p.reason,
                "numbers": p.numbers.iter().map(|(k, v)| (k.clone(), number(*v)))
                    .collect::<serde_json::Map<_, _>>(),
                "checks": p.checks.iter().map(|c| json!({
                    "id": c.id, "core": c.core, "outcome": c.outcome, "detail": c.detail,
                })).collect::<Vec<_>>(),
            }),
            None => json!({
                "part": name.as_str(), "verdict": "not_run", "reason": null,
                "numbers": {}, "checks": [],
            }),
        })
        .collect();
    json!({
        "test": FORMAT,
        "at": r.at,
        "date": loadmaster_probe::time::rfc3339(r.at.max(0) as u64),
        "model": { "name": r.model, "quant": r.quant, "path": r.path },
        "gpu": r.gpu,
        "runtime": r.runtime,
        "runtime_build": r.runtime_build,
        "ctx": r.ctx,
        "verdict": r.verdict,
        "parts": parts,
        "stored": stored,
    })
}

pub fn run(a: Args) -> anyhow::Result<ExitCode> {
    let model = bench::open_local(&a.model, "test")?;
    let (record, stored) = if a.last {
        let found = match a.state.open_existing()? {
            Some(db) => store::latest(&db, &super::model_key(&model.path))?
                .map(|r| (r, Some(db.path().display().to_string()))),
            None => None,
        };
        found.with_context(|| {
            format!(
                "{} is not tested yet; run `loadmaster test {}`",
                a.model,
                loadmaster_plan::emit::shell_join(std::slice::from_ref(&a.model))
            )
        })?
    } else {
        let parts = selected(&a.only, &model)?;
        let stop = Stop::listen()?;
        let done = run_parts(&a, &model, &parts, &mut |s| eprintln!("{s}"), &|| {
            stop.asked()
        })?;
        let mut stored = None;
        if !a.no_store {
            let mut db = a.state.open()?;
            done.store(&mut db)?;
            stored = Some(db.path().display().to_string());
        }
        (done.record, stored)
    };
    if a.json {
        let v = to_json(&record, stored.as_deref());
        println!("{}", serde_json::to_string_pretty(&v)?);
    } else {
        let mut out = render(&record, crate::ui::style());
        if let Some(db) = stored.filter(|_| !a.last) {
            out.push_str(&format!("stored in {db}\n"));
        }
        crate::ui::print(&out);
    }
    Ok(exit_code(&record.verdict))
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    #[test]
    fn every_fixture_has_a_part_and_both_parts_have_a_core_fixture() {
        let of = |name| -> Vec<String> {
            fixture::builtin()
                .into_iter()
                .filter(|f| PartName::of_fixture(&f.id) == name)
                .map(|f| if f.core { format!("{}*", f.id) } else { f.id })
                .collect()
        };
        assert_eq!(
            of(PartName::Tools),
            [
                "template.hash",
                "tool.single*",
                "tool.parallel",
                "tool.nested",
                "tool.result_roundtrip*",
                "stream.tool",
                "reasoning.leak"
            ]
        );
        assert_eq!(
            of(PartName::Output),
            ["schema.strict*", "schema.union", "schema.enum_pattern"]
        );
    }

    #[test]
    fn the_load_part_checks_real_memory_against_the_plan() {
        let verdict = |real| load_part(1.0, 10 * GIB, real).verdict;
        assert_eq!(verdict(Some(8 * GIB)), "pass");
        assert_eq!(verdict(Some(10 * GIB + GIB / 4)), "pass");
        assert_eq!(verdict(Some(11 * GIB)), "partial");
        // Not measured is not a pass.
        assert_eq!(verdict(None), "partial");
    }

    #[test]
    fn real_memory_is_the_sum_of_the_gpu_buffers() {
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/llama-log/");
        let real = |f: &str| {
            let log = std::fs::read_to_string(format!("{root}{f}")).unwrap();
            real_buffers(&llama_log::parse(&log)).map(|b| b >> 20)
        };
        // 4455.35 + 4608.00 + 304.75; the CPU and host buffers do not count.
        assert_eq!(real("cuda-fits.log"), Some(9368));
        assert_eq!(real_buffers(&LoadLog::default()), None);
    }

    #[test]
    fn the_worst_part_is_the_verdict() {
        let parts =
            |v: &[&str]| -> Vec<Part> { v.iter().map(|v| part(PartName::Load, v, None)).collect() };
        assert_eq!(overall(&parts(&["pass", "pass"])), "pass");
        assert_eq!(overall(&parts(&["pass", "partial"])), "partial");
        assert_eq!(overall(&parts(&["partial", "fail", "pass"])), "fail");
    }

    #[test]
    fn the_sheet_has_a_line_and_numbers_per_part() {
        let mut speed = part(
            PartName::Speed,
            "partial",
            Some("slower than the plan's estimate".into()),
        );
        speed.numbers = [
            ("gen_tok_s", 41.2),
            ("prompt_tok_s", 1830.0),
            ("ttft_ms", 35.4),
            ("estimate_lo_tok_s", 95.0),
            ("estimate_hi_tok_s", 150.0),
        ]
        .map(|(k, v)| (k.to_owned(), v))
        .to_vec();
        let mut tools = part(PartName::Tools, "pass", None);
        tools.numbers = vec![("passed".into(), 7.0), ("checks".into(), 7.0)];
        let mut output = part(
            PartName::Output,
            "fail",
            Some("schema.strict: schema_dropped_silent".into()),
        );
        output.numbers = vec![("passed".into(), 0.0), ("checks".into(), 3.0)];
        let r = Record {
            at: 1_798_128_000,
            model: "Qwen3 8B".into(),
            quant: "Q4_K_M".into(),
            path: "/models/q.gguf".into(),
            gpu: "RTX 4090 24 GB".into(),
            runtime: "llama.cpp".into(),
            runtime_build: Some("b6700".into()),
            ctx: 32768,
            verdict: "fail".into(),
            parts: vec![
                load_part(1.234, 9 * GIB, Some(9 * GIB)),
                speed,
                tools,
                output,
            ],
        };
        let plain = crate::ui::Style {
            color: false,
            wrap: false,
        };
        insta::assert_snapshot!(render(&r, plain));
    }
}
