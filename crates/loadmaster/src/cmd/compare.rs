//! `loadmaster compare`: two to six models side by side, from the numbers loadmaster has:
//! facts from the header, the plan at one common context, and what `test`, `bench` and `up`
//! measured on this machine (ADR 0041). It starts nothing.

use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::bail;
use loadmaster_hw::{Gpu, HwSnapshot};
use loadmaster_lock::Lockfile;
use loadmaster_model::ModelInfo;
use loadmaster_plan::{Error as PlanError, NoFit, Plan, PlanRequest, explain::gib1};
use loadmaster_state::tests::{Part, Record};
use loadmaster_state::{Db, history, tests};
use serde::Serialize;

use super::bench::{model_name, unix_now};
use super::test::num;

/// The version of the `--json` shape.
const FORMAT: u32 = 1;
const USAGE_DAYS: i64 = 30;
const NOT_TESTED: &str = "not tested";

/// Compare models side by side: size, memory, speed and what each one can do. All models
/// are planned at the same context. Measured numbers come from `loadmaster test`, `bench`
/// and `up` on this machine; no model is started.
#[derive(clap::Args)]
pub struct Args {
    /// Two to six models: .gguf files, names from `loadmaster scan`, or `hf://` and
    /// `ollama://` references, also ones that are not downloaded.
    #[arg(required = true, num_args = 2..=6, value_name = "MODEL")]
    models: Vec<String>,
    /// The context size to plan every model at (default: the largest that all models take).
    #[arg(long)]
    ctx: Option<u32>,
    /// Print the rows, and the axes for a chart, as JSON.
    #[arg(long)]
    json: bool,
    /// The lockfile that says under which names `loadmaster up` serves the models.
    #[arg(long, default_value = "models.lock")]
    lock: PathBuf,
    /// Never use the network for a reference: only what is cached.
    #[arg(long)]
    offline: bool,
    #[command(flatten)]
    state: super::StateArgs,
    #[command(flatten)]
    hw: crate::HwArgs,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Better {
    More,
    Less,
}

/// Where a value comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Source {
    /// The model's header.
    Fact,
    /// The plan at the common context.
    Planned,
    /// The plan's estimate, shown because nothing was measured.
    Estimated,
    /// Measured on this machine.
    Measured,
    NotTested,
    /// The model has no such value.
    None,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct Cell {
    pub(crate) text: String,
    value: Option<f64>,
    pub(crate) source: Source,
    /// The better value of the row.
    pub(crate) best: bool,
    /// What the row is judged and scaled by, when it is not `value`.
    #[serde(skip)]
    rank: Option<f64>,
}

impl Cell {
    fn new(source: Source, value: f64, text: impl Into<String>) -> Self {
        Cell {
            text: text.into(),
            value: Some(value),
            source,
            best: false,
            rank: Some(value),
        }
    }

    fn empty(source: Source, text: &str) -> Self {
        Cell {
            text: text.into(),
            value: None,
            source,
            best: false,
            rank: None,
        }
    }

    fn not_tested() -> Self {
        Self::empty(Source::NotTested, NOT_TESTED)
    }

    fn none() -> Self {
        Self::empty(Source::None, "-")
    }
}

#[derive(Debug, Serialize)]
pub(crate) struct Row {
    pub(crate) row: &'static str,
    #[serde(skip)]
    label: &'static str,
    pub(crate) unit: Option<&'static str>,
    /// Which value is better; `null` for a row that is only information.
    better: Option<Better>,
    pub(crate) values: Vec<Cell>,
}

/// One axis of a chart: 0 to 100 per model, and more is always better.
#[derive(Debug, Serialize)]
pub(crate) struct Axis {
    pub(crate) axis: &'static str,
    pub(crate) values: Vec<Option<f64>>,
}

/// The axes for a chart, in order. Each is a row, besides `context` and `capability`.
const AXES: [&str; 9] = [
    "size",
    "memory",
    "speed",
    "first_token",
    "load_time",
    "tools",
    "output",
    "context",
    "capability",
];

#[derive(Serialize)]
struct Head {
    /// The model as it was given.
    model: String,
    name: String,
    quant: String,
    kind: &'static str,
    on_disk: bool,
    /// The context the measured speed was measured at.
    measured_ctx: Option<u32>,
}

/// What was measured for one model on this GPU.
#[derive(Default)]
struct Measured {
    ctx: Option<u32>,
    /// Generation tok/s; for an embedding model, texts/s.
    speed: Option<f64>,
    ttft_ms: Option<f64>,
    load_s: Option<f64>,
    tools: Option<Part>,
    output: Option<Part>,
}

struct Subject {
    arg: String,
    info: ModelInfo,
    on_disk: bool,
    plan: Result<Box<Plan>, Box<NoFit>>,
    measured: Measured,
    /// Requests in the last days; `None` when `models.lock` does not serve the model.
    requests: Option<u64>,
}

/// The newest measured numbers of the model file `key` that are of the GPU `gpu`.
fn measured(db: &Db, key: &str, gpu: &str, ctx: u32) -> anyhow::Result<Measured> {
    let mut m = Measured::default();
    let part = |name: &str| -> anyhow::Result<Option<(Record, Part)>> {
        Ok(tests::latest_with(db, key, name)?
            .filter(|r| r.gpu == gpu)
            .and_then(|r| r.part(name).cloned().map(|p| (r, p))))
    };
    m.tools = part("tools")?.map(|(_, p)| p);
    m.output = part("output")?.map(|(_, p)| p);
    let load = part("load")?;
    let mut load_at = None;
    if let Some((r, p)) = &load {
        m.load_s = p.number("seconds");
        load_at = m.load_s.map(|_| r.at);
    }
    // A test stores its speed as a bench run too, so the newest run has the newest speed.
    if let Some(run) = loadmaster_state::bench::latest(db, key)?.filter(|r| r.gpu == gpu) {
        // The context size that is nearest to the common one.
        if let Some(near) = run
            .rows
            .iter()
            .map(|r| r.ctx)
            .min_by_key(|c| c.abs_diff(ctx))
        {
            let of = |prompt: &str| {
                run.rows
                    .iter()
                    .find(|r| r.ctx == near && r.prompt == prompt)
            };
            m.ctx = Some(near);
            m.speed = of("long").and_then(|r| r.gen_tok_s);
            m.ttft_ms = of("short").map(|r| r.ttft_ms);
            if load_at.is_none_or(|at| run.at >= at)
                && let Some(r) = of("short")
            {
                m.load_s = Some(r.load_ms as f64 / 1000.0);
            }
        }
    }
    // An embedding model generates nothing, so its speed is only in the test record.
    if let Some((r, p)) = part("speed")?
        && let Some(texts) = p.number("texts_s")
    {
        m.ctx = Some(r.ctx);
        m.speed = Some(texts);
        m.ttft_ms = None;
    }
    Ok(m)
}

/// The names under which `lock` serves the model.
fn served_as(lock: &Lockfile, info: &ModelInfo) -> Vec<String> {
    let source = loadmaster_lock::source_string(&info.source, &info.path);
    let key = super::model_key(&info.path);
    lock.models
        .iter()
        .filter(|m| m.source == source || super::model_key(m.source.as_ref()) == key)
        .map(|m| m.name.clone())
        .collect()
}

/// Parameters that work on each token: a mixture-of-experts model uses some of its experts.
/// An expert is three matrices of `n_ff_exp` by `n_embd`. When the header does not give
/// `n_ff_exp`, the share of the experts is that of their bytes.
fn active_params(m: &ModelInfo) -> f64 {
    let total = m.n_params as f64;
    let (Some(n), Some(used)) = (m.n_expert.filter(|n| *n > 1), m.n_expert_used) else {
        return total;
    };
    let idle = 1.0 - f64::from(used.min(n)) / f64::from(n);
    let experts = match m.n_ff_exp {
        Some(ff) => {
            let layers = m.layers.iter().filter(|l| l.expert_bytes > 0).count();
            layers as f64 * f64::from(n) * 3.0 * f64::from(ff) * f64::from(m.n_embd)
        }
        None => {
            let bytes: u64 = m.layers.iter().map(|l| l.expert_bytes).sum();
            total * bytes as f64 / (m.weight_bytes as f64).max(1.0)
        }
    };
    total - experts.min(total) * idle
}

fn check_cell(p: Option<&Part>, embedding: bool) -> Cell {
    if embedding {
        return Cell::none();
    }
    let Some(p) = p else {
        return Cell::not_tested();
    };
    let (passed, checks) = (
        p.number("passed").unwrap_or(0.0),
        p.number("checks").unwrap_or(0.0),
    );
    let share = if checks > 0.0 {
        100.0 * passed / checks
    } else {
        0.0
    };
    let mut c = Cell::new(
        Source::Measured,
        (share * 10.0).round() / 10.0,
        format!("{} {passed}/{checks}", p.verdict),
    );
    // The verdict counts first: `partial` means that the core checks pass.
    let verdict = match p.verdict.as_str() {
        "pass" => 2.0,
        "partial" => 1.0,
        _ => 0.0,
    };
    c.rank = Some(verdict * 1000.0 + share);
    c
}

/// The plan's speed estimate at its first context fill, as `bench` compares it.
fn estimate(s: &Subject) -> Option<(u32, u32)> {
    let plan = s.plan.as_ref().ok()?;
    plan.speed.as_ref()?.at.first().map(|a| a.tok_s_x10)
}

fn speed_row(subjects: &[Subject]) -> Row {
    let measured = all_measured(subjects);
    // Texts per second and tokens per second do not compare.
    let embeddings = subjects.iter().filter(|s| s.info.is_embedding()).count();
    let mixed = embeddings != 0 && embeddings != subjects.len();
    let values = subjects
        .iter()
        .map(|s| {
            let mid = estimate(s).map(|(lo, hi)| (f64::from(lo) + f64::from(hi)) / 20.0);
            let mut cell = match (s.measured.speed, estimate(s)) {
                (Some(v), _) => {
                    let unit = if s.info.is_embedding() {
                        "texts/s"
                    } else {
                        "tok/s"
                    };
                    Cell::new(Source::Measured, v, format!("{} {unit}", num(v)))
                }
                (None, Some(band)) if !s.info.is_embedding() => Cell::new(
                    Source::Estimated,
                    mid.unwrap_or(0.0),
                    format!("~{} (estimate)", loadmaster_plan::speed::band_text(band)),
                ),
                _ => Cell::not_tested(),
            };
            // Like with like: measured numbers when every model has one, else estimates.
            cell.rank = match (mixed, measured) {
                (true, _) => None,
                (false, true) => s.measured.speed,
                (false, false) => mid.filter(|_| !s.info.is_embedding()),
            };
            cell
        })
        .collect();
    Row {
        row: "speed",
        label: "speed",
        unit: Some(if embeddings == subjects.len() {
            "texts/s"
        } else {
            "tok/s"
        }),
        better: Some(Better::More),
        values,
    }
}

fn rows(subjects: &[Subject]) -> Vec<Row> {
    let row = |row, label, unit, better, cell: &dyn Fn(&Subject) -> Cell| Row {
        row,
        label,
        unit,
        better,
        values: subjects.iter().map(cell).collect(),
    };
    let footprint = |s: &Subject| match &s.plan {
        Ok(p) => (p.footprint.gpu_bytes, p.footprint.host_bytes),
        Err(n) => (n.closest.gpu_bytes, n.closest.host_bytes),
    };
    let size =
        |s: &Subject| s.info.weight_bytes + s.info.mmproj.as_ref().map_or(0, |m| m.weight_bytes);
    let or_not_tested = |v: Option<f64>, text: &dyn Fn(f64) -> String| match v {
        Some(v) => Cell::new(Source::Measured, v, text(v)),
        None => Cell::not_tested(),
    };
    let mut out = vec![
        row("params", "parameters", None, None, &|s| {
            let n = s.info.n_params as f64;
            Cell::new(Source::Fact, n, format!("{:.1} B", n / 1e9))
        }),
        row("active_params", "active per token", None, None, &|s| {
            let n = active_params(&s.info).round();
            let about = if s.info.is_moe() { "~" } else { "" };
            Cell::new(Source::Fact, n, format!("{about}{:.1} B", n / 1e9))
        }),
        row("quant", "quant", Some("bits/weight"), None, &|s| {
            let bits = s.info.weight_bytes as f64 * 8.0 / (s.info.n_params as f64).max(1.0);
            Cell::new(
                Source::Fact,
                (bits * 100.0).round() / 100.0,
                format!("{} ({bits:.1} bits)", s.info.quant),
            )
        }),
        row(
            "trained_ctx",
            "trained context",
            Some("tokens"),
            None,
            &|s| {
                let n = s.info.n_ctx_train;
                Cell::new(Source::Fact, f64::from(n), n.to_string())
            },
        ),
        row(
            "size",
            "file size",
            Some("bytes"),
            Some(Better::Less),
            &|s| Cell::new(Source::Fact, size(s) as f64, gib1(size(s))),
        ),
        row(
            "memory",
            "memory",
            Some("bytes"),
            Some(Better::Less),
            &|s| {
                let (gpu, host) = footprint(s);
                Cell::new(Source::Planned, (gpu + host) as f64, gib1(gpu + host))
            },
        ),
        row("gpu_memory", "  on the GPU", Some("bytes"), None, &|s| {
            let (gpu, _) = footprint(s);
            Cell::new(Source::Planned, gpu as f64, gib1(gpu))
        }),
        row("fit", "fit", None, Some(Better::More), &|s| {
            let (value, text) = match &s.plan {
                Ok(p) if p.placement.is_full(s.info.n_layer) => (2.0, "GPU".to_owned()),
                Ok(_) => (1.0, "GPU + CPU".to_owned()),
                Err(n) => (0.0, format!("no, {} short", gib1(n.short_by))),
            };
            Cell::new(Source::Planned, value, text)
        }),
    ];
    out.push(speed_row(subjects));
    out.extend([
        row(
            "first_token",
            "first token",
            Some("ms"),
            Some(Better::Less),
            &|s| {
                if s.info.is_embedding() {
                    return Cell::none();
                }
                or_not_tested(s.measured.ttft_ms, &|v| format!("{v:.0} ms"))
            },
        ),
        row(
            "load_time",
            "load time",
            Some("s"),
            Some(Better::Less),
            &|s| or_not_tested(s.measured.load_s, &|v| format!("{v:.1} s")),
        ),
        row(
            "tools",
            "tool calls",
            Some("% of checks"),
            Some(Better::More),
            &|s| check_cell(s.measured.tools.as_ref(), s.info.is_embedding()),
        ),
        row(
            "output",
            "structured output",
            Some("% of checks"),
            Some(Better::More),
            &|s| check_cell(s.measured.output.as_ref(), s.info.is_embedding()),
        ),
        row("requests", "requests, 30 days", None, None, &|s| {
            s.requests.map_or_else(Cell::none, |n| {
                Cell::new(Source::Measured, n as f64, n.to_string())
            })
        }),
    ]);
    // A measured speed beside an estimate: neither is marked.
    let some_tested =
        subjects.iter().any(|s| s.measured.speed.is_some()) && !all_measured(subjects);
    for r in &mut out {
        if r.row != "speed" || !some_tested {
            mark(r);
        }
    }
    out
}

fn all_measured(subjects: &[Subject]) -> bool {
    subjects.iter().all(|s| s.measured.speed.is_some())
}

/// Mark the better values of a row: the best one, and any that equal it. Nothing is marked
/// when fewer than two models have a value, or when all are equal.
fn mark(r: &mut Row) {
    let Some(better) = r.better else { return };
    let ranks: Vec<f64> = r.values.iter().filter_map(|c| c.rank).collect();
    let (min, max) = ranks
        .iter()
        .fold((f64::MAX, f64::MIN), |(lo, hi), v| (lo.min(*v), hi.max(*v)));
    if ranks.len() < 2 || min == max {
        return;
    }
    let best = match better {
        Better::More => max,
        Better::Less => min,
    };
    for c in &mut r.values {
        c.best = c.rank == Some(best);
    }
}

/// `values` on a scale from 0 to 100, where the best is 100 and the others are in proportion
/// to it: half the speed, or twice the memory, is 50.
fn scale(values: &[Option<f64>], better: Better) -> Vec<Option<f64>> {
    let known = values.iter().flatten().copied();
    let best = match better {
        Better::More => known.fold(0.0, f64::max),
        Better::Less => known.fold(f64::MAX, f64::min),
    };
    values
        .iter()
        .map(|v| {
            v.map(|v| {
                let share = match better {
                    Better::More if best > 0.0 => v / best,
                    Better::More => 0.0,
                    Better::Less if v > 0.0 => best / v,
                    Better::Less => 1.0,
                };
                (share * 1000.0).round() / 10.0
            })
        })
        .collect()
}

fn axes(subjects: &[Subject], rows: &[Row]) -> Vec<Axis> {
    AXES.iter()
        .filter_map(|name| {
            let of = |f: &dyn Fn(&ModelInfo) -> f64| -> Vec<Option<f64>> {
                subjects.iter().map(|s| Some(f(&s.info))).collect()
            };
            let known = match *name {
                "context" => Some(scale(&of(&|m| f64::from(m.n_ctx_train)), Better::More)),
                // The part of the score (ADR 0035), which is on this scale already.
                "capability" => Some(of(&|m| {
                    let bits = m.weight_bytes as f64 * 800.0 / (m.n_params as f64).max(1.0);
                    f64::from(loadmaster_plan::score::capability(m.n_params, bits as u32))
                })),
                _ => None,
            };
            if let Some(values) = known {
                return Some(Axis { axis: name, values });
            }
            let r = rows.iter().find(|r| r.row == *name)?;
            let values = match *name {
                // Already a share of all checks, the same for every comparison.
                "tools" | "output" => r.values.iter().map(|c| c.value).collect(),
                _ => {
                    let ranks: Vec<_> = r.values.iter().map(|c| c.rank).collect();
                    scale(&ranks, r.better?)
                }
            };
            Some(Axis { axis: name, values })
        })
        .collect()
}

/// The commands that fill the rows that say `not tested`.
fn commands(subjects: &[Subject], rows: &[Row]) -> Vec<String> {
    let mut out = Vec::new();
    for (i, s) in subjects.iter().enumerate() {
        let missing = rows.iter().any(|r| {
            r.values[i].source == Source::NotTested || r.values[i].source == Source::Estimated
        });
        // `test` runs GGUF models only.
        if missing && s.info.format == loadmaster_model::Format::Gguf {
            let model = loadmaster_plan::emit::shell_join(std::slice::from_ref(&s.arg));
            if !s.on_disk {
                out.push(format!("lm pull {model}"));
            }
            out.push(format!("lm test {model}"));
        }
    }
    out.dedup();
    out
}

/// What the reader must know about the numbers.
fn notes(subjects: &[Subject], names: &[String], ctx: u32, pretend: bool) -> Vec<String> {
    let mut out = Vec::new();
    if subjects.iter().any(|s| s.measured.speed.is_some()) && !all_measured(subjects) {
        out.push(
            "speed has no mark, because not every model has a measured one; the chart axis uses the estimates".into(),
        );
    }
    for (s, name) in subjects.iter().zip(names) {
        if let Some(at) = s.measured.ctx.filter(|c| *c != ctx) {
            out.push(format!("{name} was measured at ctx {at}"));
        }
    }
    if pretend {
        out.push("--pretend: numbers measured on this machine are not shown".into());
    }
    out
}

/// The column titles: the names, with the quant when two names are the same.
fn titles(subjects: &[Subject]) -> Vec<String> {
    let names: Vec<String> = subjects.iter().map(|s| model_name(&s.info)).collect();
    names
        .iter()
        .zip(subjects)
        .map(|(n, s)| {
            if names.iter().filter(|x| *x == n).count() > 1 {
                format!("{n} {}", s.info.quant)
            } else {
                n.clone()
            }
        })
        .collect()
}

fn table(names: &[String], rows: &[Row], style: crate::ui::Style) -> String {
    use std::fmt::Write;
    let label_w = rows.iter().map(|r| r.label.len()).max().unwrap_or(0);
    let cell = |c: &Cell| {
        if c.best {
            format!("{} ✓", c.text)
        } else {
            c.text.clone()
        }
    };
    let widths: Vec<usize> = names
        .iter()
        .enumerate()
        .map(|(i, n)| {
            rows.iter()
                .map(|r| cell(&r.values[i]).chars().count())
                .chain([n.chars().count()])
                .max()
                .unwrap_or(0)
        })
        .collect();
    let mut o = String::new();
    let mut head = format!("{:label_w$}", "");
    for (n, w) in names.iter().zip(&widths) {
        write!(head, "  {n:<w$}").unwrap();
    }
    writeln!(o, "{}", style.dim(head.trim_end())).unwrap();
    for r in rows {
        let mut line = format!("{:label_w$}", r.label);
        let last = r.values.len() - 1;
        for (i, (c, w)) in r.values.iter().zip(&widths).enumerate() {
            let text = cell(c);
            // Pad outside the style, and not at the end of the line.
            let pad = if i == last {
                0
            } else {
                w - text.chars().count()
            };
            let text = if c.best {
                style.green(&text)
            } else if c.source == Source::NotTested {
                style.dim(&text)
            } else {
                text
            };
            write!(line, "  {text}{:pad$}", "").unwrap();
        }
        writeln!(o, "{line}").unwrap();
    }
    o
}

/// The machine and the files that a comparison reads.
pub(crate) struct Place {
    pub(crate) snap: HwSnapshot,
    /// The GPUs of the plans.
    pub(crate) gpu: Gpu,
    pub(crate) extra_gpus: Vec<Gpu>,
    /// Not this machine: what was measured here does not count.
    pub(crate) pretend: bool,
    /// The common context; `None` for the largest that all models take.
    pub(crate) ctx: Option<u32>,
    pub(crate) lock: PathBuf,
    pub(crate) state: super::StateArgs,
}

/// Models side by side: what the table, `--json` and the view of the TUI show.
pub(crate) struct Compared {
    heads: Vec<Head>,
    pub(crate) gpus: String,
    pub(crate) ctx: u32,
    /// The titles of the models, each one different.
    pub(crate) names: Vec<String>,
    pub(crate) rows: Vec<Row>,
    pub(crate) axes: Vec<Axis>,
    pub(crate) notes: Vec<String>,
    commands: Vec<String>,
}

/// Compare models that are each given as an argument and a header.
pub(crate) fn compare(models: Vec<(String, ModelInfo)>, at: &Place) -> anyhow::Result<Compared> {
    let plan = |m: &ModelInfo, ctx: Option<u32>| {
        let req = PlanRequest {
            ctx,
            runtime: super::default_runtime(m),
            extra_gpus: at.extra_gpus.clone(),
            ..PlanRequest::default()
        };
        match loadmaster_plan::plan(m, &at.snap, &at.gpu, &req) {
            Ok(p) => Ok(Ok(Box::new(p))),
            Err(PlanError::CannotFit(n)) => Ok(Err(n)),
            Err(e) => Err(anyhow::Error::from(e).context(model_name(m))),
        }
    };
    let ctx = match at.ctx {
        Some(c) => c,
        None => {
            // What `plan` picks for a model is the largest context it takes on this machine.
            // A model that does not fit at all does not hold the others back.
            let mut largest = Vec::new();
            for (_, m) in &models {
                largest.extend(plan(m, None)?.ok().map(|p| p.ctx));
            }
            largest.into_iter().min().unwrap_or_else(|| {
                let trained = models.iter().map(|(_, m)| m.n_ctx_train).min();
                trained
                    .unwrap_or(0)
                    .clamp(1, loadmaster_plan::MIN_DEFAULT_CTX)
            })
        }
    };

    let db = at.state.open_existing()?;
    let lock = if at.lock.exists() {
        Some(Lockfile::load(&at.lock)?)
    } else {
        None
    };
    let now = unix_now();
    let usage = match &db {
        Some(db) => history::summaries(db, now - USAGE_DAYS * 24 * 3600, now)?,
        None => Vec::new(),
    };
    // `test` and `bench` run on one GPU, and name it like this.
    let label = loadmaster_plan::explain::hw_label(&[&at.gpu]);
    let mut subjects = Vec::new();
    for (arg, info) in models {
        let on_disk = info.path.exists();
        let measured = match &db {
            Some(db) if on_disk && !at.pretend => {
                measured(db, &super::model_key(&info.path), &label, ctx)?
            }
            _ => Measured::default(),
        };
        let names = lock
            .as_ref()
            .map(|l| served_as(l, &info))
            .unwrap_or_default();
        let requests = (!names.is_empty()).then(|| {
            let of_model = usage.iter().filter(|u| names.contains(&u.model));
            of_model.map(|u| u.requests).sum()
        });
        subjects.push(Subject {
            plan: plan(&info, Some(ctx))?,
            arg,
            info,
            on_disk,
            measured,
            requests,
        });
    }

    let names = titles(&subjects);
    let rows = rows(&subjects);
    let gpus: Vec<_> = std::iter::once(&at.gpu).chain(&at.extra_gpus).collect();
    Ok(Compared {
        heads: subjects
            .iter()
            .map(|s| Head {
                model: s.arg.clone(),
                name: model_name(&s.info),
                quant: s.info.quant.to_string(),
                kind: s.info.kind_label(),
                on_disk: s.on_disk,
                measured_ctx: s.measured.ctx,
            })
            .collect(),
        gpus: loadmaster_plan::explain::hw_label(&gpus),
        ctx,
        axes: axes(&subjects, &rows),
        notes: notes(&subjects, &names, ctx, at.pretend),
        commands: commands(&subjects, &rows),
        names,
        rows,
    })
}

pub fn run(a: Args) -> anyhow::Result<ExitCode> {
    let snap = super::snapshot(&a.hw)?;
    // The same GPUs as `plan`.
    let (gpu, extra_gpus) = super::pick_gpus(&snap, "auto")?;
    let mut models = Vec::new();
    for arg in &a.models {
        match super::open_target(arg, a.offline, true)? {
            super::Target::Model(m, _) => models.push((arg.clone(), *m)),
            super::Target::Repo { spec, files } => {
                let quants = loadmaster_store::quants::repo_quants(&files);
                let names: Vec<_> = quants.iter().map(|q| q.file.as_str()).collect();
                bail!(
                    "{arg} has more than one model file; name one, as hf://{}/FILE: {}",
                    spec.repo,
                    names.join(", ")
                );
            }
        }
    }
    let at = Place {
        pretend: a.hw.pretend.is_some() || gpu.name.contains("(pretend)"),
        snap,
        gpu,
        extra_gpus,
        ctx: a.ctx,
        lock: a.lock,
        state: a.state,
    };
    let c = compare(models, &at)?;
    if a.json {
        let v = serde_json::json!({
            "compare": FORMAT,
            "gpu": c.gpus,
            "ctx": c.ctx,
            "models": c.heads,
            "rows": c.rows,
            "axes": c.axes,
            "notes": c.notes,
            "commands": c.commands,
        });
        println!("{}", serde_json::to_string_pretty(&v)?);
        return Ok(ExitCode::SUCCESS);
    }
    let style = crate::ui::style();
    let mut o = format!("loadmaster compare · {} · ctx {}\n", c.gpus, c.ctx);
    o.push_str(&table(&c.names, &c.rows, style));
    o.push_str(&format!("{}\n", style.dim("✓ = the better value")));
    for n in c.notes {
        o.push_str(&format!("{}\n", style.dim(&n)));
    }
    if !c.commands.is_empty() {
        o.push_str("to measure what is not tested:\n");
        for c in c.commands {
            o.push_str(&format!("  {c}\n"));
        }
    }
    crate::ui::print(&o);
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod scaling {
    use super::*;

    #[test]
    fn the_scale_is_in_proportion_and_more_is_better() {
        let v = [Some(10.0), Some(20.0), None];
        assert_eq!(scale(&v, Better::More), [Some(50.0), Some(100.0), None]);
        assert_eq!(scale(&v, Better::Less), [Some(100.0), Some(50.0), None]);
        // Nearly the same stays nearly the same: not 0 against 100.
        let near = scale(&[Some(100.0), Some(99.0)], Better::More);
        assert_eq!(near, [Some(100.0), Some(99.0)]);
        assert_eq!(scale(&[None, None], Better::Less), [None, None]);
        assert_eq!(scale(&[Some(0.0), Some(0.0)], Better::More), [Some(0.0); 2]);
    }

    #[test]
    fn the_better_value_is_marked_when_there_is_one() {
        let best = |values: &[Option<f64>], better| -> Vec<bool> {
            let cell = |v: &Option<f64>| match v {
                Some(v) => Cell::new(Source::Fact, *v, ""),
                None => Cell::not_tested(),
            };
            let mut r = Row {
                row: "x",
                label: "x",
                unit: None,
                better,
                values: values.iter().map(cell).collect(),
            };
            mark(&mut r);
            r.values.iter().map(|c| c.best).collect()
        };
        let less = Some(Better::Less);
        assert_eq!(best(&[Some(1.0), Some(2.0)], less), [true, false]);
        assert_eq!(
            best(&[Some(1.0), Some(2.0), Some(1.0)], less),
            [true, false, true]
        );
        // All equal, only one known, or a row that is information: no mark.
        assert_eq!(best(&[Some(1.0), Some(1.0)], less), [false, false]);
        assert_eq!(best(&[Some(1.0), None], less), [false, false]);
        assert_eq!(best(&[Some(1.0), Some(2.0)], None), [false, false]);
    }

    #[test]
    fn a_partial_verdict_is_better_than_a_fail_with_more_checks() {
        let part = |verdict: &str, passed| Part {
            part: "tools".into(),
            verdict: verdict.into(),
            reason: None,
            numbers: vec![("passed".into(), passed), ("checks".into(), 7.0)],
            checks: Vec::new(),
        };
        let rank = |v, n| check_cell(Some(&part(v, n)), false).rank;
        assert!(rank("partial", 2.0) > rank("fail", 6.0));
        assert!(rank("fail", 6.0) > rank("fail", 2.0));
        assert_eq!(check_cell(None, false).text, NOT_TESTED);
        assert_eq!(check_cell(None, true).text, "-");
    }
}
