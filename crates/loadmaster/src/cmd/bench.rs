//! `loadmaster bench`: run a model at two or more context sizes, send it the fixed prompt
//! set, and print the measured speed next to the `plan` estimate (ADR 0018). The numbers go
//! to the state database; no prompt text and no model output is stored.

use std::process::ExitCode;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, bail};
use loadmaster_plan::{Error as PlanError, Plan, PlanRequest};
use loadmaster_probe::bench::{self, PromptResult};
use loadmaster_state::bench as store;
use serde::Serialize;

use super::report::{Launch, launch, unified_refusal};

/// The version of the `--json` shape.
const FORMAT: u32 = 1;
/// The short context size of the default pair.
const SHORT_CTX: u32 = 4096;

/// Measure a model's real speed on this machine: time to first token, prompt and
/// generation tok/s and load time, at two or more context sizes, next to the `plan`
/// estimate. It starts the model with llama-server, once per context size.
#[derive(clap::Args)]
pub struct Args {
    /// A .gguf file or a name from `loadmaster scan`.
    model: String,
    /// Context sizes to measure, for example `4096,32768` (default: 4096 and what `plan`
    /// picks).
    #[arg(long, value_delimiter = ',', value_name = "N,N")]
    ctx: Vec<u32>,
    /// Timed requests per prompt. Each printed number is their median.
    #[arg(long, default_value_t = 3, value_parser = clap::value_parser!(u32).range(1..))]
    repeat: u32,
    /// The llama-server to run.
    #[arg(long, default_value = "llama-server")]
    runtime_bin: String,
    /// On unified memory (Apple Silicon), also run plans under the free-RAM safety margin.
    #[arg(long)]
    unsafe_unified: bool,
    /// Seconds to wait for the model to load.
    #[arg(long, default_value_t = 600)]
    timeout: u64,
    /// Print the results as JSON.
    #[arg(long)]
    json: bool,
    /// Do not store the results in the state database.
    #[arg(long)]
    no_store: bool,
    #[command(flatten)]
    state: super::StateArgs,
    #[command(flatten)]
    hw: crate::HwArgs,
}

impl Args {
    /// The arguments that `loadmaster tui` measures with: the defaults of the command.
    pub(crate) fn for_screen(runtime_bin: String, hw: crate::HwArgs) -> Self {
        Args {
            model: String::new(),
            ctx: Vec::new(),
            repeat: 3,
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

#[derive(Serialize)]
pub(crate) struct Report {
    bench: u32,
    pub(crate) model: ModelPart,
    pub(crate) gpu: String,
    pub(crate) runtime: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    runtime_build: Option<String>,
    prompt_set: PromptSetPart,
    /// Timed requests per prompt; each number is their median.
    pub(crate) repeat: u32,
    pub(crate) contexts: Vec<ContextPart>,
    /// The state database the results went to.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) stored: Option<String>,
}

#[derive(Serialize)]
pub(crate) struct ModelPart {
    pub(crate) name: String,
    pub(crate) quant: String,
    path: String,
}

#[derive(Serialize)]
pub(crate) struct PromptSetPart {
    version: u32,
    blake3: String,
}

#[derive(Serialize)]
pub(crate) struct ContextPart {
    pub(crate) ctx: u32,
    pub(crate) load_seconds: f64,
    pub(crate) plan: PlanPart,
    pub(crate) results: Vec<PromptResult>,
}

/// What `plan` said for this context size.
#[derive(Serialize)]
pub(crate) struct PlanPart {
    gpu_bytes: u64,
    n_gpu_layers: u32,
    kv: &'static str,
    /// The estimated generation speed, low and high; `null` when `plan` has no estimate.
    pub(crate) tok_s: Option<[f64; 2]>,
    #[serde(skip)]
    pub(crate) tok_s_x10: Option<(u32, u32)>,
}

/// The context sizes to measure: the ones asked for, or 4096 and what `plan` picks. When
/// `plan` picks 4096 or less, half of it stands in for the short one.
fn context_sizes(
    asked: &[u32],
    planned: impl FnOnce() -> anyhow::Result<u32>,
) -> anyhow::Result<Vec<u32>> {
    let mut sizes = if asked.is_empty() {
        let p = planned()?;
        if p > SHORT_CTX {
            vec![SHORT_CTX, p]
        } else {
            vec![p / 2, p]
        }
    } else {
        asked.to_vec()
    };
    sizes.sort_unstable();
    sizes.dedup();
    if sizes.len() < 2 {
        bail!("bench compares context sizes: pass two or more, for example --ctx 4096,16384");
    }
    if sizes[0] == 0 {
        bail!("a context size cannot be 0");
    }
    Ok(sizes)
}

fn plan_part(p: &Plan) -> PlanPart {
    let est = p
        .speed
        .as_ref()
        .and_then(|s| s.at.first())
        .map(|a| a.tok_s_x10);
    PlanPart {
        gpu_bytes: p.footprint.gpu_bytes,
        n_gpu_layers: p.placement.n_gpu_layers,
        kv: p.kv.flag(),
        tok_s: est.map(|(lo, hi)| [f64::from(lo) / 10.0, f64::from(hi) / 10.0]),
        tok_s_x10: est,
    }
}

/// Where a measured speed is against the estimate.
pub(crate) fn against(measured: Option<f64>, estimate: Option<[f64; 2]>) -> &'static str {
    match (measured, estimate) {
        (Some(m), Some([lo, _])) if m < lo => "below",
        (Some(m), Some([_, hi])) if m > hi => "above",
        (Some(_), Some(_)) => "within",
        _ => "-",
    }
}

fn render(r: &Report, style: crate::ui::Style) -> String {
    use std::fmt::Write;
    let num = |v: Option<f64>| match v {
        Some(x) if x >= 100.0 => format!("{x:.0}"),
        Some(x) => format!("{x:.1}"),
        None => "-".into(),
    };
    let count = |v: Option<u64>| v.map_or("-".into(), |n| n.to_string());
    let mut o = String::new();
    writeln!(
        o,
        "loadmaster bench · {} {} · {} · {}{} · prompt set {} · median of {}",
        r.model.name,
        r.model.quant,
        r.gpu,
        r.runtime,
        r.runtime_build
            .as_ref()
            .map_or(String::new(), |b| format!(" {b}")),
        r.prompt_set.version,
        r.repeat,
    )
    .unwrap();
    let head = [
        "ctx",
        "prompt",
        "tokens in/out",
        "load",
        "first token",
        "prompt tok/s",
        "gen tok/s",
        "plan estimate",
        "",
    ];
    let mut rows: Vec<[String; 9]> = Vec::new();
    for c in &r.contexts {
        for x in &c.results {
            rows.push([
                c.ctx.to_string(),
                x.prompt.clone(),
                format!("{}/{}", count(x.prompt_tokens), count(x.gen_tokens)),
                format!("{:.1} s", c.load_seconds),
                format!("{:.0} ms", x.ttft_ms),
                num(x.prompt_tok_s),
                num(x.gen_tok_s),
                c.plan
                    .tok_s_x10
                    .map_or("-".into(), loadmaster_plan::speed::band_text),
                against(x.gen_tok_s, c.plan.tok_s).into(),
            ]);
        }
    }
    let width = |i: usize| {
        rows.iter()
            .map(|r| r[i].chars().count())
            .chain([head[i].len()])
            .max()
            .unwrap_or(0)
    };
    let line = |cells: &[String; 9]| {
        let mut l = String::new();
        for (i, c) in cells.iter().enumerate() {
            // Names on the left, numbers on the right.
            if i == 1 || i == 8 {
                write!(l, "  {c:<w$}", w = width(i)).unwrap();
            } else {
                write!(l, "  {c:>w$}", w = width(i)).unwrap();
            }
        }
        l.trim_end().to_owned()
    };
    writeln!(o, "{}", style.dim(&line(&head.map(String::from)))).unwrap();
    for row in &rows {
        let l = line(row);
        let l = match row[8].as_str() {
            "below" => l.replace(" below", &style.yellow(" below")),
            "above" | "within" => {
                let w = row[8].as_str();
                l.replace(&format!(" {w}"), &style.green(&format!(" {w}")))
            }
            _ => l,
        };
        writeln!(o, "{l}").unwrap();
    }
    for c in &r.contexts {
        writeln!(
            o,
            "{}",
            style.dim(&format!(
                "  ctx {}: plan {} on the GPU, {} layers, KV {}",
                c.ctx,
                loadmaster_plan::explain::gib1(c.plan.gpu_bytes),
                c.plan.n_gpu_layers,
                c.plan.kv
            ))
        )
        .unwrap();
    }
    if r.contexts.iter().any(|c| c.plan.tok_s.is_some()) {
        writeln!(
            o,
            "{}",
            style.dim(
                "  the estimate is for generation; below, within or above says where gen tok/s is"
            )
        )
        .unwrap();
    }
    if let Some(db) = &r.stored {
        writeln!(o, "stored in {db}").unwrap();
    }
    o
}

fn stored_run(r: &Report, at: i64) -> store::Run {
    let rows = r
        .contexts
        .iter()
        .flat_map(|c| {
            c.results.iter().map(|x| store::Row {
                ctx: c.ctx,
                prompt: x.prompt.clone(),
                load_ms: (c.load_seconds * 1000.0).round() as u64,
                planned_gpu_bytes: c.plan.gpu_bytes,
                estimate_x10: c.plan.tok_s_x10,
                ttft_ms: x.ttft_ms,
                prompt_tokens: x.prompt_tokens,
                gen_tokens: x.gen_tokens,
                prompt_tok_s: x.prompt_tok_s,
                gen_tok_s: x.gen_tok_s,
                source: x.source.as_str().to_owned(),
            })
        })
        .collect();
    store::Run {
        at,
        model: r.model.name.clone(),
        quant: r.model.quant.clone(),
        path: r.model.path.clone(),
        gpu: r.gpu.clone(),
        runtime: r.runtime.clone(),
        runtime_build: r.runtime_build.clone(),
        prompt_set: r.prompt_set.version,
        prompt_digest: r.prompt_set.blake3.clone(),
        repeat: r.repeat,
        rows,
    }
}

pub fn run(a: Args) -> anyhow::Result<ExitCode> {
    refuse_pretend(&a)?;
    let model = super::open_model(&a.model).map_err(|e| {
        if a.model.starts_with("hf://") {
            e.context("bench runs the model, so it must be on disk: download it first")
        } else {
            e
        }
    })?;
    let report = measure(&a, &model, &mut |line| eprintln!("{line}"), &|| false)?;
    if a.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        crate::ui::print(&render(&report, crate::ui::style()));
    }
    Ok(ExitCode::SUCCESS)
}

fn refuse_pretend(a: &Args) -> anyhow::Result<()> {
    if a.hw.pretend.is_some() {
        bail!("--pretend is for planning; bench measures this machine's real hardware");
    }
    Ok(())
}

/// Measure `model` and store the numbers. `say` gets a line for each step; when `cancelled`
/// says so, the runtime is stopped and nothing is stored.
pub(crate) fn measure(
    a: &Args,
    model: &loadmaster_model::ModelInfo,
    say: &mut dyn FnMut(String),
    cancelled: &dyn Fn() -> bool,
) -> anyhow::Result<Report> {
    refuse_pretend(a)?;
    if model.format != loadmaster_model::Format::Gguf {
        bail!("bench runs llama.cpp; pass a GGUF model");
    }
    let snap = super::snapshot(&a.hw)?;
    let gpu = super::pick_gpu(&snap, "auto")?;
    if gpu.name.contains("(pretend)") {
        bail!("this hardware snapshot is a --pretend one; bench measures real hardware");
    }
    let plan_at = |ctx: Option<u32>| -> anyhow::Result<Plan> {
        let req = PlanRequest {
            ctx,
            ..PlanRequest::default()
        };
        match loadmaster_plan::plan(model, &snap, &gpu, &req) {
            Ok(p) => Ok(p),
            Err(PlanError::CannotFit(n)) => bail!(
                "the plan at ctx {} does not fit ({} short); bench only runs plans that fit",
                n.ctx,
                loadmaster_plan::gib(n.short_by)
            ),
            Err(e) => bail!("{e}"),
        }
    };
    let sizes = context_sizes(&a.ctx, || Ok(plan_at(None)?.ctx))?;
    // Plan every size before anything starts, so a size that cannot run stops the bench
    // before the first load.
    let mut plans = Vec::new();
    for ctx in &sizes {
        let p = plan_at(Some(*ctx))?;
        if let Some(why) = unified_refusal(&p)
            && !a.unsafe_unified
        {
            bail!("ctx {ctx}: {why}");
        }
        plans.push(p);
    }
    let set = bench::builtin();
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    let dir = super::state_dir().join("bench");
    std::fs::create_dir_all(&dir)?;
    let stamp = loadmaster_probe::time::now().replace([':', '-'], "");
    let model_name = model.name.clone().unwrap_or_else(|| {
        model
            .path
            .file_stem()
            .map_or("model".into(), |n| n.to_string_lossy().into_owned())
    });
    let mut detected = None;
    let mut contexts = Vec::new();
    for p in &plans {
        let mut argv = p.argv.clone();
        argv[0] = a.runtime_bin.clone();
        let log_path = dir.join(format!("{stamp}-ctx{}.log", p.ctx));
        say(format!("ctx {}: loading {model_name}", p.ctx));
        let timeout = Duration::from_secs(a.timeout);
        let running = match launch(&argv, &log_path, timeout, None, cancelled)? {
            Launch::Ready(r) => r,
            Launch::Ended { .. } if cancelled() => bail!("cancelled; nothing was stored"),
            Launch::Ended { observed, reason } => bail!(
                "ctx {}: the model did not load ({observed}{}); runtime log: {}",
                p.ctx,
                reason.map_or(String::new(), |r| format!(": {r}")),
                log_path.display()
            ),
        };
        let client = super::probe::client(&running.base, None);
        if detected.is_none() {
            detected = Some(rt.block_on(loadmaster_probe::detect::detect(&client)));
        }
        // llama-server serves one model and answers to any name.
        let name = detected
            .as_ref()
            .and_then(|d| d.models.first().cloned())
            .unwrap_or_else(|| model_name.clone());
        say(format!(
            "ctx {}: loaded in {:.1} s, measuring {} prompts x {}",
            p.ctx,
            running.load_seconds,
            set.prompts.len(),
            a.repeat
        ));
        let stop = async {
            while !cancelled() {
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        };
        let results = rt
            .block_on(async {
                tokio::select! {
                    r = bench::run(&client, &name, &set, a.repeat as usize) => Some(r),
                    _ = stop => None,
                }
            })
            .context("cancelled; nothing was stored")?
            .map_err(|e| {
                anyhow::anyhow!("ctx {}: {e}; runtime log: {}", p.ctx, log_path.display())
            })?;
        contexts.push(ContextPart {
            ctx: p.ctx,
            load_seconds: (running.load_seconds * 1000.0).round() / 1000.0,
            plan: plan_part(p),
            results,
        });
        // Stop this load before the next one starts.
        drop(running);
    }
    let detected = detected.context("no context size was measured")?;
    let mut report = Report {
        bench: FORMAT,
        model: ModelPart {
            name: model_name,
            quant: model.quant.to_string(),
            // Absolute, so that a later `plan` or `scan` finds it from any directory.
            path: std::path::absolute(&model.path)
                .unwrap_or_else(|_| model.path.clone())
                .display()
                .to_string(),
        },
        gpu: loadmaster_plan::explain::hw_label(&[&gpu]),
        runtime: detected.runtime,
        runtime_build: detected.version,
        prompt_set: PromptSetPart {
            version: set.version,
            blake3: set.digest.clone(),
        },
        repeat: a.repeat,
        contexts,
        stored: None,
    };
    if !a.no_store {
        let mut db = a.state.open()?;
        let at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs() as i64);
        store::insert(&mut db, &stored_run(&report, at))?;
        report.stored = Some(db.path().display().to_string());
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use loadmaster_probe::bench::Source;

    #[test]
    fn the_default_sizes_are_4096_and_the_planned_one() {
        let sizes = |asked: &[u32], planned| {
            context_sizes(asked, || Ok(planned)).map_err(|e| e.to_string())
        };
        assert_eq!(sizes(&[], 32768), Ok(vec![4096, 32768]));
        assert_eq!(sizes(&[], 4096), Ok(vec![2048, 4096]));
        assert_eq!(sizes(&[16384, 4096, 4096], 0), Ok(vec![4096, 16384]));
        assert!(sizes(&[8192], 0).unwrap_err().contains("two or more"));
    }

    #[test]
    fn the_table_shows_measured_next_to_estimated() {
        let result = |prompt: &str, tokens, ttft_ms, tg| PromptResult {
            prompt: prompt.into(),
            runs: 3,
            ttft_ms,
            prompt_tokens: Some(tokens),
            gen_tokens: Some(128),
            prompt_tok_s: Some(1830.0),
            gen_tok_s: Some(tg),
            source: Source::Backend,
        };
        let context = |ctx, load_seconds, est: (u32, u32), tg| ContextPart {
            ctx,
            load_seconds,
            plan: PlanPart {
                gpu_bytes: 6 << 30,
                n_gpu_layers: 37,
                kv: "q8_0",
                tok_s: Some([f64::from(est.0) / 10.0, f64::from(est.1) / 10.0]),
                tok_s_x10: Some(est),
            },
            results: vec![
                result("short", 24, 35.4, tg),
                result("long", 912, 512.0, tg - 1.5),
            ],
        };
        let report = Report {
            bench: FORMAT,
            model: ModelPart {
                name: "Qwen3 8B".into(),
                quant: "Q4_K_M".into(),
                path: "/models/q.gguf".into(),
            },
            gpu: "RTX 4090 24 GB".into(),
            runtime: "llama.cpp".into(),
            runtime_build: Some("b6700".into()),
            prompt_set: PromptSetPart {
                version: 1,
                blake3: "0".repeat(64),
            },
            repeat: 3,
            contexts: vec![
                context(4096, 1.234, (950, 1500), 120.0),
                context(32768, 2.5, (600, 900), 41.2),
            ],
            stored: Some("/home/u/.loadmaster/state.db".into()),
        };
        let plain = crate::ui::Style {
            color: false,
            wrap: false,
        };
        insta::assert_snapshot!(render(&report, plain));
    }
}
