use std::borrow::Borrow;
use std::process::ExitCode;

use loadmaster_plan::score::{Goal, Inputs, Score};
use loadmaster_plan::speed::{Source, Speed};
use loadmaster_plan::{Error, PlanRequest, explain};
use serde::Serialize;

use super::measured::{Known, speed_cell};
use crate::PlanArgs;

/// `--json` output: one object whatever the outcome.
#[derive(Serialize)]
#[serde(tag = "result", rename_all = "snake_case")]
enum JsonOut<'a> {
    Fits { plan: &'a loadmaster_plan::Plan },
    CannotFit { no_fit: &'a loadmaster_plan::NoFit },
}

pub fn run(args: PlanArgs) -> anyhow::Result<ExitCode> {
    let gguf = args.runtime == crate::Runtime::LlamaCpp;
    let (model, sha256) = match super::open_target(&args.model, args.offline, gguf)? {
        super::Target::Model(m, sha) => (*m, sha),
        super::Target::Repo { spec, files } => return repo_table(&args, &spec, &files),
    };
    let snap = super::snapshot(&args.hw)?;
    let (gpu, extra_gpus) = super::pick_gpus(&snap, &args.gpu)?;

    let req = PlanRequest {
        ctx: args.ctx,
        runtime: args.runtime.into(),
        mmproj_offload: !args.no_mmproj_offload,
        extra_gpus,
        parallel: args.parallel.unwrap_or_default(),
        ..PlanRequest::default()
    };
    let gpus: Vec<&_> = std::iter::once(&gpu).chain(&req.extra_gpus).collect();
    let known = Known::load(&args.speed, &gpus);
    let measured = match &sha256 {
        // Only the header was read: the file may still be on disk, under its hash.
        Some(sha) => known.of_sha(Some(sha)),
        None => known.of_path(&model.path),
    };
    let req = known.request(&req, measured);
    match loadmaster_plan::plan(&model, &snap, &gpu, &req) {
        Ok(p) => {
            if args.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&JsonOut::Fits { plan: &p })?
                );
            } else if args.command {
                println!("{}", loadmaster_plan::emit::command(&p));
            } else if args.explain {
                crate::ui::print(&explain::explain(&p, crate::ui::style()));
            } else {
                crate::ui::print(&explain::summary(&p, crate::ui::style()));
            }
            Ok(ExitCode::SUCCESS)
        }
        Err(Error::CannotFit(n)) => {
            if args.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&JsonOut::CannotFit { no_fit: &n })?
                );
            } else if !args.command {
                crate::ui::print(&explain::no_fit(&n, args.explain, crate::ui::style()));
            }
            Ok(ExitCode::from(1))
        }
        Err(e) => Err(e.into()),
    }
}

pub(crate) use loadmaster_store::quants::{RepoQuant, repo_quants};

#[derive(Debug, Clone, Serialize)]
pub(crate) struct RepoRow {
    pub(crate) quant: String,
    pub(crate) file: String,
    pub(crate) size_bytes: u64,
    /// `gpu`, `offload` or `no`.
    pub(crate) fit: &'static str,
    pub(crate) ctx: u32,
    pub(crate) kv: Option<&'static str>,
    pub(crate) gpu_bytes: u64,
    /// Bytes over budget when it does not fit.
    pub(crate) short_by: Option<u64>,
    /// False when sized from the file size, not the file's own header.
    pub(crate) exact: bool,
    /// Estimated generation tok/s x10 at the planned context.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) tok_s_x10: Option<(u32, u32)>,
    /// The same at 4k context (or the planned one, if shorter): the weights' speed, which
    /// [`best_fit`] judges.
    #[serde(skip)]
    pub(crate) short_tok_s_x10: Option<(u32, u32)>,
    /// Where the speed comes from, when it is more than an estimate.
    #[serde(skip_serializing_if = "Source::is_estimated")]
    pub(crate) speed_source: Source,
    /// `gpu` or `host`: the budget that is exceeded when it does not fit.
    #[serde(skip)]
    pub(crate) limit: Option<&'static str>,
    /// Parameters that one token uses, for a mixture-of-experts model.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) params_active: Option<u64>,
    /// Layers whose expert weights stay in RAM while every layer runs on the GPU
    /// (llama.cpp `--n-cpu-moe`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) n_cpu_moe: Option<u32>,
    /// GPU memory and RAM that the plan takes.
    #[serde(skip)]
    pub(crate) memory_bytes: u64,
    /// What a download brings: every part, and the projector.
    #[serde(skip)]
    pub(crate) files: Vec<loadmaster_store::remote::RemoteFile>,
    /// What its score is made from (ADR 0035), when it fits.
    #[serde(skip)]
    pub(crate) rated: Option<Inputs>,
}

/// The FIT cell of a plan that has experts on the CPU.
pub(crate) const EXPERTS_ON_CPU: &str = "experts on CPU";

/// Under a table that has [`EXPERTS_ON_CPU`] in it.
pub(crate) const EXPERTS_NOTE: &str = "experts on CPU = every layer runs on the GPU, and expert weights stay in RAM (--n-cpu-moe); each token reads only a few of them\n";

/// `gpu`, `offload`, `no`, or that the experts are on the CPU.
pub(crate) fn fit_label(fit: &'static str, n_cpu_moe: Option<u32>) -> &'static str {
    n_cpu_moe.map_or(fit, |_| EXPERTS_ON_CPU)
}

impl RepoRow {
    pub(crate) fn score(&self, goal: Goal) -> Option<Score> {
        self.rated.as_ref().map(|i| i.score(goal))
    }
}

/// Every GGUF quant of a Hub repo planned on this hardware: the base quant (Q4_K_M, else
/// the median) from its own header, the others from it scaled to their file size.
pub(crate) struct RepoPlan {
    pub(crate) model: loadmaster_model::ModelInfo,
    pub(crate) base: RepoQuant,
    pub(crate) rows: Vec<RepoRow>,
    /// The base quant's plan warnings (the model's own when it does not fit): what
    /// `plan hf://org/repo/file.gguf` would print for it.
    pub(crate) warnings: Vec<loadmaster_plan::Warning>,
}

/// Below this many tokens per second at 4k context, even at the fast end of its estimate, a
/// quant crawls.
pub(crate) const MIN_TOK_S: u32 = 5;

/// Scores this close are the same: the estimates behind them cannot tell two quants of one
/// model apart, so the larger (more precise) one wins.
pub(crate) const SAME_SCORE: u32 = 2;

/// The quant to recommend, from rows sorted smallest first: the largest whose score is within
/// [`SAME_SCORE`] points of the best. Quants that run entirely on the GPU at a usable speed
/// (the fast end of the 4k band at least [`MIN_TOK_S`]) go first, then all on the GPU, then
/// all that run. 4k, not the planned context: a long KV cache slows every quant alike, while
/// the weights decide which one crawls.
pub(crate) fn best_fit<R: Borrow<RepoRow>>(rows: &[R], goal: Goal) -> Option<usize> {
    let rows: Vec<&RepoRow> = rows.iter().map(Borrow::borrow).collect();
    let usable = |r: &RepoRow| r.short_tok_s_x10.is_none_or(|(_, hi)| hi >= MIN_TOK_S * 10);
    let scores: Vec<Option<u32>> = rows.iter().map(|r| Some(r.score(goal)?.total)).collect();
    let pick = |among: &dyn Fn(&RepoRow) -> bool| {
        let of = |i: usize| scores[i].filter(|_| among(rows[i]));
        let top = (0..rows.len()).filter_map(of).max()?;
        (0..rows.len()).rfind(|&i| of(i).is_some_and(|s| s + SAME_SCORE >= top))
    };
    pick(&|r| r.fit == "gpu" && usable(r))
        .or_else(|| pick(&|r| r.fit == "gpu"))
        .or_else(|| pick(&|_| true))
}

/// One row of a quant table: `m` planned on this hardware. Also the plan's warnings, when
/// it fits. Shared by the Hub quant table and `pull`'s list of Ollama tags.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_row(
    m: &loadmaster_model::ModelInfo,
    quant: &str,
    file: &str,
    size_bytes: u64,
    exact: bool,
    snap: &loadmaster_hw::HwSnapshot,
    gpu: &loadmaster_hw::Gpu,
    req: &PlanRequest,
) -> anyhow::Result<(RepoRow, Option<Vec<loadmaster_plan::Warning>>)> {
    let row = |fit, ctx, kv, gpu_bytes, short_by, speed: Option<&Speed>, limit, rated| RepoRow {
        params_active: m.params_active(),
        n_cpu_moe: None,
        files: Vec::new(),
        memory_bytes: 0,
        quant: quant.to_owned(),
        file: file.to_owned(),
        size_bytes,
        fit,
        ctx,
        kv,
        gpu_bytes,
        short_by,
        exact,
        tok_s_x10: speed.and_then(Speed::shown),
        short_tok_s_x10: speed.and_then(Speed::short),
        speed_source: speed.map(Speed::source).unwrap_or_default(),
        limit,
        rated,
    };
    Ok(match loadmaster_plan::plan(m, snap, gpu, req) {
        Ok(p) => (
            RepoRow {
                memory_bytes: p.footprint.gpu_bytes + p.footprint.host_bytes,
                n_cpu_moe: (p.placement.n_cpu_moe > 0
                    && p.placement.gpu_layer_count(m.n_layer) == m.n_layer)
                    .then_some(p.placement.n_cpu_moe),
                ..row(
                    if p.placement.is_full(m.n_layer) {
                        "gpu"
                    } else {
                        "offload"
                    },
                    p.ctx,
                    Some(p.kv.flag()),
                    p.footprint.gpu_bytes,
                    None,
                    p.speed.as_ref(),
                    None,
                    Some(Inputs::new(m, &p)),
                )
            },
            Some(p.warnings),
        ),
        Err(Error::CannotFit(n)) => (
            row(
                "no",
                n.ctx,
                None,
                n.closest.gpu_bytes,
                Some(n.short_by),
                None,
                Some(n.limit),
                None,
            ),
            None,
        ),
        Err(e) => return Err(e.into()),
    })
}

/// Plan every quant in `files` (one header fetch). Shared by `plan hf://org/repo` and
/// `suggest`.
pub(crate) fn plan_repo_quants(
    hub: &loadmaster_store::remote::Hub,
    spec: &loadmaster_store::remote::Spec,
    files: &[loadmaster_store::remote::RemoteFile],
    snap: &loadmaster_hw::HwSnapshot,
    gpu: &loadmaster_hw::Gpu,
    req: &PlanRequest,
    known: &Known,
) -> anyhow::Result<RepoPlan> {
    let quants = repo_quants(files);
    if quants.is_empty() {
        anyhow::bail!(
            "hf://{}: no GGUF files; for a safetensors repo pass --runtime vllm",
            spec.repo
        );
    }
    let base = quants
        .iter()
        .find(|q| q.label.eq_ignore_ascii_case("Q4_K_M"))
        .unwrap_or(&quants[quants.len() / 2])
        .clone();
    let model = hub.open_gguf(&spec.repo, &spec.rev, &base.file, files)?;
    // The projector's path is the URL that `open_gguf` read its header from.
    let prefix = hub.file_url(&spec.repo, &spec.rev, "");
    let projector = model.mmproj.as_ref().and_then(|m| m.path.to_str());
    let projector = projector.and_then(|p| p.strip_prefix(prefix.as_str()));
    // Header bytes are in the file size but not in the weights.
    let header = files
        .iter()
        .find(|f| f.path == base.file)
        .map_or(0, |f| f.size.saturating_sub(model.weight_bytes));
    let base_weights = base.size.saturating_sub(header).max(1) as f64;
    let mut warnings = loadmaster_plan::common_warnings(&model);
    let rows: Vec<RepoRow> = quants
        .iter()
        .map(|q| -> anyhow::Result<RepoRow> {
            let exact = q.file == base.file;
            let m = if exact {
                model.clone()
            } else {
                let ratio = q.size.saturating_sub(header) as f64 / base_weights;
                loadmaster_plan::alternatives::requantized(&model, &q.label, ratio)
            };
            let sha = files.iter().find(|f| f.path == q.file);
            let sha = sha.and_then(|f| f.sha256.as_deref());
            let req = known.request(req, known.of_sha(sha));
            let (mut row, plan_warnings) =
                plan_row(&m, &q.label, &q.file, q.size, exact, snap, gpu, &req)?;
            if exact && let Some(w) = plan_warnings {
                warnings = w;
            }
            let names = q.parts.iter().map(String::as_str).chain(projector);
            row.files = names
                .filter_map(|n| files.iter().find(|f| f.path == n).cloned())
                .collect();
            Ok(row)
        })
        .collect::<anyhow::Result<_>>()?;
    Ok(RepoPlan {
        model,
        base,
        rows,
        warnings,
    })
}

/// `plan hf://org/repo`: every GGUF quant in the repo against this GPU. One header is
/// fetched and planned exactly; the other quants are that model scaled to their file size.
fn repo_table(
    args: &PlanArgs,
    spec: &loadmaster_store::remote::Spec,
    files: &[loadmaster_store::remote::RemoteFile],
) -> anyhow::Result<ExitCode> {
    if args.runtime != crate::Runtime::LlamaCpp {
        anyhow::bail!(
            "hf://{}: a GGUF repo; plan it with --runtime llama.cpp, or pass a safetensors repo for {}",
            spec.repo,
            loadmaster_plan::Runtime::from(args.runtime).name()
        );
    }
    let snap = super::snapshot(&args.hw)?;
    let (gpu, extra_gpus) = super::pick_gpus(&snap, &args.gpu)?;
    let hw = explain::hw_label(&std::iter::once(&gpu).chain(&extra_gpus).collect::<Vec<_>>());
    let usable: u64 = gpu.usable_bytes + extra_gpus.iter().map(|g| g.usable_bytes).sum::<u64>();
    let req = PlanRequest {
        ctx: args.ctx,
        runtime: args.runtime.into(),
        mmproj_offload: !args.no_mmproj_offload,
        extra_gpus,
        ..PlanRequest::default()
    };
    let gpus: Vec<&_> = std::iter::once(&gpu).chain(&req.extra_gpus).collect();
    let known = Known::load(&args.speed, &gpus);
    let RepoPlan {
        model,
        base,
        rows,
        warnings,
    } = plan_repo_quants(
        &super::hub(args.offline),
        spec,
        files,
        &snap,
        &gpu,
        &req,
        &known,
    )?;
    let any_fit = rows.iter().any(|r| r.fit != "no");
    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "repo": spec.repo,
                "revision": spec.rev,
                "gpu": gpu.name,
                "header_from": base.file,
                "quants": rows,
                "warnings": warnings,
            }))?
        );
    } else {
        let style = crate::ui::style();
        let pick = best_fit(&rows, Goal::Balanced);
        let fit_cell = |r: &RepoRow| {
            let est = if r.exact { "" } else { "~" };
            match r.short_by {
                Some(s) => format!("✗ {est}{} short", explain::gib1(s)),
                None => format!("{est}{}", fit_label(r.fit, r.n_cpu_moe)),
            }
        };
        let ctx_cell = |r: &RepoRow| {
            if r.fit == "no" {
                "-".to_owned()
            } else {
                r.ctx.to_string()
            }
        };
        let speed = rows.iter().any(|r| r.tok_s_x10.is_some());
        let tok_s = |r: &RepoRow| speed_cell(r.tok_s_x10, r.speed_source);
        let w = rows.iter().map(|r| r.quant.len()).max().unwrap_or(5).max(5);
        let fw = rows
            .iter()
            .map(|r| fit_cell(r).chars().count())
            .max()
            .unwrap_or(3)
            .max(3);
        let tw = if speed {
            rows.iter()
                .map(|r| tok_s(r).len())
                .max()
                .unwrap_or(5)
                .max(5)
        } else {
            0
        };
        let mut out = String::new();
        let line = |out: &mut String, cells: [&str; 6]| {
            let mut l = format!(
                "{:<w$}  {:>9}  {:<fw$}  {:>6}  {:<4}",
                cells[0], cells[1], cells[2], cells[3], cells[4]
            );
            if speed {
                l.push_str(&format!("  {:>tw$}", cells[5]));
            }
            out.push_str(l.trim_end());
        };
        out.push_str(&format!(
            "{}  ·  {} quants  ·  {hw}, {} usable\n\n",
            style.bold(&match explain::params(
                model.params_active().map(|_| model.params_total()),
                model.params_active()
            ) {
                Some(p) => format!("{}  ·  {p}", model.name.as_deref().unwrap_or(&spec.repo)),
                None => model.name.clone().unwrap_or_else(|| spec.repo.clone()),
            }),
            rows.len(),
            explain::gib1(usable)
        ));
        line(&mut out, ["QUANT", "SIZE", "FIT", "CTX", "KV", "TOK/S"]);
        out.push('\n');
        for (i, r) in rows.iter().enumerate() {
            let size = explain::gib1(r.size_bytes);
            let fit = fit_cell(r);
            let ctx = ctx_cell(r);
            let speed = tok_s(r);
            let mut row = String::new();
            line(
                &mut row,
                [&r.quant, &size, &fit, &ctx, r.kv.unwrap_or("-"), &speed],
            );
            if Some(i) == pick {
                out.push_str(&style.bold(&format!("{row}  ← best fit")));
            } else if r.fit == "no" {
                out.push_str(&style.dim(&row));
            } else {
                out.push_str(&row);
            }
            out.push('\n');
        }
        out.push('\n');
        if rows.iter().any(|r| !r.exact) {
            out.push_str(&style.dim(&format!(
                "~ = planned from the {} header, scaled to that file's size\n",
                base.label
            )));
        }
        if rows.iter().any(|r| r.n_cpu_moe.is_some()) {
            out.push_str(&style.dim(EXPERTS_NOTE));
        }
        for note in known.notes(rows.iter().map(|r| r.speed_source)).lines() {
            out.push_str(&style.dim(note));
            out.push('\n');
        }
        for w in &warnings {
            out.push_str(&format!("{} {}\n", style.yellow("!"), w.short));
        }
        if let Some(p) = pick
            && let Some(short) = rows[p].short_tok_s_x10
            && rows[p + 1..].iter().any(|r| {
                r.fit == "gpu" && r.short_tok_s_x10.is_some_and(|(_, hi)| hi < MIN_TOK_S * 10)
            })
        {
            out.push_str(&style.dim(&format!(
                "best fit: {} at {} with 4k context; larger quants fit but run under {MIN_TOK_S} tok/s\n",
                rows[p].quant,
                loadmaster_plan::speed::band_text(short)
            )));
        }
        let r = &rows[pick.unwrap_or(0)];
        out.push_str(&format!(
            "exact plan{}: loadmaster plan hf://{}/{}\n",
            if pick.is_some() {
                " for the best fit"
            } else {
                " for the smallest"
            },
            spec.repo,
            r.file
        ));
        crate::ui::print(&out);
    }
    Ok(ExitCode::from(if any_fit { 0 } else { 1 }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 70B model's quant with its fit and its speed at 4k context.
    fn row(quant: &str, bits_x100: u32, fit: &'static str, tok_s: Option<(u32, u32)>) -> RepoRow {
        RepoRow {
            quant: quant.into(),
            file: format!("{quant}.gguf"),
            size_bytes: 0,
            fit,
            ctx: 8192,
            kv: None,
            gpu_bytes: 0,
            short_by: None,
            exact: false,
            // At the planned context every quant may crawl; only the 4k speed is judged.
            tok_s_x10: Some((10, 20)),
            short_tok_s_x10: tok_s,
            speed_source: Source::Estimated,
            limit: None,
            params_active: None,
            n_cpu_moe: None,
            files: Vec::new(),
            memory_bytes: 0,
            rated: (fit != "no").then(|| Inputs {
                full_gpu: fit == "gpu",
                gpu_share_pct: if fit == "gpu" { 100 } else { 60 },
                needed_bytes: 1,
                budget_bytes: 2,
                fills_budget: false,
                tok_s_x10: tok_s,
                speed_at: Some(4096),
                speed_source: Default::default(),
                ctx: 8192,
                embedding: false,
                params: 70_000_000_000,
                params_active: None,
                bits_x100,
            }),
        }
    }

    #[test]
    fn best_fit_skips_quants_that_fit_but_crawl() {
        let best = |rows: &[RepoRow]| best_fit(rows, Goal::Balanced);
        // Llama-3.3-70B-like on 192 GB at 256 GB/s: f16 fits but crawls.
        let rows = [
            row("Q4_K_M", 489, "gpu", Some((50, 58))),
            row("Q6_K", 656, "gpu", Some((37, 43))),
            row("Q8_0", 850, "gpu", Some((29, 33))),
            row("F16", 1600, "gpu", Some((15, 18))),
        ];
        assert_eq!(best(&rows), Some(0));
        // Nothing reaches the floor: the largest that fits.
        assert_eq!(best(&rows[1..]), Some(2));
        // The fast end decides: 4.0-5.0 tok/s is usable.
        let rows = [
            row("Q4_K_M", 489, "gpu", Some((60, 70))),
            row("Q8_0", 850, "gpu", Some((40, 50))),
        ];
        assert_eq!(best(&rows), Some(1));
        // No speed estimate: the largest on the GPU.
        let rows = [
            row("Q4_K_M", 489, "gpu", None),
            row("Q8_0", 850, "gpu", None),
            row("F16", 1600, "offload", None),
        ];
        assert_eq!(best(&rows), Some(1));
        // Nothing on the GPU: what runs with offload, by its score.
        let rows = [
            row("Q2_K", 335, "no", None),
            row("Q4_K_M", 489, "offload", Some((200, 220))),
            row("Q8_0", 850, "offload", Some((60, 70))),
        ];
        assert_eq!(best(&rows), Some(1));
        assert_eq!(best(&rows[..1]), None);
    }

    #[test]
    fn the_goal_moves_the_pick() {
        let rows = [
            row("Q2_K", 335, "gpu", Some((200, 220))),
            row("Q8_0", 850, "gpu", Some((100, 120))),
        ];
        assert_eq!(best_fit(&rows, Goal::Speed), Some(0));
        assert_eq!(best_fit(&rows, Goal::Balanced), Some(1));
        assert_eq!(best_fit(&rows, Goal::Capability), Some(1));
    }
}
