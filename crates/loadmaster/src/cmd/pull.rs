//! `pull`: show the quants a model exists in and which of them fit this machine, then
//! download one. Hugging Face files go into the hub cache (ADR 0022), Ollama models into
//! Ollama's store (`pull_ollama.rs`, ADR 0023).

use std::io::{IsTerminal, Write};
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use loadmaster_plan::score::{Fields, Goal, Score};
use loadmaster_plan::speed::Source;
use loadmaster_plan::{PlanRequest, explain};
use loadmaster_store::pull::{self, hf};
use loadmaster_store::quants::{find_quant, repo_quants};
use loadmaster_store::remote::{self, Hub, Search, Spec};
use serde::Serialize;

use super::disk_fit::{Disk, DiskFit, missing_hf};
use super::measured::{Known, SpeedArgs, speed_cell};
use super::plan::{EXPERTS_NOTE, RepoRow, best_fit, fit_label, plan_repo_quants};
use super::score_table::{self, Column};

#[path = "pull_ollama.rs"]
mod ollama;

/// Show the quants of a model and which fit this machine, then download one.
///
/// `lm pull hf://org/repo` lists every GGUF quant in the repo and asks which one to
/// download. `lm pull hf://org/repo/file.gguf` or `--quant Q4_K_M` downloads that one with
/// no question. Files go into the Hugging Face hub cache, where `loadmaster scan`,
/// `llama-server -hf` and `hf download` find them. `lm pull ollama://name` lists the tags of
/// an Ollama model, and `lm pull ollama://name:tag` downloads one into Ollama's store with
/// no Ollama daemon running. A download that broke resumes when the same command runs
/// again, and every file's sha256 is checked.
#[derive(clap::Args)]
pub struct Args {
    /// `hf://org/repo[@rev]` (a repo: list its quants), `hf://org/repo/file.gguf` (one
    /// quant; any part of a split model), `ollama://name` (list its tags) or
    /// `ollama://name:tag`.
    model: String,
    /// Print the quant list and download nothing.
    #[arg(long)]
    list: bool,
    /// The quant to download, by label (`Q4_K_M`) or file name; for Ollama, the tag.
    #[arg(long, value_name = "QUANT")]
    quant: Option<String>,
    /// List the quants of every GGUF repo of the same base model, not just this repo.
    #[arg(long)]
    all_repos: bool,
    /// Download the recommended quant without asking; and answer yes when a model that only
    /// Ollama can run would be downloaded.
    #[arg(long, short)]
    yes: bool,
    /// GPUs to check the fit on, as for `plan`.
    #[arg(long, default_value = "auto")]
    gpu: String,
    /// Context length to check the fit at. Default: the largest that fits.
    #[arg(long)]
    ctx: Option<u32>,
    /// What the score favours: the weights of its parts.
    #[arg(long = "for", value_enum, default_value_t = crate::For::Balanced)]
    goal: crate::For,
    /// Download even when the free disk space is too small for it.
    #[arg(long)]
    force: bool,
    /// Show every input of each score under the list.
    #[arg(long)]
    explain: bool,
    #[arg(long)]
    json: bool,
    #[command(flatten)]
    speed: SpeedArgs,
    #[command(flatten)]
    hw: crate::HwArgs,
}

impl Args {
    /// The arguments that `loadmaster tui` pulls with.
    pub(crate) fn for_screen(
        model: String,
        gpu: String,
        ctx: Option<u32>,
        hw: crate::HwArgs,
    ) -> Self {
        Args {
            model,
            list: true,
            quant: None,
            all_repos: false,
            yes: false,
            gpu,
            ctx,
            goal: crate::For::Balanced,
            force: false,
            explain: false,
            json: false,
            speed: SpeedArgs::default(),
            hw,
        }
    }
}

/// Other repos of the base model that `--all-repos` looks at, most downloaded first. Each
/// costs a listing and one header.
const ALL_REPOS_LIMIT: u32 = 12;

/// One quant in the list.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct QuantRow {
    pub(crate) repo: String,
    /// The commit the list was made from; the download uses the same one.
    revision: String,
    pub(crate) file: String,
    quant: String,
    pub(crate) size_bytes: u64,
    /// `gpu`, `offload` or `no`.
    pub(crate) fit: &'static str,
    /// Why it does not fit.
    #[serde(skip_serializing_if = "Option::is_none")]
    reason: Option<String>,
    /// False when sized from the file size, not the file's own header.
    exact: bool,
    /// Estimated generation tok/s x10, low and high.
    #[serde(skip_serializing_if = "Option::is_none")]
    tok_s_x10: Option<(u32, u32)>,
    /// Where the speed comes from, when it is more than an estimate.
    #[serde(skip_serializing_if = "Source::is_estimated")]
    pub(crate) speed_source: Source,
    /// Parameters that one token uses, for a mixture-of-experts model.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) params_active: Option<u64>,
    /// Layers whose expert weights stay in RAM while every layer runs on the GPU.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) n_cpu_moe: Option<u32>,
    pub(crate) recommended: bool,
    pub(crate) on_disk: bool,
    #[serde(flatten)]
    pub(crate) disk: DiskFit,
    /// Ollama: every tag that names this model (`file` is the first).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) tags: Vec<String>,
    #[serde(flatten)]
    fields: Fields,
    #[serde(skip)]
    pub(crate) score: Option<Score>,
}

pub(crate) struct Listing {
    pub(crate) title: String,
    /// `3 quants`, `3 quants in 2 repos`, `12 tags`.
    pub(crate) count: String,
    /// The heading of the name column, and its cell for each row.
    pub(crate) column: &'static str,
    pub(crate) names: Vec<String>,
    pub(crate) hw: String,
    /// The free space where downloads go.
    disk: Option<String>,
    pub(crate) rows: Vec<QuantRow>,
    /// Printed under the table, each on a `!` line.
    pub(crate) warnings: Vec<String>,
    /// What the marks of the TOK/S column mean.
    speed_notes: String,
    /// The quant whose header the estimates come from.
    pub(crate) estimated_from: Option<String>,
    /// Repos that could not be listed, with the reason.
    pub(crate) skipped: Vec<(String, String)>,
}

impl QuantRow {
    /// Does it fit, or why not; `~` when that is an estimate.
    pub(crate) fn fit_text(&self) -> String {
        let est = if self.exact { "" } else { "~" };
        self.disk.cell(
            format!("✓ {est}{}", fit_label(self.fit, self.n_cpu_moe)),
            self.reason.as_ref().map(|why| format!("{est}{why}")),
        )
    }

    pub(crate) fn speed_text(&self) -> String {
        speed_cell(self.tok_s_x10, self.speed_source)
    }
}

struct Hardware {
    /// What this machine measured.
    known: Known,
    goal: Goal,
    snap: loadmaster_hw::HwSnapshot,
    gpu: loadmaster_hw::Gpu,
    req: PlanRequest,
    label: String,
}

fn hardware(args: &Args) -> anyhow::Result<Hardware> {
    let snap = super::snapshot(&args.hw)?;
    let (gpu, extra_gpus) = super::pick_gpus(&snap, &args.gpu)?;
    let usable: u64 = gpu.usable_bytes + extra_gpus.iter().map(|g| g.usable_bytes).sum::<u64>();
    let label = format!(
        "{}, {} usable",
        explain::hw_label(&std::iter::once(&gpu).chain(&extra_gpus).collect::<Vec<_>>()),
        explain::gib1(usable)
    );
    let extra = extra_gpus.clone();
    let req = PlanRequest {
        ctx: args.ctx,
        extra_gpus,
        ..PlanRequest::default()
    };
    let gpus: Vec<&_> = std::iter::once(&gpu).chain(&extra).collect();
    let known = Known::load(&args.speed, &gpus);
    Ok(Hardware {
        known,
        goal: args.goal.into(),
        snap,
        gpu,
        req,
        label,
    })
}

/// A gated repo answers like a missing one; say that no token was sent.
fn hint(hub: &Hub, err: anyhow::Error) -> anyhow::Error {
    let gated = matches!(
        err.downcast_ref::<remote::Error>(),
        Some(remote::Error::Gated(_))
    ) || matches!(
        err.downcast_ref::<pull::Error>(),
        Some(pull::Error::Remote(remote::Error::Gated(_)))
    );
    if gated && !hub.has_token() {
        err.context("HF_TOKEN is not set, and this repo needs a token")
    } else {
        err
    }
}

pub fn run(args: Args) -> anyhow::Result<ExitCode> {
    if let Some(spec) = loadmaster_store::remote_ollama::Spec::parse(&args.model) {
        return ollama::run(&args, &spec);
    }
    let Some(spec) = Spec::parse(&args.model) else {
        anyhow::bail!(
            "`{}` is not a model to pull; pass hf://org/repo (to list its quants), hf://org/repo/file.gguf, or ollama://name[:tag]",
            args.model
        );
    };
    if spec.file.is_some() && args.quant.is_some() {
        anyhow::bail!("name the quant once: in the hf:// path or with --quant, not both");
    }
    let hub = super::hub(false);
    run_hf(&args, &hub, &spec).map_err(|e| hint(&hub, e))
}

fn run_hf(args: &Args, hub: &Hub, spec: &Spec) -> anyhow::Result<ExitCode> {
    let cache = hub_cache();
    let named = spec.file.clone().or_else(|| args.quant.clone());
    if !args.list
        && let Some(want) = named
    {
        // A quant was named: no list, no question.
        let info = hub.repo_info(&spec.repo, &spec.rev)?;
        let files = hub.list(&spec.repo, &info.commit)?;
        let quants = repo_quants(&files);
        if quants.is_empty() {
            anyhow::bail!("{}", no_gguf(&spec.repo));
        }
        let quant =
            find_quant(&quants, &want).map_err(|e| anyhow::anyhow!("hf://{}: {e}", spec.repo))?;
        return download(
            args,
            hub,
            &cache,
            &spec.repo,
            &spec.rev,
            &info.commit,
            &quant.file,
        );
    }

    let hw = hardware(args)?;
    let listing = list(args, hub, spec, &hw, &cache)?;
    if args.list {
        if args.json {
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "repo": spec.repo,
                    "hardware": hw.label,
                    "for": hw.goal,
                    "quants": listing.rows,
                    "skipped": listing
                        .skipped
                        .iter()
                        .map(|(repo, why)| serde_json::json!({"repo": repo, "reason": why}))
                        .collect::<Vec<_>>(),
                }))?
            );
        } else {
            show(args, &listing);
        }
        return Ok(ExitCode::SUCCESS);
    }
    let pick = pick(args, &listing, &format!("hf://{}", spec.repo))?;
    let row = &listing.rows[pick];
    // Another repo of the base model is pulled from its default branch.
    let rev = if row.repo == spec.repo {
        spec.rev.as_str()
    } else {
        "main"
    };
    download(args, hub, &cache, &row.repo, rev, &row.revision, &row.file)
}

/// The row to download: the recommended one with `--yes`, else the answer on the terminal.
fn pick(args: &Args, listing: &Listing, model: &str) -> anyhow::Result<usize> {
    let recommended = listing.rows.iter().position(|r| r.recommended);
    if args.yes {
        return recommended.ok_or_else(|| {
            anyhow::anyhow!(
                "{model}: no quant fits this machine and its free disk space, so none is recommended; name one with --quant"
            )
        });
    }
    if args.json {
        anyhow::bail!(
            "--json cannot ask which quant to download; add --list, --quant <QUANT> or --yes"
        );
    }
    show(args, listing);
    ask(listing.rows.len(), recommended)
}

/// Every quant of the model `args` names, with its fit on this machine: what `--list` shows.
pub(crate) fn listing(args: &Args) -> anyhow::Result<Listing> {
    if let Some(spec) = loadmaster_store::remote_ollama::Spec::parse(&args.model) {
        return ollama::list(&super::ollama_registry(false), &spec, &hardware(args)?);
    }
    let Some(spec) = Spec::parse(&args.model) else {
        anyhow::bail!(
            "`{}` is not a model to pull; type hf://org/repo or ollama://name",
            args.model
        );
    };
    let hub = super::hub(false);
    list(args, &hub, &spec, &hardware(args)?, &hub_cache()).map_err(|e| hint(&hub, e))
}

fn hub_cache() -> PathBuf {
    super::roots(Vec::new())
        .hf_hub
        .expect("the default roots name a hub cache")
}

fn no_gguf(repo: &str) -> String {
    format!(
        "hf://{repo}: no GGUF files. `pull` downloads GGUF quants; for a safetensors repo (vLLM, exl3) the quant is the whole repo: use `hf download {repo}`"
    )
}

/// Every quant of the repo (with `--all-repos`: of every GGUF repo of its base model),
/// planned on this hardware, smallest first.
fn list(
    args: &Args,
    hub: &Hub,
    spec: &Spec,
    hw: &Hardware,
    cache: &Path,
) -> anyhow::Result<Listing> {
    let info = hub.repo_info(&spec.repo, &spec.rev)?;
    let mut repos = vec![(spec.repo.clone(), info.commit.clone())];
    let mut skipped = Vec::new();
    if args.all_repos {
        // A repo with no base recorded is the base itself (the maker's own GGUF repo).
        let base = info.base.clone().unwrap_or_else(|| spec.repo.clone());
        let found = hub.search(&Search {
            filters: vec!["gguf".into(), format!("base_model:quantized:{base}")],
            text: None,
            sort: "downloads",
            limit: ALL_REPOS_LIMIT,
        })?;
        for m in found.models {
            if repos.iter().any(|(r, _)| *r == m.id) {
                continue;
            }
            match hub.repo_info(&m.id, "main") {
                Ok(i) => repos.push((m.id, i.commit)),
                Err(e) => skipped.push((m.id, e.to_string())),
            }
        }
    }
    let disk = Disk::at(cache.to_owned());
    let mut rows = Vec::new();
    let mut title = None;
    let mut estimated_from = None;
    for (i, (repo, commit)) in repos.iter().enumerate() {
        let pinned = Spec {
            repo: repo.clone(),
            rev: commit.clone(),
            file: None,
        };
        let planned = hub
            .list(repo, commit)
            .map_err(anyhow::Error::from)
            .and_then(|files| {
                if repo_quants(&files).is_empty() {
                    anyhow::bail!("{}", no_gguf(repo));
                }
                plan_repo_quants(hub, &pinned, &files, &hw.snap, &hw.gpu, &hw.req, &hw.known)
            });
        let plan = match planned {
            Ok(p) => p,
            // The repo the user named must list; another repo of the base model may not.
            Err(e) if i == 0 => return Err(e),
            Err(e) => {
                skipped.push((repo.clone(), format!("{e:#}")));
                continue;
            }
        };
        if i == 0 {
            title = Some(title_of(&plan.model, &spec.repo));
            if plan.rows.iter().any(|r| !r.exact) {
                estimated_from = Some(plan.base.label.clone());
            }
        }
        rows.extend(plan.rows.iter().map(|r| {
            let score = r.score(hw.goal);
            (
                r.clone(),
                QuantRow {
                    repo: repo.clone(),
                    revision: commit.clone(),
                    file: r.file.clone(),
                    quant: r.quant.clone(),
                    size_bytes: r.size_bytes,
                    fit: r.fit,
                    reason: reason(r),
                    exact: r.exact,
                    tok_s_x10: r.tok_s_x10,
                    speed_source: r.speed_source,
                    params_active: r.params_active,
                    n_cpu_moe: r.n_cpu_moe,
                    recommended: false,
                    on_disk: on_disk(cache, repo, &r.file),
                    disk: disk.check(missing_hf(cache, repo, &r.files)),
                    tags: Vec::new(),
                    fields: score.as_ref().into(),
                    score,
                },
            )
        }));
    }
    // `best_fit` reads rows smallest first; across repos that is one order for all of them.
    rows.sort_by(|(_, a), (_, b)| {
        (a.size_bytes, &a.repo, &a.file).cmp(&(b.size_bytes, &b.repo, &b.file))
    });
    let (planned, mut rows): (Vec<RepoRow>, Vec<QuantRow>) = rows.into_iter().unzip();
    if let Some(best) = best_of(&planned, &rows, hw.goal, |r| !r.disk.too_large()) {
        rows[best].recommended = true;
    }
    let repos = {
        let mut r: Vec<&str> = rows.iter().map(|r| r.repo.as_str()).collect();
        r.sort_unstable();
        r.dedup();
        r.len()
    };
    Ok(Listing {
        title: title.unwrap_or_else(|| spec.repo.clone()),
        count: if args.all_repos {
            format!("{} quants in {repos} repos", rows.len())
        } else {
            format!("{} quants", rows.len())
        },
        column: "FILE",
        // Which repo a file is in matters once there are several.
        names: rows
            .iter()
            .map(|r| {
                if args.all_repos {
                    format!("{}/{}", r.repo, r.file)
                } else {
                    r.file.clone()
                }
            })
            .collect(),
        hw: hw.label.clone(),
        disk: disk.line(),
        warnings: Vec::new(),
        speed_notes: hw.known.notes(rows.iter().map(|r| r.speed_source)),
        rows,
        estimated_from,
        skipped,
    })
}

/// The model's name; for a mixture-of-experts model also its parameters.
fn title_of(m: &loadmaster_model::ModelInfo, repo: &str) -> String {
    let name = m.name.as_deref().unwrap_or(repo);
    let active = m.params_active();
    match explain::params(active.map(|_| m.params_total()), active) {
        Some(p) => format!("{name}  ·  {p}"),
        None => name.to_owned(),
    }
}

/// The row to recommend among those that `may` be: it must fit on the disk too.
fn best_of(
    planned: &[RepoRow],
    rows: &[QuantRow],
    goal: Goal,
    may: impl Fn(&QuantRow) -> bool,
) -> Option<usize> {
    let index: Vec<usize> = (0..rows.len()).filter(|&i| may(&rows[i])).collect();
    let among: Vec<RepoRow> = index.iter().map(|&i| planned[i].clone()).collect();
    best_fit(&among, goal).map(|i| index[i])
}

/// Why a quant does not fit, from the budget its closest configuration exceeds.
fn reason(r: &RepoRow) -> Option<String> {
    let short = explain::gib1(r.short_by?);
    Some(match r.limit {
        Some("host") => format!("needs {short} more RAM"),
        _ => format!("needs {short} more GPU memory"),
    })
}

/// A file size: GiB as everywhere else, smaller units for a projector or a template.
pub(crate) fn size(bytes: u64) -> String {
    if bytes >= 1 << 30 {
        explain::gib1(bytes)
    } else if bytes < 1 << 20 {
        format!("{:.1} KiB", bytes as f64 / 1024.0)
    } else {
        format!("{:.1} MiB", bytes as f64 / f64::from(1u32 << 20))
    }
}

/// Whether any snapshot of the repo in the hub cache has the file.
fn on_disk(cache: &Path, repo: &str, file: &str) -> bool {
    std::fs::read_dir(hf::repo_dir(cache, repo).join("snapshots"))
        .map(|rd| rd.flatten().any(|snap| snap.path().join(file).exists()))
        .unwrap_or(false)
}

/// Print the list, and with `--explain` how each score was made.
fn show(args: &Args, l: &Listing) {
    let mut out = table(l, crate::ui::columns(std::io::stdout()));
    if args.explain {
        for (name, r) in l.names.iter().zip(&l.rows) {
            out.push_str(&score_table::explain(name, r.score.as_ref()));
        }
    }
    crate::ui::print(&out);
}

/// The list as a table. A terminal of `width` columns that is too narrow for the score parts
/// gets the total only, and a note.
fn table(l: &Listing, width: Option<usize>) -> String {
    let style = crate::ui::style();
    let col = |head: &str, right: bool, cell: &dyn Fn(usize, &QuantRow) -> String| {
        let cells: Vec<String> = l.rows.iter().enumerate().map(|(i, r)| cell(i, r)).collect();
        Column::new(head, right, cells)
    };
    let mut cols = vec![
        col("#", true, &|i, _| (i + 1).to_string()),
        col("SCORE", true, &|_, r| {
            score_table::score_cell(r.score.as_ref())
        }),
        col(l.column, false, &|i, _| l.names[i].clone()),
        col("SIZE", true, &|_, r| size(r.size_bytes)),
        col("FIT", false, &|_, r| r.fit_text()),
        col("TOK/S", true, &|_, r| r.speed_text()),
        col(score_table::PARTS, true, &|_, r| {
            score_table::parts_cell(r.score.as_ref())
        }),
        col("", false, &|_, r| {
            match (r.recommended, r.on_disk) {
                (true, true) => "← recommended, on disk",
                (true, false) => "← recommended",
                (false, true) => "on disk",
                (false, false) => "",
            }
            .to_owned()
        }),
    ];
    let hidden = score_table::drop_parts(&mut cols, width);
    let mut out = format!("{}  ·  {}  ·  {}\n", style.bold(&l.title), l.count, l.hw);
    if let Some(d) = &l.disk {
        out.push_str(&format!("{d}\n"));
    }
    out.push('\n');
    out.push_str(&Column::line(&cols, None));
    out.push('\n');
    for (i, r) in l.rows.iter().enumerate() {
        let line = Column::line(&cols, Some(i));
        if r.recommended {
            out.push_str(&style.bold(&line));
        } else if r.fit == "no" || r.disk.too_large() {
            out.push_str(&style.dim(&line));
        } else {
            out.push_str(&line);
        }
        out.push('\n');
    }
    out.push('\n');
    if let Some(note) = hidden {
        out.push_str(&style.dim(&note));
        out.push('\n');
    }
    if let Some(base) = &l.estimated_from {
        out.push_str(&style.dim(&format!(
            "~ = planned from the {base} header, scaled to that file's size\n"
        )));
    }
    if l.rows.iter().any(|r| r.n_cpu_moe.is_some()) {
        out.push_str(&style.dim(EXPERTS_NOTE));
    }
    for note in l.speed_notes.lines() {
        out.push_str(&style.dim(note));
        out.push('\n');
    }
    for w in &l.warnings {
        out.push_str(&format!("{} {w}\n", style.yellow("!")));
    }
    for (repo, why) in &l.skipped {
        out.push_str(&format!("{} skipped {repo}: {why}\n", style.yellow("!")));
    }
    out
}

/// Ask which row to download. Enter picks the recommended one.
fn ask(n: usize, recommended: Option<usize>) -> anyhow::Result<usize> {
    let default = match recommended {
        Some(r) => format!(", Enter = {} (recommended)", r + 1),
        None => String::new(),
    };
    eprint!("Download which quant? [1-{n}{default}, q = quit]: ");
    let _ = std::io::stderr().flush();
    let mut line = String::new();
    let read = std::io::stdin().read_line(&mut line)?;
    let answer = line.trim();
    if read == 0 {
        anyhow::bail!(
            "no answer on stdin; name the quant (--quant <QUANT>), or pass --yes for the recommended one"
        );
    }
    match (answer, recommended) {
        ("", Some(r)) => Ok(r),
        ("q" | "Q" | "n" | "N", _) => anyhow::bail!("nothing downloaded"),
        (a, _) => match a.parse::<usize>() {
            Ok(i) if (1..=n).contains(&i) => Ok(i - 1),
            _ => anyhow::bail!("`{a}` is not a number from 1 to {n}; nothing downloaded"),
        },
    }
}

/// `--json` output of a finished pull.
#[derive(Serialize)]
struct PullOut<'a> {
    result: &'static str,
    source: &'static str,
    repo: &'a str,
    revision: &'a str,
    /// The model's name in `loadmaster scan`.
    name: String,
    /// The model file in the hub cache (the first part of a split model).
    path: &'a Path,
    /// `gpu`, `offload`, `no`, or `unknown` when no GPU was found to check against.
    fit: &'static str,
    size_bytes: u64,
    files: &'a [hf::Pulled],
}

/// Whether the model fits, from its header: `gpu`, `offload`, `no` (with a warning), or
/// `unknown` (with a warning) when there is no hardware to check against.
fn check_fit(
    args: &Args,
    info: &loadmaster_model::ModelInfo,
) -> anyhow::Result<(&'static str, Option<String>)> {
    Ok(match hardware(args) {
        Ok(hw) => match loadmaster_plan::plan(info, &hw.snap, &hw.gpu, &hw.req) {
            Ok(p) if p.placement.is_full(info.n_layer) => ("gpu", None),
            Ok(_) => ("offload", None),
            Err(e @ loadmaster_plan::Error::CannotFit(_)) => {
                ("no", Some(format!("{e} ({})", hw.label)))
            }
            Err(e) => return Err(e.into()),
        },
        Err(e) => ("unknown", Some(format!("fit not checked: {e:#}"))),
    })
}

/// Print a warning of [`check_fit`].
fn warn_fit(fit: &str, warning: Option<&String>) {
    if let Some(w) = warning {
        let end = if fit == "no" {
            "; downloading it anyway"
        } else {
            ""
        };
        anstream::eprintln!("{} {w}{end}", crate::ui::style().yellow("warning:"));
    }
}

/// One quant of a Hub repo, ready to download: only headers were read.
struct HfPull {
    hub: Hub,
    cache: PathBuf,
    repo: String,
    rev: String,
    commit: String,
    sel: hf::Selection,
}

impl HfPull {
    fn open(
        hub: &Hub,
        cache: &Path,
        repo: &str,
        rev: &str,
        commit: &str,
        file: &str,
    ) -> anyhow::Result<Self> {
        let files = hub.list(repo, commit)?;
        Ok(HfPull {
            sel: hf::select(hub, repo, commit, file, &files)?,
            hub: hub.clone(),
            cache: cache.to_owned(),
            repo: repo.to_owned(),
            rev: rev.to_owned(),
            commit: commit.to_owned(),
        })
    }

    fn fetch(
        &self,
        progress: &mut dyn FnMut(usize, u64) -> ControlFlow<()>,
    ) -> Result<Vec<hf::Pulled>, pull::Error> {
        hf::pull(
            &self.hub,
            &self.cache,
            &self.repo,
            &self.rev,
            &self.commit,
            &self.sel.files,
            progress,
        )
    }
}

enum From {
    Hf(HfPull),
    Ollama(ollama::OllamaPull),
}

/// A download that the user can still say no to: what comes, how much, and where it goes.
pub(crate) struct Download {
    /// `hf://org/repo/file.gguf` or `ollama://name:tag`.
    pub(crate) name: String,
    /// The model's name in `loadmaster scan`.
    pub(crate) scan_name: String,
    /// Each file or layer, and its size.
    pub(crate) files: Vec<(String, u64)>,
    pub(crate) dest: PathBuf,
    pub(crate) fit: &'static str,
    /// Why it does not fit, or that only Ollama can run it.
    pub(crate) warnings: Vec<String>,
    from: From,
}

impl Download {
    /// The download of `row`, a row of [`listing`] for the same `args`.
    pub(crate) fn open(args: &Args, row: &QuantRow) -> anyhow::Result<Self> {
        if let Some(spec) = loadmaster_store::remote_ollama::Spec::parse(&args.model) {
            let spec = loadmaster_store::remote_ollama::Spec {
                name: spec.name,
                tag: row.file.clone(),
            };
            let p = ollama::OllamaPull::open(super::ollama_registry(false), spec)?;
            let (fit, warning) = check_fit(args, &p.remote.info)?;
            let mut warnings: Vec<String> = warning.into_iter().collect();
            if let Some(why) = &p.remote.unloadable {
                warnings.push(format!(
                    "stock llama-server cannot load this model: {why}. Only Ollama can run it"
                ));
            }
            return Ok(Download {
                name: format!("ollama://{}", p.spec.display()),
                scan_name: p.spec.display(),
                files: p.files(),
                dest: p.root.clone(),
                fit,
                warnings,
                from: From::Ollama(p),
            });
        }
        let hub = super::hub(false);
        let open = || {
            let rev = match Spec::parse(&args.model) {
                Some(s) if s.repo == row.repo => s.rev,
                _ => "main".to_owned(),
            };
            let cache = hub_cache();
            let p = HfPull::open(&hub, &cache, &row.repo, &rev, &row.revision, &row.file)?;
            let (fit, warning) = check_fit(args, &p.sel.info)?;
            Ok(Download {
                name: format!("hf://{}/{}", row.repo, row.file),
                scan_name: format!("{}/{}", row.repo, row.file),
                files: p
                    .sel
                    .files
                    .iter()
                    .map(|f| (f.path.clone(), f.size))
                    .collect(),
                dest: hf::repo_dir(&cache, &row.repo),
                fit,
                warnings: warning.into_iter().collect(),
                from: From::Hf(p),
            })
        };
        open().map_err(|e| hint(&hub, e))
    }

    pub(crate) fn total_bytes(&self) -> u64 {
        self.files.iter().map(|(_, size)| size).sum()
    }

    /// The bytes that are on disk already, whole files and parts of an earlier run.
    pub(crate) fn have_bytes(&self) -> u64 {
        let blobs: Vec<PathBuf> = match &self.from {
            From::Hf(p) => {
                let blobs = self.dest.join("blobs");
                let name = |f: &remote::RemoteFile| f.sha256.clone().or(f.oid.clone());
                let files = p.sel.files.iter();
                files
                    .map(|f| blobs.join(name(f).unwrap_or_default()))
                    .collect()
            }
            From::Ollama(p) => p.blobs(),
        };
        let len = |p: &Path| p.metadata().ok().filter(|m| m.is_file()).map(|m| m.len());
        blobs
            .iter()
            .zip(&self.files)
            .filter_map(|(b, (_, size))| {
                Some(len(b).or_else(|| len(&pull::incomplete(b)))?.min(*size))
            })
            .sum()
    }

    /// Download every file. `progress(index, bytes_on_disk)` can stop it.
    pub(crate) fn fetch(
        &self,
        progress: &mut dyn FnMut(usize, u64) -> ControlFlow<()>,
    ) -> Result<(), pull::Error> {
        match &self.from {
            From::Hf(p) => p.fetch(progress).map(|_| ()),
            From::Ollama(p) => p.fetch(progress).map(|_| ()),
        }
    }
}

/// Check the fit from the header, warn when it does not, then download every file of the
/// quant into the hub cache.
fn download(
    args: &Args,
    hub: &Hub,
    cache: &Path,
    repo: &str,
    rev: &str,
    commit: &str,
    file: &str,
) -> anyhow::Result<ExitCode> {
    let p = HfPull::open(hub, cache, repo, rev, commit, file)?;
    let sel = &p.sel;
    let style = crate::ui::style();
    let (fit, warning) = check_fit(args, &sel.info)?;
    warn_fit(fit, warning.as_ref());
    if !args.force {
        let need = missing_hf(cache, repo, &sel.files);
        Disk::at(cache.to_owned()).refuse(need)?;
    }
    let total = sel.total_bytes();
    eprintln!(
        "pulling hf://{repo}/{file}: {} file{}, {} into {}",
        sel.files.len(),
        if sel.files.len() == 1 { "" } else { "s" },
        size(total),
        hf::repo_dir(cache, repo).display()
    );
    let mut meter = Meter::new(sel.files.iter().map(|f| f.size).collect());
    let pulled = p.fetch(&mut |i, done| {
        meter.update(i, done);
        ControlFlow::Continue(())
    });
    meter.finish();
    let pulled = pulled?;
    let name = format!("{repo}/{file}");
    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&PullOut {
                result: "pulled",
                source: "hf",
                repo,
                revision: commit,
                name,
                path: &pulled[0].path,
                fit,
                size_bytes: total,
                files: &pulled,
            })?
        );
        return Ok(ExitCode::SUCCESS);
    }
    let mut out = String::new();
    for p in &pulled {
        let how = how(p.status);
        let check = match (&p.sha256, p.status) {
            (_, pull::Status::AlreadyOnDisk) => "",
            (Some(_), _) => ", sha256 ok",
            (None, _) => ", size ok (the Hub lists no sha256 for it)",
        };
        out.push_str(&format!(
            "{} {}  {}  {how}{check}\n",
            style.bold("✓"),
            p.file,
            size(p.size_bytes)
        ));
    }
    if sel.projector.is_some() {
        out.push_str("  the projector came with it: the model reads images or audio through it\n");
    }
    out.push_str(&format!(
        "next: loadmaster plan {name}\n      (or `loadmaster scan` to see it in the store)\n"
    ));
    crate::ui::print(&out);
    Ok(ExitCode::SUCCESS)
}

fn how(status: pull::Status) -> &'static str {
    match status {
        pull::Status::Downloaded => "downloaded",
        pull::Status::Resumed => "resumed and finished",
        pull::Status::AlreadyOnDisk => "already on disk",
    }
}

/// Download progress on stderr: one line redrawn in place on a terminal, nothing otherwise.
struct Meter {
    sizes: Vec<u64>,
    done: Vec<u64>,
    live: bool,
    drawn: std::time::Instant,
    started: std::time::Instant,
    /// Bytes on disk when the meter started, so the rate counts this run alone.
    base: Option<u64>,
}

impl Meter {
    fn new(sizes: Vec<u64>) -> Self {
        let now = std::time::Instant::now();
        Meter {
            done: vec![0; sizes.len()],
            sizes,
            live: std::io::stderr().is_terminal(),
            drawn: now,
            started: now,
            base: None,
        }
    }

    fn update(&mut self, i: usize, done: u64) {
        self.done[i] = done;
        if !self.live || (self.drawn.elapsed().as_millis() < 100 && done < self.sizes[i]) {
            return;
        }
        self.drawn = std::time::Instant::now();
        let have: u64 = self.done.iter().sum();
        let total: u64 = self.sizes.iter().sum::<u64>().max(1);
        let base = *self.base.get_or_insert(have);
        let secs = self.started.elapsed().as_secs_f64().max(0.001);
        let rate = (have - base) as f64 / secs / f64::from(1u32 << 20);
        eprint!(
            "\r  {:>5.1}%  {} of {}  {rate:.1} MiB/s  (file {} of {})   ",
            have as f64 * 100.0 / total as f64,
            size(have),
            size(total),
            i + 1,
            self.sizes.len()
        );
        let _ = std::io::stderr().flush();
    }

    fn finish(&self) {
        if self.live {
            eprintln!();
        }
    }
}
