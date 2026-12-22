//! `pull`: show the quants a model exists in and which of them fit this machine, then
//! download one. Hugging Face files go into the hub cache (ADR 0022).

use std::io::{IsTerminal, Write};
use std::path::Path;
use std::process::ExitCode;

use loadmaster_plan::{PlanRequest, explain};
use loadmaster_store::pull::{self, hf};
use loadmaster_store::quants::{find_quant, repo_quants};
use loadmaster_store::remote::{self, Hub, Search, Spec};
use serde::Serialize;

use super::plan::{RepoRow, best_fit, plan_repo_quants};

/// Show the quants of a model and which fit this machine, then download one.
///
/// `lm pull hf://org/repo` lists every GGUF quant in the repo and asks which one to
/// download. `lm pull hf://org/repo/file.gguf` or `--quant Q4_K_M` downloads that one with
/// no question. Files go into the Hugging Face hub cache, where `loadmaster scan`,
/// `llama-server -hf` and `hf download` find them. A download that broke resumes when the
/// same command runs again, and every file's sha256 is checked.
#[derive(clap::Args)]
pub struct Args {
    /// `hf://org/repo[@rev]` (a repo: list its quants) or `hf://org/repo/file.gguf` (one
    /// quant; any part of a split model).
    model: String,
    /// Print the quant list and download nothing.
    #[arg(long)]
    list: bool,
    /// The quant to download, by label (`Q4_K_M`) or file name.
    #[arg(long, value_name = "QUANT")]
    quant: Option<String>,
    /// List the quants of every GGUF repo of the same base model, not just this repo.
    #[arg(long)]
    all_repos: bool,
    /// Download the recommended quant without asking.
    #[arg(long, short)]
    yes: bool,
    /// GPUs to check the fit on, as for `plan`.
    #[arg(long, default_value = "auto")]
    gpu: String,
    /// Context length to check the fit at. Default: the largest that fits.
    #[arg(long)]
    ctx: Option<u32>,
    #[arg(long)]
    json: bool,
    #[command(flatten)]
    hw: crate::HwArgs,
}

/// Other repos of the base model that `--all-repos` looks at, most downloaded first. Each
/// costs a listing and one header.
const ALL_REPOS_LIMIT: u32 = 12;

/// One quant in the list.
#[derive(Debug, Clone, Serialize)]
struct QuantRow {
    repo: String,
    /// The commit the list was made from; the download uses the same one.
    revision: String,
    file: String,
    quant: String,
    size_bytes: u64,
    /// `gpu`, `offload` or `no`.
    fit: &'static str,
    /// Why it does not fit.
    #[serde(skip_serializing_if = "Option::is_none")]
    reason: Option<String>,
    /// False when sized from the file size, not the file's own header.
    exact: bool,
    /// Estimated generation tok/s x10, low and high.
    #[serde(skip_serializing_if = "Option::is_none")]
    tok_s_x10: Option<(u32, u32)>,
    recommended: bool,
    on_disk: bool,
}

struct Listing {
    title: String,
    hw: String,
    rows: Vec<QuantRow>,
    /// The quant whose header the estimates come from, per repo.
    estimated_from: Option<String>,
    /// Repos that could not be listed, with the reason.
    skipped: Vec<(String, String)>,
}

struct Hardware {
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
    let req = PlanRequest {
        ctx: args.ctx,
        extra_gpus,
        ..PlanRequest::default()
    };
    Ok(Hardware {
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
    if loadmaster_store::remote_ollama::Spec::parse(&args.model).is_some() {
        anyhow::bail!(
            "{}: pull from the Ollama registry is not built yet; it is planned for loadmaster 0.4.0",
            args.model
        );
    }
    let Some(spec) = Spec::parse(&args.model) else {
        anyhow::bail!(
            "`{}` is not a model to pull; pass hf://org/repo (to list its quants) or hf://org/repo/file.gguf",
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
    let cache = super::roots(Vec::new())
        .hf_hub
        .expect("the default roots name a hub cache");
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
                    "quants": listing.rows,
                    "skipped": listing
                        .skipped
                        .iter()
                        .map(|(repo, why)| serde_json::json!({"repo": repo, "reason": why}))
                        .collect::<Vec<_>>(),
                }))?
            );
        } else {
            crate::ui::print(&table(&listing, args.all_repos));
        }
        return Ok(ExitCode::SUCCESS);
    }
    let recommended = listing.rows.iter().position(|r| r.recommended);
    let pick = if args.yes {
        recommended.ok_or_else(|| {
            anyhow::anyhow!(
                "hf://{}: no quant fits this machine, so none is recommended; name one with --quant",
                spec.repo
            )
        })?
    } else if args.json {
        anyhow::bail!(
            "--json cannot ask which quant to download; add --list, --quant <QUANT> or --yes"
        );
    } else {
        crate::ui::print(&table(&listing, args.all_repos));
        ask(listing.rows.len(), recommended)?
    };
    let row = &listing.rows[pick];
    // Another repo of the base model is pulled from its default branch.
    let rev = if row.repo == spec.repo {
        spec.rev.as_str()
    } else {
        "main"
    };
    download(args, hub, &cache, &row.repo, rev, &row.revision, &row.file)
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
        for m in found {
            if repos.iter().any(|(r, _)| *r == m.id) {
                continue;
            }
            match hub.repo_info(&m.id, "main") {
                Ok(i) => repos.push((m.id, i.commit)),
                Err(e) => skipped.push((m.id, e.to_string())),
            }
        }
    }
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
                plan_repo_quants(hub, &pinned, &files, &hw.snap, &hw.gpu, &hw.req)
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
            title = plan.model.name.clone();
            if plan.rows.iter().any(|r| !r.exact) {
                estimated_from = Some(plan.base.label.clone());
            }
        }
        rows.extend(plan.rows.iter().map(|r| {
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
                    recommended: false,
                    on_disk: on_disk(cache, repo, &r.file),
                },
            )
        }));
    }
    // `best_fit` reads rows smallest first; across repos that is one order for all of them.
    rows.sort_by(|(_, a), (_, b)| {
        (a.size_bytes, &a.repo, &a.file).cmp(&(b.size_bytes, &b.repo, &b.file))
    });
    let (planned, mut rows): (Vec<RepoRow>, Vec<QuantRow>) = rows.into_iter().unzip();
    if let Some(best) = best_fit(&planned) {
        rows[best].recommended = true;
    }
    Ok(Listing {
        title: title.unwrap_or_else(|| spec.repo.clone()),
        hw: hw.label.clone(),
        rows,
        estimated_from,
        skipped,
    })
}

/// Why a quant does not fit, from the budget its closest configuration exceeds.
fn reason(r: &RepoRow) -> Option<String> {
    let short = explain::gib1(r.short_by?);
    Some(match r.limit {
        Some("host") => format!("needs {short} more RAM"),
        _ => format!("needs {short} more GPU memory"),
    })
}

/// A file size: GiB as everywhere else, MiB for a file under 1 GiB (a projector).
fn size(bytes: u64) -> String {
    if bytes >= 1 << 30 {
        explain::gib1(bytes)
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

fn table(l: &Listing, with_repo: bool) -> String {
    let style = crate::ui::style();
    let name = |r: &QuantRow| {
        if with_repo {
            format!("{}/{}", r.repo, r.file)
        } else {
            r.file.clone()
        }
    };
    let fit = |r: &QuantRow| {
        let est = if r.exact { "" } else { "~" };
        match &r.reason {
            Some(why) => format!("✗ {est}{why}"),
            None => format!("✓ {est}{}", r.fit),
        }
    };
    let tok_s = |r: &QuantRow| match r.tok_s_x10 {
        Some(t) => format!(
            "~{}",
            loadmaster_plan::speed::band_text(t).trim_end_matches(" tok/s")
        ),
        None => "-".to_owned(),
    };
    let width = |cells: &dyn Fn(&QuantRow) -> String, min: usize| {
        l.rows
            .iter()
            .map(|r| cells(r).chars().count())
            .max()
            .unwrap_or(0)
            .max(min)
    };
    let (nw, fw, tw) = (width(&name, 4), width(&fit, 3), width(&tok_s, 5));
    let iw = l.rows.len().to_string().len();
    let repos = {
        let mut r: Vec<&str> = l.rows.iter().map(|r| r.repo.as_str()).collect();
        r.sort_unstable();
        r.dedup();
        r.len()
    };
    let mut out = format!(
        "{}  ·  {} quants{}  ·  {}\n\n",
        style.bold(&l.title),
        l.rows.len(),
        if with_repo {
            format!(" in {repos} repos")
        } else {
            String::new()
        },
        l.hw
    );
    out.push_str(
        format!(
            "{:>iw$}  {:<nw$}  {:>9}  {:<fw$}  {:>tw$}",
            "#", "FILE", "SIZE", "FIT", "TOK/S"
        )
        .trim_end(),
    );
    out.push('\n');
    for (i, r) in l.rows.iter().enumerate() {
        let line = format!(
            "{:>iw$}  {:<nw$}  {:>9}  {:<fw$}  {:>tw$}",
            i + 1,
            name(r),
            size(r.size_bytes),
            fit(r),
            tok_s(r)
        );
        let marks = match (r.recommended, r.on_disk) {
            (true, true) => "  ← recommended, on disk",
            (true, false) => "  ← recommended",
            (false, true) => "  on disk",
            (false, false) => "",
        };
        let line = format!("{}{marks}", line.trim_end());
        if r.recommended {
            out.push_str(&style.bold(&line));
        } else if r.fit == "no" {
            out.push_str(&style.dim(&line));
        } else {
            out.push_str(&line);
        }
        out.push('\n');
    }
    out.push('\n');
    if let Some(base) = &l.estimated_from {
        out.push_str(&style.dim(&format!(
            "~ = planned from the {base} header, scaled to that file's size\n"
        )));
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
    let files = hub.list(repo, commit)?;
    let sel = hf::select(hub, repo, commit, file, &files)?;
    let style = crate::ui::style();
    let fit = match hardware(args) {
        Ok(hw) => match loadmaster_plan::plan(&sel.info, &hw.snap, &hw.gpu, &hw.req) {
            Ok(p) if p.placement.is_full(sel.info.n_layer) => "gpu",
            Ok(_) => "offload",
            Err(e @ loadmaster_plan::Error::CannotFit(_)) => {
                anstream::eprintln!(
                    "{} {e} ({}); downloading it anyway",
                    style.yellow("warning:"),
                    hw.label
                );
                "no"
            }
            Err(e) => return Err(e.into()),
        },
        Err(e) => {
            anstream::eprintln!("{} fit not checked: {e:#}", style.yellow("warning:"));
            "unknown"
        }
    };
    let total = sel.total_bytes();
    eprintln!(
        "pulling hf://{repo}/{file}: {} file{}, {} into {}",
        sel.files.len(),
        if sel.files.len() == 1 { "" } else { "s" },
        size(total),
        hf::repo_dir(cache, repo).display()
    );
    let mut meter = Meter::new(&sel.files);
    let pulled = hf::pull(hub, cache, repo, rev, commit, &sel.files, &mut |i, done| {
        meter.update(i, done)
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
        let how = match p.status {
            pull::Status::Downloaded => "downloaded",
            pull::Status::Resumed => "resumed and finished",
            pull::Status::AlreadyOnDisk => "already on disk",
        };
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
    fn new(files: &[remote::RemoteFile]) -> Self {
        let now = std::time::Instant::now();
        Meter {
            sizes: files.iter().map(|f| f.size).collect(),
            done: vec![0; files.len()],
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
