//! `suggest`: models on the Hugging Face Hub that run on this machine. A live search rather
//! than a shipped catalog, so new models appear the day they are published (ADR 0014): the
//! Hub's listing narrows the field, file sizes rule out what can never fit, and each
//! remaining repo is planned from its header exactly as `plan hf://org/repo` does.

mod candidates;
mod instead_of;
mod pick;

use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use loadmaster_hw::{Gpu, HwSnapshot, MemoryKind};
use loadmaster_plan::alternatives::Instead;
use loadmaster_plan::score::{Fields, Goal, Score};
use loadmaster_plan::speed::Source;
use loadmaster_plan::{PlanRequest, explain};
use loadmaster_store::remote::{Error as HubError, Hub, HubModel, Spec};
use serde::Serialize;

use super::disk_fit::{Disk, DiskFit, missing_hf};
use super::measured::{Known, speed_cell};
use super::plan::{EXPERTS_NOTE, RepoRow, fit_label, plan_repo_quants, plan_row, repo_quants};
use super::score_table::{self, Column};
use candidates::publisher_is_known;
use instead_of::{Change, Given};
pub(crate) use pick::{Filters, Fit, Quant, Repo, view};
use pick::{Hidden, kind_matches};

use crate::{SuggestArgs, SuggestKind, SuggestSort};

/// Below this a GGUF cannot hold the whole model (the smallest llama.cpp quants are
/// about 1.6 bits per weight).
const MIN_BITS_PER_WEIGHT: f64 = 1.2;

/// Repos planned at once: each is a tree listing and one header fetch.
const WORKERS: usize = 16;

/// Longer repo names are cut in the table.
const MAX_NAME: usize = 48;

#[derive(Debug, Clone, Serialize)]
pub(crate) struct Suggestion {
    pub(crate) repo: String,
    pub(crate) params: Option<u64>,
    /// `chat`, `vision` or `embed`.
    pub(crate) kind: &'static str,
    pub(crate) quant: String,
    /// The GGUF file, for llama.cpp.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) file: Option<String>,
    pub(crate) size_bytes: u64,
    /// `gpu`, `offload` or `no`.
    pub(crate) fit: &'static str,
    pub(crate) ctx: u32,
    pub(crate) gpu_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) short_by: Option<u64>,
    /// False when this quant was sized from another quant's header.
    pub(crate) exact: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) tok_s_x10: Option<(u32, u32)>,
    /// Where the speed comes from, when it is more than an estimate.
    #[serde(skip_serializing_if = "Source::is_estimated")]
    pub(crate) speed_source: Source,
    /// Parameters that one token uses, for a mixture-of-experts model.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) params_active: Option<u64>,
    /// Layers whose expert weights stay in RAM while every layer runs on the GPU.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) n_cpu_moe: Option<u32>,
    /// Whether the download fits on the disk.
    #[serde(flatten)]
    pub(crate) disk: DiskFit,
    /// With `--instead-of`: how it differs from the given model.
    #[serde(flatten)]
    pub(crate) change: Option<Change>,
    /// The command that plans it exactly.
    pub(crate) plan: String,
    /// Position in the Hub's order (0 = most trending or downloaded).
    #[serde(skip)]
    pub(crate) rank: usize,
    #[serde(flatten)]
    pub(crate) fields: Fields,
    #[serde(skip)]
    pub(crate) score: Option<Score>,
}

impl Suggestion {
    /// The repo, cut to [`MAX_NAME`].
    fn short_name(&self) -> String {
        if self.repo.chars().count() > MAX_NAME {
            let keep: String = self.repo.chars().take(MAX_NAME - 1).collect();
            format!("{keep}…")
        } else {
            self.repo.clone()
        }
    }

    pub(crate) fn params_cell(&self) -> String {
        let total = params_text(self.params);
        match self.params_active {
            Some(a) => format!("{total}, {} active", params_text(Some(a))),
            None => total,
        }
    }

    pub(crate) fn fit_cell(&self) -> String {
        let est = if self.exact { "" } else { "~" };
        self.disk.cell(
            format!("{est}{}", fit_label(self.fit, self.n_cpu_moe)),
            self.short_by.map(|s| format!("{} short", explain::gib1(s))),
        )
    }
}

#[derive(Debug, Default, Serialize)]
struct Skipped {
    too_large: usize,
    /// Larger than the free disk space (`--fits-disk`).
    disk: usize,
    duplicates: usize,
    /// Not by a known quantizer or the model's maker (shown with `--any-publisher`).
    other_publishers: usize,
    gated: usize,
    wrong_kind: usize,
    failed: usize,
    /// Hidden by the size, the fit, the speed or the MoE filter.
    filtered: usize,
    /// With `--instead-of`: neither lighter nor stronger, or the same model.
    no_better: usize,
}

/// What happened to one repo.
enum Outcome {
    Planned(Repo),
    TooLarge,
    Gated,
    WrongKind,
    NoBetter,
    Failed,
    RateLimited,
}

/// The repos that a search read, planned on this machine.
pub(crate) struct Loaded {
    pub(crate) runtime: loadmaster_plan::Runtime,
    hw: String,
    usable: u64,
    pub(crate) repos: Vec<Repo>,
    /// The name of each repo that was looked at: `repos`, and those that were ruled out.
    pub(crate) read: Vec<String>,
    /// Entries of the Hub's listings that were looked at.
    searched: usize,
    /// More `--candidates` find others.
    pub(crate) more: bool,
    /// With `--offline`: how long ago the Hub gave the list of repos.
    pub(crate) age: Option<Duration>,
    skipped: Skipped,
    pub(crate) rate_limited: bool,
    known: Known,
    /// The free space where downloads go.
    disk: Option<String>,
    /// The model of `--instead-of`.
    given: Option<Given>,
    kind: SuggestKind,
}

impl Loaded {
    /// What the model of `--instead-of` costs and is worth.
    pub(crate) fn given_line(&self) -> Option<String> {
        self.given.as_ref().map(Given::line)
    }
}

/// A finished `suggest`: the ranked rows and what was left out.
pub(crate) struct Found {
    pub(crate) results: Vec<Suggestion>,
    loaded: Loaded,
    /// What the marks of the TOK/S column mean.
    speed_notes: String,
}

pub fn run(a: SuggestArgs) -> anyhow::Result<ExitCode> {
    let f = find(&a)?;
    let any_fit = f.results.iter().any(|r| r.fit != "no");
    if let Some(given) = &f.loaded.given {
        return show_instead(&a, &f, given);
    }
    if a.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "hardware": f.loaded.hw,
                "runtime": f.loaded.runtime.name(),
                "ctx": a.ctx,
                "query": a.query,
                "for": Goal::from(a.goal),
                "searched": f.loaded.searched,
                "rate_limited": f.loaded.rate_limited,
                "results": f.results,
                "skipped": f.loaded.skipped,
            }))?
        );
    } else {
        crate::ui::print(&render(&a, &f, crate::ui::columns(std::io::stdout())));
    }
    Ok(ExitCode::from(if any_fit { 0 } else { 1 }))
}

/// Search the Hub, plan the candidates on this machine (or `--pretend` hardware), and rank
/// what passes the filters.
pub(crate) fn find(a: &SuggestArgs) -> anyhow::Result<Found> {
    let mut loaded = load(a, &AtomicBool::new(false), &|_, _| ())?;
    let filters = Filters {
        kind: loaded.kind,
        ..Filters::from(a)
    };
    let instead = loaded.given.is_some();
    for r in &loaded.repos {
        match pick::hidden(r, &filters, instead) {
            None => {}
            Some(Hidden::TooLarge) => loaded.skipped.too_large += 1,
            Some(Hidden::Disk) => loaded.skipped.disk += 1,
            Some(Hidden::Filter) => loaded.skipped.filtered += 1,
        }
    }
    let results = view(&loaded.repos, a.goal.into(), &filters, instead, a.limit);
    Ok(Found {
        speed_notes: loaded.known.notes(results.iter().map(|r| r.speed_source)),
        results,
        loaded,
    })
}

/// Read the candidates and plan every quant of each. It ends with an error soon after `stop`
/// is set. `seen` gets the name of each repo when it is read, and the repo when it is one to
/// show, in the order of the downloads. Used by the Find screen of the TUI.
pub(crate) fn load(
    a: &SuggestArgs,
    stop: &AtomicBool,
    seen: &(dyn Fn(&str, Option<&Repo>) + Sync),
) -> anyhow::Result<Loaded> {
    let runtime: loadmaster_plan::Runtime = a.runtime.into();
    if runtime == loadmaster_plan::Runtime::Exl3 {
        anyhow::bail!(
            "suggest searches GGUF (llama.cpp) and safetensors (vLLM) repos; exl3 is not supported yet"
        );
    }
    let gguf = runtime == loadmaster_plan::Runtime::LlamaCpp;
    if a.kind == SuggestKind::Audio && !gguf {
        anyhow::bail!("--kind audio searches llama.cpp (GGUF) models only for now");
    }
    let snap = super::snapshot(&a.hw)?;
    let (gpu, extra_gpus) = super::pick_gpus(&snap, &a.gpu)?;
    let gpus: Vec<&Gpu> = std::iter::once(&gpu).chain(&extra_gpus).collect();
    let hw = explain::hw_label(&gpus);
    let usable: u64 = gpus.iter().map(|g| g.usable_bytes).sum();
    // What a GGUF can use at most: the GPUs plus host RAM for offloaded layers; on unified
    // memory a plan must fit in the RAM free now (ADR 0007).
    let reach = match gpu.memory {
        MemoryKind::Unified => usable.min(snap.host.available_bytes),
        MemoryKind::Dedicated if gguf => usable + snap.host.available_bytes,
        MemoryKind::Dedicated => usable,
    };
    let mut req = PlanRequest {
        ctx: a.ctx,
        runtime,
        extra_gpus: extra_gpus.clone(),
        ..PlanRequest::default()
    };

    let known = Known::load(&a.speed, &gpus);
    let given = match &a.instead_of {
        Some(name) => {
            if !gguf {
                anyhow::bail!("--instead-of compares GGUF models (llama.cpp) only");
            }
            let g = Given::open(name, a.offline, &snap, &gpu, &req, &known)?;
            // The same context for every model, so that their memory compares.
            req.ctx = Some(g.ctx);
            Some(g)
        }
        None => None,
    };
    let kind = match &given {
        Some(g) if g.embedding => SuggestKind::Embed,
        _ => a.kind,
    };
    let hub = super::hub(a.offline);
    let disk = Disk::at(
        super::roots(Vec::new())
            .hf_hub
            .expect("the default roots name a hub cache"),
    );
    let mut skipped = Skipped::default();
    let candidates = candidates::find(&hub, a, kind, gguf, &mut skipped)?;
    let job = Job {
        hub: &hub,
        snap: &snap,
        gpu: &gpu,
        req: &req,
        reach,
        usable,
        kind,
        given: given.as_ref(),
        known: &known,
        disk: &disk,
    };
    // In the Hub's order, and the answer does not depend on which download ends first.
    let next = AtomicUsize::new(0);
    let limited = AtomicBool::new(false);
    let work = || {
        let mut done = Vec::new();
        while !stop.load(Ordering::SeqCst) && !limited.load(Ordering::SeqCst) {
            let i = next.fetch_add(1, Ordering::SeqCst);
            let Some(m) = candidates.repos.get(i) else {
                break;
            };
            let outcome = job.run(m, i, gguf);
            match &outcome {
                Outcome::RateLimited => limited.store(true, Ordering::SeqCst),
                Outcome::Planned(repo) => seen(&m.id, Some(repo)),
                _ => seen(&m.id, None),
            }
            done.push((i, outcome));
        }
        done
    };
    let mut outcomes: Vec<(usize, Outcome)> = std::thread::scope(|s| {
        let running: Vec<_> = (0..WORKERS).map(|_| s.spawn(work)).collect();
        running
            .into_iter()
            .flat_map(|r| r.join().expect("no panic in a plan"))
            .collect()
    });
    if stop.load(Ordering::SeqCst) {
        anyhow::bail!("the search was stopped");
    }
    outcomes.sort_by_key(|(i, _)| *i);
    let (mut repos, mut read) = (Vec::new(), Vec::new());
    for (i, o) in outcomes {
        match o {
            Outcome::Planned(r) => repos.push(r),
            Outcome::TooLarge => skipped.too_large += 1,
            Outcome::Gated => skipped.gated += 1,
            Outcome::WrongKind => skipped.wrong_kind += 1,
            Outcome::NoBetter => skipped.no_better += 1,
            Outcome::Failed => skipped.failed += 1,
            Outcome::RateLimited => continue,
        }
        read.push(candidates.repos[i].id.clone());
    }
    let rate_limited = limited.into_inner();
    Ok(Loaded {
        runtime,
        hw,
        usable,
        repos,
        read,
        searched: candidates.searched,
        more: (candidates.more && a.candidates < crate::MAX_CANDIDATES) || rate_limited,
        age: a.offline.then_some(candidates.age),
        skipped,
        rate_limited,
        disk: disk.line(),
        known,
        given,
        kind,
    })
}

/// Bytes of safetensors weights from the Hub's per-dtype parameter counts.
fn safetensors_bytes(m: &HubModel) -> Option<u64> {
    if m.dtypes.is_empty() {
        return m.params.map(|p| p * 2);
    }
    Some(
        m.dtypes
            .iter()
            .map(|(dtype, n)| {
                n * match dtype.as_str() {
                    "F64" | "I64" | "U64" => 8,
                    "F32" | "I32" | "U32" => 4,
                    "F16" | "BF16" | "I16" | "U16" => 2,
                    _ => 1,
                }
            })
            .sum(),
    )
}

struct Job<'a> {
    hub: &'a Hub,
    snap: &'a HwSnapshot,
    gpu: &'a Gpu,
    req: &'a PlanRequest,
    reach: u64,
    usable: u64,
    kind: SuggestKind,
    given: Option<&'a Given>,
    known: &'a Known,
    disk: &'a Disk,
}

impl Job<'_> {
    fn run(&self, m: &HubModel, rank: usize, gguf: bool) -> Outcome {
        let r = if gguf {
            self.gguf(m, rank)
        } else {
            self.safetensors(m, rank)
        };
        r.unwrap_or_else(|e| {
            tracing::debug!("suggest: {}: {e:#}", m.id);
            match e.downcast_ref::<HubError>() {
                Some(HubError::RateLimited(_)) => Outcome::RateLimited,
                Some(HubError::Gated(_)) => Outcome::Gated,
                _ => Outcome::Failed,
            }
        })
    }

    fn gguf(&self, m: &HubModel, rank: usize) -> anyhow::Result<Outcome> {
        let spec = Spec {
            repo: m.id.clone(),
            rev: "main".into(),
            file: None,
        };
        let files = self.hub.list(&spec.repo, &spec.rev)?;
        let quants = repo_quants(&files);
        let Some(smallest) = quants.first() else {
            return Ok(Outcome::Failed);
        };
        // Weights alone past everything the machine has: no header needed to rule it out.
        if smallest.size > self.reach {
            return Ok(Outcome::TooLarge);
        }
        let mut rp = plan_repo_quants(
            self.hub, &spec, &files, self.snap, self.gpu, self.req, self.known,
        )?;
        // A "quant" far below any real one is a stray file, not the model. The one whose
        // header was read has the parameters that its header says.
        let params = rp.model.params_total();
        let bits = |r: &RepoRow| r.size_bytes as f64 * 8.0 / params.max(1) as f64;
        rp.rows
            .retain(|r| r.exact || bits(r) >= MIN_BITS_PER_WEIGHT);
        let kind = rp.model.kind_label();
        if !kind_matches(self.kind, kind) {
            return Ok(Outcome::WrongKind);
        }
        if self.given.is_some_and(|g| g.same_model(&rp.model)) {
            return Ok(Outcome::NoBetter);
        }
        let quant = |row: RepoRow| Quant {
            disk: self
                .disk
                .check(missing_hf(&self.disk.root, &m.id, &row.files)),
            change: self.given.and_then(|g| g.change(&row)),
            row,
        };
        let quants: Vec<Quant> = rp.rows.into_iter().map(quant).collect();
        if self.given.is_some() && quants.iter().all(|q| q.change.is_none()) {
            return Ok(Outcome::NoBetter);
        }
        Ok(Outcome::Planned(Repo {
            id: m.id.clone(),
            params: Some(params),
            kind,
            gguf: true,
            rank,
            quants,
        }))
    }

    fn safetensors(&self, m: &HubModel, rank: usize) -> anyhow::Result<Outcome> {
        // vLLM keeps every weight on the GPUs.
        if safetensors_bytes(m).is_some_and(|b| b > self.usable) {
            return Ok(Outcome::TooLarge);
        }
        let files = self.hub.list(&m.id, "main")?;
        if !files.iter().any(|f| f.path == "config.json") {
            return Ok(Outcome::Failed);
        }
        let model = self.hub.open_safetensors(&m.id, "main", &files)?;
        let kind = model.kind_label();
        if !kind_matches(self.kind, kind) {
            return Ok(Outcome::WrongKind);
        }
        // What vLLM loads: the weights, the configuration and the tokenizer.
        let needed: Vec<_> = files
            .iter()
            .filter(|f| {
                [".safetensors", ".json", ".txt", ".model", ".jinja"]
                    .iter()
                    .any(|e| f.path.ends_with(e))
            })
            .cloned()
            .collect();
        let name = model.quant.to_string();
        let bytes = model.weight_bytes;
        let (row, _) = plan_row(
            &model, &name, "", bytes, true, self.snap, self.gpu, self.req,
        )?;
        Ok(Outcome::Planned(Repo {
            id: m.id.clone(),
            params: m.params,
            kind,
            gguf: false,
            rank,
            quants: vec![Quant {
                disk: self.disk.check(missing_hf(&self.disk.root, &m.id, &needed)),
                change: None,
                row,
            }],
        }))
    }
}

/// `30.5B`, `596M`.
pub(crate) fn params_text(p: Option<u64>) -> String {
    match p {
        Some(p) if p >= 1_000_000_000 => format!("{:.1}B", p as f64 / 1e9),
        Some(p) => format!("{}M", p / 1_000_000),
        None => "-".into(),
    }
}

/// How many repos were looked at, and why some are not in the list.
fn searched_line(searched: usize, skipped: &Skipped, rate_limited: bool) -> String {
    let style = crate::ui::style();
    let mut out = String::new();
    let mut counts = vec![format!("searched {searched} repos")];
    for (n, what) in [
        (skipped.too_large, "too large"),
        (skipped.disk, "larger than the free disk space"),
        (skipped.duplicates, "duplicates"),
        (
            skipped.other_publishers,
            "by other publishers (--any-publisher)",
        ),
        (skipped.wrong_kind, "other kinds"),
        (skipped.failed, "unreadable"),
        (skipped.filtered, "hidden by the filters"),
        (skipped.no_better, "neither lighter nor stronger"),
    ] {
        if n > 0 {
            counts.push(format!("{n} {what}"));
        }
    }
    if skipped.gated > 0 {
        counts.push(format!("{} gated (set HF_TOKEN)", skipped.gated));
    }
    out.push_str(&style.dim(&counts.join(" · ")));
    out.push('\n');
    if rate_limited {
        out.push_str(&format!(
            "{} stopped early: Hugging Face rate limit; set HF_TOKEN for a higher limit, or retry in a few minutes\n",
            style.yellow("!")
        ));
    }
    out
}

/// The answer to `--instead-of`: the given model, then a group of lighter models and a group
/// of stronger ones.
fn show_instead(a: &SuggestArgs, f: &Found, given: &Given) -> anyhow::Result<ExitCode> {
    let l = &f.loaded;
    let of = |why: Instead| -> Vec<&Suggestion> {
        let same = |r: &&Suggestion| r.change.is_some_and(|c| c.why == why);
        f.results.iter().filter(same).collect()
    };
    let (lighter, stronger) = (of(Instead::Lighter), of(Instead::Stronger));
    let best = lighter.first().or(stronger.first()).copied();
    let next = instead_of::next_step(given, best);
    let code = ExitCode::from(if f.results.is_empty() { 1 } else { 0 });
    if a.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "hardware": l.hw,
                "runtime": l.runtime.name(),
                "ctx": given.ctx,
                "query": a.query,
                "for": Goal::from(a.goal),
                "searched": l.searched,
                "rate_limited": l.rate_limited,
                "instead_of": given,
                "lighter": lighter,
                "stronger": stronger,
                "capability_is_estimate": true,
                "skipped": l.skipped,
            }))?
        );
        return Ok(code);
    }
    let style = crate::ui::style();
    let mut out = format!(
        "{}  ·  {}, {} usable  ·  ctx {}\n{}\n",
        style.bold(&format!("Instead of {}", given.name)),
        l.hw,
        explain::gib1(l.usable),
        given.ctx,
        given.line()
    );
    if let Some(d) = &l.disk {
        out.push_str(&format!("{d}\n"));
    }
    for (rows, title, none) in [
        (
            &lighter,
            "Lighter or faster: less memory or more tok/s, at most one class (8 points) less capable",
            "no lighter or faster model",
        ),
        (
            &stronger,
            "Stronger: more capable in the same memory",
            "no stronger model",
        ),
    ] {
        out.push_str(&format!("\n{}\n", style.bold(title)));
        if rows.is_empty() {
            out.push_str(&format!(
                "{none} among these repos; a search term or --candidates 200 looks further\n"
            ));
            continue;
        }
        for line in instead_of::table(rows, &Suggestion::fit_cell) {
            out.push_str(&line);
            out.push('\n');
        }
    }
    out.push_str("\nDIFF = this model minus the given one: GiB, tok/s, points\n");
    if f.results.iter().any(|r| r.n_cpu_moe.is_some()) {
        out.push_str(&style.dim(EXPERTS_NOTE));
    }
    for note in f.speed_notes.lines() {
        out.push_str(&format!("{}\n", style.dim(note)));
    }
    out.push_str(&next);
    out.push('\n');
    out.push_str(&searched_line(l.searched, &l.skipped, l.rate_limited));
    crate::ui::print(&out);
    Ok(code)
}

fn render(a: &SuggestArgs, f: &Found, width: Option<usize>) -> String {
    let Found {
        results,
        loaded: l,
        speed_notes,
    } = f;
    let hw = &l.hw;
    let style = crate::ui::style();
    let mut out = String::new();
    let source = match a.sort {
        SuggestSort::Trending => "trending",
        SuggestSort::Downloads => "most downloaded",
        SuggestSort::New => "newest",
    };
    let format = if l.runtime == loadmaster_plan::Runtime::LlamaCpp {
        "GGUF"
    } else {
        "safetensors"
    };
    out.push_str(&format!(
        "{}  ·  {}  ·  {}  ·  {source} {format} on Hugging Face{}\n{}\n",
        style.bold(&format!(
            "Models for {hw}, {} usable",
            explain::gib1(l.usable)
        )),
        l.runtime.name(),
        a.ctx
            .map_or("largest context that fits".to_owned(), |c| format!(
                "ctx {c}"
            )),
        a.query
            .as_deref()
            .map_or(String::new(), |q| format!(" matching \"{q}\"")),
        l.disk.as_ref().map_or(String::new(), |d| format!("{d}\n"))
    ));
    if results.is_empty() {
        out.push_str(&format!(
            "nothing that runs here among {} repos; try a search term, --sort downloads, a smaller --ctx, or --all\n",
            l.searched
        ));
    } else {
        let tok_s = |r: &Suggestion| speed_cell(r.tok_s_x10, r.speed_source);
        let col = |head: &str, right: bool, cell: &dyn Fn(&Suggestion) -> String| {
            Column::new(head, right, results.iter().map(cell).collect())
        };
        let mut cols = vec![
            col("MODEL", false, &Suggestion::short_name),
            col("SCORE", true, &|r| {
                score_table::score_cell(r.score.as_ref())
            }),
            col("PARAMS", true, &Suggestion::params_cell),
            col("KIND", false, &|r| r.kind.to_owned()),
            col("QUANT", false, &|r| r.quant.clone()),
            col("SIZE", true, &|r| explain::gib1(r.size_bytes)),
            col("FIT", false, &Suggestion::fit_cell),
            col("CTX", true, &|r| {
                if r.fit == "no" {
                    "-".to_owned()
                } else {
                    r.ctx.to_string()
                }
            }),
        ];
        if a.kind != SuggestKind::All {
            cols.remove(3);
        }
        if results.iter().any(|r| r.tok_s_x10.is_some()) {
            cols.push(col("TOK/S", true, &tok_s));
        }
        cols.push(col(score_table::PARTS, true, &|r| {
            score_table::parts_cell(r.score.as_ref())
        }));
        let hidden = score_table::drop_parts(&mut cols, width);
        out.push_str(&style.bold(&Column::line(&cols, None)));
        out.push('\n');
        for (i, r) in results.iter().enumerate() {
            let row = Column::line(&cols, Some(i));
            out.push_str(&if r.fit == "no" || r.disk.too_large() {
                style.dim(&row)
            } else {
                row
            });
            out.push('\n');
        }
        if let Some(note) = hidden {
            out.push_str(&format!("\n{}\n", style.dim(&note)));
        }
        let experts = results.iter().any(|r| r.n_cpu_moe.is_some());
        if experts || !speed_notes.is_empty() {
            out.push('\n');
        }
        if experts {
            out.push_str(&style.dim(EXPERTS_NOTE));
        }
        if !speed_notes.is_empty() {
            for note in speed_notes.lines() {
                out.push_str(&style.dim(note));
                out.push('\n');
            }
        }
        if a.explain {
            for r in results {
                let name = format!("{} {}", r.repo, r.quant);
                out.push_str(&score_table::explain(&name, r.score.as_ref()));
            }
        }
    }
    out.push('\n');
    out.push_str(&searched_line(l.searched, &l.skipped, l.rate_limited));
    let fitting = results.iter().filter(|r| r.fit != "no").count();
    if fitting > 0 && fitting < a.limit && !l.rate_limited && !a.quants {
        let what = match l.skipped.filtered {
            0 => "run here",
            _ => "run here and pass the filters",
        };
        out.push_str(&style.dim(&format!(
            "only {fitting} of the {} repos considered {what}; a search term (`loadmaster suggest 3b`) or --candidates 200 looks further",
            l.read.len()
        )));
        out.push('\n');
    }
    if a.kind == SuggestKind::Audio {
        out.push_str(&style.dim(
            "speech-to-text models such as Whisper and Parakeet run outside llama.cpp and are not planned",
        ));
        out.push('\n');
    }
    if let Some(top) = results.iter().find(|r| r.fit != "no") {
        out.push_str(&format!("exact plan: {}\n", top.plan));
    }
    out
}

#[cfg(test)]
mod tests {
    use loadmaster_plan::score::Inputs;

    use super::pick::rank;
    use super::*;

    /// A row at 32k context, Q4_K_M, half of the memory free.
    fn suggestion(repo: &str, full: bool, params: u64, tok_s: u32, goal: Goal) -> Suggestion {
        let score = (tok_s > 0).then(|| {
            Inputs {
                full_gpu: full,
                gpu_share_pct: if full { 100 } else { 60 },
                needed_bytes: 1,
                budget_bytes: 2,
                fills_budget: false,
                tok_s_x10: Some((tok_s * 10, tok_s * 10)),
                speed_at: Some(4096),
                speed_source: Default::default(),
                ctx: 32_768,
                embedding: false,
                params,
                params_active: None,
                bits_x100: 489,
            }
            .score(goal)
        });
        Suggestion {
            repo: repo.into(),
            params: Some(params),
            kind: "chat",
            quant: "Q4_K_M".into(),
            file: None,
            size_bytes: params / 2,
            fit: match (tok_s, full) {
                (0, _) => "no",
                (_, true) => "gpu",
                _ => "offload",
            },
            ctx: 32_768,
            gpu_bytes: 0,
            short_by: (tok_s == 0).then_some(9 << 30),
            exact: true,
            params_active: None,
            n_cpu_moe: None,
            disk: DiskFit::default(),
            change: None,
            tok_s_x10: (tok_s > 0).then_some((tok_s * 10, tok_s * 10)),
            speed_source: Source::Estimated,
            plan: format!("loadmaster plan hf://{repo}"),
            rank: 0,
            fields: score.as_ref().into(),
            score,
        }
    }

    fn ranked(goal: Goal) -> Vec<Suggestion> {
        let mut r = vec![
            suggestion("a/huge-400b", true, 400_000_000_000, 0, goal),
            suggestion("a/tiny-1b", true, 1_000_000_000, 400, goal),
            suggestion("a/small-8b", true, 8_000_000_000, 90, goal),
            suggestion("a/dense-27b", true, 27_000_000_000, 35, goal),
            suggestion("a/moe-35b-a3b", true, 35_000_000_000, 160, goal),
            suggestion("a/offload-120b", false, 120_000_000_000, 7, goal),
        ];
        rank(&mut r);
        r
    }

    #[test]
    fn the_goal_changes_the_order() {
        let mut out = String::new();
        for goal in [Goal::Balanced, Goal::Speed, Goal::Capability] {
            out.push_str(&format!("--for {}\n", goal.name()));
            for r in ranked(goal) {
                out.push_str(&format!(
                    "  {:<16} {:>3}  {}\n",
                    r.repo,
                    score_table::score_cell(r.score.as_ref()),
                    score_table::parts_cell(r.score.as_ref())
                ));
            }
        }
        insta::assert_snapshot!(out);
    }

    #[test]
    fn a_narrow_terminal_keeps_the_score() {
        use clap::Parser;
        let cli = crate::Cli::parse_from(["loadmaster", "suggest"]);
        let crate::Command::Suggest(a) = cli.command else {
            panic!("not suggest")
        };
        assert!(a.goal == crate::For::Balanced, "the default");
        let text = |width| {
            let found = Found {
                results: ranked(a.goal.into()),
                loaded: Loaded {
                    runtime: loadmaster_plan::Runtime::LlamaCpp,
                    hw: "RTX 4090".into(),
                    usable: 24 << 30,
                    repos: Vec::new(),
                    read: Vec::new(),
                    searched: 6,
                    more: false,
                    age: None,
                    skipped: Skipped::default(),
                    rate_limited: false,
                    known: Known::default(),
                    disk: None,
                    given: None,
                    kind: a.kind,
                },
                speed_notes: String::new(),
            };
            render(&a, &found, width)
        };
        let wide = text(None);
        assert!(
            wide.contains("SCORE") && wide.contains(score_table::PARTS),
            "{wide}"
        );
        assert!(wide.contains("✗ 9.0 GiB short"), "{wide}");
        let narrow = text(Some(80));
        assert!(
            narrow.contains("SCORE") && !narrow.contains(score_table::PARTS),
            "{narrow}"
        );
        assert!(narrow.contains("the terminal has 80"), "{narrow}");
    }

    #[test]
    fn safetensors_size_comes_from_dtype_counts() {
        let id = serde_json::json!({ "id": "Qwen/Qwen3-8B-AWQ" });
        let mut m = HubModel::from_json(&id).unwrap();
        m.dtypes = vec![
            ("I32".into(), 1_000),
            ("F16".into(), 500),
            ("F8_E4M3".into(), 10),
        ];
        assert_eq!(safetensors_bytes(&m), Some(4_000 + 1_000 + 10));
        m.dtypes.clear();
        m.params = Some(8);
        assert_eq!(safetensors_bytes(&m), Some(16), "BF16 assumed");
        assert_eq!(params_text(Some(30_532_000_000)), "30.5B");
        assert_eq!(params_text(Some(596_000_000)), "596M");
    }
}
