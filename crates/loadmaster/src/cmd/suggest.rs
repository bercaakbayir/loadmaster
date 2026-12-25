//! `suggest`: models on the Hugging Face Hub that run on this machine. A live search rather
//! than a shipped catalog, so new models appear the day they are published (ADR 0014): the
//! Hub's listing narrows the field, file sizes rule out what can never fit, and each
//! remaining repo is planned from its header exactly as `plan hf://org/repo` does.

mod instead_of;

use std::cmp::Reverse;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use loadmaster_hw::{Gpu, HwSnapshot, MemoryKind};
use loadmaster_plan::alternatives::Instead;
use loadmaster_plan::score::{self, Fields, Goal, Inputs, Score};
use loadmaster_plan::speed::Source;
use loadmaster_plan::{Error as PlanError, PlanRequest, explain};
use loadmaster_store::remote::{Error as HubError, Hub, HubModel, Search, Spec};
use serde::Serialize;

use super::disk_fit::{Disk, DiskFit, missing_hf};
use super::measured::{Known, speed_cell};
use super::plan::{
    EXPERTS_NOTE, RepoRow, SAME_SCORE, best_fit, fit_label, plan_repo_quants, repo_quants,
};
use super::score_table::{self, Column};
use instead_of::{Change, Given};

use crate::{SuggestArgs, SuggestKind, SuggestSort};

/// Known publishers, the only hand-kept data in `suggest` (it changes rarely; add an
/// organisation with a one-line PR). Quantizers that publish GGUFs of many models:
const QUANTIZERS: [&str; 4] = ["ggml-org", "unsloth", "bartowski", "lmstudio-community"];
/// Organisations that publish their own models (and often their own GGUF or AWQ builds).
const MAKERS: [&str; 36] = [
    "Qwen",
    "google",
    "meta-llama",
    "mistralai",
    "microsoft",
    "nvidia",
    "deepseek-ai",
    "openai",
    "LiquidAI",
    "openbmb",
    "ibm-granite",
    "JetBrains",
    "allenai",
    "HuggingFaceTB",
    "zai-org",
    "THUDM",
    "moonshotai",
    "MiniMaxAI",
    "tencent",
    "baidu",
    "XiaomiMiMo",
    "CohereLabs",
    "ByteDance-Seed",
    "inclusionAI",
    "stepfun-ai",
    "internlm",
    "OpenGVLab",
    "apple",
    "nomic-ai",
    "BAAI",
    "sentence-transformers",
    "intfloat",
    "mixedbread-ai",
    "Snowflake",
    "jinaai",
    "Alibaba-NLP",
];

/// Below this a GGUF cannot hold the whole model (the smallest llama.cpp quants are
/// about 1.6 bits per weight).
const MIN_BITS_PER_WEIGHT: f64 = 1.2;

/// Repos planned at once: each is a tree listing and one header fetch.
const WORKERS: usize = 12;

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
    /// Too small to score as high as the rows already found, so never planned.
    not_needed: usize,
    /// With `--instead-of`: neither lighter nor stronger, or the same model.
    no_better: usize,
}

/// What happened to one repo.
enum Outcome {
    /// For each goal: the repo's best quant, and for some mixture-of-experts models a second
    /// one.
    Planned(Vec<Vec<Suggestion>>),
    TooLarge,
    Gated,
    WrongKind,
    NoBetter,
    Failed,
    RateLimited,
}

/// A finished Hub search: the ranked rows and what was left out.
pub(crate) struct Found {
    pub(crate) runtime: loadmaster_plan::Runtime,
    pub(crate) hw: String,
    pub(crate) usable: u64,
    pub(crate) searched: usize,
    pub(crate) results: Vec<Suggestion>,
    /// The same for each other goal of [`find_for`], in its order.
    pub(crate) others: Vec<Vec<Suggestion>>,
    /// With `--offline`: how long ago the Hub gave the list of repos.
    pub(crate) age: Option<Duration>,
    skipped: Skipped,
    pub(crate) rate_limited: bool,
    /// What the marks of the TOK/S column mean.
    speed_notes: String,
    /// The free space where downloads go.
    disk: Option<String>,
    /// The model of `--instead-of`.
    given: Option<Given>,
}

impl Found {
    /// What the model of `--instead-of` costs and is worth.
    pub(crate) fn given_line(&self) -> Option<String> {
        self.given.as_ref().map(Given::line)
    }
}

pub fn run(a: SuggestArgs) -> anyhow::Result<ExitCode> {
    let f = find(&a)?;
    let any_fit = f.results.iter().any(|r| r.fit != "no");
    if let Some(given) = &f.given {
        return show_instead(&a, &f, given);
    }
    if a.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "hardware": f.hw,
                "runtime": f.runtime.name(),
                "ctx": a.ctx,
                "query": a.query,
                "for": Goal::from(a.goal),
                "searched": f.searched,
                "rate_limited": f.rate_limited,
                "results": f.results,
                "skipped": f.skipped,
            }))?
        );
    } else {
        crate::ui::print(&render(
            &a,
            f.runtime,
            &f.hw,
            f.usable,
            f.searched,
            &f.results,
            &f.skipped,
            f.rate_limited,
            &f.speed_notes,
            f.disk.as_deref(),
            crate::ui::columns(std::io::stdout()),
        ));
    }
    Ok(ExitCode::from(if any_fit { 0 } else { 1 }))
}

/// Search the Hub and plan the candidates on this machine (or `--pretend` hardware).
pub(crate) fn find(a: &SuggestArgs) -> anyhow::Result<Found> {
    find_for(a, &[], &AtomicBool::new(false), &|_| ())
}

/// [`find`] for the goal of `a` and for `more` goals, from the same downloads: each list is
/// what `find` gives for its goal. It ends with an error soon after `stop` is set. `seen` gets
/// the rows of each repo that is planned, for each goal, in the order of the downloads. Used
/// by the Find screen of the TUI.
pub(crate) fn find_for(
    a: &SuggestArgs,
    more: &[Goal],
    stop: &AtomicBool,
    seen: &(dyn Fn(&[Vec<Suggestion>]) + Sync),
) -> anyhow::Result<Found> {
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
    let (found, age) = search(&hub, a, kind, gguf)?;
    let mut skipped = Skipped::default();
    let (candidates, searched) = select(
        found,
        a.any_publisher,
        hub.has_token(),
        a.candidates as usize,
        &mut skipped,
    );

    // Plan the biggest models first, a batch at a time, and stop once no model as small as
    // the next one can score as high as the last row of the table: each plan costs a header
    // download (often 5-15 MB). Whole batches, so the answer does not depend on which
    // download ends first.
    let goals: Vec<Goal> = std::iter::once(Goal::from(a.goal))
        .chain(more.iter().copied())
        .collect();
    let ceiling = |m: &HubModel, goal| m.params.map_or(100, |p| score::ceiling(p, goal));
    let mut order: Vec<usize> = (0..candidates.len())
        .filter(|&i| {
            // Too small for the group of lighter models, whatever the quant.
            let best = |p| score::capability(p, 1600);
            let least = given.as_ref().map_or(0, Given::least_capability);
            candidates[i].params.is_none_or(|p| best(p) >= least)
        })
        .collect();
    order.sort_by_key(|&i| (Reverse(candidates[i].params.unwrap_or(u64::MAX)), i));
    let job = Job {
        hub: &hub,
        snap: &snap,
        gpu: &gpu,
        req: &req,
        reach,
        usable,
        kind,
        goals: &goals,
        given: given.as_ref(),
        known: &known,
        disk: &disk,
    };
    let mut lists: Vec<Vec<Suggestion>> = vec![Vec::new(); goals.len()];
    let mut rate_limited = false;
    let mut planned = 0;
    for batch in order.chunks(WORKERS) {
        let full = |(rows, &goal): (&Vec<Suggestion>, &Goal)| {
            let mut totals: Vec<u32> = rows
                .iter()
                .filter(|r| !r.disk.too_large())
                .filter_map(|r| Some(r.score.as_ref()?.total))
                .collect();
            totals.sort_unstable_by_key(|&t| Reverse(t));
            let last = a.limit.checked_sub(1).and_then(|i| totals.get(i));
            last.is_some_and(|&t| ceiling(&candidates[batch[0]], goal) < t)
        };
        let enough = given.is_none() && lists.iter().zip(&goals).all(full);
        if rate_limited || enough {
            break;
        }
        if stop.load(Ordering::SeqCst) {
            anyhow::bail!("the search was stopped");
        }
        planned += batch.len();
        let outcomes: Vec<Outcome> = std::thread::scope(|s| {
            let running: Vec<_> = batch
                .iter()
                .map(|&i| {
                    s.spawn({
                        let (job, m) = (&job, &candidates[i]);
                        move || {
                            let outcome = job.run(m, i, gguf);
                            if let Outcome::Planned(rows) = &outcome {
                                seen(rows);
                            }
                            outcome
                        }
                    })
                })
                .collect();
            running
                .into_iter()
                .map(|r| r.join().expect("no panic in a plan"))
                .collect()
        });
        for o in outcomes {
            match o {
                // Whether a repo fits does not depend on the goal.
                Outcome::Planned(s) if s[0][0].fit == "no" && !a.all => skipped.too_large += 1,
                Outcome::Planned(s) => {
                    for (i, (rows, results)) in s.into_iter().zip(&mut lists).enumerate() {
                        let (small, large): (Vec<_>, Vec<_>) =
                            rows.into_iter().partition(|r| !r.disk.too_large());
                        // One count per repo, and only when nothing of it is shown.
                        if !a.fits_disk {
                            results.extend(large);
                        } else if i == 0 {
                            skipped.disk += usize::from(small.is_empty());
                        }
                        results.extend(small);
                    }
                }
                Outcome::TooLarge => skipped.too_large += 1,
                Outcome::Gated => skipped.gated += 1,
                Outcome::WrongKind => skipped.wrong_kind += 1,
                Outcome::NoBetter => skipped.no_better += 1,
                Outcome::Failed => skipped.failed += 1,
                Outcome::RateLimited => rate_limited = true,
            }
        }
    }
    skipped.not_needed = candidates.len() - planned;
    for results in &mut lists {
        rank(results);
        if given.is_some() {
            // The strongest first in the second group, and `--limit` rows in each.
            let stronger = |r: &Suggestion| r.change.is_some_and(|c| c.why == Instead::Stronger);
            let (mut b, mut l): (Vec<_>, Vec<_>) =
                std::mem::take(results).into_iter().partition(stronger);
            b.sort_by_key(|r| (r.disk.too_large(), Reverse(r.change.map(|c| c.capability))));
            l.truncate(a.limit);
            b.truncate(a.limit);
            l.append(&mut b);
            *results = l;
        } else {
            results.truncate(a.limit);
        }
    }
    let results = lists.remove(0);
    Ok(Found {
        others: lists,
        age,
        disk: disk.line(),
        given,
        speed_notes: known.notes(results.iter().map(|r| r.speed_source)),
        runtime,
        hw,
        usable,
        searched,
        results,
        skipped,
        rate_limited,
    })
}

/// The Hub searches for these arguments, merged. `chat` adds no pipeline filter for GGUF
/// (many GGUF repos state none; the header decides), `text-generation` for safetensors. With
/// `--offline` also the age of the oldest answer.
fn search(
    hub: &Hub,
    a: &SuggestArgs,
    kind: SuggestKind,
    gguf: bool,
) -> anyhow::Result<(Vec<HubModel>, Option<Duration>)> {
    let format = if gguf { "gguf" } else { "safetensors" };
    let pipelines: Vec<Option<&str>> = match kind {
        SuggestKind::Chat if gguf => vec![None],
        SuggestKind::Chat => vec![Some("text-generation")],
        SuggestKind::Vision => vec![Some("image-text-to-text")],
        // Speech-input chat models, omni models (Gemma 4, MiniCPM-o) and ASR ports; the
        // projector header decides.
        SuggestKind::Audio => vec![
            Some("audio-text-to-text"),
            Some("any-to-any"),
            Some("automatic-speech-recognition"),
        ],
        SuggestKind::Embed => vec![Some("feature-extraction"), Some("sentence-similarity")],
    };
    let sort = match a.sort {
        SuggestSort::Trending => "trendingScore",
        SuggestSort::Downloads => "downloads",
        SuggestSort::New => "createdAt",
    };
    let mut out: Vec<HubModel> = Vec::new();
    let mut age = None;
    for p in pipelines {
        let q = Search {
            filters: std::iter::once(format.to_owned())
                .chain(p.map(str::to_owned))
                .collect(),
            text: a.query.clone(),
            sort,
            // The publisher filter drops many; ask for more than will be planned.
            limit: if a.any_publisher {
                a.candidates
            } else {
                (a.candidates * 3).min(300)
            },
        };
        for m in hub.search(&q)? {
            if !out.iter().any(|o| o.id == m.id) {
                out.push(m);
            }
        }
        if a.offline {
            age = age.max(hub.search_age(&q));
        }
    }
    Ok((out, age))
}

fn author(repo: &str) -> &str {
    repo.split('/').next().unwrap_or(repo)
}

/// A known publisher: a quantizer or a model maker from the lists above. (Being the base
/// model's own organisation is not enough: fine-tuners publish GGUFs of their own
/// fine-tunes.)
fn preferred(m: &HubModel) -> bool {
    let by = author(&m.id);
    QUANTIZERS.contains(&by) || MAKERS.iter().any(|o| o.eq_ignore_ascii_case(by))
}

/// The repos to plan, in the Hub's order, until `limit` are kept: gated ones need a token,
/// only known publishers unless `any_publisher`, and one repo per base model (a later repo
/// by a preferred publisher replaces an earlier one that is not). Returns them and how many
/// listings were examined; each skip is counted in `skipped`.
fn select(
    found: Vec<HubModel>,
    any_publisher: bool,
    has_token: bool,
    limit: usize,
    skipped: &mut Skipped,
) -> (Vec<HubModel>, usize) {
    let key = |m: &HubModel| m.base.clone().unwrap_or_else(|| m.id.clone());
    let mut kept: Vec<HubModel> = Vec::new();
    let mut examined = 0;
    for m in found {
        if kept.len() >= limit {
            break;
        }
        examined += 1;
        if m.gated && !has_token {
            skipped.gated += 1;
        } else if !any_publisher && !preferred(&m) {
            skipped.other_publishers += 1;
        } else if let Some(k) = kept.iter_mut().find(|k| key(k) == key(&m)) {
            skipped.duplicates += 1;
            if preferred(&m) && !preferred(k) {
                *k = m;
            }
        } else {
            kept.push(m);
        }
    }
    (kept, examined)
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

/// What fits on the disk first; then the best score; then the higher capability part, then the Hub's order. Models that
/// do not fit have no score and come last, the largest first.
pub(crate) fn rank(results: &mut [Suggestion]) {
    results.sort_by_key(|r| {
        let score = r.score.as_ref();
        (
            r.disk.too_large(),
            Reverse(score.map(|s| (s.total, s.parts.capability))),
            Reverse(if score.is_none() { r.params } else { None }),
            r.rank,
        )
    });
}

fn kind_matches(want: SuggestKind, got: &str) -> bool {
    match want {
        SuggestKind::Chat => got != "embed",
        SuggestKind::Vision => matches!(got, "vision" | "omni"),
        SuggestKind::Audio => matches!(got, "audio" | "omni"),
        SuggestKind::Embed => got == "embed",
    }
}

struct Job<'a> {
    hub: &'a Hub,
    snap: &'a HwSnapshot,
    gpu: &'a Gpu,
    req: &'a PlanRequest,
    reach: u64,
    usable: u64,
    kind: SuggestKind,
    goals: &'a [Goal],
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
        // A "quant" far below any real one is a stray file, not the model.
        if let Some(params) = m.params.filter(|&p| p > 0) {
            rp.rows
                .retain(|r| r.size_bytes as f64 * 8.0 / params as f64 >= MIN_BITS_PER_WEIGHT);
            if rp.rows.is_empty() {
                return Ok(Outcome::Failed);
            }
        }
        let kind = rp.model.kind_label();
        if !kind_matches(self.kind, kind) {
            return Ok(Outcome::WrongKind);
        }
        let disk = |row: &RepoRow| {
            self.disk
                .check(missing_hf(&self.disk.root, &m.id, &row.files))
        };
        // Choose among the quants that fit on the disk, when there is one.
        if rp
            .rows
            .iter()
            .any(|r| r.fit != "no" && !disk(r).too_large())
        {
            rp.rows.retain(|r| !disk(r).too_large());
        }
        let suggestion = |row: &RepoRow, change: Option<Change>, goal: Goal| {
            let score = row.score(goal);
            Suggestion {
                repo: m.id.clone(),
                params: Some(rp.model.params_total()),
                kind,
                quant: row.quant.clone(),
                file: Some(row.file.clone()),
                size_bytes: row.size_bytes,
                fit: row.fit,
                ctx: row.ctx,
                gpu_bytes: row.gpu_bytes,
                short_by: row.short_by,
                exact: row.exact,
                tok_s_x10: row.tok_s_x10,
                speed_source: row.speed_source,
                params_active: row.params_active,
                n_cpu_moe: row.n_cpu_moe,
                disk: disk(row),
                change,
                plan: format!("loadmaster plan hf://{}/{}", m.id, row.file),
                rank,
                fields: score.as_ref().into(),
                score,
            }
        };
        if let Some(given) = self.given {
            if given.same_model(&rp.model) {
                return Ok(Outcome::NoBetter);
            }
            let of = |&goal: &Goal| -> Vec<Suggestion> {
                let chosen = given.choose(&rp.rows, goal).into_iter();
                chosen
                    .map(|(i, change)| suggestion(&rp.rows[i], Some(change), goal))
                    .collect()
            };
            let out: Vec<Vec<Suggestion>> = self.goals.iter().map(of).collect();
            // Which groups have a quant does not depend on the goal.
            return Ok(if out[0].is_empty() {
                Outcome::NoBetter
            } else {
                Outcome::Planned(out)
            });
        }
        let of = |&goal: &Goal| {
            let i = best_fit(&rp.rows, goal).unwrap_or(0);
            let mut out = vec![suggestion(&rp.rows[i], None, goal)];
            let experts = experts_row(&rp.rows, i, goal);
            out.extend(experts.map(|i| suggestion(&rp.rows[i], None, goal)));
            out
        };
        Ok(Outcome::Planned(self.goals.iter().map(of).collect()))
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
        let disk = self.disk.check(missing_hf(&self.disk.root, &m.id, &needed));
        let s = |fit, ctx, gpu_bytes, short_by, score: Option<Score>| Suggestion {
            repo: m.id.clone(),
            params: m.params,
            kind,
            quant: model.quant.to_string(),
            file: None,
            size_bytes: model.weight_bytes,
            fit,
            params_active: model.params_active(),
            n_cpu_moe: None,
            disk,
            change: None,
            ctx,
            gpu_bytes,
            short_by,
            exact: true,
            tok_s_x10: None,
            speed_source: Source::Estimated,
            plan: format!("loadmaster plan hf://{} --runtime vllm", m.id),
            rank,
            fields: score.as_ref().into(),
            score,
        };
        let plan = match loadmaster_plan::plan(&model, self.snap, self.gpu, self.req) {
            Ok(p) => Ok(p),
            Err(PlanError::CannotFit(n)) => Err(n),
            Err(e) => return Err(e.into()),
        };
        let of = |&goal: &Goal| {
            vec![match &plan {
                Ok(p) => {
                    let score = Inputs::new(&model, p).score(goal);
                    s("gpu", p.ctx, p.footprint.gpu_bytes, None, Some(score))
                }
                Err(n) => s("no", n.ctx, n.closest.gpu_bytes, Some(n.short_by), None),
            }]
        };
        Ok(Outcome::Planned(self.goals.iter().map(of).collect()))
    }
}

/// A mixture-of-experts model that is only whole on the GPU as a poor quant: the quant with
/// experts on the CPU that is clearly better, as a row of its own.
fn experts_row(rows: &[RepoRow], best: usize, goal: Goal) -> Option<usize> {
    let capability = |r: &RepoRow| r.score(goal).map(|s| s.parts.capability);
    let than = capability(&rows[best]).filter(|_| rows[best].fit == "gpu")? + SAME_SCORE;
    let with_experts: Vec<usize> = (0..rows.len())
        .filter(|&i| rows[i].n_cpu_moe.is_some() && capability(&rows[i]) > Some(than))
        .collect();
    let of: Vec<RepoRow> = with_experts.iter().map(|&i| rows[i].clone()).collect();
    best_fit(&of, goal).map(|i| with_experts[i])
}

/// `30.5B`, `596M`.
fn params_text(p: Option<u64>) -> String {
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
        (skipped.not_needed, "too small to score higher"),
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
                "hardware": f.hw,
                "runtime": f.runtime.name(),
                "ctx": given.ctx,
                "query": a.query,
                "for": Goal::from(a.goal),
                "searched": f.searched,
                "rate_limited": f.rate_limited,
                "instead_of": given,
                "lighter": lighter,
                "stronger": stronger,
                "capability_is_estimate": true,
                "skipped": f.skipped,
            }))?
        );
        return Ok(code);
    }
    let style = crate::ui::style();
    let mut out = format!(
        "{}  ·  {}, {} usable  ·  ctx {}\n{}\n",
        style.bold(&format!("Instead of {}", given.name)),
        f.hw,
        explain::gib1(f.usable),
        given.ctx,
        given.line()
    );
    if let Some(d) = &f.disk {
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
                "{none} among these repos; a search term or --candidates 100 looks further\n"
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
    out.push_str(&searched_line(f.searched, &f.skipped, f.rate_limited));
    crate::ui::print(&out);
    Ok(code)
}

#[allow(clippy::too_many_arguments)]
fn render(
    a: &SuggestArgs,
    runtime: loadmaster_plan::Runtime,
    hw: &str,
    usable: u64,
    searched: usize,
    results: &[Suggestion],
    skipped: &Skipped,
    rate_limited: bool,
    speed_notes: &str,
    disk: Option<&str>,
    width: Option<usize>,
) -> String {
    let style = crate::ui::style();
    let mut out = String::new();
    let source = match a.sort {
        SuggestSort::Trending => "trending",
        SuggestSort::Downloads => "most downloaded",
        SuggestSort::New => "newest",
    };
    let format = if runtime == loadmaster_plan::Runtime::LlamaCpp {
        "GGUF"
    } else {
        "safetensors"
    };
    out.push_str(&format!(
        "{}  ·  {}  ·  {}  ·  {source} {format} on Hugging Face{}\n{}\n",
        style.bold(&format!(
            "Models for {hw}, {} usable",
            explain::gib1(usable)
        )),
        runtime.name(),
        a.ctx
            .map_or("largest context that fits".to_owned(), |c| format!(
                "ctx {c}"
            )),
        a.query
            .as_deref()
            .map_or(String::new(), |q| format!(" matching \"{q}\"")),
        disk.map_or(String::new(), |d| format!("{d}\n"))
    ));
    if results.is_empty() {
        out.push_str(&format!(
            "nothing that runs here among {searched} repos; try a search term, --sort downloads, a smaller --ctx, or --all\n"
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
    out.push_str(&searched_line(searched, skipped, rate_limited));
    let fitting = results.iter().filter(|r| r.fit != "no").count();
    if fitting > 0 && fitting < a.limit && !rate_limited {
        out.push_str(&style.dim(&format!(
            "only {fitting} of the {} repos considered run here; a search term (`loadmaster suggest 3b`) or --candidates 100 looks further",
            a.candidates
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
    use super::*;

    fn hub_model(id: &str, base: Option<&str>) -> HubModel {
        HubModel {
            id: id.into(),
            downloads: 0,
            trending: 0.0,
            created: None,
            gated: false,
            pipeline: None,
            tags: Vec::new(),
            base: base.map(str::to_owned),
            params: None,
            arch: None,
            dtypes: Vec::new(),
        }
    }

    #[test]
    fn select_keeps_known_publishers_once_per_base_model() {
        let found = || {
            vec![
                hub_model("someone/Qwen3-8B-GGUF", Some("Qwen/Qwen3-8B")),
                hub_model("bartowski/Qwen3-8B-GGUF", Some("Qwen/Qwen3-8B")),
                hub_model("unsloth/Qwen3-8B-GGUF", Some("Qwen/Qwen3-8B")),
                hub_model(
                    "google/gemma-3-4b-it-qat-q4_0-gguf",
                    Some("google/gemma-3-4b-it"),
                ),
                hub_model("x/standalone-GGUF", None),
            ]
        };
        let ids = |v: &[HubModel]| v.iter().map(|m| m.id.clone()).collect::<Vec<_>>();
        let mut sk = Skipped::default();
        let (kept, examined) = select(found(), false, false, 10, &mut sk);
        assert_eq!(
            ids(&kept),
            [
                "bartowski/Qwen3-8B-GGUF",
                "google/gemma-3-4b-it-qat-q4_0-gguf"
            ],
            "a model maker counts as a known publisher; an unknown original upload does not"
        );
        assert_eq!((examined, sk.other_publishers, sk.duplicates), (5, 2, 1));

        // --any-publisher: the first per base, replaced by a known quantizer's.
        let mut sk = Skipped::default();
        let (kept, _) = select(found(), true, false, 10, &mut sk);
        assert_eq!(
            ids(&kept),
            [
                "bartowski/Qwen3-8B-GGUF",
                "google/gemma-3-4b-it-qat-q4_0-gguf",
                "x/standalone-GGUF"
            ]
        );
        assert_eq!(sk.duplicates, 2);

        // Stops once `limit` are kept.
        let mut sk = Skipped::default();
        let (kept, examined) = select(found(), true, false, 1, &mut sk);
        assert_eq!((kept.len(), examined), (1, 1));
    }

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
            let rows = ranked(a.goal.into());
            let runtime = loadmaster_plan::Runtime::LlamaCpp;
            let skipped = Skipped::default();
            render(
                &a,
                runtime,
                "RTX 4090",
                24 << 30,
                6,
                &rows,
                &skipped,
                false,
                "",
                None,
                width,
            )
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
        let mut m = hub_model("Qwen/Qwen3-8B-AWQ", None);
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
