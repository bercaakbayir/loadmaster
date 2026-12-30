//! What `suggest` and the Find screen show of the repos that were read: the filters, the
//! quant that stands for each model, and the order.

use std::cmp::Reverse;
use std::collections::HashMap;

use loadmaster_plan::alternatives::Instead;
use loadmaster_plan::score::Goal;

use super::{Change, Suggestion, publisher_is_known};
use crate::cmd::disk_fit::DiskFit;
use crate::cmd::plan::{RepoRow, SAME_SCORE, best_fit};
use crate::{SizeClass, SuggestArgs, SuggestKind};

/// A repo that was read, with every quant planned on this machine.
#[derive(Debug, Clone)]
pub(crate) struct Repo {
    pub(crate) id: String,
    pub(crate) params: Option<u64>,
    /// `chat`, `vision`, `audio`, `omni` or `embed`.
    pub(crate) kind: &'static str,
    /// Its quants are files that `pull` can download.
    pub(crate) gguf: bool,
    /// Position in the Hub's order (0 = most trending or downloaded).
    pub(crate) rank: usize,
    /// The smallest first.
    pub(crate) quants: Vec<Quant>,
}

#[derive(Debug, Clone)]
pub(crate) struct Quant {
    pub(crate) row: RepoRow,
    pub(crate) disk: DiskFit,
    /// With `--instead-of`: how it differs from the given model.
    pub(crate) change: Option<Change>,
}

/// Which plans to show.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum Fit {
    /// Those that do not fit too.
    Any,
    #[default]
    Runs,
    /// Every layer and expert on the GPU.
    Gpu,
    /// A part on the CPU.
    Offload,
}

/// What to show of the repos that were read. No filter needs the Hub again.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Filters {
    pub(crate) kind: SuggestKind,
    pub(crate) size: Option<SizeClass>,
    pub(crate) fit: Fit,
    /// Hide what is larger than the free disk space.
    pub(crate) disk: bool,
    /// Every quant is a row, and not only the best one of each model.
    pub(crate) quants: bool,
    /// Only mixture-of-experts models.
    pub(crate) moe: bool,
    /// Hide what is slower, or has no speed.
    pub(crate) min_tok_s: Option<u32>,
    /// Repos by anyone, and not only by the known publishers.
    pub(crate) anyone: bool,
}

impl From<&SuggestArgs> for Filters {
    fn from(a: &SuggestArgs) -> Self {
        Filters {
            kind: a.kind,
            size: a.size,
            fit: match a.fit {
                Some(crate::SuggestFit::Gpu) => Fit::Gpu,
                Some(crate::SuggestFit::Offload) => Fit::Offload,
                None if a.all => Fit::Any,
                None => Fit::Runs,
            },
            disk: a.fits_disk,
            quants: a.quants,
            moe: a.moe,
            min_tok_s: a.min_tok_s,
            anyone: a.any_publisher,
        }
    }
}

pub(super) fn kind_matches(want: SuggestKind, got: &str) -> bool {
    match want {
        SuggestKind::All => true,
        SuggestKind::Chat => got != "embed",
        SuggestKind::Vision => matches!(got, "vision" | "omni"),
        SuggestKind::Audio => matches!(got, "audio" | "omni"),
        SuggestKind::Embed => got == "embed",
    }
}

impl SizeClass {
    /// By whole billions: a model that is sold as 4B can have 4.6 billion parameters.
    fn has(self, params: u64) -> bool {
        match params / 1_000_000_000 {
            0..=4 => self == SizeClass::Small,
            5..=12 => self == SizeClass::Medium,
            13..=30 => self == SizeClass::Large,
            _ => self == SizeClass::Huge,
        }
    }
}

impl Filters {
    fn repo(&self, r: &Repo) -> bool {
        kind_matches(self.kind, r.kind)
            && (self.anyone || publisher_is_known(&r.id))
            && self.size.is_none_or(|s| r.params.is_some_and(|p| s.has(p)))
            && (!self.moe || r.quants.iter().any(|q| q.row.params_active.is_some()))
    }

    fn quant(&self, q: &Quant) -> bool {
        // The middle of the estimate.
        let speed = |min: u32| {
            let of = q.row.tok_s_x10;
            of.is_some_and(|(lo, hi)| (lo + hi) / 2 >= min * 10)
        };
        (match self.fit {
            Fit::Any => true,
            Fit::Runs => q.row.fit != "no",
            Fit::Gpu => q.row.fit == "gpu",
            Fit::Offload => q.row.fit == "offload",
        }) && !(self.disk && q.disk.too_large())
            && self.min_tok_s.is_none_or(speed)
    }
}

/// The best of these quants for `goal`.
fn best<'a>(among: &[&'a Quant], goal: Goal) -> Option<&'a Quant> {
    let rows: Vec<&RepoRow> = among.iter().map(|q| &q.row).collect();
    best_fit(&rows, goal).map(|i| among[i])
}

/// A mixture-of-experts model that is only whole on the GPU as a poor quant: the quant with
/// experts on the CPU that is clearly better, as a row of its own.
fn with_experts<'a>(among: &[&'a Quant], than: &Quant, goal: Goal) -> Option<&'a Quant> {
    let capability = |r: &RepoRow| r.score(goal).map(|s| s.parts.capability);
    let least = capability(&than.row).filter(|_| than.row.fit == "gpu")? + SAME_SCORE;
    let better: Vec<&Quant> = among
        .iter()
        .copied()
        .filter(|q| q.row.n_cpu_moe.is_some() && capability(&q.row) > Some(least))
        .collect();
    best(&better, goal)
}

impl Repo {
    /// The quants that show, which all pass the filters.
    fn shown(&self, goal: Goal, f: &Filters, instead: bool) -> Vec<&Quant> {
        let mut pass: Vec<&Quant> = self.quants.iter().filter(|q| f.quant(q)).collect();
        if instead {
            pass.retain(|q| q.change.is_some());
        }
        if f.quants || pass.is_empty() {
            return pass;
        }
        // Choose among the quants that fit on the disk, when there is one.
        let small = |q: &&Quant| !q.disk.too_large();
        if pass.iter().any(|q| q.row.fit != "no" && small(q)) {
            pass.retain(small);
        }
        if instead {
            let of = |why| {
                let same = |q: &&Quant| q.change.is_some_and(|c| c.why == why);
                let group: Vec<&Quant> = pass.iter().copied().filter(same).collect();
                best(&group, goal)
            };
            return [Instead::Lighter, Instead::Stronger]
                .into_iter()
                .filter_map(of)
                .collect();
        }
        let first = best(&pass, goal).unwrap_or(pass[0]);
        std::iter::once(first)
            .chain(with_experts(&pass, first, goal))
            .collect()
    }

    fn suggestion(&self, q: &Quant, goal: Goal) -> Suggestion {
        let row = &q.row;
        let score = row.score(goal);
        let plan = if self.gguf {
            format!("loadmaster plan hf://{}/{}", self.id, row.file)
        } else {
            format!("loadmaster plan hf://{} --runtime vllm", self.id)
        };
        Suggestion {
            repo: self.id.clone(),
            params: self.params,
            kind: self.kind,
            quant: row.quant.clone(),
            file: self.gguf.then(|| row.file.clone()),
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
            disk: q.disk,
            change: q.change,
            plan,
            rank: self.rank,
            fields: score.as_ref().into(),
            score,
        }
    }
}

/// Why a repo that was read shows nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Hidden {
    TooLarge,
    Disk,
    Filter,
}

pub(super) fn hidden(r: &Repo, f: &Filters, instead: bool) -> Option<Hidden> {
    if f.repo(r) && !r.shown(Goal::Balanced, f, instead).is_empty() {
        return None;
    }
    let more_disk = Filters {
        disk: false,
        ..f.clone()
    };
    Some(if r.quants.iter().all(|q| q.row.fit == "no") {
        Hidden::TooLarge
    } else if f.disk && hidden(r, &more_disk, instead).is_none() {
        Hidden::Disk
    } else {
        Hidden::Filter
    })
}

/// The rows for `goal`, the best first. `limit` counts models when each quant is a row, and
/// each of the two groups when the models are to replace another one (`instead`).
pub(crate) fn view(
    repos: &[Repo],
    goal: Goal,
    f: &Filters,
    instead: bool,
    limit: usize,
) -> Vec<Suggestion> {
    let mut rows: Vec<Suggestion> = repos
        .iter()
        .filter(|r| f.repo(r))
        .flat_map(|r| {
            let shown = r.shown(goal, f, instead).into_iter();
            shown.map(|q| r.suggestion(q, goal))
        })
        .collect();
    rank(&mut rows);
    if instead {
        // The strongest first in the second group.
        let is_stronger = |r: &Suggestion| r.change.is_some_and(|c| c.why == Instead::Stronger);
        let (mut stronger, mut lighter): (Vec<_>, Vec<_>) = rows.into_iter().partition(is_stronger);
        stronger.sort_by_key(|r| (r.disk.too_large(), Reverse(r.change.map(|c| c.capability))));
        for group in [&mut lighter, &mut stronger] {
            together(group, f.quants, limit);
        }
        lighter.append(&mut stronger);
        return lighter;
    }
    together(&mut rows, f.quants, limit);
    rows
}

/// Keep `limit` rows, or the quants of `limit` models, which then go next to each other in the
/// place of the best one.
fn together(rows: &mut Vec<Suggestion>, quants: bool, limit: usize) {
    if !quants {
        return rows.truncate(limit);
    }
    let mut place: HashMap<String, usize> = HashMap::new();
    for r in rows.iter() {
        let n = place.len();
        place.entry(r.repo.clone()).or_insert(n);
    }
    rows.retain(|r| place[&r.repo] < limit);
    rows.sort_by_key(|r| place[&r.repo]);
}

/// What fits on the disk first; then the best score; then the higher capability part, then
/// the Hub's order. Models that do not fit have no score and come last, the largest first.
pub(super) fn rank(rows: &mut [Suggestion]) {
    rows.sort_by(|a, b| {
        let key = |r: &Suggestion| {
            let score = r.score.as_ref();
            (
                r.disk.too_large(),
                Reverse(score.map(|s| (s.total, s.parts.capability))),
                Reverse(if score.is_none() { r.params } else { None }),
                r.rank,
            )
        };
        // The name last: the order must not depend on which download ended first.
        key(a).cmp(&key(b)).then_with(|| a.repo.cmp(&b.repo))
    });
}
