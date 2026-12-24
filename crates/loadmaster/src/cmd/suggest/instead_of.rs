//! `suggest --instead-of`: other models against one that the user runs, at the same context.

use loadmaster_model::ModelInfo;
use loadmaster_plan::PlanRequest;
use loadmaster_plan::alternatives::{CLASS, Difference, Instead, Weighed};
use loadmaster_plan::explain;
use loadmaster_plan::score::Goal;
use loadmaster_plan::speed::Source;
use serde::Serialize;

use super::{Suggestion, params_text};
use crate::cmd::Target;
use crate::cmd::measured::{Known, speed_cell};
use crate::cmd::plan::{RepoRow, best_fit, plan_repo_quants, plan_row};
use crate::cmd::score_table::Column;

/// With no `--ctx`, models are compared at this context, or at the largest that the given
/// model gets, if that is less. More would mostly compare KV caches.
const CTX: u32 = 32_768;

/// The model to replace, planned on this machine.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct Given {
    /// As the user typed it.
    pub(crate) name: String,
    /// The one file that was planned, also when `name` is a repo.
    file: String,
    /// Its own name.
    model: String,
    quant: String,
    pub(crate) ctx: u32,
    params: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    params_active: Option<u64>,
    fit: &'static str,
    #[serde(flatten)]
    weighed: Weighed,
    #[serde(skip_serializing_if = "Source::is_estimated")]
    speed_source: Source,
    #[serde(skip)]
    pub(super) embedding: bool,
    #[serde(skip)]
    arch: String,
    #[serde(skip)]
    n_layer: u32,
}

/// Why a row is in the list, and by how much it differs.
#[derive(Debug, Clone, Copy, Serialize)]
pub(crate) struct Change {
    #[serde(skip)]
    pub(crate) why: Instead,
    pub(super) memory_bytes: u64,
    pub(super) capability: u32,
    pub(super) difference: Difference,
}

impl Change {
    /// `-1.2 GiB of memory, +8 tok/s, +3 capability`: this model minus the given one.
    pub(crate) fn line(&self) -> String {
        let d = &self.difference;
        let speed = d.tok_s_x10.map_or(String::new(), |t| {
            format!(", {} tok/s", signed_int((t as f64 / 10.0).round() as i64))
        });
        format!(
            "{} GiB of memory{speed}, {} capability",
            signed(d.memory_bytes as f64 / f64::from(1u32 << 30)),
            signed_int(d.capability)
        )
    }
}

/// What a planned quant costs and is worth. `None` when it does not fit.
fn weigh(r: &RepoRow) -> Option<Weighed> {
    Some(Weighed {
        memory_bytes: r.memory_bytes,
        tok_s_x10: r.tok_s_x10,
        capability: r.score(Goal::Balanced)?.parts.capability,
    })
}

impl Given {
    /// Plan the model that `name` means: a local model or an `hf://` one. A repo with no file
    /// named gives its recommended quant.
    pub(super) fn open(
        name: &str,
        offline: bool,
        snap: &loadmaster_hw::HwSnapshot,
        gpu: &loadmaster_hw::Gpu,
        req: &PlanRequest,
        known: &Known,
    ) -> anyhow::Result<Self> {
        let hub = crate::cmd::hub(offline);
        let target = crate::cmd::open_target(name, offline, true)?;
        let at = |ctx: Option<u32>| -> anyhow::Result<(ModelInfo, RepoRow)> {
            let req = PlanRequest { ctx, ..req.clone() };
            match &target {
                Target::Model(m, sha) => {
                    if m.format != loadmaster_model::Format::Gguf {
                        anyhow::bail!("{name}: --instead-of compares GGUF models (llama.cpp)");
                    }
                    let measured = match sha {
                        Some(sha) => known.of_sha(Some(sha)),
                        None => known.of_path(&m.path),
                    };
                    let req = known.request(&req, measured);
                    let quant = m.quant.to_string();
                    let (row, _) =
                        plan_row(m, &quant, name, m.weight_bytes, true, snap, gpu, &req)?;
                    Ok(((**m).clone(), row))
                }
                Target::Repo { spec, files } => {
                    let mut p = plan_repo_quants(&hub, spec, files, snap, gpu, &req, known)?;
                    let i = best_fit(&p.rows, Goal::Balanced).unwrap_or(0);
                    Ok((p.model, p.rows.swap_remove(i)))
                }
            }
        };
        let (mut model, mut row) = at(req.ctx)?;
        if req.ctx.is_none() && row.ctx > CTX {
            (model, row) = at(Some(CTX))?;
        }
        let Some(weighed) = weigh(&row) else {
            anyhow::bail!(
                "{name} does not fit this machine at ctx {} ({} short), so there is nothing to compare with; `loadmaster suggest` lists what fits",
                row.ctx,
                explain::gib1(row.short_by.unwrap_or(0))
            );
        };
        Ok(Given {
            name: name.to_owned(),
            file: match &target {
                Target::Model(..) => name.to_owned(),
                Target::Repo { spec, .. } => format!("hf://{}/{}", spec.repo, row.file),
            },
            model: model.name.clone().unwrap_or_else(|| name.to_owned()),
            quant: row.quant.clone(),
            ctx: row.ctx,
            params: model.params_total(),
            params_active: model.params_active(),
            fit: row.fit,
            weighed,
            speed_source: row.speed_source,
            embedding: model.is_embedding(),
            arch: model.arch.clone(),
            n_layer: model.n_layer,
        })
    }

    /// The lowest capability part that can stand in for this model.
    pub(super) fn least_capability(&self) -> u32 {
        self.weighed.capability.saturating_sub(CLASS)
    }

    /// The same model, maybe in another quant or tuned further: `plan` compares quants.
    pub(super) fn same_model(&self, m: &ModelInfo) -> bool {
        m.arch == self.arch && m.n_layer == self.n_layer && m.params_total() == self.params
    }

    fn change(&self, r: &RepoRow) -> Option<Change> {
        let w = weigh(r)?;
        Some(Change {
            why: w.instead_of(&self.weighed)?,
            memory_bytes: w.memory_bytes,
            capability: w.capability,
            difference: w.minus(&self.weighed),
        })
    }

    /// The best quant of a repo for each group it has one in.
    pub(super) fn choose(&self, rows: &[RepoRow], goal: Goal) -> Vec<(usize, Change)> {
        [Instead::Lighter, Instead::Stronger]
            .into_iter()
            .filter_map(|why| {
                let of: Vec<(usize, Change)> = rows
                    .iter()
                    .enumerate()
                    .filter_map(|(i, r)| Some((i, self.change(r)?)))
                    .filter(|(_, c)| c.why == why)
                    .collect();
                let among: Vec<RepoRow> = of.iter().map(|(i, _)| rows[*i].clone()).collect();
                best_fit(&among, goal).map(|i| of[i])
            })
            .collect()
    }

    fn speed(&self) -> String {
        speed_cell(self.weighed.tok_s_x10, self.speed_source)
    }

    /// `Qwen3 8B Q4_K_M: 8.2B parameters, 6.9 GiB of memory, ~97-133 tok/s, capability 41`.
    pub(super) fn line(&self) -> String {
        let speed = match self.weighed.tok_s_x10 {
            Some(_) => format!(", {} tok/s", self.speed()),
            None => String::new(),
        };
        let params = explain::params(self.params_active.map(|_| self.params), self.params_active)
            .unwrap_or_else(|| format!("{} parameters", params_text(Some(self.params))));
        format!(
            "{} {}: {params}, {} of memory{speed}, capability {}",
            self.model,
            self.quant,
            explain::gib1(self.weighed.memory_bytes),
            self.weighed.capability
        )
    }
}

/// `+1.2`, `-3.0`, `0.0`.
fn signed(x: f64) -> String {
    let s = format!("{x:+.1}");
    match s.as_str() {
        "+0.0" | "-0.0" => "0.0".to_owned(),
        _ => s,
    }
}

/// `+3`, `-3`, `0`.
fn signed_int(n: i64) -> String {
    if n == 0 {
        "0".to_owned()
    } else {
        format!("{n:+}")
    }
}

/// The rows of one group as a table, with a column after each number for its difference to
/// the given model.
pub(super) fn table(rows: &[&Suggestion], fit: &dyn Fn(&Suggestion) -> String) -> Vec<String> {
    let col = |head: &str, right: bool, cell: &dyn Fn(&Suggestion, &Change) -> String| {
        let cells = rows
            .iter()
            .filter_map(|r| Some(cell(r, r.change.as_ref()?)))
            .collect();
        Column::new(head, right, cells)
    };
    let cols = [
        col("MODEL", false, &|r, _| r.short_name()),
        col("PARAMS", true, &|r, _| r.params_cell()),
        col("QUANT", false, &|r, _| r.quant.clone()),
        col("MEMORY", true, &|_, c| explain::gib1(c.memory_bytes)),
        col("DIFF", true, &|_, c| {
            signed(c.difference.memory_bytes as f64 / f64::from(1u32 << 30))
        }),
        col("TOK/S", true, &|r, _| {
            speed_cell(r.tok_s_x10, r.speed_source)
        }),
        col("DIFF", true, &|_, c| {
            c.difference.tok_s_x10.map_or("-".to_owned(), |t| {
                signed_int((t as f64 / 10.0).round() as i64)
            })
        }),
        col("CAP", true, &|_, c| c.capability.to_string()),
        col("DIFF", true, &|_, c| signed_int(c.difference.capability)),
        col("FIT", false, &|r, _| fit(r)),
    ];
    std::iter::once(None)
        .chain((0..rows.len()).map(Some))
        .map(|i| Column::line(&cols, i))
        .collect()
}

/// Under both groups: what the numbers are not, and how to check a model.
pub(super) fn next_step(given: &Given, best: Option<&Suggestion>) -> String {
    let other = best.map_or("<model>".to_owned(), |r| {
        format!("{}/{}", r.repo, r.file.as_deref().unwrap_or_default())
    });
    format!(
        "Capability is an estimate from the parameter count and the quant, not a test of answers.\nTo confirm it, pull a model, test it, and compare the two:\n  loadmaster test {other}\n  loadmaster compare {} {other}\n",
        given.file
    )
}
