//! Co-residency planning (ADR 0029): which settings let several models stay in memory
//! together on one machine.
//!
//! [`plan_set`] is pure, like [`crate::plan`]. It reuses the one-model planner: each model is
//! planned against the memory the models before it left free, so every rule of the footprint
//! (layers, KV, projector, splits, unified memory) holds for a set too.

use loadmaster_hw::{Gpu, HwSnapshot, MemoryKind, Vendor};
use loadmaster_model::{Format, ModelInfo, Quant};
use serde::Serialize;

use crate::alternatives::{GGUF_LADDER, bpw, requantized};
use crate::{
    Error, KvType, MIN_DEFAULT_CTX, Parallel, Plan, PlanRequest, UNIFIED_RAM_MARGIN_PCT, Warning,
    WarningKind, footprint, gib, headroom_for, host_budget, plan_one,
};

/// Kept free per model: `models.lock` stores footprints rounded up to 0.01 GiB, and the
/// server adds up the rounded numbers. With this reserve a set that fits here also fits there.
pub const ROUNDING: u64 = (1 << 30) / 100 + 1;

/// The shortest context the alternatives go down to.
const MIN_ALTERNATIVE_CTX: u32 = 512;

#[derive(Debug, Clone, Default)]
pub struct SetRequest {
    /// The context of every model, each limited to its training context. `None`: the
    /// largest at which the set fits.
    pub ctx: Option<u32>,
    pub mmproj_offload: bool,
    /// Slots of every model. [`Parallel::Auto`] is not supported for a set.
    pub parallel: Parallel,
    /// When the set does not fit, keep part of one model on the CPU.
    pub offload: bool,
}

/// One model of the set, by the name it is shown under.
#[derive(Debug, Clone, Copy)]
pub struct Input<'a> {
    pub name: &'a str,
    pub model: &'a ModelInfo,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Member {
    pub name: String,
    /// GPU bytes this model adds to the set: its footprint without the shared headroom.
    pub added_bytes: u64,
    /// Positions in [`SetPlan::gpus`] of the GPUs it is on.
    pub on: Vec<usize>,
    pub plan: Plan,
}

/// The combined budget of one GPU.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GpuBudget {
    pub gpu: Gpu,
    /// Per model on this GPU: its position in the set, and its bytes without headroom.
    pub models: Vec<(usize, u64)>,
    /// Counted once per GPU, not once per model.
    pub headroom: u64,
    pub headroom_basis: String,
    /// [`ROUNDING`] for each model on this GPU.
    pub rounding: u64,
    /// The sum of the above.
    pub bytes: u64,
}

/// One combination of settings the search evaluated.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SetTrial {
    pub label: String,
    /// GPU bytes with every layer on the GPU, headroom included.
    pub gpu_bytes: u64,
    pub host_bytes: u64,
    pub fits: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SetPlan {
    pub ctx: u32,
    pub ctx_reason: String,
    /// In the order they were given.
    pub members: Vec<Member>,
    pub gpus: Vec<GpuBudget>,
    pub gpu_bytes: u64,
    /// Usable bytes of all the GPUs.
    pub budget: u64,
    /// Host RAM the set needs; on unified memory this includes the GPU side.
    pub host_need: u64,
    pub host_budget: u64,
    pub host_basis: String,
    pub trials: Vec<SetTrial>,
    pub warnings: Vec<Warning>,
}

/// What one model looks like in an alternative.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Setting {
    pub name: String,
    pub quant: String,
    pub ctx: u32,
    pub placement: String,
    pub added_bytes: u64,
}

/// A change that makes the set fit.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SetAlternative {
    /// `context`, `quant` or `layers`.
    pub kind: &'static str,
    pub label: String,
    /// How to get it.
    pub how: String,
    pub members: Vec<Setting>,
    pub gpu_bytes: u64,
    pub host_need: u64,
    /// A quant size is scaled from bits per weight, not read from a file.
    pub estimated: bool,
}

/// The smallest footprint of one model with every layer on the GPU.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Need {
    pub name: String,
    pub quant: String,
    pub ctx: u32,
    pub kv: KvType,
    pub n_layer: u32,
    pub added_bytes: u64,
    pub footprint: footprint::Footprint,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SetNoFit {
    pub ctx: u32,
    pub ctx_reason: String,
    pub gpus: Vec<Gpu>,
    pub needs: Vec<Need>,
    /// GPU bytes of all models with every layer on the GPU, headroom and rounding included.
    pub gpu_bytes: u64,
    pub headroom: u64,
    pub rounding: u64,
    pub budget: u64,
    pub host_need: u64,
    pub host_budget: u64,
    /// `gpu`, `host`, or `placement` (enough memory in total, but not on the right GPUs).
    pub limit: &'static str,
    pub short_by: u64,
    pub trials: Vec<SetTrial>,
    pub alternatives: Vec<SetAlternative>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "result", rename_all = "snake_case")]
pub enum SetOutcome {
    Fits { set: Box<SetPlan> },
    CannotFit { no_fit: Box<SetNoFit> },
}

/// Settings of one model that the search varies.
#[derive(Clone)]
struct Choice<'a> {
    name: &'a str,
    model: std::borrow::Cow<'a, ModelInfo>,
    ctx: u32,
    kv: KvType,
    /// May leave layers (or experts) on the CPU. Placed after the others.
    offload: bool,
}

struct Machine<'a> {
    hw: &'a HwSnapshot,
    gpus: &'a [Gpu],
    req: &'a SetRequest,
    host_budget: u64,
}

struct Placed {
    members: Vec<Member>,
    /// Per GPU, `(member, bytes without headroom)`.
    on_gpu: Vec<Vec<(usize, u64)>>,
    host_need: u64,
}

impl Machine<'_> {
    fn unified(&self) -> bool {
        self.gpus[0].memory == MemoryKind::Unified
    }

    fn headroom(&self, g: usize) -> u64 {
        headroom_for(&self.gpus[g], None).bytes
    }

    fn margin(&self) -> u64 {
        if self.unified() {
            self.host_budget / 100 * UNIFIED_RAM_MARGIN_PCT
        } else {
            0
        }
    }

    fn safe(&self, p: &Placed) -> bool {
        p.host_need + self.margin() <= self.host_budget
    }

    fn request(&self, c: &Choice, extra_gpus: Vec<Gpu>) -> PlanRequest {
        PlanRequest {
            ctx: Some(c.ctx),
            kv: Some(c.kv),
            mmproj_offload: self.req.mmproj_offload,
            parallel: self.req.parallel,
            extra_gpus,
            ..PlanRequest::default()
        }
    }

    /// `c` alone, on a GPU and host that hold anything: its footprint with every layer on
    /// the GPU.
    fn need(&self, c: &Choice) -> Result<Need, Error> {
        let endless = u64::MAX / 4;
        let mut hw = self.hw.clone();
        hw.host.available_bytes = endless;
        let gpu = Gpu {
            usable_bytes: endless,
            ..self.gpus[0].clone()
        };
        let p = plan_one(&c.model, &hw, &gpu, &self.request(c, Vec::new()))?;
        Ok(Need {
            name: c.name.to_owned(),
            quant: p.model.quant.clone(),
            ctx: c.ctx,
            kv: c.kv,
            n_layer: p.model.n_layer,
            added_bytes: p.footprint.gpu_bytes - self.headroom(0),
            footprint: p.footprint,
        })
    }

    /// Put every model in memory, or `None`. The largest goes first. A model goes whole on
    /// one GPU, the emptiest that holds it; if the set does not fit that way, the fullest
    /// that still holds it. Only a model that no GPU holds is split over several.
    fn place(&self, choices: &[Choice]) -> Result<Option<Placed>, Error> {
        let spread = self.place_by(choices, true)?;
        if spread.is_some() || self.gpus.len() == 1 {
            return Ok(spread);
        }
        self.place_by(choices, false)
    }

    fn place_by(&self, choices: &[Choice], spread: bool) -> Result<Option<Placed>, Error> {
        let mut order = Vec::new();
        for (i, c) in choices.iter().enumerate() {
            let size = self.need(c)?.added_bytes;
            order.push((c.offload, std::cmp::Reverse(size), i));
        }
        order.sort();
        let mut used: Vec<Vec<(usize, u64)>> = vec![Vec::new(); self.gpus.len()];
        let mut host_used = 0u64;
        let mut members: Vec<Option<Member>> = vec![None; choices.len()];
        for (_, _, i) in order {
            let c = &choices[i];
            let room: Vec<u64> = (0..self.gpus.len())
                .map(|g| {
                    let held: u64 = used[g].iter().map(|(_, b)| b + ROUNDING).sum();
                    self.gpus[g].usable_bytes.saturating_sub(held + ROUNDING)
                })
                .collect();
            let host_room = self.host_budget.saturating_sub(host_used);
            if host_room == 0 {
                return Ok(None);
            }
            let Some((on, plan)) = self.place_one(c, &room, host_room, spread)? else {
                return Ok(None);
            };
            let shares: Vec<u64> = if plan.footprint.per_device.is_empty() {
                vec![plan.footprint.gpu_bytes]
            } else {
                plan.footprint.per_device.iter().map(|d| d.bytes).collect()
            };
            let mut added_bytes = 0;
            for (&g, bytes) in on.iter().zip(shares) {
                let bytes = bytes.saturating_sub(self.headroom(g));
                used[g].push((i, bytes));
                added_bytes += bytes;
            }
            host_used += plan.host_need + if self.unified() { ROUNDING } else { 0 };
            members[i] = Some(Member {
                name: c.name.to_owned(),
                added_bytes,
                on,
                plan,
            });
        }
        for u in &mut used {
            u.sort_unstable();
        }
        Ok(Some(Placed {
            members: members.into_iter().flatten().collect(),
            on_gpu: used,
            host_need: host_used,
        }))
    }

    /// One model in the room that is left: the GPUs it goes on, and its plan.
    fn place_one(
        &self,
        c: &Choice,
        room: &[u64],
        host_room: u64,
        spread: bool,
    ) -> Result<Option<(Vec<usize>, Plan)>, Error> {
        let mut hw = self.hw.clone();
        hw.host.available_bytes = host_room;
        let with_room = |g: usize| Gpu {
            usable_bytes: room[g],
            ..self.gpus[g].clone()
        };
        let attempt = |on: &[usize]| -> Result<Option<Plan>, Error> {
            let extra = on[1..].iter().map(|&g| with_room(g)).collect();
            match plan_one(&c.model, &hw, &with_room(on[0]), &self.request(c, extra)) {
                Ok(p) => Ok(Some(p)),
                Err(Error::CannotFit(_)) => Ok(None),
                Err(e) => Err(e),
            }
        };
        let mut by_room: Vec<usize> = (0..room.len()).collect();
        by_room.sort_by_key(|&g| (room[g], g));
        let mut groups: Vec<Vec<usize>> = by_room.iter().map(|&g| vec![g]).collect();
        if spread {
            groups.sort_by_key(|g| (std::cmp::Reverse(room[g[0]]), g[0]));
        }
        // Then split over the GPUs with the most room: all of them, then one fewer.
        for skip in 0..by_room.len().saturating_sub(1) {
            let mut on = by_room[skip..].to_vec();
            on.sort_unstable();
            groups.push(on);
        }
        let mut partial: Option<(Vec<usize>, Plan)> = None;
        for on in groups {
            let Some(mut p) = attempt(&on)? else { continue };
            let full = p.placement.is_full(c.model.n_layer);
            if !full && !c.offload {
                continue;
            }
            // The plan was made for the room that was left. Show the real machine.
            p.gpu = self.gpus[on[0]].clone();
            p.budget = p.gpu.usable_bytes;
            if !p.gpus.is_empty() {
                p.gpus = on.iter().map(|&g| self.gpus[g].clone()).collect();
            }
            p.host_budget = self.host_budget;
            p.trials.clear();
            // The RAM margin is the set's, not one model's.
            p.warnings.retain(|w| !w.is(WarningKind::TightRam));
            p.kv_reason = "chosen for the set".into();
            if full {
                return Ok(Some((on, p)));
            }
            // Offload: the most bytes on the GPU.
            let gpu_bytes = p.footprint.gpu_bytes;
            if partial
                .as_ref()
                .is_none_or(|(_, best)| gpu_bytes > best.footprint.gpu_bytes)
            {
                partial = Some((on, p));
            }
        }
        Ok(partial)
    }

    /// GPU and host bytes with every layer on the GPU, headroom and rounding included.
    fn totals(&self, choices: &[Choice]) -> Result<(u64, u64), Error> {
        let mut gpu: u64 = (0..self.gpus.len()).map(|g| self.headroom(g)).sum();
        let mut host = 0;
        for c in choices {
            let n = self.need(c)?;
            gpu += n.added_bytes + ROUNDING;
            host += n.footprint.host_bytes;
            if self.unified() {
                host += n.added_bytes + ROUNDING;
            }
        }
        Ok((gpu, host))
    }

    /// The set with every layer on the GPU. KV caches start at f16; while the set does not
    /// fit, the largest f16 cache goes to q8_0. A result that leaves the RAM margin is
    /// preferred over one that does not.
    fn on_gpu(
        &self,
        inputs: &[Choice<'_>],
        trials: &mut Vec<SetTrial>,
    ) -> Result<Option<Placed>, Error> {
        let mut choices = inputs.to_vec();
        let mut tight = None;
        loop {
            let placed = self.place(&choices)?;
            let (gpu_bytes, host_bytes) = self.totals(&choices)?;
            trials.push(SetTrial {
                label: trial_label(&choices),
                gpu_bytes,
                host_bytes,
                fits: placed.is_some(),
            });
            if let Some(p) = placed {
                if self.safe(&p) {
                    return Ok(Some(p));
                }
                tight.get_or_insert(p);
            }
            let mut largest: Option<(u64, usize)> = None;
            for (i, c) in choices.iter().enumerate() {
                if c.kv == KvType::F16
                    && c.model.has_kv_cache()
                    && footprint::kv_type_valid(&c.model, KvType::Q8_0)
                {
                    let kv = self.need(c)?.footprint.term("kv").map_or(0, |t| t.bytes);
                    if largest.is_none_or(|(best, _)| kv > best) {
                        largest = Some((kv, i));
                    }
                }
            }
            match largest {
                Some((_, i)) => choices[i].kv = KvType::Q8_0,
                None => return Ok(tight),
            }
        }
    }

    /// The set with part of one model on the CPU: the largest for which that works.
    fn with_offload(&self, inputs: &[Choice<'_>]) -> Result<Option<(usize, Placed)>, Error> {
        let choices: Vec<Choice> = inputs.iter().map(smallest_kv).collect();
        let mut order = Vec::new();
        for (i, c) in choices.iter().enumerate() {
            order.push((std::cmp::Reverse(self.need(c)?.added_bytes), i));
        }
        order.sort();
        let mut tight = None;
        for (_, i) in order {
            let mut choices = choices.clone();
            choices[i].offload = true;
            if let Some(p) = self.place(&choices)? {
                if self.safe(&p) {
                    return Ok(Some((i, p)));
                }
                tight.get_or_insert((i, p));
            }
        }
        Ok(tight)
    }

    fn budgets(&self, p: &Placed) -> Vec<GpuBudget> {
        self.gpus
            .iter()
            .zip(&p.on_gpu)
            .map(|(gpu, models)| {
                let headroom = headroom_for(gpu, None);
                let rounding = ROUNDING * models.len() as u64;
                GpuBudget {
                    gpu: gpu.clone(),
                    headroom: headroom.bytes,
                    headroom_basis: headroom.basis,
                    rounding,
                    bytes: headroom.bytes + rounding + models.iter().map(|(_, b)| b).sum::<u64>(),
                    models: models.clone(),
                }
            })
            .collect()
    }

    fn alternative(
        &self,
        kind: &'static str,
        label: String,
        how: String,
        p: &Placed,
        estimated: bool,
    ) -> SetAlternative {
        SetAlternative {
            kind,
            label,
            how,
            gpu_bytes: self.budgets(p).iter().map(|b| b.bytes).sum(),
            host_need: p.host_need,
            members: p
                .members
                .iter()
                .map(|m| Setting {
                    name: m.name.clone(),
                    quant: m.plan.model.quant.clone(),
                    ctx: m.plan.ctx,
                    placement: crate::alternatives::placement_text(&m.plan),
                    added_bytes: m.added_bytes,
                })
                .collect(),
            estimated,
        }
    }

    /// Changes that make the set fit, one kind at a time.
    fn alternatives<'a>(
        &self,
        ctx: u32,
        at: &dyn Fn(u32) -> Vec<Choice<'a>>,
    ) -> Result<Vec<SetAlternative>, Error> {
        let mut out = Vec::new();
        let mut ignored = Vec::new();
        // 1. A shorter context.
        for shorter in powers_below(ctx, MIN_ALTERNATIVE_CTX) {
            if let Some(p) = self.on_gpu(&at(shorter), &mut ignored)? {
                out.push(self.alternative(
                    "context",
                    format!("ctx {shorter}"),
                    format!("--ctx {shorter}"),
                    &p,
                    false,
                ));
                break;
            }
        }
        // 2. A smaller quant of one model, or of all of them.
        let base = at(ctx);
        let smaller = |c: &Choice<'a>, step: usize| -> Option<Choice<'a>> {
            let Quant::Gguf(name) = &c.model.quant else {
                return None;
            };
            let cur = bpw(name)?;
            let (to, b) = GGUF_LADDER
                .iter()
                .rev()
                .filter(|(_, b)| *b < cur - 0.05)
                .nth(step)?;
            Some(Choice {
                model: std::borrow::Cow::Owned(requantized(&c.model, to, b / cur)),
                ..c.clone()
            })
        };
        let how = "size estimated from bits per weight; plan the real file to confirm";
        let mut found = false;
        for i in 0..base.len() {
            for step in 0..GGUF_LADDER.len() {
                let mut choices = base.clone();
                let Some(c) = smaller(&base[i], step) else {
                    break;
                };
                let label = format!("{} at {}", c.name, c.model.quant);
                choices[i] = c;
                if let Some(p) = self.on_gpu(&choices, &mut ignored)? {
                    out.push(self.alternative("quant", label, how.into(), &p, true));
                    found = true;
                    break;
                }
            }
        }
        for step in 0..GGUF_LADDER.len() {
            if found {
                break;
            }
            let mut changed = false;
            let choices: Vec<Choice> = base
                .iter()
                .map(|c| {
                    // A model that has no smaller step stays at its smallest.
                    let c2 = (0..=step).rev().find_map(|s| smaller(c, s));
                    changed |= smaller(c, step).is_some();
                    c2.unwrap_or_else(|| c.clone())
                })
                .collect();
            if !changed {
                break;
            }
            if let Some(p) = self.on_gpu(&choices, &mut ignored)? {
                let quants: Vec<String> = choices
                    .iter()
                    .map(|c| format!("{} at {}", c.name, c.model.quant))
                    .collect();
                out.push(self.alternative("quant", quants.join(", "), how.into(), &p, true));
                found = true;
            }
        }
        // 3. Fewer GPU layers for one model.
        if let Some((i, p)) = self.with_offload(&base)? {
            out.push(self.alternative(
                "layers",
                format!("{} partly on CPU", base[i].name),
                "--offload".into(),
                &p,
                false,
            ));
        }
        Ok(out)
    }

    fn finish(
        &self,
        ctx: u32,
        ctx_reason: String,
        p: Placed,
        trials: Vec<SetTrial>,
        offloaded: Option<usize>,
    ) -> SetPlan {
        let mut warnings: Vec<Warning> = Vec::new();
        for m in &p.members {
            for w in &m.plan.warnings {
                // Machine-wide warnings are the same for every model: keep one.
                let shared = p.members.iter().all(|o| o.plan.warnings.contains(w));
                let w = if shared {
                    w.clone()
                } else {
                    Warning {
                        short: format!("{}: {}", m.name, w.short),
                        ..w.clone()
                    }
                };
                if !warnings.contains(&w) {
                    warnings.push(w);
                }
            }
        }
        if let Some(i) = offloaded {
            warnings.push(Warning::new(
                format!("{} is partly on the CPU", p.members[i].name),
                "the set does not fit with every layer on the GPU; --offload allows this, and that model is slower",
            ));
        }
        if self.gpus[0].vendor == Vendor::Nvidia {
            warnings.push(Warning::new(
                "several models together: not validated yet",
                "the headroom covers the driver and one CUDA context, but each model is a process with its own; no measurement backs the sum yet (ADR 0029)",
            ));
        }
        if !self.safe(&p) {
            warnings.push(Warning {
                kind: WarningKind::TightRam,
                short: "tight on RAM: use a smaller --ctx or close other apps".into(),
                detail: format!(
                    "the set leaves {} of {} available RAM unused, under the {UNIFIED_RAM_MARGIN_PCT}% safety margin",
                    gib(self.host_budget.saturating_sub(p.host_need)),
                    gib(self.host_budget)
                ),
            });
        }
        let gpus = self.budgets(&p);
        let mut members = p.members;
        for m in &mut members {
            m.plan.ctx_reason = if m.plan.ctx < ctx {
                format!("its training context, below the set's {ctx}")
            } else {
                ctx_reason.clone()
            };
        }
        SetPlan {
            ctx,
            ctx_reason,
            gpu_bytes: gpus.iter().map(|g| g.bytes).sum(),
            budget: self.gpus.iter().map(|g| g.usable_bytes).sum(),
            gpus,
            members,
            host_need: p.host_need,
            host_budget: self.host_budget,
            host_basis: self.hw.host.available_basis.clone(),
            trials,
            warnings,
        }
    }

    fn no_fit(
        &self,
        ctx: u32,
        ctx_reason: String,
        choices: &[Choice<'_>],
        trials: Vec<SetTrial>,
        alternatives: Vec<SetAlternative>,
    ) -> Result<SetNoFit, Error> {
        let choices: Vec<Choice> = choices.iter().map(smallest_kv).collect();
        let (gpu_bytes, host_need) = self.totals(&choices)?;
        let budget: u64 = self.gpus.iter().map(|g| g.usable_bytes).sum();
        let over_gpu = gpu_bytes.saturating_sub(budget);
        let over_host = host_need.saturating_sub(self.host_budget);
        let (limit, short_by) = if over_gpu == 0 && over_host == 0 {
            ("placement", 0)
        } else if over_host > over_gpu {
            ("host", over_host)
        } else {
            ("gpu", over_gpu)
        };
        Ok(SetNoFit {
            ctx,
            ctx_reason,
            gpus: self.gpus.to_vec(),
            needs: choices
                .iter()
                .map(|c| self.need(c))
                .collect::<Result<_, _>>()?,
            gpu_bytes,
            headroom: (0..self.gpus.len()).map(|g| self.headroom(g)).sum(),
            rounding: ROUNDING * choices.len() as u64,
            budget,
            host_need,
            host_budget: self.host_budget,
            limit,
            short_by,
            trials,
            alternatives,
        })
    }
}

fn smallest_kv<'a>(c: &Choice<'a>) -> Choice<'a> {
    let kv = if c.model.has_kv_cache() && footprint::kv_type_valid(&c.model, KvType::Q8_0) {
        KvType::Q8_0
    } else {
        c.kv
    };
    Choice { kv, ..c.clone() }
}

fn trial_label(choices: &[Choice]) -> String {
    let ctx = choices.iter().map(|c| c.ctx).max().unwrap_or(0);
    let of = |kv: KvType| -> Vec<&str> {
        choices
            .iter()
            .filter(|c| c.kv == kv && c.model.has_kv_cache())
            .map(|c| c.name)
            .collect()
    };
    let mut label = format!("ctx {ctx}");
    for kv in [KvType::F16, KvType::Q8_0] {
        let names = of(kv);
        if !names.is_empty() {
            label += &format!(", {} KV: {}", kv.flag(), names.join(" "));
        }
    }
    label
}

/// Powers of two below `ctx`, largest first, down to `min`.
fn powers_below(ctx: u32, min: u32) -> impl Iterator<Item = u32> {
    (0..32u32)
        .rev()
        .map(|e| 1u32 << e)
        .filter(move |&p| p < ctx && p >= min)
}

/// Plan `inputs` to stay in memory together on `gpus` (at least one of each).
pub fn plan_set<'a>(
    inputs: &[Input<'a>],
    hw: &HwSnapshot,
    gpus: &[Gpu],
    req: &SetRequest,
) -> Result<SetOutcome, Error> {
    if req.ctx == Some(0) {
        return Err(Error::ZeroContext);
    }
    if gpus.is_empty() {
        return Err(Error::NoGpu);
    }
    let unavailable = |reason: String| Error::RuntimeUnavailable {
        runtime: "llama.cpp",
        reason,
    };
    if req.parallel == Parallel::Auto {
        return Err(unavailable(
            "--parallel auto is for one model; give a set a number of slots".into(),
        ));
    }
    if let Some(i) = inputs.iter().find(|i| i.model.format != Format::Gguf) {
        return Err(unavailable(format!(
            "{} is not a GGUF file; a set is planned for llama.cpp only",
            i.name
        )));
    }
    let m = Machine {
        hw,
        gpus,
        req,
        host_budget: host_budget(&hw.host),
    };
    let at = |ctx: u32| -> Vec<Choice<'a>> {
        inputs
            .iter()
            .map(|i| Choice {
                name: i.name,
                model: std::borrow::Cow::Borrowed(i.model),
                ctx: ctx.min(i.model.n_ctx_train.max(1)),
                kv: KvType::F16,
                offload: false,
            })
            .collect()
    };
    let train = inputs
        .iter()
        .map(|i| i.model.n_ctx_train.max(1))
        .max()
        .unwrap_or(MIN_DEFAULT_CTX);

    let mut trials = Vec::new();
    let (ctx, ctx_reason) = match req.ctx {
        Some(ctx) => {
            if let Some(p) = m.on_gpu(&at(ctx), &mut trials)? {
                let set = m.finish(ctx, "requested with --ctx".into(), p, trials, None);
                return Ok(SetOutcome::Fits { set: Box::new(set) });
            }
            (ctx, "requested with --ctx".to_owned())
        }
        None => {
            let candidates =
                std::iter::once(train).chain(powers_below(train, MIN_DEFAULT_CTX.min(train)));
            let mut tight = None;
            for ctx in candidates {
                let Some(p) = m.on_gpu(&at(ctx), &mut trials)? else {
                    continue;
                };
                if m.safe(&p) {
                    tight = Some((ctx, p));
                    break;
                }
                tight.get_or_insert((ctx, p));
            }
            if let Some((ctx, p)) = tight {
                let reason = if ctx == train {
                    format!("not given; the largest training context, {train}, fits for the set")
                } else {
                    format!(
                        "not given; largest power of two below the training context {train} at which the set fits"
                    )
                };
                let set = m.finish(ctx, reason, p, trials, None);
                return Ok(SetOutcome::Fits { set: Box::new(set) });
            }
            let ctx = train.min(MIN_DEFAULT_CTX);
            (
                ctx,
                format!("not given; the set does not fit from {train} down to {ctx}"),
            )
        }
    };
    if req.offload
        && let Some((i, p)) = m.with_offload(&at(ctx))?
    {
        let offloaded =
            (!p.members[i].plan.placement.is_full(inputs[i].model.n_layer)).then_some(i);
        let set = m.finish(ctx, ctx_reason, p, trials, offloaded);
        return Ok(SetOutcome::Fits { set: Box::new(set) });
    }
    let alternatives = m.alternatives(ctx, &at)?;
    let no_fit = m.no_fit(ctx, ctx_reason, &at(ctx), trials, alternatives)?;
    Ok(SetOutcome::CannotFit {
        no_fit: Box::new(no_fit),
    })
}
