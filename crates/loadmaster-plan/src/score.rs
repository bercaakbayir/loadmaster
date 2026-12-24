//! The score of a model for one machine (ADR 0035): four parts from 0 to 100 and one total.
//!
//! A pure function of a plan and of the model's header. The CLI passes in what was measured,
//! and this crate reads no database. Every part is a whole number, and the total is made from
//! the parts as shown, so a reader can repeat the sum. Only `+ - * /` and comparisons are
//! used on fractions, so every platform gives the same bytes.

use loadmaster_model::ModelInfo;
use serde::Serialize;

use crate::speed::Source;
use crate::{Plan, Runtime, UNIFIED_RAM_MARGIN_PCT, explain, speed};

/// What the ranking is for: the weights of the parts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Goal {
    #[default]
    Balanced,
    Speed,
    Capability,
}

/// The weight of each part, in percent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Weights {
    pub fit: u32,
    pub speed: u32,
    pub context: u32,
    pub capability: u32,
}

impl Goal {
    pub fn name(self) -> &'static str {
        match self {
            Goal::Balanced => "balanced",
            Goal::Speed => "speed",
            Goal::Capability => "capability",
        }
    }

    pub fn weights(self) -> Weights {
        let w = |fit, speed, context, capability| Weights {
            fit,
            speed,
            context,
            capability,
        };
        match self {
            Goal::Balanced => w(15, 20, 10, 55),
            Goal::Speed => w(15, 60, 5, 20),
            Goal::Capability => w(10, 5, 5, 80),
        }
    }
}

/// Speed that scores 0 and 100, tok/s x10, on a log scale: 5 tok/s is the floor under which
/// a model crawls, 80 tok/s is four doublings above it.
pub const SPEED_X10: (u32, u32) = (50, 800);
/// Context that scores 0 and 100, on a log scale, for a model that generates text. The top
/// is what Ollama's docs ask for agents and coding tools (64k tokens).
pub const CONTEXT: (u32, u32) = (2_048, 65_536);
/// The same for an embedding model, which reads passages and not conversations.
pub const CONTEXT_EMBED: (u32, u32) = (256, 8_192);
/// Parameters that score 0 and 100, on a log scale: 1/4 billion to 1024 billion, twelve
/// doublings.
pub const PARAMS: (u64, u64) = (250_000_000, 1_024_000_000_000);
/// The share of the budget (percent) that a plan leaves free for full marks on fit: the RAM
/// margin of ADR 0007.
pub const SPARE_PCT: u32 = UNIFIED_RAM_MARGIN_PCT as u32;
/// Part of the fit marks that is left when a plan uses its budget to the last byte.
const FULL_BUDGET_PCT: u32 = 75;
/// Fit marks at most when part of the model runs on the CPU.
const OFFLOAD_MAX: u32 = 50;

/// What a quant costs, as hundredths of a doubling of parameters, by bits per weight x100.
/// From the 7B perplexities in llama.cpp pull request 1684: the loss against F16, over the
/// 0.692 that one doubling gains (7B to 13B at F16). Bits are file size over F16 size x 16.
const QUANT_LOSS: [(u32, u32); 10] = [
    (329, 126), // Q2_K
    (338, 80),  // Q3_K_S
    (377, 35),  // Q3_K_M
    (412, 26),  // Q3_K_L
    (438, 17),  // Q4_K_S
    (468, 8),   // Q4_K_M
    (533, 5),   // Q5_K_S
    (548, 2),   // Q5_K_M
    (634, 1),   // Q6_K
    (1600, 0),  // F16
];

/// Everything a score is made from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Inputs {
    /// Every layer and expert is on the GPU.
    pub full_gpu: bool,
    /// Of the bytes the plan needs, those in GPU memory, in percent.
    pub gpu_share_pct: u32,
    /// The bytes of the tightest budget (GPU memory, or RAM), and what the plan needs of it.
    pub needed_bytes: u64,
    pub budget_bytes: u64,
    /// The runtime fills its budget with KV cache by design (vLLM), so spare memory is not
    /// judged.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub fills_budget: bool,
    /// Generation speed (tok/s x10, low and high) with `speed_at` tokens in the context.
    /// `None` when there is no estimate.
    pub tok_s_x10: Option<(u32, u32)>,
    pub speed_at: Option<u32>,
    #[serde(skip_serializing_if = "Source::is_estimated")]
    pub speed_source: Source,
    pub ctx: u32,
    pub embedding: bool,
    /// Total parameters, counted from the tensors in the header, without per-layer embedding
    /// tables.
    pub params: u64,
    /// Those that one token uses, for a mixture-of-experts model. The speed comes from these.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub params_active: Option<u64>,
    /// Bits per weight x100, from the tensor bytes in the header.
    pub bits_x100: u32,
}

/// The parts of a score, each from 0 to 100.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Parts {
    pub fit: u32,
    /// `None` when no speed is known; its weight then goes to the other parts.
    pub speed: Option<u32>,
    pub context: u32,
    /// An estimate from size and precision, not a benchmark of answers.
    pub capability: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Score {
    pub total: u32,
    pub parts: Parts,
    pub goal: Goal,
    pub inputs: Inputs,
}

/// The score fields of a `--json` row: `null` for a model that does not fit.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct Fields {
    pub score: Option<u32>,
    pub score_parts: Option<Parts>,
    pub score_inputs: Option<Inputs>,
}

impl From<Option<&Score>> for Fields {
    fn from(s: Option<&Score>) -> Self {
        Fields {
            score: s.map(|s| s.total),
            score_parts: s.map(|s| s.parts),
            score_inputs: s.map(|s| s.inputs.clone()),
        }
    }
}

/// Base-2 logarithm by repeated squaring, for a positive `x`: the platform's `log2` may
/// differ in its last bit.
fn log2(mut x: f64) -> f64 {
    let mut whole = 0.0;
    while x >= 2.0 {
        x /= 2.0;
        whole += 1.0;
    }
    while x < 1.0 {
        x *= 2.0;
        whole -= 1.0;
    }
    let mut bit = 0.5;
    for _ in 0..24 {
        x *= x;
        if x >= 2.0 {
            x /= 2.0;
            whole += bit;
        }
        bit /= 2.0;
    }
    whole
}

/// 0 at `lo` and below, 100 at `hi` and above, even steps per doubling between.
fn log_scale(x: f64, lo: f64, hi: f64) -> u32 {
    if x <= lo {
        return 0;
    }
    if x >= hi {
        return 100;
    }
    (100.0 * log2(x / lo) / log2(hi / lo)).round() as u32
}

/// Hundredths of a doubling lost at `bits` per weight x100. Below the table, the slope from
/// Q3_K_M to Q2_K goes on.
fn quant_loss(bits: u32) -> f64 {
    let (first, loss) = QUANT_LOSS[0];
    if bits <= first {
        let (b, l) = QUANT_LOSS[2];
        return f64::from(loss)
            + f64::from(first - bits) * f64::from(loss - l) / f64::from(b - first);
    }
    for w in QUANT_LOSS.windows(2) {
        let ((b0, l0), (b1, l1)) = (w[0], w[1]);
        if bits <= b1 {
            return f64::from(l0) - f64::from(bits - b0) * f64::from(l0 - l1) / f64::from(b1 - b0);
        }
    }
    0.0
}

/// The capability part of `params` parameters at `bits_x100` bits per weight.
pub fn capability(params: u64, bits_x100: u32) -> u32 {
    if params == 0 {
        return 0;
    }
    let (lo, hi) = (PARAMS.0 as f64, PARAMS.1 as f64);
    let doublings = log2(params as f64 / lo) - quant_loss(bits_x100) / 100.0;
    (100.0 * doublings / log2(hi / lo))
        .round()
        .clamp(0.0, 100.0) as u32
}

/// The best total that any model of `params` parameters can reach: full marks on every other
/// part, at full precision.
pub fn ceiling(params: u64, goal: Goal) -> u32 {
    total(
        Parts {
            fit: 100,
            speed: Some(100),
            context: 100,
            capability: capability(params, 1600),
        },
        goal,
    )
}

/// The weighted mean of the parts as shown, rounded.
fn total(p: Parts, goal: Goal) -> u32 {
    let w = goal.weights();
    let (mut sum, mut of) = (
        w.fit * p.fit + w.context * p.context + w.capability * p.capability,
        w.fit + w.context + w.capability,
    );
    if let Some(s) = p.speed {
        sum += w.speed * s;
        of += w.speed;
    }
    (sum + of / 2) / of
}

impl Inputs {
    /// The inputs of `plan`, which was made from `model`.
    pub fn new(model: &ModelInfo, plan: &Plan) -> Self {
        let gpu_budget: u64 = if plan.gpus.is_empty() {
            plan.budget
        } else {
            plan.gpus.iter().map(|g| g.usable_bytes).sum()
        };
        let (gpu, host) = (plan.footprint.gpu_bytes, plan.footprint.host_bytes);
        // The tightest of the two budgets.
        let (needed, budget) = [(gpu, gpu_budget), (plan.host_need, plan.host_budget)]
            .into_iter()
            .filter(|(_, of)| *of > 0)
            .max_by(|a, b| {
                (u128::from(a.0) * u128::from(b.1)).cmp(&(u128::from(b.0) * u128::from(a.1)))
            })
            .unwrap_or((gpu, gpu_budget));
        let full_gpu = plan.placement.is_full(plan.model.n_layer);
        let at = plan.speed.as_ref().and_then(|s| s.at.first());
        Inputs {
            full_gpu,
            gpu_share_pct: if full_gpu {
                100
            } else {
                (u128::from(gpu) * 100 / u128::from(gpu + host).max(1)) as u32
            },
            needed_bytes: needed,
            budget_bytes: budget,
            fills_budget: plan.runtime == Runtime::Vllm,
            tok_s_x10: plan.speed.as_ref().and_then(|s| s.short()),
            speed_at: at.map(|a| a.fill),
            speed_source: plan.speed_source,
            ctx: plan.ctx,
            embedding: model.is_embedding(),
            params: model.params_total(),
            params_active: model.params_active(),
            bits_x100: (u128::from(model.weight_bytes) * 800 / u128::from(model.n_params).max(1))
                .min(u128::from(u32::MAX)) as u32,
        }
    }

    /// The share of the tightest budget that stays free, in percent x100.
    fn spare_x100(&self) -> u32 {
        let free = self.budget_bytes.saturating_sub(self.needed_bytes);
        (u128::from(free) * 10_000 / u128::from(self.budget_bytes).max(1)) as u32
    }

    /// Full marks on the GPU, half at most when the CPU helps; less when little memory stays
    /// free.
    fn fit(&self) -> u32 {
        let base = if self.full_gpu {
            100
        } else {
            OFFLOAD_MAX * self.gpu_share_pct.min(100) / 100
        };
        let full = SPARE_PCT * 100;
        let spare = if self.fills_budget {
            full
        } else {
            self.spare_x100().min(full)
        };
        let pct_x100 = FULL_BUDGET_PCT * 100 + (100 - FULL_BUDGET_PCT) * 100 * spare / full;
        (base * pct_x100 + 5_000) / 10_000
    }

    /// The middle of the speed band.
    fn mid_x10(&self) -> Option<u32> {
        self.tok_s_x10
            .map(|(lo, hi)| ((u64::from(lo) + u64::from(hi)) / 2) as u32)
    }

    fn context_scale(&self) -> (u32, u32) {
        if self.embedding {
            CONTEXT_EMBED
        } else {
            CONTEXT
        }
    }

    pub fn parts(&self) -> Parts {
        let (lo, hi) = self.context_scale();
        Parts {
            fit: self.fit(),
            speed: self
                .mid_x10()
                .map(|m| log_scale(f64::from(m), f64::from(SPEED_X10.0), f64::from(SPEED_X10.1))),
            context: log_scale(f64::from(self.ctx), f64::from(lo), f64::from(hi)),
            capability: capability(self.params, self.bits_x100),
        }
    }

    pub fn score(&self, goal: Goal) -> Score {
        let parts = self.parts();
        Score {
            total: total(parts, goal),
            parts,
            goal,
            inputs: self.clone(),
        }
    }
}

impl Parts {
    /// `100/71/80/56`: fit, speed, context, capability; `-` for no speed.
    pub fn text(&self) -> String {
        let speed = self.speed.map_or("-".to_owned(), |s| s.to_string());
        format!("{}/{speed}/{}/{}", self.fit, self.context, self.capability)
    }
}

/// `30.532B`.
fn billions(n: u64) -> String {
    format!(
        "{}.{:03}B",
        n / 1_000_000_000,
        n % 1_000_000_000 / 1_000_000
    )
}

impl Score {
    /// Every input and how it became a part, one line per part, then the sum.
    pub fn explain(&self) -> Vec<String> {
        let (i, p, w) = (&self.inputs, &self.parts, self.goal.weights());
        let x100 = |n: u32| format!("{}.{:02}", n / 100, n % 100);
        let place = if i.full_gpu {
            "all on the GPU".to_owned()
        } else {
            format!(
                "{}% of the bytes on the GPU (at most {OFFLOAD_MAX} with CPU offload)",
                i.gpu_share_pct
            )
        };
        let memory = if i.fills_budget {
            "the runtime fills its memory by design".to_owned()
        } else {
            format!(
                "needs {} of {}, {}% free (full marks from {SPARE_PCT}%)",
                explain::gib1(i.needed_bytes),
                explain::gib1(i.budget_bytes),
                x100(i.spare_x100())
            )
        };
        let speed = match (i.tok_s_x10, i.speed_at, i.mid_x10()) {
            (Some(t), at, Some(mid)) => format!(
                "{}{}, middle {}.{} (0 at {}, 100 at {})",
                speed::band_text(t),
                match (i.speed_source, at) {
                    (Source::Measured, _) => " measured on this machine".to_owned(),
                    (_, None) => String::new(),
                    (Source::Calibrated, Some(n)) =>
                        format!(" with {n} tokens in the context (corrected estimate)"),
                    (Source::Estimated, Some(n)) => format!(" with {n} tokens in the context"),
                },
                mid / 10,
                mid % 10,
                SPEED_X10.0 / 10,
                SPEED_X10.1 / 10
            ),
            _ => "not known, so the other parts share its weight".to_owned(),
        };
        let speed = match i.params_active {
            Some(a) => format!("{speed}; each token uses {} of the parameters", billions(a)),
            None => speed,
        };
        let (lo, hi) = i.context_scale();
        let mut sum = vec![format!("{}% x {} fit", w.fit, p.fit)];
        let mut of = 100;
        match p.speed {
            Some(s) => sum.push(format!("{}% x {s} speed", w.speed)),
            None => of -= w.speed,
        }
        sum.push(format!("{}% x {} context", w.context, p.context));
        sum.push(format!("{}% x {} capability", w.capability, p.capability));
        vec![
            format!("fit         {:>3}  {place}; {memory}", p.fit),
            format!(
                "speed       {:>3}  {speed}",
                p.speed.map_or("-".to_owned(), |s| s.to_string())
            ),
            format!(
                "context     {:>3}  {} tokens (0 at {lo}, 100 at {hi})",
                p.context, i.ctx
            ),
            format!(
                "capability  {:>3}  {} {}parameters at {} bits per weight, {:.2} doublings lost to the quant (estimate, not a benchmark)",
                p.capability,
                billions(i.params),
                if i.params_active.is_some() {
                    "total "
                } else {
                    ""
                },
                x100(i.bits_x100),
                quant_loss(i.bits_x100) / 100.0
            ),
            format!(
                "score       {:>3}  {}{} (--for {})",
                self.total,
                sum.join(" + "),
                if of == 100 {
                    String::new()
                } else {
                    format!(", over {of}%")
                },
                self.goal.name()
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inputs() -> Inputs {
        Inputs {
            full_gpu: true,
            gpu_share_pct: 100,
            needed_bytes: 50,
            budget_bytes: 100,
            fills_budget: false,
            tok_s_x10: Some((190, 210)),
            speed_at: Some(4096),
            speed_source: Source::Estimated,
            ctx: 32_768,
            embedding: false,
            params: 8_000_000_000,
            params_active: None,
            bits_x100: 1600,
        }
    }

    #[test]
    fn the_total_is_the_weighted_mean_of_the_parts_shown() {
        for g in [Goal::Balanced, Goal::Speed, Goal::Capability] {
            let w = g.weights();
            assert_eq!(w.fit + w.speed + w.context + w.capability, 100, "{g:?}");
        }
        let s = inputs().score(Goal::Balanced);
        // 20 tok/s is two of four doublings, 32k four of five, 8B five of twelve.
        assert_eq!(
            s.parts,
            Parts {
                fit: 100,
                speed: Some(50),
                context: 80,
                capability: 42
            }
        );
        // (15 x 100 + 20 x 50 + 10 x 80 + 55 x 42) / 100 = 56.1
        assert_eq!(s.total, 56);
        let mut i = inputs();
        i.tok_s_x10 = None;
        let s = i.score(Goal::Balanced);
        assert_eq!((s.parts.speed, s.total), (None, 58)); // 4610 / 80
        assert!(s.explain()[4].contains("over 80%"), "{:?}", s.explain());
    }

    #[test]
    fn offload_and_a_full_budget_cost_fit_marks() {
        let mut i = inputs();
        i.needed_bytes = 100;
        assert_eq!(i.parts().fit, 75);
        i.needed_bytes = 85;
        assert_eq!(i.parts().fit, 100);
        i.full_gpu = false;
        i.gpu_share_pct = 60;
        assert_eq!(i.parts().fit, 30);
    }

    #[test]
    fn a_quant_costs_what_its_perplexity_says() {
        // One doubling is 100/12 points; Q4_K_M loses 0.08 of one, Q2_K 1.26.
        let at = |bits| capability(32_000_000_000, bits);
        assert_eq!((at(1600), at(468), at(329)), (58, 58, 48));
        assert!(at(200) < at(329));
        let mut last = u32::MAX;
        for bits in (0..1700).rev().step_by(7) {
            assert!(at(bits) <= last);
            last = at(bits);
        }
        assert_eq!(capability(0, 400), 0);
        assert_eq!(capability(2_000_000_000_000, 1600), 100);
    }

    #[test]
    fn log2_agrees_with_the_platform() {
        for x in [0.3, 1.0, 1.5, 2.0, 3.0, 1000.0, 4096.0] {
            assert!((log2(x) - f64::log2(x)).abs() < 1e-6, "{x}");
        }
    }
}
