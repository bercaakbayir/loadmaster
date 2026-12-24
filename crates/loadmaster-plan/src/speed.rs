//! Generation speed from memory bandwidth (ADR 0009). Producing a token reads every weight
//! that token uses (for MoE, only the routed experts in use) and the KV cache so far, so
//! time per token is bytes over bandwidth, plus a fixed overhead per layer (kernel
//! launches and synchronisation). Prompt processing is compute-bound and not estimated.
//!
//! `t = gpu_bytes / (BW_gpu x e) + cpu_bytes / BW_host + n_layer x c`, reported as a band
//! from the `e` and `c` ranges of the backend. The ranges were fitted so every published
//! llama.cpp tg128 result in `validation/speed.toml` falls inside them.

use loadmaster_hw::{Gpu, MemoryKind, Vendor};
use loadmaster_model::ModelInfo;
use serde::Serialize;

use crate::footprint::{self, Config, KvType, Placement};

/// Fitted ranges for one backend: bandwidth efficiency `e` and per-layer overhead `c`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Band {
    pub name: &'static str,
    pub eff: (f64, f64),
    /// Microseconds per layer per token.
    pub per_layer_us: (f64, f64),
}

/// Fitted to 41 Metal tg128 results (M1 to M4 Max, Q4_0/Q8_0/F16 7B): e 0.86-0.97,
/// c 140-180 us, widened by a few points for models outside that set.
pub const METAL: Band = Band {
    name: "Metal",
    eff: (0.84, 0.97),
    per_layer_us: (130.0, 190.0),
};

/// The M5 Pro, Max and Ultra spend less time per layer. Fitted to 12 tg128 results of the same
/// 7B model: e 0.88-1.00, c 65 us, widened (ADR 0036). The plain M5 stays inside [`METAL`].
pub const METAL_M5: Band = Band {
    name: "Metal, M5 Pro to Ultra",
    eff: (0.88, 1.0),
    per_layer_us: (50.0, 90.0),
};

/// Fitted to 8 CUDA tg128 results (RTX 3080 to A100, Q4_0 7B): e 0.98-0.99, c 45-105 us,
/// widened for models outside that set; few points, so the widest band.
pub const CUDA: Band = Band {
    name: "CUDA",
    eff: (0.95, 1.0),
    per_layer_us: (40.0, 110.0),
};

/// A layer of a mixture-of-experts model takes this much longer than a dense one, on top of the
/// bytes: it routes each token and runs its experts as small multiplications. Fitted to
/// published gpt-oss 20B and Gemma 4 26B A4B results on CUDA and Metal (`validation/observed.toml`,
/// ADR 0036).
const MOE_PER_LAYER: (f64, f64) = (1.2, 1.5);

impl Band {
    /// The same backend for a mixture-of-experts model.
    pub fn moe(self) -> Band {
        Band {
            per_layer_us: (
                self.per_layer_us.0 * MOE_PER_LAYER.0,
                self.per_layer_us.1 * MOE_PER_LAYER.1,
            ),
            ..self
        }
    }
}

/// Host RAM bandwidth for CPU-offloaded weights next to a dedicated GPU: dual-channel
/// DDR4-3200 (51 GB/s) to DDR5-6000 (96 GB/s), as a range, since it cannot be detected.
const HOST_DEDICATED_GBS: (f64, f64) = (40.0, 90.0);

/// The estimate at one context fill.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SpeedAt {
    /// Tokens already in the context (KV read per new token).
    pub fill: u32,
    /// Bytes read per token from GPU memory and from host RAM.
    pub gpu_bytes: u64,
    pub cpu_bytes: u64,
    /// Tokens per second, x10 (the band's low and high ends).
    pub tok_s_x10: (u32, u32),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Speed {
    pub at: Vec<SpeedAt>,
    pub backend: &'static str,
    pub bandwidth_bytes_s: u64,
    pub bandwidth_basis: String,
    /// How CPU-side reads were costed, when any weights are on the CPU.
    pub host_basis: Option<String>,
    /// The correction that `at` has from this machine's own measurements.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub calibration: Option<Calibration>,
    /// What this very file did on this machine. It replaces the estimate wherever one number
    /// is shown; `at` keeps the estimate.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub measured: Option<Measured>,
}

/// Where a speed comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    #[default]
    Estimated,
    /// An estimate that this machine's own measurements corrected.
    Calibrated,
    /// Measured with this file on this machine.
    Measured,
}

impl Source {
    pub fn is_estimated(&self) -> bool {
        *self == Source::Estimated
    }
}

/// What `loadmaster bench` measured for one file at one context size (ADR 0036). The caller
/// reads it from its records; this crate reads no database.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Measured {
    pub ctx: u32,
    /// Tokens per second x10, the slowest and the fastest prompt.
    pub tok_s_x10: (u32, u32),
    /// The GPU bytes of the plan that ran: tells whether the whole model was on the GPU.
    pub planned_gpu_bytes: u64,
}

/// A correction of the estimates from what this machine measured with other models, in
/// thousandths.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Calibration {
    /// Measured over the middle of the estimate: the median over the models.
    pub factor_x1000: u32,
    /// The factors of the band's low and high ends. They differ from `factor_x1000` when a
    /// measurement would otherwise be outside its own corrected band.
    pub low_x1000: u32,
    pub high_x1000: u32,
    /// How many bench runs, of how many models, it comes from.
    pub runs: u32,
    pub models: u32,
}

/// The bench results of one model: the raw estimate and the measurement of each row, both in
/// tok/s x10.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Benched {
    pub runs: u32,
    pub rows: Vec<((u32, u32), u32)>,
}

/// Measured over estimated outside this range (thousandths) says that something else was
/// wrong, such as another program on the GPU: the row is left out.
const PLAUSIBLE_X1000: (u64, u64) = (500, 2_000);

fn median(mut v: Vec<u64>) -> Option<u64> {
    v.sort_unstable();
    let n = v.len();
    Some((*v.get(n / 2)? + *v.get(n.checked_sub(1)? / 2)?) / 2)
}

impl Calibration {
    /// One factor per model (the median of its rows), then the median over the models, so a
    /// model that was measured often does not weigh more. `None` without a usable row.
    pub fn from_benches(models: &[Benched]) -> Option<Self> {
        let ratio = |((lo, hi), m): ((u32, u32), u32)| {
            let mid2 = u64::from(lo) + u64::from(hi);
            let r = (u64::from(m) * 2_000).checked_div(mid2)?;
            (PLAUSIBLE_X1000.0..=PLAUSIBLE_X1000.1)
                .contains(&r)
                .then_some(r)
        };
        let mut used = Vec::new();
        let (mut factors, mut runs) = (Vec::new(), 0);
        for m in models {
            let rows: Vec<_> = m
                .rows
                .iter()
                .filter_map(|&r| Some((r, ratio(r)?)))
                .collect();
            let Some(f) = median(rows.iter().map(|(_, r)| *r).collect()) else {
                continue;
            };
            factors.push(f);
            runs += m.runs;
            used.extend(rows.into_iter().map(|(r, _)| r));
        }
        let models = factors.len() as u32;
        let f = median(factors)?;
        // Every measurement stays inside its own corrected band.
        let low = used
            .iter()
            .map(|&((lo, _), m)| u64::from(m) * 1_000 / u64::from(lo.max(1)));
        let high = used
            .iter()
            .map(|&((_, hi), m)| (u64::from(m) * 1_000).div_ceil(u64::from(hi.max(1))));
        Some(Calibration {
            factor_x1000: f as u32,
            low_x1000: low.fold(f, u64::min) as u32,
            high_x1000: high.fold(f, u64::max) as u32,
            runs,
            models,
        })
    }

    pub fn apply(&self, (lo, hi): (u32, u32)) -> (u32, u32) {
        let x = |t: u32, f: u32| u64::from(t) * u64::from(f);
        (
            (x(lo, self.low_x1000) / 1_000) as u32,
            x(hi, self.high_x1000).div_ceil(1_000) as u32,
        )
    }

    /// `x1.18`.
    pub fn text(&self) -> String {
        format!("x{:.2}", f64::from(self.factor_x1000) / 1000.0)
    }

    /// `x1.18, from 3 bench runs of 2 models`.
    pub fn basis(&self) -> String {
        let s = |n: u32| if n == 1 { "" } else { "s" };
        format!(
            "{}, from {} bench run{} of {} model{}",
            self.text(),
            self.runs,
            s(self.runs),
            self.models,
            s(self.models)
        )
    }
}

/// Whether a plan that took `planned_gpu_bytes` at `ctx` had the whole model on the GPU: the
/// planner moves layers to the CPU only when even the smallest KV cache does not fit.
fn ran_whole(model: &ModelInfo, gpu: &Gpu, ctx: u32, planned_gpu_bytes: u64) -> bool {
    KvType::ALL
        .into_iter()
        .filter_map(|kv| {
            let cfg = Config {
                ctx,
                n_seq: 1,
                n_ubatch: crate::DEFAULT_UBATCH,
                kv,
                flash_attn: true,
                mmproj_on_gpu: true,
                devices: Vec::new(),
                headroom: crate::headroom_for(gpu, None),
            };
            footprint::footprint(model, Placement::full(model.n_layer), &cfg)
        })
        .map(|f| f.gpu_bytes)
        .min()
        .is_some_and(|whole| whole <= planned_gpu_bytes)
}

/// The raw estimate for a bench row, to compare with what it measured: the whole model on the
/// GPU and `fill` tokens in the context. `None` when the row ran with CPU offload, whose
/// speed depends on RAM that is not measured, or without a known bandwidth.
pub fn for_bench(model: &ModelInfo, gpu: &Gpu, row: &Measured, fill: u32) -> Option<(u32, u32)> {
    if !ran_whole(model, gpu, row.ctx, row.planned_gpu_bytes) {
        return None;
    }
    let cfg = Config {
        ctx: fill.clamp(1, 4096),
        n_seq: 1,
        n_ubatch: crate::DEFAULT_UBATCH,
        kv: KvType::F16,
        flash_attn: true,
        mmproj_on_gpu: true,
        devices: Vec::new(),
        headroom: crate::headroom_for(gpu, None),
    };
    let s = estimate(model, Placement::full(model.n_layer), &cfg, gpu)?;
    s.at.first().map(|a| a.tok_s_x10)
}

/// The row that speaks for a plan at `ctx`. With the whole model on the GPU, a row that also
/// ran so: the largest context up to `ctx`, else the smallest. With CPU offload the split
/// depends on the context, so only a row at `ctx` itself.
fn row_for(
    model: &ModelInfo,
    gpu: &Gpu,
    rows: &[Measured],
    ctx: u32,
    full: bool,
) -> Option<Measured> {
    let same = |r: &&Measured| {
        (full || r.ctx == ctx) && ran_whole(model, gpu, r.ctx, r.planned_gpu_bytes) == full
    };
    let up_to = rows.iter().filter(same).filter(|r| r.ctx <= ctx);
    up_to
        .max_by_key(|r| r.ctx)
        .or_else(|| rows.iter().filter(same).min_by_key(|r| r.ctx))
        .copied()
}

/// The estimate of a plan with what this machine knows: the correction, when no weight is on
/// the CPU, and the measurement of this file.
pub(crate) fn with_measurements(
    est: Option<Speed>,
    model: &ModelInfo,
    gpu: &Gpu,
    req: &crate::PlanRequest,
    ctx: u32,
    full: bool,
) -> Option<Speed> {
    let row = row_for(model, gpu, &req.measured, ctx, full).filter(|_| req.placement.is_none());
    let mut s = est.or_else(|| {
        row.map(|_| Speed {
            at: Vec::new(),
            backend: backend(gpu).name,
            bandwidth_bytes_s: 0,
            bandwidth_basis: String::new(),
            host_basis: None,
            calibration: None,
            measured: None,
        })
    })?;
    if let Some(c) = req.calibration
        && !s.at.is_empty()
        && s.at.iter().all(|a| a.cpu_bytes == 0)
    {
        for a in &mut s.at {
            a.tok_s_x10 = c.apply(a.tok_s_x10);
        }
        s.calibration = Some(c);
    }
    s.measured = row;
    Some(s)
}

impl Speed {
    /// Where [`Speed::shown`] comes from.
    pub fn source(&self) -> Source {
        match (&self.measured, &self.calibration) {
            (Some(_), _) => Source::Measured,
            (None, Some(_)) => Source::Calibrated,
            (None, None) => Source::Estimated,
        }
    }

    /// The speed at the planned context, for one number in a table: measured, else the
    /// estimate.
    pub fn shown(&self) -> Option<(u32, u32)> {
        let est = || self.at.last().map(|a| a.tok_s_x10);
        self.measured.map(|m| m.tok_s_x10).or_else(est)
    }

    /// The same at 4k context (or the planned one, if shorter).
    pub fn short(&self) -> Option<(u32, u32)> {
        let est = || self.at.first().map(|a| a.tok_s_x10);
        self.measured.map(|m| m.tok_s_x10).or_else(est)
    }

    /// `95-150 tok/s` at the first fill.
    pub fn headline(&self) -> String {
        self.at
            .first()
            .map_or(String::new(), |a| band_text(a.tok_s_x10))
    }
}

pub fn band_text((lo, hi): (u32, u32)) -> String {
    let f = |x: u32| {
        if x >= 100 {
            format!("{}", (x + 5) / 10)
        } else {
            format!("{:.1}", f64::from(x) / 10.0)
        }
    };
    match (f(lo), f(hi)) {
        // A measurement: one number.
        (a, b) if a == b => format!("{a} tok/s"),
        (a, b) => format!("{a}-{b} tok/s"),
    }
}

/// Bytes of weights read per token on the GPU and on the CPU. MoE routed experts count at
/// `n_expert_used / n_expert`; token embeddings are a row lookup and are not counted.
pub fn weight_reads(model: &ModelInfo, p: Placement) -> (u64, u64) {
    let n = model.n_layer;
    let active = match (model.n_expert, model.n_expert_used) {
        (Some(e), Some(u)) if e > 0 => f64::from(u) / f64::from(e),
        _ => 1.0,
    };
    let (mut gpu, mut cpu) = (0.0, 0.0);
    for (il, l) in (0u32..).zip(&model.layers) {
        let dense = l.bytes.saturating_sub(l.expert_bytes) as f64;
        let experts = l.expert_bytes as f64 * active;
        if p.layer_on_gpu(il, n) {
            gpu += dense;
            if il < p.n_cpu_moe {
                cpu += experts;
            } else {
                gpu += experts;
            }
        } else {
            cpu += dense + experts;
        }
    }
    let out = model.output_bytes as f64;
    if p.output_on_gpu(n) {
        gpu += out;
    } else {
        cpu += out;
    }
    (gpu.round() as u64, cpu.round() as u64)
}

/// KV bytes read per token with `fill` tokens in the context, on the GPU and on the CPU
/// (a layer's cache lives with the layer). Sliding-window layers read at most the window;
/// recurrent layers read their fixed state instead.
fn kv_reads(model: &ModelInfo, p: Placement, cfg: &Config, fill: u32) -> (u64, u64) {
    let (mut gpu, mut cpu) = (0, 0);
    for (il, l) in (0u32..).zip(&model.layers) {
        let cells = match (l.swa, model.swa_window) {
            (true, Some(w)) => fill.min(w),
            _ => fill,
        };
        let b = footprint::kv_bytes_per_cell(cfg.kv, l).unwrap_or(0) * u64::from(cells)
            + l.recurrent_bytes;
        if p.layer_on_gpu(il, model.n_layer) {
            gpu += b;
        } else {
            cpu += b;
        }
    }
    (gpu, cpu)
}

/// The Metal fit of a chip, from its name (`Apple M5 Pro 24 GiB (pretend)`).
pub fn metal(chip: &str) -> Band {
    let newer = ["M5 Pro", "M5 Max", "M5 Ultra"];
    if newer.iter().any(|n| chip.contains(n)) {
        METAL_M5
    } else {
        METAL
    }
}

pub fn backend(gpu: &Gpu) -> Band {
    match gpu.vendor {
        Vendor::Apple => metal(&gpu.name),
        // No ROCm or Vulkan points yet; the CUDA fit stands in (ADR 0009).
        Vendor::Nvidia | Vendor::Amd => CUDA,
    }
}

fn backend_for(model: &ModelInfo, gpu: &Gpu) -> Band {
    let band = backend(gpu);
    if model.is_moe() { band.moe() } else { band }
}

/// Host bandwidth range in bytes/s for CPU-side reads, and how it was chosen.
fn host_bandwidth(gpu: &Gpu, bw: u64) -> ((f64, f64), String) {
    match gpu.memory {
        // The same RAM, but the CPU cores reach a fraction of what the GPU does.
        MemoryKind::Unified => (
            (bw as f64 / 3.0, bw as f64 / 1.5),
            "CPU cores on the same unified memory: 1/3 to 2/3 of its bandwidth (unvalidated)"
                .into(),
        ),
        MemoryKind::Dedicated => (
            (HOST_DEDICATED_GBS.0 * 1e9, HOST_DEDICATED_GBS.1 * 1e9),
            format!(
                "host RAM assumed {:.0}-{:.0} GB/s (dual-channel DDR4 to DDR5; not detected)",
                HOST_DEDICATED_GBS.0, HOST_DEDICATED_GBS.1
            ),
        ),
    }
}

/// Tokens per second x10, low and high, for bytes read per token.
pub fn tok_s_x10(
    band: Band,
    gpu_bytes: u64,
    cpu_bytes: u64,
    n_layer: u32,
    bw: u64,
    host_bw: (f64, f64),
) -> (u32, u32) {
    let t = |eff: f64, host: f64, c_us: f64| {
        gpu_bytes as f64 / (bw as f64 * eff)
            + if cpu_bytes > 0 {
                cpu_bytes as f64 / host
            } else {
                0.0
            }
            + f64::from(n_layer) * c_us * 1e-6
    };
    let slow = t(band.eff.0, host_bw.0, band.per_layer_us.1);
    let fast = t(band.eff.1, host_bw.1, band.per_layer_us.0);
    let x10 = |t: f64| (10.0 / t).round() as u32;
    (x10(slow), x10(fast))
}

/// The estimate for a placement, at 4k context (when the plan is longer) and at the
/// planned context; `None` when the GPU's bandwidth is unknown.
pub fn estimate(model: &ModelInfo, p: Placement, cfg: &Config, gpu: &Gpu) -> Option<Speed> {
    let bw = gpu.bandwidth_bytes_s?;
    let band = backend_for(model, gpu);
    let (host_bw, host_text) = host_bandwidth(gpu, bw);
    let (wg, wc) = weight_reads(model, p);
    let fills: Vec<u32> = if cfg.ctx > 4096 {
        vec![4096, cfg.ctx]
    } else {
        vec![cfg.ctx]
    };
    let at = fills
        .into_iter()
        .map(|fill| {
            let (kg, kc) = kv_reads(model, p, cfg, fill);
            let (g, c) = (wg + kg, wc + kc);
            SpeedAt {
                fill,
                gpu_bytes: g,
                cpu_bytes: c,
                tok_s_x10: tok_s_x10(band, g, c, model.n_layer, bw, host_bw),
            }
        })
        .collect();
    Some(Speed {
        at,
        backend: band.name,
        bandwidth_bytes_s: bw,
        bandwidth_basis: gpu.bandwidth_basis.clone(),
        host_basis: (wc > 0).then_some(host_text),
        calibration: None,
        measured: None,
    })
}

/// Several GPUs splitting the layers (`split[d]` layer slots each, the output head the last
/// slot of the last GPU): they work one after another on each token, so the time is the
/// sum of each GPU's bytes over its own bandwidth. `None` unless every GPU's bandwidth is
/// known.
pub fn estimate_split(
    model: &ModelInfo,
    p: Placement,
    cfg: &Config,
    gpus: &[Gpu],
    split: &[u32],
) -> Option<Speed> {
    let bws: Vec<u64> = gpus
        .iter()
        .map(|g| g.bandwidth_bytes_s)
        .collect::<Option<_>>()?;
    let band = backend_for(model, &gpus[0]);
    let (host_bw, host_text) = host_bandwidth(&gpus[0], bws[0]);
    let n = model.n_layer;
    let active = match (model.n_expert, model.n_expert_used) {
        (Some(e), Some(u)) if e > 0 => f64::from(u) / f64::from(e),
        _ => 1.0,
    };
    // The GPU of each GPU-resident layer, in order.
    let mut device_of = Vec::new();
    for (d, &k) in split.iter().enumerate() {
        device_of.extend(std::iter::repeat_n(d, k as usize));
    }
    let fills: Vec<u32> = if cfg.ctx > 4096 {
        vec![4096, cfg.ctx]
    } else {
        vec![cfg.ctx]
    };
    let mut any_cpu = false;
    let at = fills
        .into_iter()
        .map(|fill| {
            let mut dev = vec![0f64; gpus.len()];
            let mut cpu = 0f64;
            let mut slot = 0;
            for (il, l) in (0u32..).zip(&model.layers) {
                let dense = l.bytes.saturating_sub(l.expert_bytes) as f64;
                let experts = l.expert_bytes as f64 * active;
                let cells = match (l.swa, model.swa_window) {
                    (true, Some(w)) => fill.min(w),
                    _ => fill,
                };
                let kv = (footprint::kv_bytes_per_cell(cfg.kv, l).unwrap_or(0) * u64::from(cells))
                    as f64
                    * if model.has_kv_cache() { 1.0 } else { 0.0 }
                    + l.recurrent_bytes as f64;
                if p.layer_on_gpu(il, n) {
                    let d = device_of.get(slot).copied().unwrap_or(gpus.len() - 1);
                    slot += 1;
                    dev[d] += dense + kv;
                    if il < p.n_cpu_moe {
                        cpu += experts;
                    } else {
                        dev[d] += experts;
                    }
                } else {
                    cpu += dense + experts + kv;
                }
            }
            if p.output_on_gpu(n) {
                dev[gpus.len() - 1] += model.output_bytes as f64;
            } else {
                cpu += model.output_bytes as f64;
            }
            any_cpu |= cpu > 0.0;
            let t = |eff: f64, host: f64, c_us: f64| {
                dev.iter()
                    .zip(&bws)
                    .map(|(b, bw)| b / (*bw as f64 * eff))
                    .sum::<f64>()
                    + if cpu > 0.0 { cpu / host } else { 0.0 }
                    + f64::from(n) * c_us * 1e-6
            };
            let slow = t(band.eff.0, host_bw.0, band.per_layer_us.1);
            let fast = t(band.eff.1, host_bw.1, band.per_layer_us.0);
            SpeedAt {
                fill,
                gpu_bytes: dev.iter().sum::<f64>().round() as u64,
                cpu_bytes: cpu.round() as u64,
                tok_s_x10: ((10.0 / slow).round() as u32, (10.0 / fast).round() as u32),
            }
        })
        .collect();
    Some(Speed {
        at,
        backend: band.name,
        bandwidth_bytes_s: bws.iter().copied().min().unwrap_or(0),
        bandwidth_basis: format!(
            "{} GPUs in sequence: {}",
            gpus.len(),
            gpus.iter()
                .map(|g| g.bandwidth_basis.as_str())
                .collect::<Vec<_>>()
                .join(" | ")
        ),
        host_basis: any_cpu.then_some(host_text),
        calibration: None,
        measured: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: f64 = (1u64 << 30) as f64;

    #[test]
    fn bands_contain_the_published_benchmarks() {
        #[derive(serde::Deserialize)]
        struct File {
            point: Vec<Point>,
        }
        #[derive(serde::Deserialize)]
        struct Point {
            device: String,
            backend: String,
            bandwidth_gbs: f64,
            n_layer: u32,
            model_gib: f64,
            tg_tok_s: f64,
        }
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../validation/speed.toml");
        let f: File = toml::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        assert!(f.point.len() >= 40);
        for p in f.point {
            let band = if p.backend == "metal" {
                metal(&p.device)
            } else {
                CUDA
            };
            let (lo, hi) = tok_s_x10(
                band,
                (p.model_gib * GIB) as u64,
                0,
                p.n_layer,
                (p.bandwidth_gbs * 1e9) as u64,
                (1.0, 1.0),
            );
            let obs = (p.tg_tok_s * 10.0).round() as u32;
            assert!(
                lo <= obs && obs <= hi,
                "{} {} GiB: observed {} outside {}",
                p.device,
                p.model_gib,
                p.tg_tok_s,
                band_text((lo, hi))
            );
        }
    }

    #[test]
    fn offload_is_slower_and_bands_are_ordered() {
        let on_gpu = tok_s_x10(CUDA, 4_000_000_000, 0, 32, 1_008_000_000_000, (40e9, 90e9));
        let half = tok_s_x10(
            CUDA,
            2_000_000_000,
            2_000_000_000,
            32,
            1_008_000_000_000,
            (40e9, 90e9),
        );
        assert!(on_gpu.0 < on_gpu.1 && half.0 < half.1);
        assert!(half.1 < on_gpu.0, "{half:?} vs {on_gpu:?}");
    }

    #[test]
    fn a_calibrated_band_holds_every_measurement_it_comes_from() {
        assert_eq!(Calibration::from_benches(&[]), None);
        let one = |rows: &[((u32, u32), u32)]| Benched {
            runs: 1,
            rows: rows.to_vec(),
        };
        // Middle 130, measured 156: x1.2, and the relative width stays.
        let c = Calibration::from_benches(&[one(&[((1200, 1400), 1560)])]).unwrap();
        assert_eq!(
            (c.factor_x1000, c.low_x1000, c.high_x1000),
            (1200, 1200, 1200)
        );
        assert_eq!(c.apply((1000, 1100)), (1200, 1320));
        assert_eq!(c.basis(), "x1.20, from 1 bench run of 1 model");
        // Models that disagree widen the band instead of hiding it. The third is not
        // plausible and is left out.
        let models = [
            one(&[((900, 1100), 800), ((900, 1100), 820)]),
            one(&[((900, 1100), 1500)]),
            one(&[((900, 1100), 100)]),
        ];
        let c = Calibration::from_benches(&models).unwrap();
        assert_eq!((c.runs, c.models), (2, 2));
        for m in &models[..2] {
            for &(est, seen) in &m.rows {
                let (lo, hi) = c.apply(est);
                assert!(lo <= seen && seen <= hi, "{seen} outside {lo}-{hi}");
            }
        }
    }

    #[test]
    fn band_text_rounds_sensibly() {
        assert_eq!(band_text((1750, 1750)), "175 tok/s");
        assert_eq!(band_text((953, 1504)), "95-150 tok/s");
        assert_eq!(band_text((42, 97)), "4.2-9.7 tok/s");
    }
}
