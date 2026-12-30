//! Footprint arithmetic, KV budget, layer-split search and runtime flag emitters.
//!
//! [`plan`] is a pure function of a [`ModelInfo`], a [`HwSnapshot`] and a [`PlanRequest`]:
//! no clock, randomness or environment, so the same inputs give byte-identical output.

pub mod alternatives;
pub mod emit;
pub mod explain;
pub mod footprint;
pub mod score;
pub mod set;
pub mod speed;
mod vllm;

use loadmaster_hw::{Gpu, Host, HwSnapshot, MIB, MemoryKind, Vendor};
use loadmaster_model::{Format, ModelInfo, Quant, Source};
use serde::Serialize;

pub use alternatives::Alternative;
pub use footprint::{Config, Footprint, Headroom, KvType, Placement, Term, gib};

/// Default headroom on NVIDIA: driver reserve and CUDA context.
pub const HEADROOM_NVIDIA: u64 = 800 * MIB;
/// Default headroom on Apple Silicon: OS and display share the same memory.
pub const HEADROOM_APPLE: u64 = 1536 * MIB;
pub const DEFAULT_UBATCH: u32 = 512;
/// The smallest context the default-context search will pick.
pub const MIN_DEFAULT_CTX: u32 = 4096;
/// On unified memory, the share of available RAM a plan should leave unused. Free RAM
/// falls as apps open, and wired Metal buffers cannot be paged out, so a plan that only
/// just fits can freeze or restart the machine (see `validation/observed.toml`).
pub const UNIFIED_RAM_MARGIN_PCT: u64 = 15;
/// The most slots `--parallel auto` picks (ADR 0027). Our own limit: each slot holds a full
/// context of KV cache, and a local server seldom has more clients at once.
pub const MAX_AUTO_SLOTS: u32 = 8;

/// How many requests the backend serves at once (llama-server slots, ADR 0027).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Parallel {
    /// One slot, and nothing about slots in the output: the plan before ADR 0027.
    #[default]
    Unset,
    /// Plan for exactly this many slots, each with the full context.
    Slots(u32),
    /// The most slots (up to [`MAX_AUTO_SLOTS`]) that fit with the planned context,
    /// placement and KV type.
    Auto,
}

/// The slots of a plan that was asked for them (ADR 0027).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Slots {
    /// llama-server `-np`. Each slot has the plan's `ctx` tokens.
    pub n: u32,
    /// Why this count.
    pub reason: String,
    /// The context llama-server is started with (`-c`): `ctx x n`, shared out per slot.
    pub total_ctx: u64,
    /// GPU and host bytes one slot holds: its KV cache and recurrent state.
    pub per_slot_bytes: u64,
    /// The same for all slots.
    pub all_slots_bytes: u64,
    /// What the plan needs over the same plan with one slot (slots and compute buffers).
    pub extra_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Runtime {
    LlamaCpp,
    Vllm,
    Exl3,
}

impl Runtime {
    pub fn name(self) -> &'static str {
        match self {
            Runtime::LlamaCpp => "llama.cpp",
            Runtime::Vllm => "vllm",
            Runtime::Exl3 => "exl3",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanRequest {
    /// Requested context; `None` picks the largest that fits fully on the GPU.
    pub ctx: Option<u32>,
    pub runtime: Runtime,
    /// Force a KV cache type instead of choosing one.
    pub kv: Option<KvType>,
    pub headroom: Option<u64>,
    pub n_ubatch: u32,
    /// Put the projector on the GPU (llama.cpp's default).
    pub mmproj_offload: bool,
    /// More GPUs to split the layers across, after the one passed to [`plan`]
    /// (llama.cpp `--split-mode layer`). Empty: one GPU.
    pub extra_gpus: Vec<Gpu>,
    /// Parallel slots (llama.cpp only).
    pub parallel: Parallel,
    /// Evaluate this placement instead of searching for one (llama.cpp and exl3): the
    /// footprint and speed of a split chosen by hand. The KV type is the best that fits at
    /// it, unless `kv` forces one.
    pub placement: Option<Placement>,
    /// What this machine measured with this file, read by the caller (llama.cpp only).
    pub measured: Vec<speed::Measured>,
    /// The correction of this machine's estimates, read by the caller (llama.cpp only).
    pub calibration: Option<speed::Calibration>,
}

impl Default for PlanRequest {
    fn default() -> Self {
        PlanRequest {
            ctx: None,
            runtime: Runtime::LlamaCpp,
            kv: None,
            headroom: None,
            n_ubatch: DEFAULT_UBATCH,
            mmproj_offload: true,
            extra_gpus: Vec::new(),
            parallel: Parallel::Unset,
            placement: None,
            measured: Vec::new(),
            calibration: None,
        }
    }
}

/// One configuration the search evaluated, in order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Trial {
    pub label: String,
    pub gpu_bytes: u64,
    pub host_bytes: u64,
    pub fits: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModelSummary {
    pub path: String,
    pub name: Option<String>,
    pub arch: String,
    pub quant: String,
    pub n_layer: u32,
    pub n_ctx_train: u32,
    pub weight_bytes: u64,
    pub mmproj: Option<String>,
    pub moe: bool,
    /// Mixture-of-experts models: all parameters, and those that one token uses.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub params: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub params_active: Option<u64>,
    pub chat_template_blake3: Option<String>,
    /// `org/name` when the model came from the Hugging Face cache or Hub (vLLM serves by
    /// repo id).
    pub hf_repo: Option<String>,
    /// The GGUF in `hf_repo` when only its header was fetched: llama-server downloads it
    /// with `--hf-repo`/`--hf-file`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hf_file: Option<String>,
    /// Chat (omitted) or embedding.
    #[serde(skip_serializing_if = "is_chat")]
    pub kind: loadmaster_model::ModelKind,
}

fn is_chat(k: &loadmaster_model::ModelKind) -> bool {
    *k == loadmaster_model::ModelKind::Chat
}

/// A caveat on a plan: `short` for the summary, `detail` (may be empty) for `--explain`.
/// Serialises and displays as `short: detail`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Warning {
    pub kind: WarningKind,
    pub short: String,
    pub detail: String,
}

/// Warnings other code acts on, so a reworded text cannot silently break them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WarningKind {
    /// Unified memory: the plan leaves under the free-RAM margin (ADR 0007).
    TightRam,
    Other,
}

impl Warning {
    pub fn new(short: impl Into<String>, detail: impl Into<String>) -> Self {
        Warning {
            kind: WarningKind::Other,
            short: short.into(),
            detail: detail.into(),
        }
    }

    pub fn is(&self, kind: WarningKind) -> bool {
        self.kind == kind
    }
}

impl std::fmt::Display for Warning {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.detail.is_empty() {
            f.write_str(&self.short)
        } else {
            write!(f, "{}: {}", self.short, self.detail)
        }
    }
}

impl Serialize for Warning {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.collect_str(self)
    }
}

/// A config file a runtime reads instead of (or as well as) flags.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ConfigFile {
    pub name: String,
    pub contents: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Plan {
    pub model: ModelSummary,
    pub gpu: Gpu,
    pub runtime: Runtime,
    pub ctx: u32,
    /// Why this context was used.
    pub ctx_reason: String,
    pub placement: Placement,
    pub kv: KvType,
    pub kv_reason: String,
    pub flash_attn: bool,
    pub n_ubatch: u32,
    pub footprint: Footprint,
    /// GPU bytes the footprint must fit in (`Gpu::usable_bytes`).
    pub budget: u64,
    /// Host bytes CPU-side tensors must fit in.
    pub host_budget: u64,
    /// Host RAM this plan needs; on unified memory this includes the GPU side.
    pub host_need: u64,
    /// Where the available host memory figure came from.
    pub host_basis: String,
    pub trials: Vec<Trial>,
    pub warnings: Vec<Warning>,
    /// The launch command as argv.
    pub argv: Vec<String>,
    /// For runtimes configured by file (tabbyAPI), the file to write next to the command.
    pub config_file: Option<ConfigFile>,
    /// Nearby configurations: more context, the next quant up and down, no offload.
    pub alternatives: Vec<Alternative>,
    /// Every GPU the layers are split across, when more than one (`gpu` is the first).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub gpus: Vec<Gpu>,
    /// llama.cpp `--device` names to pin, when the machine has more GPUs than the plan
    /// uses (otherwise llama.cpp splits across every visible GPU).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub devices: Vec<String>,
    /// The projector stays on the CPU (`--no-mmproj-offload`).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub mmproj_on_cpu: bool,
    /// Generation speed from memory bandwidth (llama.cpp only, when bandwidth is known).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speed: Option<speed::Speed>,
    /// Where the speed comes from, when it is more than an estimate.
    #[serde(skip_serializing_if = "speed::Source::is_estimated")]
    pub speed_source: speed::Source,
    /// Parallel slots, when the plan was asked for them (`--parallel`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub slots: Option<Slots>,
}

/// A suggested change that would make the model fit.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Fix {
    pub summary: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct NoFit {
    pub model: ModelSummary,
    pub gpu: Gpu,
    /// Every GPU tried, when more than one (`gpu` is the first).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub gpus: Vec<Gpu>,
    pub ctx: u32,
    /// `gpu` or `host`: which budget is exceeded by the closest configuration.
    pub limit: &'static str,
    pub short_by: u64,
    /// The closest configuration tried.
    pub closest: Footprint,
    pub trials: Vec<Trial>,
    pub fixes: Vec<Fix>,
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{} does not fit: {} short on {}", .0.model.path, gib(.0.short_by), .0.limit)]
    CannotFit(Box<NoFit>),
    #[error("{runtime} cannot run this: {reason}")]
    RuntimeUnavailable {
        runtime: &'static str,
        reason: String,
    },
    #[error(
        "{kv} KV cache does not work for {model}: KV row width is not a multiple of 32; use f16"
    )]
    KvTypeInvalid { kv: &'static str, model: String },
    #[error(
        "no GPU found; CPU-only planning is not supported yet. Run `loadmaster gpu` to see what was detected"
    )]
    NoGpu,
    #[error("context must be at least 1 token")]
    ZeroContext,
    #[error("--parallel must be at least 1 slot")]
    ZeroSlots,
}

struct Search<'a> {
    model: &'a ModelInfo,
    gpu: &'a Gpu,
    /// Every GPU the layers may go on, `gpu` first.
    gpus: Vec<&'a Gpu>,
    host_budget: u64,
    host_total: u64,
    headroom: Headroom,
    n_ubatch: u32,
    mmproj_on_gpu: bool,
    /// Parallel slots every configuration is evaluated with.
    n_seq: u32,
}

/// A configuration that was evaluated, with its footprint.
struct Candidate {
    placement: Placement,
    cfg: Config,
    fp: Footprint,
}

impl Search<'_> {
    fn config(&self, ctx: u32, kv: KvType) -> Config {
        Config {
            ctx,
            n_seq: self.n_seq,
            // An encoder takes each input in one batch (llama.cpp asserts n_ubatch >= tokens).
            n_ubatch: if self.model.has_kv_cache() {
                self.n_ubatch
            } else {
                ctx
            },
            kv,
            // Always on: required for a quantised V cache, and the compute buffer shrinks.
            flash_attn: true,
            headroom: self.headroom.clone(),
            mmproj_on_gpu: self.mmproj_on_gpu,
            devices: if self.gpus.len() > 1 {
                self.gpus.iter().map(|g| g.usable_bytes).collect()
            } else {
                Vec::new()
            },
        }
    }

    fn eval(&self, placement: Placement, ctx: u32, kv: KvType) -> Option<Candidate> {
        self.eval_slots(placement, ctx, kv, self.n_seq)
    }

    /// [`Self::eval`] for another slot count.
    fn eval_slots(
        &self,
        placement: Placement,
        ctx: u32,
        kv: KvType,
        n_seq: u32,
    ) -> Option<Candidate> {
        let cfg = Config {
            n_seq,
            ..self.config(ctx, kv)
        };
        let fp = footprint::footprint(self.model, placement, &cfg)?;
        Some(Candidate { placement, cfg, fp })
    }

    /// Host RAM the configuration needs. On unified memory the GPU side is the same RAM
    /// (and Metal buffers are wired, so it cannot be paged out): both sides count, minus
    /// the headroom, which is RAM the OS already holds.
    fn host_need(&self, c: &Candidate) -> u64 {
        match self.gpu.memory {
            MemoryKind::Unified => {
                c.fp.gpu_bytes.saturating_sub(c.cfg.headroom.bytes) + c.fp.host_bytes
            }
            MemoryKind::Dedicated => c.fp.host_bytes,
        }
    }

    fn fits(&self, c: &Candidate) -> bool {
        let gpu_ok = if c.fp.per_device.is_empty() {
            c.fp.gpu_bytes <= self.gpu.usable_bytes
        } else {
            c.fp.per_device
                .iter()
                .zip(&self.gpus)
                .all(|(d, g)| d.bytes <= g.usable_bytes)
        };
        gpu_ok && self.host_need(c) <= self.host_budget
    }

    /// Bytes over the GPU budget(s).
    fn gpu_over(&self, c: &Candidate) -> u64 {
        if c.fp.per_device.is_empty() {
            c.fp.gpu_bytes.saturating_sub(self.gpu.usable_bytes)
        } else {
            c.fp.per_device
                .iter()
                .zip(&self.gpus)
                .map(|(d, g)| d.bytes.saturating_sub(g.usable_bytes))
                .sum()
        }
    }

    /// RAM a plan should leave unused: [`UNIFIED_RAM_MARGIN_PCT`] of the available RAM on
    /// unified memory, nothing on a dedicated GPU.
    fn ram_margin(&self) -> u64 {
        match self.gpu.memory {
            MemoryKind::Unified => self.host_budget / 100 * UNIFIED_RAM_MARGIN_PCT,
            MemoryKind::Dedicated => 0,
        }
    }

    /// Fits and leaves the RAM margin.
    fn fits_safely(&self, c: &Candidate) -> bool {
        self.fits(c) && self.host_need(c) + self.ram_margin() <= self.host_budget
    }

    fn trial(&self, label: String, c: &Candidate) -> Trial {
        Trial {
            label,
            gpu_bytes: c.fp.gpu_bytes,
            host_bytes: self.host_need(c),
            fits: self.fits(c),
        }
    }

    fn full_fits(&self, ctx: u32, kv: KvType) -> bool {
        self.eval(Placement::full(self.model.n_layer), ctx, kv)
            .is_some_and(|c| self.fits(&c))
    }

    fn full_fits_safely(&self, ctx: u32, kv: KvType) -> bool {
        self.eval(Placement::full(self.model.n_layer), ctx, kv)
            .is_some_and(|c| self.fits_safely(&c))
    }

    /// Largest context (a multiple of 256) at which the model fits fully on the GPU with
    /// q8_0 or f16 KV, if any.
    fn max_full_ctx(&self, upper: u32) -> Option<u32> {
        self.max_ctx_where(upper, Self::full_fits)
    }

    fn max_ctx_where(&self, upper: u32, ok: fn(&Self, u32, KvType) -> bool) -> Option<u32> {
        let kv = [KvType::Q8_0, KvType::F16]
            .into_iter()
            .find(|&kv| footprint::kv_type_valid(self.model, kv))?;
        let step = footprint::KV_PAD;
        if !ok(self, step, kv) {
            return None;
        }
        let (mut lo, mut hi) = (1u32, upper.max(step) / step);
        // Footprint grows with ctx, so binary search on multiples of 256.
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if ok(self, mid * step, kv) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        Some(lo * step)
    }
}

pub fn headroom_for(gpu: &Gpu, overridden: Option<u64>) -> Headroom {
    match overridden {
        Some(bytes) => Headroom {
            bytes,
            basis: "user override".into(),
        },
        None => match gpu.vendor {
            Vendor::Nvidia => Headroom {
                bytes: HEADROOM_NVIDIA,
                basis: "NVIDIA driver and CUDA context (default 800 MiB)".into(),
            },
            Vendor::Amd => Headroom {
                bytes: HEADROOM_NVIDIA,
                basis: "AMD driver and ROCm/Vulkan context (assumed as NVIDIA's 800 MiB)".into(),
            },
            Vendor::Apple => Headroom {
                bytes: HEADROOM_APPLE,
                basis: "macOS and display on unified memory (default 1536 MiB)".into(),
            },
        },
    }
}

fn host_budget(host: &Host) -> u64 {
    if host.available_bytes > 0 {
        host.available_bytes
    } else {
        host.total_bytes
    }
}

fn summary(model: &ModelInfo) -> ModelSummary {
    ModelSummary {
        path: model.path.display().to_string(),
        name: model.name.clone(),
        arch: model.arch.clone(),
        quant: model.quant.to_string(),
        n_layer: model.n_layer,
        n_ctx_train: model.n_ctx_train,
        weight_bytes: model.weight_bytes,
        mmproj: model.mmproj.as_ref().map(|m| m.path.display().to_string()),
        moe: model.is_moe(),
        params: model.params_active().map(|_| model.params_total()),
        params_active: model.params_active(),
        chat_template_blake3: model.chat_template.as_ref().map(|t| t.blake3.clone()),
        hf_repo: match &model.source {
            Source::HfCache { repo, .. } | Source::HfRemote { repo, .. } => Some(repo.clone()),
            _ => None,
        },
        hf_file: match &model.source {
            Source::HfRemote { file, .. } => file.clone(),
            _ => None,
        },
        kind: model.kind,
    }
}

/// Plan `model` on `gpu` (one of `hw.gpus`), with alternatives.
pub fn plan(
    model: &ModelInfo,
    hw: &HwSnapshot,
    gpu: &Gpu,
    req: &PlanRequest,
) -> Result<Plan, Error> {
    let mut p = plan_one(model, hw, gpu, req)?;
    p.alternatives = alternatives::compute(model, hw, gpu, req, &p);
    Ok(p)
}

/// One plan, without alternatives.
pub(crate) fn plan_one(
    model: &ModelInfo,
    hw: &HwSnapshot,
    gpu: &Gpu,
    req: &PlanRequest,
) -> Result<Plan, Error> {
    if req.ctx == Some(0) {
        return Err(Error::ZeroContext);
    }
    if req.parallel == Parallel::Slots(0) {
        return Err(Error::ZeroSlots);
    }
    let unavailable = |reason: &str| Error::RuntimeUnavailable {
        runtime: req.runtime.name(),
        reason: reason.into(),
    };
    if req.parallel != Parallel::Unset && req.runtime != Runtime::LlamaCpp {
        return Err(unavailable(
            "--parallel plans llama-server slots; this runtime batches requests on its own",
        ));
    }
    match req.runtime {
        Runtime::LlamaCpp => {
            if model.format != Format::Gguf {
                return Err(unavailable(
                    "llama.cpp loads GGUF files; convert with convert_hf_to_gguf.py or pass a .gguf, or use --runtime vllm",
                ));
            }
            search_plan(model, hw, gpu, req, true)
        }
        Runtime::Vllm => vllm::plan(model, hw, gpu, req, common_warnings(model)),
        Runtime::Exl3 => {
            if gpu.vendor != Vendor::Nvidia {
                return Err(unavailable("ExLlamaV3 needs an NVIDIA GPU (CUDA)"));
            }
            if !matches!(model.quant, Quant::Exl3 { .. }) {
                return Err(unavailable(&format!(
                    "this model is {}, not an EXL3 quant; pass an EXL3 model directory",
                    model.quant
                )));
            }
            // tabbyAPI processes prompts in chunks of 2048 tokens.
            let req = PlanRequest {
                n_ubatch: if req.n_ubatch == DEFAULT_UBATCH {
                    2048
                } else {
                    req.n_ubatch
                },
                ..req.clone()
            };
            let mut p = search_plan(model, hw, gpu, &req, false)?;
            p.warnings.push(Warning::new(
                "ExLlamaV3 compute buffer not validated",
                "estimated with the llama.cpp formula",
            ));
            Ok(p)
        }
    }
}

/// `--device` names for the GPUs a llama.cpp plan uses, when the machine has others
/// llama.cpp would otherwise also use. NVIDIA only: CUDA names devices `CUDA<i>`.
fn device_names(hw: &HwSnapshot, used: &[&Gpu]) -> Vec<String> {
    let nvidia = hw
        .gpus
        .iter()
        .filter(|g| g.vendor == Vendor::Nvidia)
        .count();
    if nvidia > 1 && used.iter().all(|g| g.vendor == Vendor::Nvidia) {
        used.iter().map(|g| format!("CUDA{}", g.index)).collect()
    } else {
        Vec::new()
    }
}

/// CUDA numbers GPUs fastest-first unless told otherwise; the index loadmaster reads (NVML,
/// PCI bus order) then names a different card when the GPUs differ.
fn device_order_warning(hw: &HwSnapshot) -> Option<Warning> {
    let nvidia: Vec<&Gpu> = hw
        .gpus
        .iter()
        .filter(|g| g.vendor == Vendor::Nvidia)
        .collect();
    (nvidia.len() > 1 && nvidia.iter().any(|g| g.name != nvidia[0].name)).then(|| {
        Warning::new(
            "mixed GPUs: run with CUDA_DEVICE_ORDER=PCI_BUS_ID",
            "so CUDA<i> in the command is the card loadmaster planned for (CUDA otherwise numbers them fastest first)",
        )
    })
}

/// Warnings about the model itself, whatever the hardware: unknown architecture, short file.
pub fn common_warnings(model: &ModelInfo) -> Vec<Warning> {
    let mut warnings = Vec::new();
    if !model.arch_known {
        warnings.push(Warning::new(
            format!("architecture `{}` unknown", model.arch),
            "not in loadmaster's table; assumed dense full attention",
        ));
    }
    if !model.complete {
        warnings.push(Warning::new(
            "incomplete download?",
            "the model file is shorter than its tensor table",
        ));
    }
    warnings
}

/// The llama.cpp-style search: every layer on the GPU with the best KV type, then (when
/// `allow_offload`) experts and layers to the CPU.
fn search_plan(
    model: &ModelInfo,
    hw: &HwSnapshot,
    gpu: &Gpu,
    req: &PlanRequest,
    allow_offload: bool,
) -> Result<Plan, Error> {
    if let Some(kv) = req.kv
        && !footprint::kv_type_valid(model, kv)
    {
        return Err(Error::KvTypeInvalid {
            kv: kv.flag(),
            model: model.path.display().to_string(),
        });
    }
    let s = Search {
        model,
        gpu,
        gpus: std::iter::once(gpu).chain(&req.extra_gpus).collect(),
        host_budget: host_budget(&hw.host),
        host_total: hw.host.total_bytes,
        headroom: headroom_for(gpu, req.headroom),
        n_ubatch: req.n_ubatch,
        mmproj_on_gpu: req.mmproj_offload,
        n_seq: match req.parallel {
            Parallel::Slots(n) => n,
            Parallel::Unset | Parallel::Auto => 1,
        },
    };
    let mut warnings = common_warnings(model);

    let kv_order: Vec<KvType> = match req.kv {
        Some(kv) => vec![kv],
        None => KvType::ALL
            .into_iter()
            .filter(|&kv| footprint::kv_type_valid(model, kv))
            .collect(),
    };

    let (ctx, ctx_reason) = match req.ctx {
        Some(ctx) => {
            if ctx > model.n_ctx_train {
                warnings.push(Warning::new(
                    format!(
                        "ctx {ctx} is above the training context ({})",
                        model.n_ctx_train
                    ),
                    "quality degrades without RoPE scaling",
                ));
            }
            (ctx, "requested with --ctx".to_owned())
        }
        None => default_ctx(&s, &kv_order),
    };

    let n_layer = model.n_layer;
    let mut st = State::default();

    // 0. A placement chosen by hand: evaluate it, with the best KV type that fits there.
    if let Some(pl) = req.placement {
        let pl = Placement {
            n_gpu_layers: pl.n_gpu_layers.min(n_layer + 1),
            n_cpu_moe: if model.is_moe() {
                pl.n_cpu_moe.min(n_layer)
            } else {
                0
            },
        };
        let kv = req.kv.unwrap_or_else(|| {
            kv_order
                .iter()
                .copied()
                .filter(|&kv| kv != KvType::Q4_0)
                .find(|&kv| s.eval(pl, ctx, kv).is_some_and(|c| s.fits(&c)))
                .unwrap_or(kv_order[0])
        });
        if let Some(c) = s.eval(pl, ctx, kv) {
            st.consider(
                &s,
                format!(
                    "set by hand: -ngl {} --n-cpu-moe {}, {} KV",
                    pl.n_gpu_layers,
                    pl.n_cpu_moe,
                    kv.flag()
                ),
                c,
            );
        }
    }

    // 1. Everything on the GPU, best KV type first. On unified memory a KV type that only
    //    just fits is passed over for a smaller one (not q4_0) that leaves the RAM margin.
    let safe_kv = kv_order.iter().copied().find(|&kv| {
        (kv != KvType::Q4_0 || req.kv.is_some())
            && s.eval(Placement::full(n_layer), ctx, kv)
                .is_some_and(|c| s.fits_safely(&c))
    });
    let mut tight_kv = Vec::new();
    for &kv in kv_order.iter().filter(|_| req.placement.is_none()) {
        let Some(c) = s.eval(Placement::full(n_layer), ctx, kv) else {
            continue;
        };
        let label = format!("all layers on GPU, {} KV", kv.flag());
        if safe_kv.is_some_and(|safe| safe != kv) && s.fits(&c) {
            st.trials
                .push(s.trial(label + " (under the RAM margin)", &c));
            tight_kv.push(kv.flag());
            continue;
        }
        if st.consider(&s, label, c) {
            break;
        }
    }

    // 2. Offload with q8_0 KV (or the forced type): routed experts first for MoE, since
    //    they dominate bytes but not latency, then whole layers.
    if st.chosen.is_none() && allow_offload && req.placement.is_none() {
        let kv = match req.kv {
            Some(kv) => kv,
            None if kv_order.contains(&KvType::Q8_0) => KvType::Q8_0,
            None => kv_order[0],
        };
        let full = Placement::full(n_layer);
        if model.is_moe() {
            let moe = (1..=n_layer).find_map(|k| {
                s.eval(
                    Placement {
                        n_cpu_moe: k,
                        ..full
                    },
                    ctx,
                    kv,
                )
                .filter(|c| s.fits(c))
            });
            let c = moe.or_else(|| {
                s.eval(
                    Placement {
                        n_cpu_moe: n_layer,
                        ..full
                    },
                    ctx,
                    kv,
                )
            });
            if let Some(c) = c {
                let k = c.placement.n_cpu_moe;
                st.consider(
                    &s,
                    format!(
                        "experts of first {k}/{n_layer} layers on CPU, {} KV",
                        kv.flag()
                    ),
                    c,
                );
            }
        }
        if st.chosen.is_none() {
            let n_cpu_moe = if model.is_moe() { n_layer } else { 0 };
            let at = |ngl| {
                s.eval(
                    Placement {
                        n_gpu_layers: ngl,
                        n_cpu_moe,
                    },
                    ctx,
                    kv,
                )
            };
            let c = (0..=n_layer)
                .rev()
                .find_map(|ngl| at(ngl).filter(|c| s.fits(c)))
                .or_else(|| at(0));
            if let Some(c) = c {
                let label = if c.placement.output_on_gpu(n_layer) {
                    format!(
                        "{}/{n_layer} layers + output head on GPU, {} KV",
                        c.placement.gpu_layer_count(n_layer),
                        kv.flag()
                    )
                } else {
                    format!("everything on CPU, {} KV", kv.flag())
                };
                st.consider(&s, label, c);
            }
        }
    }

    let State {
        mut trials,
        chosen,
        closest,
    } = st;
    let Some(mut c) = chosen else {
        let closest = closest.expect("at least one configuration is evaluated");
        return Err(no_fit(&s, model, ctx, closest, trials));
    };
    let slots = slots(&s, req.parallel, &mut c, &mut trials);
    if slots.as_ref().is_some_and(|x| x.n > 1) {
        warnings.push(Warning::new(
            "parallel slots: not validated yet",
            "the KV cache is counted once per slot and the compute buffer for all slots together; no measurement backs this yet (ADR 0027)",
        ));
    }

    let mut kv_reason = match req.placement {
        Some(_) if req.kv.is_none() => format!(
            "placement set by hand; {} is the best KV type that fits there",
            c.cfg.kv.flag()
        ),
        _ => kv_reason(req.kv, &c, n_layer, &kv_order),
    };
    if !tight_kv.is_empty() {
        kv_reason = format!(
            "{} fits but would leave under {UNIFIED_RAM_MARGIN_PCT}% of available RAM unused; {} leaves that margin",
            tight_kv.join(" and "),
            c.cfg.kv.flag()
        );
    }
    if c.cfg.kv == KvType::Q4_0 && req.kv.is_none() {
        warnings.push(Warning::new(
            "q4_0 KV cache lowers quality",
            "measurably; consider a smaller --ctx or a smaller quant",
        ));
    }
    if req.runtime == Runtime::LlamaCpp
        && let Some(w) = device_order_warning(hw)
    {
        warnings.push(w);
    }
    if !c.fp.per_device.is_empty() {
        warnings.push(Warning::new(
            "split across GPUs: not validated yet",
            "per-GPU compute buffers are assumed full size; llama.cpp may also enable pipeline parallelism",
        ));
    }
    let host_need = s.host_need(&c);
    let split_gpus: Vec<Gpu> = if c.fp.per_device.is_empty() {
        Vec::new()
    } else {
        s.gpus.iter().map(|g| (*g).clone()).collect()
    };
    if !s.fits_safely(&c) {
        let spare = s.host_budget.saturating_sub(host_need);
        let fix = match s.max_ctx_where(ctx.saturating_sub(1), Search::full_fits_safely) {
            Some(safe) => format!("--ctx {safe} keeps the {UNIFIED_RAM_MARGIN_PCT}% margin"),
            None => "close other apps or use a smaller quant".into(),
        };
        warnings.push(Warning {
            kind: WarningKind::TightRam,
            short: format!("tight on RAM: {fix}"),
            detail: format!(
                "leaves {} of {} available RAM unused, under the {UNIFIED_RAM_MARGIN_PCT}% safety margin; free RAM falls as apps open, and running out with Metal memory wired can freeze or restart the machine",
                gib(spare),
                gib(s.host_budget)
            ),
        });
    }
    let speed = match req.runtime {
        Runtime::LlamaCpp if !model.is_embedding() && !c.fp.per_device.is_empty() => {
            let split: Vec<u32> = c.fp.per_device.iter().map(|d| d.layers).collect();
            speed::estimate_split(model, c.placement, &c.cfg, &split_gpus, &split)
        }
        Runtime::LlamaCpp if !model.is_embedding() => {
            speed::estimate(model, c.placement, &c.cfg, gpu)
        }
        _ => None,
    };
    let speed = if req.runtime == Runtime::LlamaCpp && !model.is_embedding() {
        let full = c.placement.is_full(n_layer);
        speed::with_measurements(speed, model, gpu, req, ctx, full)
    } else {
        speed
    };
    let mut plan = Plan {
        model: summary(model),
        gpu: gpu.clone(),
        runtime: req.runtime,
        ctx,
        ctx_reason,
        placement: c.placement,
        kv: c.cfg.kv,
        kv_reason,
        flash_attn: c.cfg.flash_attn,
        n_ubatch: c.cfg.n_ubatch,
        footprint: c.fp,
        budget: gpu.usable_bytes,
        host_budget: s.host_budget,
        host_need,
        host_basis: hw.host.available_basis.clone(),
        trials,
        warnings,
        argv: Vec::new(),
        config_file: None,
        alternatives: Vec::new(),
        mmproj_on_cpu: model.mmproj.is_some() && !req.mmproj_offload,
        devices: device_names(hw, &s.gpus),
        gpus: split_gpus,
        speed_source: speed.as_ref().map(speed::Speed::source).unwrap_or_default(),
        speed,
        slots,
    };
    match req.runtime {
        Runtime::Exl3 => {
            plan.config_file = Some(emit::exl3::config(&plan));
            plan.argv = emit::exl3::argv();
        }
        _ => plan.argv = emit::llama_cpp::argv(&plan),
    }
    Ok(plan)
}

/// The slots of the chosen configuration, when the request asked for them. For
/// [`Parallel::Auto`] this grows `c` to the most slots that still fit (and, on unified
/// memory, leave the RAM margin) with the same context, placement and KV type.
fn slots(
    s: &Search<'_>,
    parallel: Parallel,
    c: &mut Candidate,
    trials: &mut Vec<Trial>,
) -> Option<Slots> {
    let ctx = c.cfg.ctx;
    let (placement, kv) = (c.placement, c.cfg.kv);
    let at = |n| s.eval_slots(placement, ctx, kv, n);
    let reason = match parallel {
        Parallel::Unset => return None,
        Parallel::Slots(_) => "requested with --parallel".to_owned(),
        Parallel::Auto if !s.model.has_kv_cache() => {
            "an encoder keeps no KV cache; one slot".to_owned()
        }
        Parallel::Auto => {
            let mut stopped = None;
            for n in 2..=MAX_AUTO_SLOTS {
                let Some(next) = at(n) else { break };
                let fits = s.fits_safely(&next);
                trials.push(Trial {
                    fits,
                    ..s.trial(
                        format!("{n} slots x ctx {ctx}, {} KV", next.cfg.kv.flag()),
                        &next,
                    )
                });
                if !fits {
                    stopped = Some(n);
                    break;
                }
                *c = next;
            }
            match stopped {
                Some(n) => format!(
                    "the most that fit with ctx {ctx} each; {n} would not{}",
                    if s.ram_margin() > 0 {
                        " leave the RAM margin"
                    } else {
                        ""
                    }
                ),
                None => format!("the --parallel auto limit of {MAX_AUTO_SLOTS}; more would fit"),
            }
        }
    };
    let n = c.cfg.n_seq;
    let one = at(1)?;
    let held = |fp: &Footprint| -> u64 {
        fp.gpu
            .iter()
            .chain(&fp.host)
            .filter(|t| matches!(t.key, "kv" | "recurrent" | "kv_cpu" | "recurrent_cpu"))
            .map(|t| t.bytes)
            .sum()
    };
    let total = |fp: &Footprint| fp.gpu_bytes + fp.host_bytes;
    Some(Slots {
        n,
        reason,
        total_ctx: u64::from(ctx) * u64::from(n),
        per_slot_bytes: held(&one.fp),
        all_slots_bytes: held(&c.fp),
        extra_bytes: total(&c.fp).saturating_sub(total(&one.fp)),
    })
}

#[derive(Default)]
struct State {
    trials: Vec<Trial>,
    chosen: Option<Candidate>,
    closest: Option<Candidate>,
}

impl State {
    /// Record a trial; keep it as the choice if it fits, else as the closest miss.
    fn consider(&mut self, s: &Search<'_>, label: String, c: Candidate) -> bool {
        let t = s.trial(label, &c);
        let fits = t.fits;
        self.trials.push(t);
        if fits {
            self.chosen = Some(c);
        } else if self
            .closest
            .as_ref()
            .is_none_or(|b| overshoot(s, &c) < overshoot(s, b))
        {
            self.closest = Some(c);
        }
        fits
    }
}

fn overshoot(s: &Search<'_>, c: &Candidate) -> u64 {
    s.gpu_over(c) + s.host_need(c).saturating_sub(s.host_budget)
}

fn default_ctx(s: &Search<'_>, kv_order: &[KvType]) -> (u32, String) {
    let train = s.model.n_ctx_train.max(1);
    let mut candidates = vec![train];
    let mut p = (train - 1).checked_ilog2().map_or(1, |e| 1u32 << e);
    while p >= MIN_DEFAULT_CTX {
        candidates.push(p);
        p /= 2;
    }
    let first_two: Vec<KvType> = kv_order
        .iter()
        .copied()
        .filter(|kv| *kv != KvType::Q4_0)
        .collect();
    let first = |ok: &dyn Fn(u32, KvType) -> bool| {
        candidates.iter().find_map(|&ctx| {
            first_two
                .iter()
                .find(|&&kv| ok(ctx, kv))
                .map(|&kv| (ctx, kv))
        })
    };
    // Prefer a context that leaves the RAM margin; failing that, one that fits at all
    // (and gets the tight-on-RAM warning).
    let safe = first(&|ctx, kv| s.full_fits_safely(ctx, kv));
    let any = first(&|ctx, kv| s.full_fits(ctx, kv));
    if let Some((ctx, kv)) = safe.or(any) {
        let mut reason = if ctx == train {
            format!(
                "not given; the training context {train} fits on GPU with {} KV",
                kv.flag()
            )
        } else {
            format!(
                "not given; largest power of two below the training context {train} that fits on GPU with {} KV",
                kv.flag()
            )
        };
        if let (Some((safe_ctx, _)), Some((any_ctx, _))) = (safe, any)
            && any_ctx > safe_ctx
        {
            reason += &format!(
                " and leaves {UNIFIED_RAM_MARGIN_PCT}% of available RAM unused ({any_ctx} fits, without that margin)"
            );
        }
        return (ctx, reason);
    }
    let ctx = train.min(MIN_DEFAULT_CTX);
    (
        ctx,
        format!(
            "not given; nothing from {train} down to {MIN_DEFAULT_CTX} fits fully on GPU, so {ctx} with offload"
        ),
    )
}

fn kv_reason(forced: Option<KvType>, c: &Candidate, n_layer: u32, kv_order: &[KvType]) -> String {
    if forced.is_some() {
        return "requested with --kv".into();
    }
    let kv = c.cfg.kv;
    if !c.placement.is_full(n_layer) {
        return format!(
            "nothing fits with every layer on GPU; offloading keeps {} because quantising the cache further costs quality, offloading only speed",
            kv.flag()
        );
    }
    let rejected: Vec<&str> = kv_order
        .iter()
        .take_while(|&&k| k != kv)
        .map(|k| k.flag())
        .collect();
    if rejected.is_empty() {
        format!("{} fits with every layer on GPU", kv.flag())
    } else {
        format!(
            "{} does not fit with every layer on GPU; {} does",
            rejected.join(" or "),
            kv.flag()
        )
    }
}

fn no_fit(
    s: &Search<'_>,
    model: &ModelInfo,
    ctx: u32,
    closest: Candidate,
    trials: Vec<Trial>,
) -> Error {
    let gpu_over = s.gpu_over(&closest);
    let host_over = s.host_need(&closest).saturating_sub(s.host_budget);
    let (limit, short_by) = if gpu_over >= host_over {
        ("gpu", gpu_over)
    } else {
        ("host", host_over)
    };
    let mut fixes = Vec::new();
    if let Some(max) = s.max_full_ctx(ctx.saturating_sub(1)) {
        fixes.push(Fix {
            summary: format!("use --ctx {max} (largest context that fits fully on GPU)"),
        });
    }
    if s.mmproj_on_gpu
        && limit == "gpu"
        && let Some(m) = &model.mmproj
        && m.weight_bytes + m.compute_bytes() >= short_by
    {
        fixes.push(Fix {
            summary: format!(
                "keep the projector on the CPU with --no-mmproj-offload (frees {})",
                gib(m.weight_bytes + m.compute_bytes())
            ),
        });
    }
    let held = if limit == "gpu" {
        s.gpu.in_use_bytes()
    } else {
        s.host_total.saturating_sub(s.host_budget)
    };
    if held >= short_by {
        fixes.push(Fix {
            summary: format!(
                "free {} of {} memory held by other processes ({} in use)",
                gib(short_by),
                if limit == "gpu" { "GPU" } else { "host" },
                gib(held)
            ),
        });
    }
    fixes.push(Fix {
        summary: format!(
            "use a quant at least {} smaller than {} ({})",
            gib(short_by),
            model.quant,
            gib(model.weight_bytes)
        ),
    });
    fixes.truncate(2);
    Error::CannotFit(Box::new(NoFit {
        model: summary(model),
        gpu: s.gpu.clone(),
        gpus: if s.gpus.len() > 1 {
            s.gpus.iter().map(|g| (*g).clone()).collect()
        } else {
            Vec::new()
        },
        ctx,
        limit,
        short_by,
        closest: closest.fp,
        trials,
        fixes,
    }))
}
