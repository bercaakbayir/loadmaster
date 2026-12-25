//! Footprint arithmetic (spec §7, with the llama.cpp placement rules in ADR 0004).
//!
//! Every function here is pure over `ModelInfo` and a [`Config`]; every term carries the
//! inputs it was computed from so `--explain` can print it.

use loadmaster_hw::MIB;
use loadmaster_model::gguf::GgmlType;
use loadmaster_model::{Layer, ModelInfo};
use serde::Serialize;

/// llama.cpp pads the KV cache size to a multiple of this.
pub const KV_PAD: u32 = 256;
/// Fixed parts of the llama.cpp compute buffer (ADR 0005).
pub const COMPUTE_BASE: u64 = 16 * MIB;
pub const COMPUTE_BASE_NO_FA: u64 = 32 * MIB;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum KvType {
    /// 16-bit (f16 on llama.cpp, the model dtype on vLLM, FP16 on exl3).
    F16,
    Q8_0,
    Q4_0,
    /// vLLM `--kv-cache-dtype fp8`: one byte per element.
    Fp8,
}

impl KvType {
    /// The llama.cpp cache types, in preference order.
    pub const ALL: [KvType; 3] = [KvType::F16, KvType::Q8_0, KvType::Q4_0];

    /// Bytes for a row of `n` elements, or `None` when `n` is not a whole number of blocks.
    pub fn row_bytes(self, n: u64) -> Option<u64> {
        match self {
            KvType::F16 => GgmlType::F16.row_bytes(n),
            KvType::Q8_0 => GgmlType::Q8_0.row_bytes(n),
            KvType::Q4_0 => GgmlType::Q4_0.row_bytes(n),
            KvType::Fp8 => Some(n),
        }
    }

    /// The llama.cpp `-ctk`/`-ctv` value (and the name used in explanations).
    pub fn flag(self) -> &'static str {
        match self {
            KvType::F16 => "f16",
            KvType::Q8_0 => "q8_0",
            KvType::Q4_0 => "q4_0",
            KvType::Fp8 => "fp8",
        }
    }

    pub fn is_quantized(self) -> bool {
        self != KvType::F16
    }
}

/// Where the weights go, in llama.cpp terms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Placement {
    /// The `-ngl` value. `n_layer + 1` or more offloads every layer and the output head.
    pub n_gpu_layers: u32,
    /// `--n-cpu-moe`: routed experts of the first `k` layers stay on the CPU.
    pub n_cpu_moe: u32,
}

impl Placement {
    pub fn full(n_layer: u32) -> Self {
        Placement {
            n_gpu_layers: n_layer + 1,
            n_cpu_moe: 0,
        }
    }

    /// llama.cpp counts the output head as one of the `-ngl` layers and offloads it first,
    /// then the *last* `ngl - 1` repeating layers (observed: ADR 0004).
    pub fn layer_on_gpu(&self, il: u32, n_layer: u32) -> bool {
        il >= (n_layer + 1).saturating_sub(self.n_gpu_layers)
    }

    pub fn output_on_gpu(&self, _n_layer: u32) -> bool {
        self.n_gpu_layers >= 1
    }

    pub fn gpu_layer_count(&self, n_layer: u32) -> u32 {
        self.n_gpu_layers.saturating_sub(1).min(n_layer)
    }

    pub fn is_full(&self, n_layer: u32) -> bool {
        self.gpu_layer_count(n_layer) == n_layer && self.n_cpu_moe == 0
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Headroom {
    pub bytes: u64,
    pub basis: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Config {
    /// The context of one sequence (one llama-server slot).
    pub ctx: u32,
    /// Sequences decoded in parallel: llama-server's slot count (ADR 0027).
    pub n_seq: u32,
    pub n_ubatch: u32,
    pub kv: KvType,
    pub flash_attn: bool,
    pub headroom: Headroom,
    /// The projector's weights and encoders on the GPU (llama.cpp's default;
    /// `--no-mmproj-offload` keeps them on the CPU).
    pub mmproj_on_gpu: bool,
    /// Usable bytes of each GPU when splitting layers across several (llama.cpp
    /// `--split-mode layer`); empty or one entry for a single GPU.
    pub devices: Vec<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Term {
    /// Stable identifier: `weights`, `kv`, `compute`, `mmproj`, `headroom`.
    pub key: &'static str,
    pub bytes: u64,
    /// How the number was computed, with its inputs.
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Footprint {
    /// Device-side terms, summed over GPUs; they sum to `gpu_bytes`.
    pub gpu: Vec<Term>,
    pub gpu_bytes: u64,
    /// Host-side terms (weights and KV left on the CPU); they sum to `host_bytes`.
    pub host: Vec<Term>,
    pub host_bytes: u64,
    /// Per GPU, when the layers are split across several (in device order).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub per_device: Vec<DeviceSide>,
}

/// One GPU's share of a split plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DeviceSide {
    /// Layer slots on this GPU, the output head counting as one on the last
    /// (llama.cpp's `--tensor-split` value for it).
    pub layers: u32,
    pub bytes: u64,
}

impl Footprint {
    pub fn term(&self, key: &str) -> Option<&Term> {
        self.gpu.iter().find(|t| t.key == key)
    }
}

/// KV cells a layer allocates for one sequence. Sliding-window layers hold the window plus
/// one ubatch (llama.cpp `size_swa`), never more than the full context. Each parallel
/// sequence has its own cells: see [`Config::n_seq`] and [`kv_cells_all`].
pub fn kv_cells(cfg: &Config, layer: &Layer, window: Option<u32>) -> u64 {
    let full = u64::from(cfg.ctx.next_multiple_of(KV_PAD));
    match (layer.swa, window) {
        (true, Some(w)) => {
            let swa = (u64::from(w) + u64::from(cfg.n_ubatch)).next_multiple_of(u64::from(KV_PAD));
            swa.min(full)
        }
        _ => full,
    }
}

/// KV cells a layer allocates for every parallel sequence (ADR 0027). llama.cpp keeps one
/// stream of cells per sequence when the cache is not unified: the K and V tensors are
/// `kv_size x n_stream` rows, with `n_stream = n_seq_max` (`llama_kv_cache` constructor,
/// src/llama-kv-cache.cpp at 20ec61bb), and each stream holds `n_ctx_seq = pad256(n_ctx /
/// n_seq_max)` cells (`llama_context` constructor, src/llama-context.cpp at 20ec61bb).
pub fn kv_cells_all(cfg: &Config, layer: &Layer, window: Option<u32>) -> u64 {
    kv_cells(cfg, layer, window) * u64::from(cfg.n_seq.max(1))
}

/// The cells the compute buffer's masks and K/V views span: the padded context of every
/// parallel sequence. For one sequence this is the padded context. For more it is an upper
/// bound that no measurement backs yet (ADR 0027).
fn compute_ctx(cfg: &Config) -> u64 {
    u64::from(cfg.ctx.next_multiple_of(KV_PAD)) * u64::from(cfg.n_seq.max(1))
}

/// Appended to a compute buffer's detail when it covers more than one slot.
fn slots_note(cfg: &Config) -> String {
    match cfg.n_seq {
        0 | 1 => String::new(),
        n => format!("; ctx is all {n} slots"),
    }
}

/// Bytes per KV cell that one layer allocates, or `None` when the row width is not a whole
/// number of blocks for a quantised cache type. A layer that shares the cache of another
/// allocates nothing (`llama_kv_cache` constructor skips layers without `has_kv`,
/// src/llama-kv-cache.cpp at 38eff130).
pub fn kv_bytes_per_cell(kv: KvType, layer: &Layer) -> Option<u64> {
    let read = kv_read_per_cell(kv, layer)?;
    Some(if layer.kv_shared { 0 } else { read })
}

/// Bytes per KV cell that one layer reads, from its own cache or from a shared one.
pub fn kv_read_per_cell(kv: KvType, layer: &Layer) -> Option<u64> {
    Some(kv.row_bytes(layer.k_dim.into())? + kv.row_bytes(layer.v_dim.into())?)
}

/// Recurrent state of one layer for all sequences: llama.cpp allocates one f32 row of conv
/// and one of recurrent state per sequence (`mem_size = max(1, n_seq_max)`, `n_rs_seq` 0;
/// llama-memory-recurrent.cpp at 6c01da6). Fixed: it does not grow with context.
pub fn recurrent_bytes(cfg: &Config, layer: &Layer) -> u64 {
    layer.recurrent_bytes * u64::from(cfg.n_seq.max(1))
}

/// Whether every layer's KV rows are valid for `kv`.
pub fn kv_type_valid(model: &ModelInfo, kv: KvType) -> bool {
    model
        .layers
        .iter()
        .all(|l| kv_bytes_per_cell(kv, l).is_some())
}

/// llama.cpp GPU compute buffer: the peak of live intermediate tensors for one ubatch.
///
/// Fitted to buffer sizes llama.cpp reported (`validation/observed.toml`, ADR 0005), rounded
/// up so every observation is covered:
/// - flash attention: `16 MiB + mask + max(FFN, attention)`, where
///   mask = `2 B x n_ubatch x ctx`, FFN = `16 B x n_ubatch x ffn_width`, and
///   attention = `12 B x n_ubatch x (n_embd + q + k + v) + 2 B x ctx x (k + v)`;
/// - without: `32 MiB + n_ubatch x ctx x (4 B x n_head + 4 B)` (f32 scores and mask).
pub fn compute_buffer(model: &ModelInfo, cfg: &Config) -> Term {
    let ub = u64::from(cfg.n_ubatch);
    let ctx = compute_ctx(cfg);
    let slots = slots_note(cfg);
    let (k, v) = kv_width(model);
    let q = u64::from(model.n_head) * u64::from(model.head_dim);
    let embd = u64::from(model.n_embd);
    if cfg.flash_attn {
        let mask = 2 * ub * ctx;
        let ffn = 16 * ub * u64::from(model.ffn_width());
        let attn = 12 * ub * (embd + q + k + v) + 2 * ctx * (k + v);
        let (peak, which) = if ffn >= attn {
            (
                ffn,
                format!("FFN 16 B x n_ubatch {ub} x ffn {}", model.ffn_width()),
            )
        } else {
            (
                attn,
                format!(
                    "attention 12 B x n_ubatch {ub} x (n_embd {embd} + q {q} + k {k} + v {v}) + 2 B x ctx {ctx} x (k + v)"
                ),
            )
        };
        Term {
            key: "compute",
            bytes: COMPUTE_BASE + mask + peak,
            detail: format!(
                "16 MiB + mask 2 B x n_ubatch {ub} x ctx {ctx} + peak of {which}; flash attention{slots}"
            ),
        }
    } else {
        let scores = ub * ctx * (4 * u64::from(model.n_head) + 4);
        Term {
            key: "compute",
            bytes: COMPUTE_BASE_NO_FA + scores,
            detail: format!(
                "32 MiB + f32 scores and mask n_ubatch {ub} x ctx {ctx} x (4 B x n_head {} + 4 B){slots}",
                model.n_head
            ),
        }
    }
}

/// Host compute buffer. With every layer on the GPU llama.cpp keeps only the input side on
/// the CPU (observed exactly `2 B x n_ubatch x ctx + 16 B x n_ubatch x n_embd`); with layers
/// on the CPU the CPU runs a full graph, bounded by the GPU formula.
pub fn host_compute_buffer(model: &ModelInfo, cfg: &Config, all_layers_on_gpu: bool) -> Term {
    if all_layers_on_gpu {
        let ub = u64::from(cfg.n_ubatch);
        let ctx = compute_ctx(cfg);
        Term {
            key: "compute_cpu",
            bytes: 2 * ub * ctx + 16 * ub * u64::from(model.n_embd),
            detail: format!(
                "mask 2 B x n_ubatch {ub} x ctx {ctx} + 16 B x n_ubatch x n_embd {}{}",
                model.n_embd,
                slots_note(cfg)
            ),
        }
    } else {
        let t = compute_buffer(model, cfg);
        Term {
            key: "compute_cpu",
            bytes: t.bytes,
            detail: "layers run on the CPU: same bound as the GPU compute buffer".into(),
        }
    }
}

/// Largest per-layer K and V widths.
fn kv_width(model: &ModelInfo) -> (u64, u64) {
    model.layers.iter().fold((0, 0), |(k, v), l| {
        (k.max(u64::from(l.k_dim)), v.max(u64::from(l.v_dim)))
    })
}

pub fn mmproj(model: &ModelInfo) -> Option<Term> {
    let m = model.mmproj.as_ref()?;
    // llama.cpp encodes one image or audio chunk at a time: the larger output buffer.
    let inputs: Vec<String> = [("one image", &m.vision), ("one 30 s clip", &m.audio)]
        .into_iter()
        .filter_map(|(what, e)| {
            e.as_ref()
                .map(|e| format!("{what}: {} tokens ({})", e.n_tokens, e.tokens_basis))
        })
        .collect();
    let tokens = m.encoders().map(|e| e.n_tokens).max().unwrap_or(0);
    let embeddings = u64::from(tokens) * u64::from(model.n_embd) * 2;
    Some(Term {
        key: "mmproj",
        bytes: m.weight_bytes + embeddings,
        detail: format!(
            "{} weights + {} x n_embd {} x 2 B",
            gib(m.weight_bytes),
            inputs.join(" or "),
            model.n_embd
        ),
    })
}

/// The encoders' compute buffers (upper-bound estimates; ADR 0011, ADR 0015). Each encoder
/// of a projector file reserves its own at warmup.
pub fn encoder_compute(model: &ModelInfo) -> Vec<Term> {
    let Some(m) = model.mmproj.as_ref() else {
        return Vec::new();
    };
    [("vision_compute", &m.vision), ("audio_compute", &m.audio)]
        .into_iter()
        .filter_map(|(key, e)| {
            e.as_ref().filter(|e| e.compute_bytes > 0).map(|e| Term {
                key,
                bytes: e.compute_bytes,
                detail: e.compute_basis.clone(),
            })
        })
        .collect()
}

/// The projector's weights and its encoders' compute buffers.
fn projector_terms(model: &ModelInfo) -> Vec<Term> {
    mmproj(model)
        .into_iter()
        .chain(encoder_compute(model))
        .collect()
}

/// The full footprint of `model` under `placement` and `cfg`. `None` when `cfg.kv` is not
/// valid for this model's KV row widths.
pub fn footprint(model: &ModelInfo, placement: Placement, cfg: &Config) -> Option<Footprint> {
    let n_layer = model.n_layer;
    let mut w_gpu = 0u64;
    let mut w_cpu = model.embd_bytes + model.lookup_bytes;
    let mut experts_cpu = 0u64;
    let mut kv_gpu = 0u64;
    let mut kv_cpu = 0u64;
    let (mut rs_gpu, mut rs_cpu) = (0u64, 0u64);
    let mut gpu_layers = 0u32;
    for (il, layer) in (0u32..).zip(&model.layers) {
        let kv = if model.has_kv_cache() {
            kv_bytes_per_cell(cfg.kv, layer)? * kv_cells_all(cfg, layer, model.swa_window)
        } else {
            0
        };
        let rs = recurrent_bytes(cfg, layer);
        if placement.layer_on_gpu(il, n_layer) {
            gpu_layers += 1;
            kv_gpu += kv;
            rs_gpu += rs;
            if il < placement.n_cpu_moe {
                w_gpu += layer.bytes - layer.expert_bytes;
                experts_cpu += layer.expert_bytes;
            } else {
                w_gpu += layer.bytes;
            }
        } else {
            kv_cpu += kv;
            rs_cpu += rs;
            w_cpu += layer.bytes;
        }
    }
    let output_gpu = placement.output_on_gpu(n_layer);
    if output_gpu {
        w_gpu += model.output_bytes;
    } else {
        w_cpu += model.output_bytes;
    }
    // Small non-layer tensors (rope_freqs etc.) follow the layers.
    if gpu_layers > 0 {
        w_gpu += model.other_bytes;
    } else {
        w_cpu += model.other_bytes;
    }
    w_cpu += experts_cpu;

    let mut weights_detail = if gpu_layers == 0 && !output_gpu {
        "nothing on GPU".to_owned()
    } else {
        format!("{gpu_layers}/{n_layer} layers")
    };
    if experts_cpu > 0 {
        weights_detail += &format!(
            " (experts of first {} layers on CPU, {})",
            placement.n_cpu_moe.min(n_layer),
            gib(experts_cpu)
        );
    }
    if output_gpu {
        weights_detail += &format!(
            " + output head {}{}",
            gib(model.output_bytes),
            if model.output_tied {
                " (tied: second copy of token embeddings)"
            } else {
                ""
            }
        );
    } else if gpu_layers > 0 {
        weights_detail += "; output head on CPU";
    }
    weights_detail += &format!("; token embeddings {}", gib(model.embd_bytes));
    if model.lookup_bytes > 0 {
        weights_detail += &format!(" and per-layer embeddings {}", gib(model.lookup_bytes));
    }
    weights_detail += " stay on CPU";

    let mut gpu = vec![
        Term {
            key: "weights",
            bytes: w_gpu,
            detail: weights_detail,
        },
        Term {
            key: "kv",
            bytes: kv_gpu,
            detail: kv_detail(model, cfg, gpu_layers),
        },
    ];
    // Hybrid models only, so other plans keep the same terms.
    if model.n_recurrent_layers() > 0 {
        gpu.push(Term {
            key: "recurrent",
            bytes: rs_gpu,
            detail: recurrent_detail(model, cfg, gpu_layers),
        });
    }
    gpu.push(if gpu_layers > 0 {
        compute_buffer(model, cfg)
    } else {
        Term {
            key: "compute",
            bytes: 0,
            detail: "no layers on GPU".into(),
        }
    });
    // Several GPUs: layers fill them in order (llama.cpp assigns contiguous layers by the
    // cumulative `--tensor-split`; the output head is a slot on the last GPU). Each GPU
    // gets its own compute buffer and headroom; the projector goes on the first.
    let n_dev = cfg.devices.len();
    let mut per_device = Vec::new();
    if n_dev > 1 {
        let compute = gpu
            .iter()
            .find(|t| t.key == "compute")
            .map_or(0, |t| t.bytes);
        let vision_bytes: u64 = if cfg.mmproj_on_gpu {
            projector_terms(model).iter().map(|t| t.bytes).sum()
        } else {
            0
        };
        let other = if gpu_layers > 0 { model.other_bytes } else { 0 };
        let fixed =
            |d: usize| cfg.headroom.bytes + compute + if d == 0 { vision_bytes + other } else { 0 };
        let costs: Vec<u64> = (0u32..)
            .zip(&model.layers)
            .filter(|(il, _)| placement.layer_on_gpu(*il, n_layer))
            .map(|(il, layer)| {
                let w = if il < placement.n_cpu_moe {
                    layer.bytes - layer.expert_bytes
                } else {
                    layer.bytes
                };
                let kv = if model.has_kv_cache() {
                    kv_bytes_per_cell(cfg.kv, layer).unwrap_or(0)
                        * kv_cells(cfg, layer, model.swa_window)
                } else {
                    0
                };
                w + kv + recurrent_bytes(cfg, layer)
            })
            .collect();
        let out = if output_gpu { model.output_bytes } else { 0 };
        let mut layers = vec![0u32; n_dev];
        let mut bytes: Vec<u64> = (0..n_dev).map(fixed).collect();
        let mut d = 0;
        for c in costs {
            // Move on when this GPU is full; the last one keeps room for the output head.
            let cap =
                |d: usize| cfg.devices[d].saturating_sub(if d + 1 == n_dev { out } else { 0 });
            while d + 1 < n_dev && bytes[d] + c > cap(d) {
                d += 1;
            }
            bytes[d] += c;
            layers[d] += 1;
        }
        if output_gpu {
            bytes[n_dev - 1] += out;
            layers[n_dev - 1] += 1;
        }
        per_device = layers
            .into_iter()
            .zip(bytes)
            .map(|(layers, bytes)| DeviceSide { layers, bytes })
            .collect();
        for t in gpu.iter_mut().filter(|t| t.key == "compute") {
            t.bytes *= n_dev as u64;
            t.detail = format!(
                "{} on each of {n_dev} GPUs (unvalidated for splits)",
                t.detail
            );
        }
    }
    let vision = projector_terms(model);
    let (vision_gpu, vision_cpu) = if cfg.mmproj_on_gpu {
        (vision, Vec::new())
    } else {
        (Vec::new(), vision)
    };
    gpu.extend(vision_gpu);
    gpu.push(Term {
        key: "headroom",
        bytes: cfg.headroom.bytes * n_dev.max(1) as u64,
        detail: if n_dev > 1 {
            format!("{} on each of {n_dev} GPUs", cfg.headroom.basis)
        } else {
            cfg.headroom.basis.clone()
        },
    });
    let gpu_bytes = gpu.iter().map(|t| t.bytes).sum();

    let mut host = vec![Term {
        key: "weights_cpu",
        bytes: w_cpu,
        detail: format!(
            "token embeddings{}{}{}{}",
            if model.lookup_bytes > 0 {
                " + per-layer embeddings"
            } else {
                ""
            },
            if gpu_layers < n_layer {
                format!(" + {} layers", n_layer - gpu_layers)
            } else {
                String::new()
            },
            if experts_cpu > 0 {
                " + routed experts"
            } else {
                ""
            },
            if output_gpu { "" } else { " + output head" },
        ),
    }];
    if kv_cpu > 0 {
        host.push(Term {
            key: "kv_cpu",
            bytes: kv_cpu,
            detail: format!("KV of {} CPU layers", n_layer - gpu_layers),
        });
    }
    if rs_cpu > 0 {
        host.push(Term {
            key: "recurrent_cpu",
            bytes: rs_cpu,
            detail: format!(
                "recurrent state of {} CPU layers",
                model.layers[..(n_layer - gpu_layers) as usize]
                    .iter()
                    .filter(|l| l.is_recurrent())
                    .count()
            ),
        });
    }
    host.push(host_compute_buffer(
        model,
        cfg,
        gpu_layers == n_layer && experts_cpu == 0,
    ));
    for t in vision_cpu {
        host.push(Term {
            key: match t.key {
                "mmproj" => "mmproj_cpu",
                "audio_compute" => "audio_compute_cpu",
                _ => "vision_compute_cpu",
            },
            detail: format!("{} (on CPU: --no-mmproj-offload)", t.detail),
            ..t
        });
    }
    let host_bytes = host.iter().map(|t| t.bytes).sum();
    Some(Footprint {
        gpu,
        gpu_bytes,
        host,
        host_bytes,
        per_device,
    })
}

fn kv_detail(model: &ModelInfo, cfg: &Config, gpu_layers: u32) -> String {
    if !model.has_kv_cache() {
        return format!(
            "none: `{}` is an encoder, llama.cpp allocates no KV cache",
            model.arch
        );
    }
    let ty = cfg.kv.flag();
    let on_gpu = &model.layers[(model.n_layer - gpu_layers) as usize..];
    // Recurrent layers keep no KV cache: count the attention layers "8 of 32".
    let shared = on_gpu.iter().filter(|l| l.kv_shared).count();
    let gpu: Vec<&Layer> = on_gpu
        .iter()
        .filter(|l| !l.is_recurrent() && !l.kv_shared)
        .collect();
    let shared_note = match shared {
        0 => String::new(),
        n => format!("; {n} more layers share these caches"),
    };
    let of = if gpu.len() < on_gpu.len() {
        format!(" of {}", on_gpu.len())
    } else {
        String::new()
    };
    let Some(&sample) = gpu.first() else {
        if shared > 0 {
            return format!("{ty}, {shared} layers on GPU share the caches of CPU layers");
        }
        return format!("{ty}, no layers on GPU");
    };
    let width = |l: &Layer| format!("(K {} + V {})", l.k_dim, l.v_dim);
    let elem = match cfg.kv {
        KvType::F16 => "2 B".to_owned(),
        KvType::Q8_0 => "34/32 B".to_owned(),
        KvType::Q4_0 => "18/32 B".to_owned(),
        KvType::Fp8 => "1 B".to_owned(),
    };
    let swa = gpu.iter().filter(|l| l.swa).count();
    // Each slot has its own cells (ADR 0027).
    let slots = match cfg.n_seq {
        0 | 1 => String::new(),
        n => format!(" x {n} slots"),
    };
    if swa > 0 {
        let swa_layer = gpu.iter().copied().find(|l| l.swa).unwrap_or(sample);
        let global_layer = gpu.iter().copied().find(|l| !l.swa).unwrap_or(sample);
        format!(
            "{ty}: {} global layers x {} cells x {} + {swa} sliding-window layers x {} cells (window {}) x {}, x {elem}{slots}{shared_note}",
            gpu.len() - swa,
            kv_cells(cfg, global_layer, model.swa_window),
            width(global_layer),
            kv_cells(cfg, swa_layer, model.swa_window),
            model.swa_window.unwrap_or(0),
            width(swa_layer),
        )
    } else {
        format!(
            "{ty}: {}{of} layers x {} cells x {}{} x {elem}{slots}{shared_note}",
            gpu.len(),
            kv_cells(cfg, sample, model.swa_window),
            width(sample),
            if model.kv_layout == loadmaster_model::KvLayout::Mla {
                " (MLA latent)"
            } else {
                ""
            },
        )
    }
}

fn recurrent_detail(model: &ModelInfo, cfg: &Config, gpu_layers: u32) -> String {
    let on_gpu = &model.layers[(model.n_layer - gpu_layers) as usize..];
    let rec: Vec<&Layer> = on_gpu.iter().filter(|l| l.is_recurrent()).collect();
    let n_seq = cfg.n_seq.max(1);
    match rec.first() {
        None => "no recurrent layers on GPU".into(),
        Some(l) => format!(
            "f32 conv + recurrent state: {} recurrent layers x {} x {n_seq} sequence{}; fixed, does not grow with context",
            rec.len(),
            mib(l.recurrent_bytes),
            if n_seq == 1 { "" } else { "s" }
        ),
    }
}

fn mib(bytes: u64) -> String {
    format!("{:.2} MiB", bytes as f64 / MIB as f64)
}

/// Bytes as GiB with two decimals, the unit every human-facing number uses.
pub fn gib(bytes: u64) -> String {
    format!("{:.2} GiB", bytes as f64 / (1u64 << 30) as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layer(k: u32, v: u32, swa: bool) -> Layer {
        Layer {
            bytes: 0,
            expert_bytes: 0,
            k_dim: k,
            v_dim: v,
            swa,
            kv_shared: false,
            recurrent_bytes: 0,
        }
    }

    fn cfg(ctx: u32, kv: KvType) -> Config {
        Config {
            ctx,
            n_seq: 1,
            n_ubatch: 512,
            kv,
            flash_attn: true,
            mmproj_on_gpu: true,
            devices: Vec::new(),
            headroom: Headroom {
                bytes: 0,
                basis: String::new(),
            },
        }
    }

    #[test]
    fn llama3_8b_kv_matches_llama_cpp() {
        // llama.cpp reports "KV self size = 1024.00 MiB" for Llama-3-8B at -c 8192, f16,
        // and 544.00 MiB at q8_0: 32 layers x 8 KV heads x 128 dims.
        let l = layer(1024, 1024, false);
        let per_layer =
            |kv| kv_bytes_per_cell(kv, &l).unwrap() * kv_cells(&cfg(8192, kv), &l, None);
        assert_eq!(32 * per_layer(KvType::F16), 1024 * MIB);
        assert_eq!(32 * per_layer(KvType::Q8_0), 544 * MIB);
        assert_eq!(32 * per_layer(KvType::Q4_0), 288 * MIB);
    }

    #[test]
    fn swa_layers_cap_at_window_plus_ubatch() {
        let l = layer(2048, 2048, true);
        assert_eq!(kv_cells(&cfg(32768, KvType::F16), &l, Some(1024)), 1536);
        assert_eq!(kv_cells(&cfg(1000, KvType::F16), &l, Some(1024)), 1024);
        assert_eq!(
            kv_cells(&cfg(32768, KvType::F16), &layer(1, 1, false), Some(1024)),
            32768
        );
    }

    #[test]
    fn ctx_is_padded() {
        assert_eq!(
            kv_cells(&cfg(1000, KvType::F16), &layer(1, 1, false), None),
            1024
        );
    }

    #[test]
    fn quantised_kv_needs_whole_blocks() {
        assert!(kv_bytes_per_cell(KvType::Q8_0, &layer(80, 80, false)).is_none());
        assert!(kv_bytes_per_cell(KvType::F16, &layer(80, 80, false)).is_some());
    }

    #[test]
    fn recurrent_layers_keep_a_fixed_state_and_no_kv() {
        let rec = Layer {
            recurrent_bytes: 1_122_304,
            ..layer(0, 0, false)
        };
        for kv in KvType::ALL {
            assert_eq!(kv_bytes_per_cell(kv, &rec), Some(0));
        }
        let mut c = cfg(32768, KvType::Q8_0);
        assert_eq!(recurrent_bytes(&c, &rec), 1_122_304);
        c.ctx = 262_144;
        assert_eq!(recurrent_bytes(&c, &rec), 1_122_304);
        c.n_seq = 4;
        assert_eq!(recurrent_bytes(&c, &rec), 4 * 1_122_304);
        assert_eq!(recurrent_bytes(&c, &layer(512, 512, false)), 0);
    }

    #[test]
    fn placement_offloads_last_layers() {
        // -ngl 3 on 4 layers: output head + the last 2 layers.
        let p = Placement {
            n_gpu_layers: 3,
            n_cpu_moe: 0,
        };
        let on: Vec<bool> = (0..4).map(|il| p.layer_on_gpu(il, 4)).collect();
        assert_eq!(on, [false, false, true, true]);
        assert!(p.output_on_gpu(4));
        assert_eq!(p.gpu_layer_count(4), 2);
        assert!(Placement::full(4).is_full(4));
        assert!(
            !Placement {
                n_gpu_layers: 0,
                n_cpu_moe: 0
            }
            .output_on_gpu(4)
        );
    }
}
