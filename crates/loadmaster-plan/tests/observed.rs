//! Replays `validation/observed.toml` (buffer sizes llama.cpp reported for real runs)
//! through the footprint arithmetic. Needs the model files, so it is ignored by default:
//! `cargo test -p loadmaster-plan --test observed -- --ignored --nocapture`.

use std::path::{Path, PathBuf};

use loadmaster_model::ModelInfo;
use loadmaster_plan::footprint::{self, Config, Headroom, KvType, Placement};
use serde::Deserialize;

#[derive(Deserialize)]
struct File {
    model: Vec<Model>,
}

#[derive(Deserialize)]
struct Model {
    name: String,
    sha256: String,
    #[serde(default)]
    paths: Vec<String>,
    #[serde(default)]
    run: Vec<Run>,
    #[serde(default)]
    incident: Vec<Incident>,
}

#[derive(Deserialize)]
struct Run {
    args: Args,
    gpu: Device,
    cpu: Device,
}

#[derive(Deserialize)]
struct Args {
    ctx: u32,
    ubatch: u32,
    flash_attn: bool,
    ngl: u32,
    kv: String,
}

#[derive(Deserialize)]
struct Device {
    model: Option<f64>,
    kv: f64,
    /// llama.cpp's `RS buffer` (hybrid models, ADR 0016).
    rs: Option<f64>,
    compute: f64,
}

/// A configuration that took the machine down; the planner must refuse it.
#[derive(Deserialize)]
struct Incident {
    args: Args,
    outcome: String,
    gpu_usable_mib: u64,
    host_available_mib: u64,
}

const MIB: f64 = (1 << 20) as f64;

fn expand(p: &str) -> PathBuf {
    match p.strip_prefix("~/") {
        Some(rest) => Path::new(&std::env::var("HOME").unwrap_or_default()).join(rest),
        None => PathBuf::from(p),
    }
}

/// The model file, or its header from `cargo xtask fetch-headers`.
fn locate(m: &Model) -> Option<PathBuf> {
    let header = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../validation/headers")
        .join(format!("{}.gguf", m.sha256));
    m.paths
        .iter()
        .map(|p| expand(p))
        .chain([header])
        .find(|p| p.exists())
}

fn kv_type(name: &str) -> KvType {
    match name {
        "f16" => KvType::F16,
        "q8_0" => KvType::Q8_0,
        "q4_0" => KvType::Q4_0,
        k => panic!("unknown kv type {k}"),
    }
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / MIB
}

#[test]
#[ignore = "needs the model files listed in validation/observed.toml"]
fn planner_matches_observed_buffers() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../validation/observed.toml");
    let file: File = toml::from_str(&std::fs::read_to_string(root).unwrap()).unwrap();
    let mut failures = Vec::new();
    for m in &file.model {
        let Some(path) = locate(m) else {
            eprintln!(
                "skip {}: not on disk; run `cargo xtask fetch-headers`",
                m.name
            );
            continue;
        };
        let info = ModelInfo::from_gguf(&path).unwrap();
        eprintln!("{}", m.name);
        eprintln!(
            "  {:>6} {:>5} {:>3} {:>4} {:>4} | {:>17} {:>17} {:>15} {:>15} | {:>17}",
            "ctx",
            "ub",
            "fa",
            "ngl",
            "kv",
            "gpu model",
            "cpu model",
            "gpu kv",
            "cpu kv",
            "gpu compute"
        );
        for r in &m.run {
            let a = &r.args;
            let kv = kv_type(&a.kv);
            let cfg = Config {
                ctx: a.ctx,
                n_seq: 1,
                n_ubatch: a.ubatch,
                kv,
                flash_attn: a.flash_attn,
                mmproj_on_gpu: true,
                devices: Vec::new(),
                headroom: Headroom {
                    bytes: 0,
                    basis: String::new(),
                },
            };
            let placement = Placement {
                n_gpu_layers: a.ngl,
                n_cpu_moe: 0,
            };
            let fp = footprint::footprint(&info, placement, &cfg).unwrap();
            let get = |terms: &[footprint::Term], key: &str| {
                mib(terms.iter().find(|t| t.key == key).map_or(0, |t| t.bytes))
            };
            let planned = [
                get(&fp.gpu, "weights"),
                get(&fp.host, "weights_cpu"),
                get(&fp.gpu, "kv"),
                get(&fp.host, "kv_cpu"),
                get(&fp.gpu, "compute"),
            ];
            let seen = [
                r.gpu.model.unwrap_or(f64::NAN),
                r.cpu.model.unwrap_or(f64::NAN),
                r.gpu.kv,
                r.cpu.kv,
                r.gpu.compute,
            ];
            let cell = |i: usize| {
                format!(
                    "{:7.2}/{:<7.2}{}",
                    planned[i],
                    seen[i],
                    if (planned[i] - seen[i]).abs() <= 1.0 {
                        " "
                    } else {
                        "!"
                    }
                )
            };
            eprintln!(
                "  {:>6} {:>5} {:>3} {:>4} {:>4} | {} {} {} {} | {}",
                a.ctx,
                a.ubatch,
                if a.flash_attn { "on" } else { "off" },
                a.ngl,
                a.kv,
                cell(0),
                cell(1),
                cell(2),
                cell(3),
                cell(4)
            );
            // Weights and KV must match within 1 MiB; compute must not be underestimated.
            for (i, what) in ["gpu model", "cpu model", "gpu kv", "cpu kv"]
                .iter()
                .enumerate()
            {
                if !seen[i].is_nan() && (planned[i] - seen[i]).abs() > 1.0 {
                    failures.push(format!(
                        "{} ctx {} ngl {}: {what} planned {:.2} observed {:.2}",
                        m.name, a.ctx, a.ngl, planned[i], seen[i]
                    ));
                }
            }
            if let Some(rs) = r.gpu.rs {
                let planned_rs = get(&fp.gpu, "recurrent");
                eprintln!("  recurrent state planned {planned_rs:.2} observed {rs:.2}");
                if (planned_rs - rs).abs() > 1.0 {
                    failures.push(format!(
                        "{} ctx {}: gpu recurrent state planned {planned_rs:.2} observed {rs:.2}",
                        m.name, a.ctx
                    ));
                }
            }
            if planned[4] + 0.5 < seen[4] || planned[4] > seen[4] * 1.5 + 16.0 {
                failures.push(format!(
                    "{} ctx {} ub {}: gpu compute off, planned {:.2} observed {:.2}",
                    m.name, a.ctx, a.ubatch, planned[4], seen[4]
                ));
            }
        }
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

#[test]
#[ignore = "needs the model files listed in validation/observed.toml"]
fn planner_refuses_recorded_incidents() {
    use loadmaster_hw::{FakeHw, MIB};
    use loadmaster_plan::{Error, PlanRequest, plan};

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../validation/observed.toml");
    let file: File = toml::from_str(&std::fs::read_to_string(root).unwrap()).unwrap();
    for m in &file.model {
        let Some(path) = locate(m) else {
            eprintln!(
                "skip {}: not on disk; run `cargo xtask fetch-headers`",
                m.name
            );
            continue;
        };
        let info = ModelInfo::from_gguf(&path).unwrap();
        for inc in &m.incident {
            let mut hw = FakeHw::m2_8g().0;
            hw.gpus[0].usable_bytes = inc.gpu_usable_mib * MIB;
            hw.host.available_bytes = inc.host_available_mib * MIB;
            // The exact configuration that ran: same context, ubatch and KV type.
            let req = PlanRequest {
                ctx: Some(inc.args.ctx),
                n_ubatch: inc.args.ubatch,
                kv: Some(kv_type(&inc.args.kv)),
                ..Default::default()
            };
            let result = plan(&info, &hw, &hw.gpus[0], &req);
            eprintln!(
                "{} ctx {} ({}): {:?}",
                m.name,
                inc.args.ctx,
                inc.outcome,
                result.as_ref().map(|p| p.kv).map_err(|e| e.to_string())
            );
            assert!(
                matches!(result, Err(Error::CannotFit(_))),
                "{} ctx {}: planner would allow a config that caused: {}",
                m.name,
                inc.args.ctx,
                inc.outcome
            );
        }
    }
}
