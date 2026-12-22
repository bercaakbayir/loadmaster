//! `llama-server` command line.

use loadmaster_model::ModelKind;

use crate::{KvType, Plan};

pub const BIN: &str = "llama-server";

pub fn argv(plan: &Plan) -> Vec<String> {
    let mut a: Vec<String> = vec![BIN.into()];
    // Planned from Hub headers: llama-server fetches the exact file (and the projector).
    match (&plan.model.hf_repo, &plan.model.hf_file) {
        (Some(repo), Some(file)) => {
            a.extend([
                "--hf-repo".into(),
                repo.clone(),
                "--hf-file".into(),
                file.clone(),
            ]);
        }
        _ => a.extend(["-m".into(), plan.model.path.clone()]),
    }
    if let Some(mmproj) = &plan.model.mmproj {
        let flag = if mmproj.starts_with("https://") || mmproj.starts_with("http://") {
            "--mmproj-url"
        } else {
            "--mmproj"
        };
        a.extend([flag.into(), mmproj.clone()]);
        if plan.mmproj_on_cpu {
            a.push("--no-mmproj-offload".into());
        }
    }
    // The context is shared out over the slots: each gets `ctx` tokens (ADR 0027).
    let (slots, total_ctx) = plan
        .slots
        .as_ref()
        .map_or((1, u64::from(plan.ctx)), |s| (s.n, s.total_ctx));
    a.extend(["-c".into(), total_ctx.to_string()]);
    a.extend(["-ngl".into(), plan.placement.n_gpu_layers.to_string()]);
    if !plan.devices.is_empty() {
        a.extend(["--device".into(), plan.devices.join(",")]);
    }
    if !plan.footprint.per_device.is_empty() {
        let split: Vec<String> = plan
            .footprint
            .per_device
            .iter()
            .map(|d| d.layers.to_string())
            .collect();
        a.extend([
            "--split-mode".into(),
            "layer".into(),
            "--tensor-split".into(),
            split.join(","),
        ]);
    }
    if plan.placement.n_cpu_moe > 0 {
        a.extend(["--n-cpu-moe".into(), plan.placement.n_cpu_moe.to_string()]);
    }
    a.extend([
        "-fa".into(),
        if plan.flash_attn { "on" } else { "off" }.into(),
    ]);
    if plan.kv != KvType::F16 {
        a.extend(["-ctk".into(), plan.kv.flag().into()]);
        a.extend(["-ctv".into(), plan.kv.flag().into()]);
    }
    if plan.n_ubatch != crate::DEFAULT_UBATCH {
        a.extend(["-ub".into(), plan.n_ubatch.to_string()]);
    }
    // The KV cache is planned for this many sequences of `ctx` tokens: one, unless the
    // plan was asked for slots.
    a.extend(["-np".into(), slots.to_string()]);
    match plan.model.kind {
        ModelKind::Embedding { pooling, encoder } => {
            a.push("--embeddings".into());
            if let Some(p) = pooling.flag() {
                a.extend(["--pooling".into(), p.into()]);
            }
            // Both batches must hold a whole input (n_batch >= n_ubatch >= tokens): they
            // are the longest input the server accepts, so always stated.
            if encoder {
                if plan.n_ubatch == crate::DEFAULT_UBATCH {
                    a.extend(["-ub".into(), plan.n_ubatch.to_string()]);
                }
                a.extend(["-b".into(), plan.n_ubatch.to_string()]);
            }
        }
        ModelKind::Chat => {
            if plan.model.chat_template_blake3.is_some() {
                a.push("--jinja".into());
            }
        }
    }
    a
}

pub fn command(plan: &Plan) -> String {
    super::shell_join(&plan.argv)
}
