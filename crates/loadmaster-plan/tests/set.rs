//! Co-residency planning (ADR 0029): several models in memory together.

mod common;

use common::*;
use loadmaster_hw::{HwSnapshot, pretend};
use loadmaster_plan::set::{Input, SetNoFit, SetOutcome, SetPlan, SetRequest, plan_set};
use loadmaster_plan::{
    Error, KvType, Parallel, UNIFIED_RAM_MARGIN_PCT, WarningKind, explain, explain::Style,
};
use proptest::prelude::*;

fn run(models: &[&str], hw: &HwSnapshot, req: SetRequest) -> Result<SetOutcome, Error> {
    let infos: Vec<_> = models.iter().map(|m| model(m)).collect();
    let inputs: Vec<Input> = models
        .iter()
        .zip(&infos)
        .map(|(m, model)| Input {
            name: m.split('/').next().unwrap(),
            model,
        })
        .collect();
    plan_set(&inputs, hw, &hw.gpus, &req)
}

fn at(ctx: u32) -> SetRequest {
    SetRequest {
        ctx: Some(ctx),
        mmproj_offload: true,
        ..SetRequest::default()
    }
}

fn fits(models: &[&str], hw: &HwSnapshot, req: SetRequest) -> SetPlan {
    match run(models, hw, req).unwrap() {
        SetOutcome::Fits { set } => *set,
        SetOutcome::CannotFit { no_fit } => {
            panic!("{}", explain::set_no_fit(&no_fit, true, Style::PLAIN))
        }
    }
}

fn no_fit(models: &[&str], hw: &HwSnapshot, req: SetRequest) -> SetNoFit {
    match run(models, hw, req).unwrap() {
        SetOutcome::CannotFit { no_fit } => *no_fit,
        SetOutcome::Fits { set } => panic!("{}", explain::set_summary(&set, Style::PLAIN)),
    }
}

/// The combined formula, checked on every GPU of a plan.
fn check(p: &SetPlan) {
    for (g, b) in p.gpus.iter().enumerate() {
        let sum: u64 = b.models.iter().map(|(_, bytes)| bytes).sum();
        assert_eq!(b.bytes, sum + b.headroom + b.rounding);
        assert!(b.bytes <= b.gpu.usable_bytes, "GPU {g} is over");
    }
    for (i, m) in p.members.iter().enumerate() {
        let shares: u64 = p
            .gpus
            .iter()
            .flat_map(|b| &b.models)
            .filter(|(j, _)| *j == i)
            .map(|(_, b)| b)
            .sum();
        assert_eq!(shares, m.added_bytes);
        let headroom = p.gpus[0].headroom * m.on.len() as u64;
        assert_eq!(m.added_bytes + headroom, m.plan.footprint.gpu_bytes);
    }
    assert!(p.host_need <= p.host_budget);
}

#[test]
fn a_set_is_one_budget_with_the_headroom_counted_once() {
    let hw = pretend("rtx 4090").unwrap();
    let p = fits(&[QWEN3_8B, LLAMA_8B, QWEN35_0_8B], &hw, at(16384));
    check(&p);
    assert_eq!(p.members.len(), 3);
    assert_eq!(
        p.members[0].name, "qwen3-8b",
        "the order they were given in"
    );
    for m in &p.members {
        assert_eq!((m.plan.ctx, m.plan.kv), (16384, KvType::F16));
        assert!(m.plan.placement.is_full(m.plan.model.n_layer));
    }

    let text = explain::set_summary(&p, Style::PLAIN);
    for part in [
        "✓ Fit together on RTX 4090",
        "QUANT",
        "all 36 on GPU",
        "f16",
        "16384",
    ] {
        assert!(text.contains(part), "missing `{part}`:\n{text}");
    }
    assert_eq!(text.matches("llama-server ").count(), 3, "{text}");
    let text = explain::set_explain(&p, Style::PLAIN);
    for part in [
        "WEIGHT   qwen3-8b",
        "36 layers x 16384 cells x (K 1024 + V 1024) x 2 B",
        "BUDGET   3 models together",
        "headroom, once per GPU",
        "rounding",
        "total, of 23.50 GiB usable",
        "host total",
        "fits GPU",
    ] {
        assert!(text.contains(part), "missing `{part}`:\n{text}");
    }
}

#[test]
fn kv_caches_shrink_largest_first_and_the_context_is_the_largest_that_fits() {
    let hw = pretend("rtx 4090").unwrap();
    let set = [QWEN3_8B, LLAMA_8B, QWEN35_0_8B];
    let p = fits(
        &set,
        &hw,
        SetRequest {
            mmproj_offload: true,
            ..SetRequest::default()
        },
    );
    check(&p);
    assert!(p.members.iter().any(|m| m.plan.kv == KvType::Q8_0));
    assert!(p.ctx_reason.starts_with("not given"), "{}", p.ctx_reason);
    // Twice the context does not fit.
    assert!(matches!(
        run(&set, &hw, at(p.ctx * 2)).unwrap(),
        SetOutcome::CannotFit { .. }
    ));
    // A model never gets more than its training context.
    for m in &p.members {
        assert_eq!(m.plan.ctx, p.ctx.min(m.plan.model.n_ctx_train));
    }
}

#[test]
fn a_set_that_does_not_fit_gets_alternatives_that_do() {
    let hw = pretend("rtx 3090").unwrap();
    let set = [QWEN3_30B_A3B, LLAMA_8B];
    let n = no_fit(&set, &hw, at(32768));
    assert_eq!((n.limit, n.short_by), ("gpu", n.gpu_bytes - n.budget));
    let kinds: Vec<_> = n.alternatives.iter().map(|a| a.kind).collect();
    for kind in ["context", "quant", "layers"] {
        assert!(kinds.contains(&kind), "{kinds:?}");
    }
    for a in &n.alternatives {
        assert!(a.gpu_bytes <= n.budget, "{a:?}");
        assert_eq!(a.members.len(), 2);
        assert_eq!(a.estimated, a.kind == "quant");
    }

    // The context alternative is a real plan with that flag.
    let shorter = n.alternatives.iter().find(|a| a.kind == "context").unwrap();
    let p = fits(&set, &hw, at(shorter.members[0].ctx));
    assert_eq!(p.gpu_bytes, shorter.gpu_bytes);
    // So is the layers alternative, with --offload.
    let layers = n.alternatives.iter().find(|a| a.kind == "layers").unwrap();
    let p = fits(
        &set,
        &hw,
        SetRequest {
            offload: true,
            ..at(32768)
        },
    );
    check(&p);
    assert_eq!(p.gpu_bytes, layers.gpu_bytes);
    assert_eq!(
        p.members
            .iter()
            .filter(|m| !m.plan.placement.is_full(m.plan.model.n_layer))
            .count(),
        1,
        "one model gives way, the other stays whole"
    );

    let text = explain::set_no_fit(&n, true, Style::PLAIN);
    for part in [
        "✗ Don't fit together",
        "These fit:",
        "--ctx 16384",
        "Q3_K_M",
        "--offload",
    ] {
        assert!(text.contains(part), "missing `{part}`:\n{text}");
    }
}

#[test]
fn two_gpus_hold_a_model_each_and_split_only_what_fits_on_none() {
    let hw = pretend("2x rtx 3090").unwrap();
    let p = fits(&[QWEN3_30B_A3B, LLAMA_8B], &hw, at(32768));
    check(&p);
    for m in &p.members {
        assert_eq!(m.on.len(), 1, "{} is whole on one GPU", m.name);
        let argv = m.plan.argv.join(" ");
        assert!(
            argv.contains(&format!("--device CUDA{}", m.on[0])),
            "{argv}"
        );
        assert!(!argv.contains("--tensor-split"), "{argv}");
    }
    assert_ne!(p.members[0].on, p.members[1].on);

    // Room to spare is used on both cards, not packed on the first.
    let p = fits(&[QWEN3_8B, QWEN35_0_8B], &hw, at(4096));
    assert_ne!(p.members[0].on, p.members[1].on);

    // 17 GiB on 12 GiB cards has to be split; the small model takes what is left.
    let hw = pretend("2x rtx 3060").unwrap();
    let p = fits(&[QWEN35_0_8B, QWEN3_30B_A3B], &hw, at(8192));
    check(&p);
    assert_eq!((p.members[0].on.len(), p.members[1].on.len()), (1, 2));
    assert!(
        p.members[1]
            .plan
            .argv
            .contains(&"--tensor-split".to_owned())
    );
}

#[test]
fn unified_memory_counts_both_sides_and_leaves_the_margin() {
    let mut hw = pretend("m4 pro 48gb").unwrap();
    let default = || SetRequest {
        mmproj_offload: true,
        ..SetRequest::default()
    };
    let p = fits(&[QWEN3_8B, LLAMA_8B], &hw, default());
    check(&p);
    let sides: u64 = p
        .members
        .iter()
        .map(|m| m.added_bytes + m.plan.footprint.host_bytes)
        .sum();
    assert_eq!(p.host_need, sides + p.gpus[0].rounding);
    assert!(p.host_need + p.host_budget / 100 * UNIFIED_RAM_MARGIN_PCT <= p.host_budget);
    let text = explain::set_explain(&p, Style::PLAIN);
    assert!(text.contains("RAM needed"), "{text}");

    // Little free RAM: free RAM is the limit, though the GPU side would hold the set.
    hw.host.available_bytes = 12 << 30;
    let n = no_fit(&[QWEN3_8B, LLAMA_8B], &hw, at(32768));
    assert_eq!(n.limit, "host");
    // Only just enough: it fits, with the warning.
    let need = fits(
        &[QWEN3_8B, LLAMA_8B],
        &pretend("m4 pro 48gb").unwrap(),
        at(4096),
    )
    .host_need;
    hw.host.available_bytes = need + need / 50;
    let p = fits(&[QWEN3_8B, LLAMA_8B], &hw, at(4096));
    check(&p);
    assert_eq!(
        p.warnings
            .iter()
            .filter(|w| w.is(WarningKind::TightRam))
            .count(),
        1,
        "one warning for the set: {:?}",
        p.warnings
    );
}

#[test]
fn slots_count_for_every_model_and_unsupported_input_is_named() {
    let hw = pretend("rtx 4090").unwrap();
    let one = fits(&[QWEN3_8B, QWEN35_0_8B], &hw, at(8192));
    let two = fits(
        &[QWEN3_8B, QWEN35_0_8B],
        &hw,
        SetRequest {
            parallel: Parallel::Slots(2),
            ..at(8192)
        },
    );
    check(&two);
    for (a, b) in one.members.iter().zip(&two.members) {
        assert!(b.added_bytes > a.added_bytes);
        assert_eq!(b.plan.slots.as_ref().unwrap().n, 2);
    }
    let err = run(
        &[QWEN3_8B, LLAMA_8B],
        &hw,
        SetRequest {
            parallel: Parallel::Auto,
            ..at(8192)
        },
    );
    assert!(err.unwrap_err().to_string().contains("--parallel auto"));
    let hf = hf_model(HF_LLAMA_8B);
    let gguf = model(QWEN3_8B);
    let inputs = [
        Input {
            name: "a",
            model: &gguf,
        },
        Input {
            name: "safetensors-one",
            model: &hf,
        },
    ];
    let err = plan_set(&inputs, &hw, &hw.gpus, &at(8192)).unwrap_err();
    assert!(
        err.to_string().contains("safetensors-one is not a GGUF"),
        "{err}"
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]
    /// Any set on any machine: the same inputs give the same bytes, and a plan is in budget.
    #[test]
    fn plans_are_deterministic_and_in_budget(
        picks in prop::collection::vec(0usize..ALL.len(), 2..5),
        ctx in prop::option::of(prop::sample::select(vec![4096u32, 10_000, 32768])),
        machine in prop::sample::select(vec!["rtx 3090", "2x rtx 3060", "m4 pro 24gb"]),
        offload: bool,
    ) {
        let hw = pretend(machine).unwrap();
        let models: Vec<&str> = picks.iter().map(|&i| ALL[i]).collect();
        let req = || SetRequest { ctx, offload, mmproj_offload: true, ..SetRequest::default() };
        let a = run(&models, &hw, req()).unwrap();
        let b = run(&models, &hw, req()).unwrap();
        prop_assert_eq!(serde_json::to_string(&a).unwrap(), serde_json::to_string(&b).unwrap());
        match a {
            SetOutcome::Fits { set } => check(&set),
            SetOutcome::CannotFit { no_fit } => for alt in &no_fit.alternatives {
                prop_assert!(alt.gpu_bytes <= no_fit.budget);
                prop_assert!(alt.host_need <= no_fit.host_budget);
            }
        }
    }
}
