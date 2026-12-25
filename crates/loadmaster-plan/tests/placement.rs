//! A placement chosen by hand (`PlanRequest::placement`): evaluated with the same footprint
//! rules, not searched.

mod common;

use common::*;
use loadmaster_hw::pretend;
use loadmaster_plan::{Error, Placement, PlanRequest, plan};

fn at(ngl: u32, n_cpu_moe: u32, ctx: u32) -> PlanRequest {
    PlanRequest {
        ctx: Some(ctx),
        placement: Some(Placement {
            n_gpu_layers: ngl,
            n_cpu_moe,
        }),
        ..PlanRequest::default()
    }
}

#[test]
fn fewer_layers_on_gpu_move_bytes_to_the_host() {
    let hw = pretend("rtx 3090").unwrap();
    let m = model(QWEN3_8B);
    let auto = plan(
        &m,
        &hw,
        &hw.gpus[0],
        &PlanRequest {
            ctx: Some(8192),
            ..PlanRequest::default()
        },
    )
    .unwrap();
    assert!(auto.placement.is_full(m.n_layer));

    let half = plan(&m, &hw, &hw.gpus[0], &at(m.n_layer / 2 + 1, 0, 8192)).unwrap();
    assert_eq!(half.placement.gpu_layer_count(m.n_layer), m.n_layer / 2);
    assert!(half.footprint.gpu_bytes < auto.footprint.gpu_bytes);
    assert!(half.footprint.host_bytes > auto.footprint.host_bytes);
    assert!(
        half.argv
            .iter()
            .any(|a| a == &(m.n_layer / 2 + 1).to_string())
    );
    assert!(half.kv_reason.contains("by hand"), "{}", half.kv_reason);
    // Slower: half the weights are read from host RAM.
    let tok = |p: &loadmaster_plan::Plan| p.speed.as_ref().unwrap().at[0].tok_s_x10.1;
    assert!(tok(&half) < tok(&auto));

    // Everything on the CPU.
    let cpu = plan(&m, &hw, &hw.gpus[0], &at(0, 0, 8192)).unwrap();
    assert_eq!(cpu.placement.gpu_layer_count(m.n_layer), 0);
}

#[test]
fn moe_experts_on_cpu_and_out_of_range_values_are_clamped() {
    let hw = pretend("rtx 3090").unwrap();
    let m = model(QWEN3_30B_A3B);
    let p = plan(&m, &hw, &hw.gpus[0], &at(999, 10, 8192)).unwrap();
    assert_eq!(p.placement.n_gpu_layers, m.n_layer + 1);
    assert_eq!(p.placement.n_cpu_moe, 10);
    assert!(
        p.argv
            .windows(2)
            .any(|w| w[0] == "--n-cpu-moe" && w[1] == "10")
    );
    // A dense model has no experts to move.
    let d = model(QWEN3_8B);
    let p = plan(&d, &hw, &hw.gpus[0], &at(999, 10, 8192)).unwrap();
    assert_eq!(p.placement.n_cpu_moe, 0);
}

#[test]
fn a_placement_that_does_not_fit_is_reported() {
    let hw = pretend("8GB").unwrap();
    let m = model(QWEN3_30B_A3B);
    match plan(&m, &hw, &hw.gpus[0], &at(999, 0, 8192)) {
        Err(Error::CannotFit(n)) => assert!(n.short_by > 0),
        other => panic!("expected CannotFit, got {other:?}"),
    }
}

/// A split chosen by hand and parallel slots (ADR 0027) in one request: the split stays, and
/// the KV cache counts once per slot, on the GPU and on the host.
#[test]
fn a_placement_and_parallel_slots_work_together() {
    use loadmaster_plan::Parallel;
    let hw = pretend("rtx 3090").unwrap();
    let m = model(QWEN3_8B);
    let ngl = m.n_layer / 2 + 1;
    let slots = |parallel| {
        let req = PlanRequest {
            parallel,
            ..at(ngl, 0, 8192)
        };
        plan(&m, &hw, &hw.gpus[0], &req).unwrap()
    };
    let kv = |p: &loadmaster_plan::Plan| -> (u64, u64) {
        let of = |terms: &[loadmaster_plan::Term], key| {
            terms.iter().filter(|t| t.key == key).map(|t| t.bytes).sum()
        };
        (of(&p.footprint.gpu, "kv"), of(&p.footprint.host, "kv_cpu"))
    };
    let one = slots(Parallel::Unset);
    let four = slots(Parallel::Slots(4));
    assert_eq!(four.placement.n_gpu_layers, ngl);
    assert_eq!(four.slots.as_ref().unwrap().n, 4);
    assert_eq!(one.kv, four.kv);
    assert_eq!(kv(&four), (kv(&one).0 * 4, kv(&one).1 * 4));
    assert!(kv(&one).0 > 0 && kv(&one).1 > 0);
    assert!(four.argv.windows(2).any(|w| w == ["-np", "4"]));
    assert!(
        four.argv
            .windows(2)
            .any(|w| w == ["-ngl", &ngl.to_string()])
    );

    // `auto` grows the slots at the same split, and stops where they no longer fit.
    let auto = slots(Parallel::Auto);
    assert_eq!(auto.placement.n_gpu_layers, ngl);
    assert!(auto.slots.as_ref().unwrap().n > 1);
    assert!(auto.footprint.gpu_bytes <= auto.budget);
}
