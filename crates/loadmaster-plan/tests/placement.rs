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
