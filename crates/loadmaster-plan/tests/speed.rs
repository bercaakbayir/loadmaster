//! Speed estimates through the planner: present only with a known bandwidth, ordered bands,
//! slower with offload and with a fuller context, and MoE reads only the experts in use.

mod common;

use common::*;
use loadmaster_hw::{FakeHw, HwSnapshot};
use loadmaster_plan::{PlanRequest, plan};

fn with_bandwidth(mut hw: HwSnapshot, gbs: u64) -> HwSnapshot {
    hw.gpus[0].bandwidth_bytes_s = Some(gbs * 1_000_000_000);
    hw.gpus[0].bandwidth_basis = "test".into();
    hw
}

fn at(ctx: u32) -> PlanRequest {
    PlanRequest {
        ctx: Some(ctx),
        ..PlanRequest::default()
    }
}

#[test]
fn only_with_a_known_bandwidth() {
    let hw = FakeHw::rtx_4090().0;
    let p = plan(&model(QWEN3_8B), &hw, &hw.gpus[0], &at(8192)).unwrap();
    assert_eq!(p.speed, None);
    let hw = with_bandwidth(hw, 1008);
    let p = plan(&model(QWEN3_8B), &hw, &hw.gpus[0], &at(8192)).unwrap();
    let s = p.speed.unwrap();
    assert_eq!(s.at.len(), 2);
    let (a, b) = (&s.at[0], &s.at[1]);
    assert_eq!((a.fill, b.fill), (4096, 8192));
    assert!(a.tok_s_x10.0 < a.tok_s_x10.1);
    // A fuller context reads more KV per token.
    assert!(b.gpu_bytes > a.gpu_bytes && b.tok_s_x10.1 < a.tok_s_x10.1);
    // Dense 8B Q4_K_M on a 4090: within the range llama.cpp users report (~100-150).
    assert!(
        a.tok_s_x10.0 >= 800 && a.tok_s_x10.1 <= 1800,
        "{:?}",
        a.tok_s_x10
    );
}

#[test]
fn moe_reads_only_active_experts_and_offload_is_slower() {
    let hw = with_bandwidth(FakeHw::rtx_4090().0, 1008);
    let m = model(QWEN3_30B_A3B);
    let full = plan(&m, &hw, &hw.gpus[0], &at(4096)).unwrap();
    let s = full.speed.unwrap();
    // 8 of 128 experts per token: far less than the whole file is read.
    assert!(
        s.at[0].gpu_bytes < m.weight_bytes / 4,
        "{}",
        s.at[0].gpu_bytes
    );
    assert_eq!(s.at[0].cpu_bytes, 0);

    let small = with_bandwidth(FakeHw::rtx_3060_12g().0, 360);
    let off = plan(&m, &small, &small.gpus[0], &at(4096)).unwrap();
    assert!(!off.placement.is_full(m.n_layer));
    let o = off.speed.unwrap();
    assert!(o.at[0].cpu_bytes > 0 && o.host_basis.is_some());
    assert!(o.at[0].tok_s_x10.1 < s.at[0].tok_s_x10.0);
}

#[test]
fn a_crowding_projector_offers_the_cpu() {
    // Gemma 3 12B at 64k on a 12 GB card: q4_0 KV with the projector on the GPU; keeping it
    // on the CPU frees enough for q8_0.
    let hw = FakeHw::rtx_3060_12g().0;
    let m = model(GEMMA3_12B);
    let p = plan(&m, &hw, &hw.gpus[0], &at(65536)).unwrap();
    assert_eq!(p.kv, loadmaster_plan::KvType::Q4_0);
    let alt = p
        .alternatives
        .iter()
        .find(|a| a.label == "projector on CPU")
        .expect("a projector-on-CPU alternative");
    assert!(alt.fits);
    let req = PlanRequest {
        mmproj_offload: false,
        ..at(65536)
    };
    let cpu = plan(&m, &hw, &hw.gpus[0], &req).unwrap();
    assert!(cpu.argv.contains(&"--no-mmproj-offload".to_owned()));
    assert!(cpu.footprint.term("mmproj").is_none());
    assert!(cpu.footprint.host.iter().any(|t| t.key == "mmproj_cpu"));
}

/// Measurements are inputs like any other: the same ones give the same bytes, and a plan
/// without them says nothing about them.
#[test]
fn measurements_are_passed_in_and_the_plan_stays_deterministic() {
    use loadmaster_plan::explain::explain;
    use loadmaster_plan::speed::{Benched, Calibration, Measured, Source};

    let hw = with_bandwidth(FakeHw::rtx_4090().0, 1008);
    let m = model(QWEN3_8B);
    let style = loadmaster_plan::explain::Style::PLAIN;
    let run = |req: &PlanRequest| {
        let p = plan(&m, &hw, &hw.gpus[0], req).unwrap();
        let text = explain(&p, style) + &serde_json::to_string(&p).unwrap();
        (p, text)
    };
    let (plain, text) = run(&at(8192));
    assert_eq!(plain.speed_source, Source::Estimated);
    for word in ["speed_source", "calibration", "measured\"", "correction"] {
        assert!(!text.contains(word), "{word} in {text}");
    }

    // Another model ran 1.2 times as fast as its estimate.
    let calibration = Calibration::from_benches(&[Benched {
        runs: 1,
        rows: vec![((1000, 1200), 1320)],
    }]);
    let corrected = PlanRequest {
        calibration,
        ..at(8192)
    };
    let (p, text) = run(&corrected);
    assert_eq!(run(&corrected).1, text);
    assert_eq!(p.speed_source, Source::Calibrated);
    assert!(
        text.contains("x1.20, from 1 bench run of 1 model"),
        "{text}"
    );
    let raw = plain.speed.as_ref().unwrap().at[0].tok_s_x10;
    assert_eq!(p.speed.unwrap().at[0].tok_s_x10.0, raw.0 * 6 / 5);

    // This file was measured: the number replaces the estimate.
    let measured = PlanRequest {
        measured: vec![Measured {
            ctx: 4096,
            tok_s_x10: (1310, 1330),
            planned_gpu_bytes: plain.footprint.gpu_bytes,
        }],
        ..corrected
    };
    let (p, text) = run(&measured);
    assert_eq!(run(&measured).1, text);
    assert_eq!(p.speed_source, Source::Measured);
    assert_eq!(p.speed.unwrap().shown(), Some((1310, 1330)));
    assert!(text.contains("\"speed_source\":\"measured\""), "{text}");

    // A row that ran with layers on the CPU says nothing about a plan that is all on the GPU.
    let mut offloaded = measured;
    offloaded.measured[0].planned_gpu_bytes = 1 << 30;
    assert_eq!(run(&offloaded).0.speed_source, Source::Calibrated);
}

/// Published llama-bench tg128 results of gpt-oss 20B (mxfp4), whose active experts are few
/// bytes, so the time per layer dominates:
/// https://github.com/ggml-org/llama.cpp/discussions/15396
#[test]
fn mixture_of_experts_estimates_hold_published_results() {
    let m = model(GPT_OSS_20B);
    for (hw, seen) in [
        ("rtx 3090", 1618),
        ("rtx 4090", 2252),
        ("m2 ultra 192gb", 1161),
        ("m3 ultra 512gb", 1155),
        ("m4 max 36gb", 924),
        ("m1 max 64gb", 752),
        ("m1 pro 32gb", 457),
    ] {
        let snap = loadmaster_hw::pretend(hw).unwrap();
        let p = plan(&m, &snap, &snap.gpus[0], &at(1024)).unwrap();
        let (lo, hi) = p.speed.unwrap().at[0].tok_s_x10;
        assert!(lo <= seen && seen <= hi, "{hw}: {seen} outside {lo}-{hi}");
    }
}
