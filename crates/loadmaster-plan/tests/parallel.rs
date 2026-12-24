//! Parallel slots (ADR 0027): each llama-server slot holds its own KV cache of the planned
//! context, and `auto` takes the most slots that fit.

mod common;

use common::*;
use loadmaster_hw::FakeHw;
use loadmaster_plan::{
    Error, MAX_AUTO_SLOTS, Parallel, Plan, PlanRequest, Runtime, WarningKind, explain, plan,
};

fn planned(model: &str, hw: FakeHw, ctx: u32, parallel: Parallel) -> Result<Plan, Error> {
    let req = PlanRequest {
        ctx: Some(ctx),
        parallel,
        ..PlanRequest::default()
    };
    plan(&common::model(model), &hw.0, &hw.0.gpus[0], &req)
}

fn term(p: &Plan, key: &str) -> u64 {
    p.footprint.term(key).map_or(0, |t| t.bytes)
}

fn flag<'a>(p: &'a Plan, name: &str) -> &'a str {
    let at = p.argv.iter().position(|a| a == name).unwrap();
    &p.argv[at + 1]
}

#[test]
fn without_the_flag_nothing_changes_and_one_slot_is_the_same_plan() {
    let unset = planned(QWEN3_8B, FakeHw::rtx_4090(), 8192, Parallel::Unset).unwrap();
    assert_eq!(unset.slots, None);
    assert_eq!((flag(&unset, "-c"), flag(&unset, "-np")), ("8192", "1"));
    let json = serde_json::to_string(&unset).unwrap();
    assert!(!json.contains("slots"), "no new key in --json: {json}");
    assert!(!explain::explain(&unset, explain::Style::PLAIN).contains("slot"));

    let one = planned(QWEN3_8B, FakeHw::rtx_4090(), 8192, Parallel::Slots(1)).unwrap();
    assert_eq!(one.footprint, unset.footprint);
    assert_eq!(one.argv, unset.argv);
    let slots = one.slots.unwrap();
    assert_eq!((slots.n, slots.total_ctx, slots.extra_bytes), (1, 8192, 0));
    assert_eq!(slots.per_slot_bytes, slots.all_slots_bytes);
}

#[test]
fn each_slot_holds_its_own_kv_cache_of_the_planned_context() {
    let one = planned(QWEN3_8B, FakeHw::rtx_4090(), 8192, Parallel::Slots(1)).unwrap();
    let four = planned(QWEN3_8B, FakeHw::rtx_4090(), 8192, Parallel::Slots(4)).unwrap();
    assert_eq!(four.ctx, 8192, "the plan's context is one slot's");
    assert_eq!(term(&four, "kv"), 4 * term(&one, "kv"));
    assert_eq!(term(&four, "weights"), term(&one, "weights"));
    assert!(term(&four, "compute") > term(&one, "compute"));
    // llama-server shares `-c` over the slots.
    assert_eq!((flag(&four, "-c"), flag(&four, "-np")), ("32768", "4"));

    let slots = four.slots.clone().unwrap();
    assert_eq!(slots.per_slot_bytes, term(&one, "kv"));
    assert_eq!(slots.all_slots_bytes, term(&four, "kv"));
    assert_eq!(
        slots.extra_bytes,
        (four.footprint.gpu_bytes + four.footprint.host_bytes)
            - (one.footprint.gpu_bytes + one.footprint.host_bytes)
    );
    assert!(slots.extra_bytes > 3 * slots.per_slot_bytes);

    let text = explain::explain(&four, explain::Style::PLAIN);
    for line in [
        "x 4 slots",
        "  slots 4: requested with --parallel",
        "    each slot holds ctx 8192: 1.12 GiB of KV cache and state; 4 slots: 4.50 GiB",
        "llama-server shares -c 32768 over -np 4",
        "parallel slots: not validated yet",
    ] {
        assert!(text.contains(line), "missing `{line}` in:\n{text}");
    }
    assert!(
        explain::summary(&four, explain::Style::PLAIN)
            .contains("  slots      4 x 8192 tokens, 1.12 GiB each"),
    );
    // Same inputs, same bytes.
    let again = planned(QWEN3_8B, FakeHw::rtx_4090(), 8192, Parallel::Slots(4)).unwrap();
    assert_eq!(
        serde_json::to_string(&again).unwrap(),
        serde_json::to_string(&four).unwrap()
    );
}

#[test]
fn sliding_window_and_recurrent_layers_also_count_once_per_slot() {
    for model in [GEMMA3_12B, QWEN35_0_8B] {
        let one = planned(model, FakeHw::rtx_4090(), 8192, Parallel::Slots(1)).unwrap();
        let three = planned(model, FakeHw::rtx_4090(), 8192, Parallel::Slots(3)).unwrap();
        assert_eq!(term(&three, "kv"), 3 * term(&one, "kv"), "{model}");
        assert_eq!(
            term(&three, "recurrent"),
            3 * term(&one, "recurrent"),
            "{model}"
        );
    }
}

#[test]
fn auto_takes_the_most_slots_that_fit_with_the_same_plan() {
    let auto = planned(QWEN3_8B, FakeHw::rtx_4090(), 32768, Parallel::Auto).unwrap();
    let one = planned(QWEN3_8B, FakeHw::rtx_4090(), 32768, Parallel::Unset).unwrap();
    let n = auto.slots.as_ref().unwrap().n;
    assert!((2..MAX_AUTO_SLOTS).contains(&n), "{n} slots");
    assert_eq!(
        (auto.ctx, auto.kv, auto.placement),
        (one.ctx, one.kv, one.placement),
        "slots never cost context, KV precision or layers"
    );
    assert!(auto.footprint.gpu_bytes <= auto.budget);
    // It is the same plan as asking for that count, and one more does not fit that way.
    let asked = planned(QWEN3_8B, FakeHw::rtx_4090(), 32768, Parallel::Slots(n)).unwrap();
    assert_eq!(asked.footprint, auto.footprint);
    assert_eq!(asked.argv, auto.argv);
    let more = planned(QWEN3_8B, FakeHw::rtx_4090(), 32768, Parallel::Slots(n + 1));
    assert!(
        more.map_or(true, |p| (p.kv, p.placement) != (one.kv, one.placement)),
        "{} slots would also fit",
        n + 1
    );
    let reason = &auto.slots.as_ref().unwrap().reason;
    assert_eq!(
        reason,
        &format!("the most that fit with ctx 32768 each; {} would not", n + 1)
    );
    // The search shows each count it tried.
    assert!(
        auto.trials
            .iter()
            .any(|t| t.label.starts_with("2 slots x ctx 32768") && t.fits)
    );
    assert!(auto.trials.last().is_some_and(|t| !t.fits));

    // A small context: the limit, not memory, stops it.
    let small = planned(QWEN3_8B, FakeHw::rtx_4090(), 4096, Parallel::Auto).unwrap();
    assert_eq!(small.slots.unwrap().n, MAX_AUTO_SLOTS);
}

#[test]
fn auto_leaves_the_ram_margin_on_unified_memory() {
    let mut hw = FakeHw::m3_max_64g();
    hw.0.host.available_bytes = 24 << 30;
    let auto = planned(QWEN3_8B, hw, 16384, Parallel::Auto).unwrap();
    let slots = auto.slots.as_ref().unwrap();
    assert!((2..MAX_AUTO_SLOTS).contains(&slots.n), "{} slots", slots.n);
    assert!(
        !auto.warnings.iter().any(|w| w.is(WarningKind::TightRam)),
        "{:?}",
        auto.warnings
    );
    assert!(
        slots.reason.ends_with("would not leave the RAM margin"),
        "{}",
        slots.reason
    );
}

#[test]
fn slots_are_for_llama_cpp_only() {
    let req = PlanRequest {
        runtime: Runtime::Vllm,
        parallel: Parallel::Slots(2),
        ..PlanRequest::default()
    };
    let hw = FakeHw::rtx_4090().0;
    let err = plan(&hf_model(HF_LLAMA_8B), &hw, &hw.gpus[0], &req).unwrap_err();
    assert!(
        err.to_string()
            .contains("--parallel plans llama-server slots"),
        "{err}"
    );
    assert!(matches!(
        planned(QWEN3_8B, FakeHw::rtx_4090(), 8192, Parallel::Slots(0)),
        Err(Error::ZeroSlots)
    ));
}
