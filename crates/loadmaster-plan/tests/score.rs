//! The score over real plans of every fixture model: always from 0 to 100, always the same.

mod common;

use loadmaster_hw::{FakeHw, GIB, MIB};
use loadmaster_plan::score::{Goal, Inputs, ceiling};
use loadmaster_plan::{Error, PlanRequest, plan};
use proptest::prelude::*;

const GOALS: [Goal; 3] = [Goal::Balanced, Goal::Speed, Goal::Capability];

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn a_planned_model_scores_0_to_100_and_the_same_each_time(
        model in 0usize..common::ALL.len(),
        ctx in 256u32..=262_144,
        usable in 1024u64..=49_152,
        host in 1u64..=128,
        gbs in proptest::option::of(20u64..=2_000),
        goal in 0usize..3,
    ) {
        let m = &common::all_models()[model];
        let mut hw = FakeHw::rtx_4090().0;
        hw.gpus[0].usable_bytes = usable * MIB;
        hw.gpus[0].total_bytes = hw.gpus[0].total_bytes.max(usable * MIB);
        hw.gpus[0].bandwidth_bytes_s = gbs.map(|g| g * 1_000_000_000);
        hw.host.available_bytes = host * GIB;
        let req = PlanRequest { ctx: Some(ctx), ..Default::default() };
        let rate = || match plan(m, &hw, &hw.gpus[0], &req) {
            Ok(p) => Some(Inputs::new(m, &p).score(GOALS[goal])),
            Err(Error::CannotFit(_)) => None,
            Err(e) => panic!("{e}"),
        };
        if let Some(s) = rate() {
            prop_assert!(s.total <= 100);
            for part in [s.parts.fit, s.parts.speed.unwrap_or(0), s.parts.context, s.parts.capability] {
                prop_assert!(part <= 100);
            }
            prop_assert_eq!(s.parts.speed.is_some(), gbs.is_some());
            prop_assert!(s.total <= ceiling(m.n_params, GOALS[goal]));
            let again = rate().unwrap();
            prop_assert_eq!(serde_json::to_string(&s.inputs).unwrap(), serde_json::to_string(&again.inputs).unwrap());
            prop_assert_eq!(s.explain(), again.explain());
            prop_assert_eq!(s, again);
        }
    }

    /// Any inputs at all, not only those a plan gives.
    #[test]
    fn any_inputs_stay_in_range(
        full_gpu: bool, gpu_share_pct: u32, needed_bytes: u64, budget_bytes: u64, fills_budget: bool,
        tok_s_x10: Option<(u32, u32)>, ctx: u32, embedding: bool, params: u64, params_active: Option<u64>, bits_x100: u32, goal in 0usize..3,
    ) {
        let i = Inputs { full_gpu, gpu_share_pct, needed_bytes, budget_bytes, fills_budget, tok_s_x10, speed_at: Some(4096), speed_source: Default::default(), ctx, embedding, params, params_active, bits_x100 };
        let s = i.score(GOALS[goal]);
        prop_assert!(s.total <= 100);
        prop_assert!(s.parts.fit <= 100 && s.parts.context <= 100 && s.parts.capability <= 100);
        prop_assert!(s.explain().len() == 5);
        prop_assert_eq!(&s, &i.score(GOALS[goal]));
    }
}

/// A mixture-of-experts model: the speed part comes from the parameters that one token uses,
/// the capability part from all of them. A dense model of the same size reads them all.
#[test]
fn experts_count_for_capability_and_not_for_speed() {
    let mut hw = FakeHw::rtx_4090().0;
    hw.gpus[0].bandwidth_bytes_s = Some(1_008_000_000_000);
    let req = PlanRequest {
        ctx: Some(8192),
        ..Default::default()
    };
    let moe = common::model(common::QWEN3_30B_A3B);
    let mut dense = moe.clone();
    dense.n_expert = None;
    dense.n_expert_used = None;
    for l in &mut dense.layers {
        l.expert_bytes = 0;
    }
    let rate = |m| Inputs::new(m, &plan(m, &hw, &hw.gpus[0], &req).unwrap()).score(Goal::Balanced);
    let (moe, dense) = (rate(&moe), rate(&dense));
    assert_eq!(moe.parts.capability, dense.parts.capability);
    assert!(moe.parts.speed > dense.parts.speed);
    insta::assert_snapshot!(
        "experts_count_for_capability_and_not_for_speed",
        format!(
            "mixture of experts\n{}\n\nthe same size, dense\n{}",
            moe.explain().join("\n"),
            dense.explain().join("\n")
        )
    );
}
