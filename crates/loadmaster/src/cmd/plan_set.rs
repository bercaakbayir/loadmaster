//! `plan` with two or more models: plan them to live together on one machine. A stub. The
//! task that builds co-residency planning fills in [`run`]; `lib.rs` already sends every
//! `plan` call with more than one model here.

use std::process::ExitCode;

use crate::PlanArgs;

/// `args.model` is the first model and `args.more_models` holds the others.
pub fn run(_args: PlanArgs) -> anyhow::Result<ExitCode> {
    Err(super::not_built("plan with two or more models"))
}
