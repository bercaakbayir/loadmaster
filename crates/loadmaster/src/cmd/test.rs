//! `test`: a stub. The task that builds the command fills in this file: its arguments go
//! in [`Args`] and its work in [`run`]. The registration in `lib.rs` does not change.

use std::process::ExitCode;

/// Test a model on this machine: load, speed, tool calls and structured output.
#[derive(clap::Args)]
pub struct Args {}

pub fn run(_args: Args) -> anyhow::Result<ExitCode> {
    Err(super::not_built("test"))
}
