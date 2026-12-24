//! `connect`: a stub. The task that builds the command fills in this file: its arguments go
//! in [`Args`] and its work in [`run`]. The registration in `lib.rs` does not change.

use std::process::ExitCode;

/// Show how a project connects to the models that loadmaster serves.
#[derive(clap::Args)]
pub struct Args {}

pub fn run(_args: Args) -> anyhow::Result<ExitCode> {
    Err(super::not_built("connect"))
}
