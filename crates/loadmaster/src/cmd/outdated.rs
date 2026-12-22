//! `outdated`: a stub. The task that builds the command fills in this file: its arguments go
//! in [`Args`] and its work in [`run`]. The registration in `lib.rs` does not change.

use std::process::ExitCode;

/// List local models that have a newer revision upstream.
#[derive(clap::Args)]
pub struct Args {}

pub fn run(_args: Args) -> anyhow::Result<ExitCode> {
    Err(super::not_built("outdated"))
}
