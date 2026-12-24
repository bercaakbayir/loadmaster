//! `plan` with two or more models: plan them to live together on one machine (ADR 0029),
//! and with `--group NAME` write the result to models.lock.

use std::process::ExitCode;

use anyhow::{Context, bail};
use loadmaster_lock::{Change, Lockfile, Model, diff, source_string};
use loadmaster_model::ModelInfo;
use loadmaster_plan::explain;
use loadmaster_plan::set::{Input, SetOutcome, SetPlan, SetRequest, plan_set};

use super::lock::{Stores, default_name, host, sha256};
use crate::PlanArgs;

/// The name of each model of a set: its lockfile entry's, when it was asked for by that name
/// or is in the lockfile already, else a free one.
pub(crate) fn names(
    lock: Option<&Lockfile>,
    models: &[(Option<String>, ModelInfo)],
) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    for (entry, model) in models {
        let source = source_string(&model.source, &model.path);
        let name = entry.clone().unwrap_or_else(|| {
            let known = lock.and_then(|l| {
                l.models
                    .iter()
                    .find(|e| e.source == source && !names.contains(&e.name))
            });
            known.map_or_else(|| default_name(model), |e| e.name.clone())
        });
        let taken = |n: &str| {
            names.iter().any(|x| x == n)
                || (entry.is_none()
                    && lock.is_some_and(|l| {
                        l.route(n)
                            .is_some_and(|e| e.name != n || e.source != source)
                    }))
        };
        let name = if taken(&name) {
            (2..)
                .map(|i| format!("{name}-{i}"))
                .find(|n| !taken(n))
                .expect("some suffix is free")
        } else {
            name
        };
        names.push(name);
    }
    names
}

/// `args.model` is the first model and `args.more_models` holds the others.
pub fn run(args: PlanArgs) -> anyhow::Result<ExitCode> {
    if args.update {
        bail!("--update re-plans one models.lock entry; use --group NAME to write a set");
    }
    if args.runtime != crate::Runtime::LlamaCpp {
        bail!("two or more models are planned together for llama.cpp only");
    }
    let lock = if args.lock.exists() {
        Some(Lockfile::load(&args.lock)?)
    } else {
        None
    };
    let args_models = std::iter::once(&args.model).chain(&args.more_models);
    let mut members = Vec::new();
    for arg in args_models {
        // The name of a lockfile entry means that entry.
        members.push(match lock.as_ref().and_then(|l| l.model(arg)) {
            Some(e) => (Some(e.name.clone()), Stores::default().resolve(&e.source)?),
            None => (None, open(arg, args.offline)?),
        });
    }
    let names = names(lock.as_ref(), &members);
    let models: Vec<ModelInfo> = members.into_iter().map(|(_, m)| m).collect();

    let snap = super::snapshot(&args.hw)?;
    let (gpu, extra) = super::pick_gpus(&snap, &args.gpu)?;
    let gpus: Vec<_> = std::iter::once(gpu).chain(extra).collect();
    let inputs: Vec<Input> = names
        .iter()
        .zip(&models)
        .map(|(name, model)| Input { name, model })
        .collect();
    let req = SetRequest {
        ctx: args.ctx,
        mmproj_offload: !args.no_mmproj_offload,
        parallel: args.parallel.unwrap_or_default(),
        offload: args.offload,
    };
    let style = crate::ui::style();
    let outcome = plan_set(&inputs, &snap, &gpus, &req)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&outcome)?);
    }
    match outcome {
        SetOutcome::Fits { set } => {
            if args.command {
                for m in &set.members {
                    println!("{}", loadmaster_plan::emit::command(&m.plan));
                }
            } else if args.explain {
                crate::ui::print(&explain::set_explain(&set, style));
            } else if !args.json {
                crate::ui::print(&explain::set_summary(&set, style));
            }
            if let Some(group) = &args.group {
                write_group(&args, lock, group, &set, &models)?;
            }
            Ok(ExitCode::SUCCESS)
        }
        SetOutcome::CannotFit { no_fit } => {
            if !args.json && !args.command {
                crate::ui::print(&explain::set_no_fit(&no_fit, args.explain, style));
            }
            Ok(ExitCode::from(1))
        }
    }
}

fn open(arg: &str, offline: bool) -> anyhow::Result<ModelInfo> {
    match super::open_target(arg, offline, true).with_context(|| arg.to_owned())? {
        super::Target::Model(m, _) => Ok(*m),
        super::Target::Repo { .. } => {
            bail!("{arg} is a repo with several quants; name one file: {arg}/FILE.gguf")
        }
    }
}

/// Write the set's settings to models.lock. Messages go to stderr: stdout is the plan.
fn write_group(
    args: &PlanArgs,
    lock: Option<Lockfile>,
    group: &str,
    set: &SetPlan,
    models: &[ModelInfo],
) -> anyhow::Result<()> {
    if args.hw.pretend.is_some() {
        bail!("--group writes settings for this machine; it does not go with --pretend");
    }
    let changes = save_group(&args.lock, lock, group, set, models)?;
    if changes.is_empty() {
        eprintln!("group {group}: up to date");
        return Ok(());
    }
    for c in &changes {
        eprintln!("{c}");
    }
    eprintln!(
        "wrote group {group} to {}; start it with `loadmaster up --group {group}`",
        args.lock.display()
    );
    Ok(())
}

/// Write the set as `group` to the lockfile at `path`, and return what changed; nothing
/// changed: nothing is written. A model that is new in the lockfile is hashed, which reads
/// its whole file, unless its store names it by its hash.
pub(crate) fn save_group(
    path: &std::path::Path,
    lock: Option<Lockfile>,
    group: &str,
    set: &SetPlan,
    models: &[ModelInfo],
) -> anyhow::Result<Vec<Change>> {
    let old = lock.unwrap_or_else(|| Lockfile::new(host(&set.gpus[0].gpu)));
    let mut members = Vec::new();
    for (m, info) in set.members.iter().zip(models) {
        if !info.path.exists() {
            bail!(
                "models.lock needs the model on disk: download {} first",
                m.name
            );
        }
        let sha = match old.model(&m.name) {
            Some(e) => e.sha256.clone(),
            None => sha256(info, false)?,
        };
        let source = source_string(&info.source, &info.path);
        members.push(Model::from_plan(&m.name, source, sha, &m.plan));
    }
    let mut new = old.clone();
    new.set_group(group, members);
    let problems = new.problems();
    if !problems.is_empty() {
        bail!("{}", problems.join("; "));
    }
    let changes = diff(&old, &new);
    if !changes.is_empty() {
        new.save(path, true)?;
    }
    Ok(changes)
}
