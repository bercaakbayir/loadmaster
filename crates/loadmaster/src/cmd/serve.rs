//! `up`, `down`, `swap`: run and talk to the supervisor. `status` is in `status/`.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

use anyhow::{Context, bail};
use loadmaster_hw::MemoryKind;
use loadmaster_lock::{Lockfile, Model, gb_to_bytes};
use loadmaster_plan::gib;
use loadmaster_serve::process::LaunchSpec;
use loadmaster_serve::{Group, ModelSpec, Options, QueueOptions, Routes, Supervisor};
use serde_json::Value;

use super::console::text::{self, Start, StartModel};
use super::console::{Console, Look};
use super::lock::Stores;
use crate::{UpArgs, ui};

pub(super) fn runtime() -> anyhow::Result<tokio::runtime::Runtime> {
    Ok(tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?)
}

/// The full command line for one entry, minus `--host`/`--port` (the supervisor adds them).
fn launch_argv(m: &Model, path: &Path, mmproj: Option<PathBuf>) -> Vec<String> {
    let p = path.display().to_string();
    let mut a = vec![m.runtime_bin.clone()];
    match m.runtime.as_str() {
        "vllm" => {
            a.extend([
                "serve".into(),
                p,
                "--max-model-len".into(),
                m.ctx.to_string(),
            ]);
            a.extend(["--served-model-name".into(), m.name.clone()]);
            a.extend(m.flags.iter().cloned());
        }
        "exl3" => {
            a.extend(m.flags.iter().cloned());
            let dir = path
                .parent()
                .map_or(".".into(), |d| d.display().to_string());
            let name = path
                .file_name()
                .map_or(p.clone(), |n| n.to_string_lossy().into_owned());
            a.extend(["--model-dir".into(), dir, "--model-name".into(), name]);
            a.extend(["--max-seq-len".into(), m.ctx.to_string()]);
        }
        _ => {
            a.extend(["-m".into(), p]);
            if let Some(mm) = mmproj {
                a.extend(["--mmproj".into(), mm.display().to_string()]);
            }
            a.extend(["-c".into(), m.launch_ctx().to_string()]);
            a.extend(m.flags.iter().cloned());
            if let Some(n) = m.parallel {
                a.extend(["-np".into(), n.to_string()]);
            }
        }
    }
    a
}

/// What an entry takes of the budget: its footprint without the headroom, which the budget
/// leaves out already.
pub(super) fn planned_bytes(m: &Model, footprint_gb: f64, headroom: u64) -> u64 {
    gb_to_bytes(footprint_gb).saturating_sub(headroom * u64::from(m.gpu_count()))
}

/// The largest context the planner fits on this machine for a lockfile entry: the plan's
/// default context, with the entry's runtime and slots. The proxy names it when it refuses
/// a prompt that is too long (ADR 0028). `None` when the model does not fit at all.
fn max_ctx(
    m: &Model,
    info: &loadmaster_model::ModelInfo,
    snap: &loadmaster_hw::HwSnapshot,
    gpu: &loadmaster_hw::Gpu,
) -> Option<u32> {
    let req = loadmaster_plan::PlanRequest {
        runtime: loadmaster_lock::runtime(&m.runtime)?,
        parallel: m
            .parallel
            .map(loadmaster_plan::Parallel::Slots)
            .unwrap_or_default(),
        ..Default::default()
    };
    loadmaster_plan::plan(info, snap, gpu, &req)
        .ok()
        .map(|p| p.ctx)
}

/// How long the models outside a group must be unused before the group returns. Long enough
/// for the next message of a short exchange to find its model still loaded.
const GROUP_RETURN: Duration = Duration::from_secs(10);

/// The lockfile group `name`, when it fits this machine's budget.
fn active_group(
    lock: &Lockfile,
    name: &str,
    specs: &[ModelSpec],
    budget: u64,
) -> anyhow::Result<Group> {
    let Some(g) = lock.group(name) else {
        let known: Vec<&str> = lock.groups.iter().map(|g| g.name.as_str()).collect();
        bail!(
            "no group `{name}` in models.lock ({}); `loadmaster plan MODEL MODEL --group {name}` writes one",
            if known.is_empty() {
                "it has none".to_owned()
            } else {
                format!("it has {}", known.join(", "))
            }
        );
    };
    let need: u64 = specs
        .iter()
        .filter(|s| g.models.contains(&s.name))
        .map(|s| s.bytes)
        .sum();
    if need > budget {
        bail!(
            "group `{name}` needs {} but the budget is {}; plan it again: `loadmaster plan {} --group {name}`",
            gib(need),
            gib(budget),
            g.models.join(" ")
        );
    }
    Ok(Group {
        name: g.name.clone(),
        models: g.models.clone(),
        return_after: GROUP_RETURN,
    })
}

/// What to load at the start: the group, then `keep_warm` models. With a group, a
/// `keep_warm` model outside it is loaded only when it fits beside the group.
fn preload(specs: &[ModelSpec], group: Option<&Group>, budget: u64) -> Vec<String> {
    let Some(g) = group else {
        let warm = specs.iter().filter(|s| s.keep_warm);
        return warm.map(|s| s.name.clone()).collect();
    };
    let (members, others): (Vec<_>, Vec<_>) =
        specs.iter().partition(|s| g.models.contains(&s.name));
    let mut held: u64 = members.iter().map(|s| s.bytes).sum();
    let mut out: Vec<String> = members.iter().map(|s| s.name.clone()).collect();
    for s in others {
        if s.keep_warm && held + s.bytes <= budget {
            held += s.bytes;
            out.push(s.name.clone());
        }
    }
    out
}

pub fn up(args: UpArgs) -> anyhow::Result<ExitCode> {
    if args.hw.pretend.is_some() {
        anyhow::bail!(
            "--pretend is for planning; `up` runs models on this machine's real hardware"
        );
    }
    let lock = Lockfile::load(&args.lock.lock)?;
    let snap = super::snapshot(&args.hw)?;
    let gpu = super::pick_gpu(&snap, "auto")?;
    if gpu.name != lock.host.gpu {
        eprintln!(
            "warning: models.lock was planned on {} but this machine has {}; footprints may not hold",
            lock.host.gpu, gpu.name
        );
    }
    let headroom = gb_to_bytes(lock.host.headroom_gb);
    // On unified memory the GPU side is RAM too: the budget is also capped by free RAM.
    let usable = match gpu.memory {
        MemoryKind::Unified if snap.host.available_bytes > 0 => {
            gpu.usable_bytes.min(snap.host.available_bytes + headroom)
        }
        _ => gpu.usable_bytes,
    };
    let mut budget = usable.saturating_sub(headroom);
    // Several NVIDIA GPUs: llama.cpp splits each model across all of them, so they are one
    // pool here. Which model sits on which GPU is not modelled (ADR 0012).
    let (_, others) = super::pick_gpus(&snap, "auto")?;
    if !others.is_empty() {
        budget += others
            .iter()
            .map(|g| g.usable_bytes.saturating_sub(headroom))
            .sum::<u64>();
        eprintln!(
            "warning: {} GPUs treated as one {} pool; per-GPU placement is not modelled, so evictions may free the wrong card",
            others.len() + 1,
            loadmaster_plan::gib(budget)
        );
    }

    let logs = super::state_dir().join("logs");
    let mut stores = Stores::default();
    let mut specs = Vec::new();
    let mut targets = Vec::new();
    let mut problems = Vec::new();
    let mut contexts = Vec::new();
    for m in &lock.models {
        let Some(footprint) = m.footprint_gb else {
            problems.push(format!(
                "{}: no footprint_gb; run `loadmaster plan --update {}`",
                m.name, m.name
            ));
            continue;
        };
        let info = match stores.resolve(&m.source) {
            Ok(i) => i,
            Err(e) => {
                problems.push(format!("{}: {e}", m.name));
                continue;
            }
        };
        let mmproj = match &m.mmproj {
            Some(src) if Path::new(src).exists() => Some(PathBuf::from(src)),
            Some(_) => info.mmproj.as_ref().map(|mm| mm.path.clone()),
            None => None,
        };
        targets.push(super::verify::Target {
            name: m.name.clone(),
            template_blake3: info.chat_template.as_ref().map(|t| t.blake3.clone()),
            quant: info.quant.to_string(),
            embedding: info.is_embedding(),
        });
        let env = m
            .env
            .iter()
            .filter_map(|e| e.split_once('=').map(|(k, v)| (k.to_owned(), v.to_owned())))
            .collect();
        contexts.push(loadmaster_serve::context::Entry {
            name: m.name.clone(),
            // The same weights on the same runtime: a request may move between them.
            family: format!("{} {}", m.runtime, m.source),
            ctx: m.slot_ctx(),
            max_ctx: max_ctx(m, &info, &snap, &gpu),
        });
        specs.push(ModelSpec {
            name: m.name.clone(),
            launch: LaunchSpec {
                argv: launch_argv(m, &info.path, mmproj),
                env,
                log: logs.join(format!("{}.log", m.name)),
                ready_path: "/health".into(),
            },
            bytes: planned_bytes(m, footprint, headroom),
            keep_warm: m.keep_warm,
            idle_unload: m.idle_unload_s.map(Duration::from_secs),
        });
    }
    if !problems.is_empty() {
        bail!("cannot start:\n  {}", problems.join("\n  "));
    }

    let routes = Routes {
        by_name: lock
            .models
            .iter()
            .flat_map(|m| {
                std::iter::once(&m.name)
                    .chain(&m.aliases)
                    .map(move |n| (n.clone(), m.name.clone()))
            })
            .collect(),
        listed: lock.models.iter().map(|m| m.name.clone()).collect(),
    };
    let opts = Options {
        budget,
        load_timeout: Duration::from_secs(lock.proxy.load_timeout_s),
        idle_unload: Duration::from_secs(lock.proxy.idle_unload_s),
        max_restarts: 3,
        backoff: Duration::from_secs(1),
        stop_grace: Duration::from_secs(10),
    };
    let group = match &args.group {
        Some(name) => Some(active_group(&lock, name, &specs, budget)?),
        None => None,
    };
    let preload = preload(&specs, group.as_ref(), budget);
    let queue = QueueOptions {
        group,
        timeout: lock.proxy.queue_timeout_s.map(Duration::from_secs),
        slots: lock
            .models
            .iter()
            // The proxy sends a backend no more requests than it has slots (ADR 0026).
            .filter_map(|m| Some((m.name.clone(), m.slots()?)))
            .collect(),
    };
    let context_table = loadmaster_serve::context::Table {
        mode: match lock.proxy.context_fit {
            loadmaster_lock::ContextFit::Route => loadmaster_serve::context::Mode::Route,
            loadmaster_lock::ContextFit::Reject => loadmaster_serve::context::Mode::Reject,
            loadmaster_lock::ContextFit::Off => loadmaster_serve::context::Mode::Off,
        },
        entries: contexts,
    };
    let listen = lock.proxy.listen.clone();
    let verify = args.verify;
    let lock_path = args.lock.lock.clone();
    let start = Start {
        listen: listen.clone(),
        models: lock
            .models
            .iter()
            .zip(&specs)
            .zip(&targets)
            .map(|((m, spec), target)| StartModel {
                name: m.name.clone(),
                ctx: m.slot_ctx(),
                slots: m.slots(),
                bytes: spec.bytes,
                embedding: target.embedding,
            })
            .collect(),
        budget,
        gpu: gpu.name.clone(),
        logs: ui::tilde(&logs.display().to_string()),
        preload_why: match &args.group {
            _ if verify => "to check each one, --verify".to_owned(),
            Some(g) => format!("group {g}"),
            None => "keep_warm".to_owned(),
        },
        preload: if verify {
            lock.models.iter().map(|m| m.name.clone()).collect()
        } else {
            preload.clone()
        },
        lock_arg: if lock_path == Path::new(loadmaster_lock::FILE_NAME) {
            String::new()
        } else {
            let file = lock_path.display().to_string();
            format!(" --lock {}", loadmaster_plan::emit::shell_join(&[file]))
        },
    };
    let quiet = args.quiet;

    runtime()?.block_on(async move {
        let listener = tokio::net::TcpListener::bind(&listen)
            .await
            .with_context(|| format!("binding {listen} (is another `loadmaster up` running?)"))?;
        let sup = Supervisor::with_queue(opts, queue, specs);
        sup.set_context_table(context_table);
        let look = Look {
            quiet,
            url: text::url(&listen),
            names: text::name_width(sup.names()),
        };
        let watched = std::sync::Arc::clone(&sup);
        let console = Console::start(look, move || watched.activity());
        let out = console.reporter();
        out.text(if quiet {
            text::start_line(&start)
        } else {
            text::start_block(&start, ui::stderr_style())
        });
        let events = console.reporter();
        sup.set_events(Box::new(move |e| events.event(e)));
        if let Some(why) = loadmaster_hw::sample::unsupported().filter(|_| !quiet) {
            out.text(format!("note: {why}\n"));
        }
        if verify {
            tokio::spawn(super::verify::run(
                std::sync::Arc::clone(&sup),
                targets,
                listen.clone(),
                lock_path,
                out.clone(),
            ));
        }
        // The history goes to the state database. A database that cannot be opened is
        // not a reason to refuse to serve.
        let history = loadmaster_state::locate(None, |k| std::env::var(k).ok())
            .and_then(|path| loadmaster_state::Db::open(&path));
        let history = match history {
            Ok(db) => Some(db),
            Err(e) => {
                out.text(format!("warning: no history will be recorded: {e}\n"));
                None
            }
        };
        let served =
            loadmaster_serve::serve_recording(listener, sup, routes, preload, history).await;
        if served.is_ok() && !quiet {
            out.text("loadmaster: stopped\n");
        }
        console.finish();
        served?;
        anyhow::Ok(())
    })?;
    Ok(ExitCode::SUCCESS)
}

fn base_url(lock_path: &Path) -> anyhow::Result<String> {
    let lock = Lockfile::load(lock_path)?;
    Ok(format!("http://{}", lock.proxy.listen))
}

pub(super) async fn admin(
    lock_path: &Path,
    method: reqwest::Method,
    path: &str,
) -> anyhow::Result<Value> {
    let url = format!("{}{path}", base_url(lock_path)?);
    let resp = reqwest::Client::new()
        .request(method, &url)
        .send()
        .await
        .with_context(|| {
            format!("no supervisor answering at {url}; is `loadmaster up` running?")
        })?;
    let status = resp.status();
    let body: Value = resp.json().await.unwrap_or(Value::Null);
    if !status.is_success() {
        bail!(
            "{}",
            body["error"]["message"].as_str().unwrap_or(status.as_str())
        );
    }
    Ok(body)
}

pub fn down(lock_path: &Path) -> anyhow::Result<ExitCode> {
    let v = runtime()?.block_on(admin(
        lock_path,
        reqwest::Method::POST,
        "/loadmaster/shutdown",
    ))?;
    match (v["in_flight"].as_u64(), v["grace_s"].as_u64()) {
        (Some(n @ 1..), Some(grace)) => println!(
            "stopping · waits up to {grace} s for {}",
            text::plural(n as usize, "response")
        ),
        _ => println!("stopping"),
    }
    Ok(ExitCode::SUCCESS)
}

pub fn swap(lock_path: &Path, name: &str) -> anyhow::Result<ExitCode> {
    let v = runtime()?.block_on(admin(
        lock_path,
        reqwest::Method::POST,
        &format!("/loadmaster/swap/{name}"),
    ))?;
    println!("{} is ready", v["ready"].as_str().unwrap_or(name));
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(toml: &str) -> Model {
        let text = format!(
            "version = 1\n[host]\ngpu = \"g\"\nvram_gb = 24.0\nheadroom_gb = 1.0\n[[model]]\nname = \"m\"\nsource = \"m.gguf\"\nruntime = \"llama.cpp\"\nruntime_bin = \"llama-server\"\nctx = 8192\n{toml}\n"
        );
        let lock: Lockfile = toml::from_str(&text).unwrap();
        lock.models[0].clone()
    }

    /// ADR 0027: an entry with `parallel` starts llama-server with the context of every
    /// slot and the slot count; an entry without it starts as before.
    #[test]
    fn a_backend_starts_with_the_slots_its_entry_records() {
        let m = entry("parallel = 4\nflags = [\"-ngl\", \"37\"]");
        assert_eq!(
            launch_argv(&m, Path::new("m.gguf"), None),
            [
                "llama-server",
                "-m",
                "m.gguf",
                "-c",
                "32768",
                "-ngl",
                "37",
                "-np",
                "4"
            ]
        );
        let m = entry("flags = [\"-ngl\", \"37\", \"-np\", \"1\"]");
        assert_eq!(
            launch_argv(&m, Path::new("m.gguf"), None),
            [
                "llama-server",
                "-m",
                "m.gguf",
                "-c",
                "8192",
                "-ngl",
                "37",
                "-np",
                "1"
            ]
        );
    }
}
