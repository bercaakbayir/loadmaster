//! `gc`: find model files that are on disk more than once across the stores, and get the
//! space back on request (ADR 0024).

use std::io::{IsTerminal, Write};
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::process::ExitCode;

use loadmaster_plan::explain;
use loadmaster_store::gc::{self, Action, Store};

/// Find model files that are on disk more than once, and free the space they waste.
///
/// With no flag, `gc` only lists: the duplicate files across the Hugging Face cache,
/// Ollama, LM Studio and `--path` directories, and the bytes each extra copy wastes.
/// `--link` replaces the extra copies with hard links, so every store keeps its file.
/// `--delete` removes them. Both ask first; `--yes` answers for you.
#[derive(clap::Args)]
pub struct Args {
    /// Extra directories to scan, as for `scan`.
    #[arg(long)]
    path: Vec<PathBuf>,
    /// Replace each extra copy with a hard link to the kept one. No store loses a model.
    #[arg(long, conflicts_with = "delete")]
    link: bool,
    /// Delete each extra copy. The store it was in no longer has the model.
    #[arg(long)]
    delete: bool,
    /// Confirm `--link` or `--delete` without a question. Without it, and with no terminal
    /// to ask on, nothing is changed.
    #[arg(long, short)]
    yes: bool,
    /// The store whose copy stays (default order: hf, ollama, lmstudio, loose).
    #[arg(long, value_enum, value_name = "STORE")]
    keep: Option<Keep>,
    #[arg(long)]
    json: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
enum Keep {
    Hf,
    Ollama,
    Lmstudio,
    Loose,
}

impl From<Keep> for Store {
    fn from(k: Keep) -> Self {
        match k {
            Keep::Hf => Store::Hf,
            Keep::Ollama => Store::Ollama,
            Keep::Lmstudio => Store::LmStudio,
            Keep::Loose => Store::Loose,
        }
    }
}

pub(crate) fn size(bytes: u64) -> String {
    if bytes >= 1 << 30 {
        explain::gib1(bytes)
    } else {
        format!("{:.1} MiB", bytes as f64 / f64::from(1u32 << 20))
    }
}

pub fn run(args: Args) -> anyhow::Result<ExitCode> {
    let action = match (args.link, args.delete) {
        (true, _) => Some(Action::Link),
        (_, true) => Some(Action::Delete),
        _ => None,
    };
    let scan = loadmaster_store::scan(&super::roots(args.path.clone()));
    let keep: Vec<Store> = args.keep.map(Store::from).into_iter().collect();
    let live = std::io::stderr().is_terminal();
    let report = gc::find(&scan, &keep, &mut |path, done, bytes| {
        if live && done == 0 && bytes >= 1 << 30 {
            eprintln!("hashing {} ({})", path.display(), size(bytes));
        }
        ControlFlow::Continue(())
    })
    .expect("nothing stops the search");

    if !args.json {
        crate::ui::print(&table(&report, action));
    }
    let Some(action) = action.filter(|_| !report.duplicates.is_empty()) else {
        if args.json {
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "duplicates": report.duplicates,
                    "wasted_bytes": report.wasted_bytes,
                    "unreadable": unreadable(&report),
                    "action": "none",
                }))?
            );
        }
        return Ok(ExitCode::SUCCESS);
    };
    let extra: usize = report.duplicates.iter().map(|g| g.copies.len() - 1).sum();
    let what = match action {
        Action::Link => format!("Replace {extra} file(s) with hard links"),
        Action::Delete => format!("Delete {extra} file(s)"),
    };
    if !args.yes && !confirm(&format!("{what}, freeing {}?", size(report.wasted_bytes)))? {
        anyhow::bail!("nothing was changed; pass --yes to confirm");
    }
    let outcomes: Vec<gc::Outcome> = report
        .duplicates
        .iter()
        .flat_map(|g| gc::reclaim(g, action))
        .collect();
    let freed: u64 = outcomes.iter().map(|o| o.freed_bytes).sum();
    let failed = outcomes.iter().filter(|o| o.error.is_some()).count();
    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "duplicates": report.duplicates,
                "wasted_bytes": report.wasted_bytes,
                "unreadable": unreadable(&report),
                "action": action,
                "freed_bytes": freed,
                "files": outcomes,
            }))?
        );
    } else {
        let style = crate::ui::style();
        let mut out = String::new();
        for o in &outcomes {
            match &o.error {
                None => out.push_str(&format!(
                    "{} {}\n",
                    match action {
                        Action::Link => "linked ",
                        Action::Delete => "deleted",
                    },
                    o.path.display()
                )),
                Some(e) => out.push_str(&format!(
                    "{} {}: {e}\n",
                    style.yellow("skipped"),
                    o.path.display()
                )),
            }
        }
        out.push_str(&format!("freed {}", size(freed)));
        if failed > 0 {
            out.push_str(&format!(", {failed} file(s) left as they were"));
        }
        out.push('\n');
        crate::ui::print(&out);
    }
    // Something asked for was not done: not a clean result.
    Ok(ExitCode::from(if failed > 0 { 1 } else { 0 }))
}

fn unreadable(report: &gc::Report) -> Vec<serde_json::Value> {
    report
        .unreadable
        .iter()
        .map(|(path, why)| serde_json::json!({"path": path, "reason": why}))
        .collect()
}

/// Ask on the terminal. With no terminal there is nobody to ask: the answer is no.
pub(crate) fn confirm(question: &str) -> anyhow::Result<bool> {
    if !std::io::stdin().is_terminal() {
        return Ok(false);
    }
    eprint!("{question} [y/N]: ");
    let _ = std::io::stderr().flush();
    let mut line = String::new();
    std::io::stdin().read_line(&mut line)?;
    Ok(matches!(line.trim(), "y" | "Y" | "yes"))
}

fn table(report: &gc::Report, action: Option<Action>) -> String {
    let style = crate::ui::style();
    let mut out = String::new();
    if report.duplicates.is_empty() {
        out.push_str("no duplicate model files\n");
    }
    for g in &report.duplicates {
        out.push_str(&format!(
            "{}  ·  {} each  ·  {} copies  ·  {} wasted\n",
            style.bold(&g.copies[0].model),
            size(g.size_bytes),
            g.copies.len(),
            size(g.wasted_bytes)
        ));
        for c in &g.copies {
            let line = format!(
                "  {:<5}  {:<8}  {}",
                if c.keep { "keep" } else { "extra" },
                c.store.name(),
                c.path.display()
            );
            out.push_str(&if c.keep { line } else { style.dim(&line) });
            out.push('\n');
        }
        out.push_str(&style.dim(&format!("  sha256 {}\n\n", g.sha256)));
    }
    for (path, why) in &report.unreadable {
        out.push_str(&format!(
            "{} could not read {}: {why}\n",
            style.yellow("!"),
            path.display()
        ));
    }
    if !report.duplicates.is_empty() {
        out.push_str(&format!(
            "{} duplicate file(s), {} wasted\n",
            report.duplicates.len(),
            size(report.wasted_bytes)
        ));
        if action.is_none() {
            out.push_str(
                "nothing was changed. `loadmaster gc --link` keeps every store working and stores the bytes once; `--delete` removes the extra copies\n",
            );
        }
    }
    out
}
