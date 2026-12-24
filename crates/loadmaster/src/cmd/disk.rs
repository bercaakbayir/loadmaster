//! `disk`: how much disk the local models take, per volume, store and model (ADR 0038).

use std::fmt::Write;
use std::path::PathBuf;
use std::process::ExitCode;

use loadmaster_probe::time::rfc3339;
use loadmaster_store::usage::{self, Kind, Usage};
use serde_json::{Value, json};

use super::gc::size;
use super::history::table;
use super::local::{self, Known};

/// Show how much disk space the local models take, and how much is free.
///
/// It covers the Hugging Face cache, Ollama, LM Studio and `--path` directories. A file
/// that several models or hard links share counts once. Nothing is changed.
#[derive(clap::Args)]
pub struct Args {
    /// Extra directories to scan, as for `scan`.
    #[arg(long)]
    path: Vec<PathBuf>,
    /// Print the report as JSON.
    #[arg(long)]
    json: bool,
    #[command(flatten)]
    lock: crate::LockArgs,
    #[command(flatten)]
    state: super::StateArgs,
}

fn day(at: Option<i64>) -> String {
    at.map_or("never".into(), |t| rfc3339(t as u64)[..10].to_owned())
}

fn text(u: &Usage, known: &[Known], style: crate::ui::Style) -> String {
    let mut o = String::new();
    let opt = |b: Option<u64>| b.map_or("unknown".into(), size);
    let rows: Vec<Vec<String>> = u
        .volumes
        .iter()
        .map(|v| {
            vec![
                v.volume.mount.display().to_string(),
                size(v.model_bytes),
                opt(v.volume.free_bytes),
                opt(v.volume.total_bytes),
            ]
        })
        .collect();
    table(&mut o, style, &["VOLUME", "MODELS", "FREE", "TOTAL"], &rows);
    o.push('\n');
    let mut rows: Vec<Vec<String>> = u
        .stores
        .iter()
        .map(|s| vec![s.store.name().into(), size(s.bytes), s.models.to_string()])
        .collect();
    let models = u.stores.iter().map(|s| s.models).sum::<usize>();
    rows.push(vec![
        "total".into(),
        size(u.total_bytes),
        models.to_string(),
    ]);
    table(&mut o, style, &["STORE", "SIZE", "MODELS"], &rows);
    if !u.models.is_empty() {
        o.push('\n');
        let rows: Vec<Vec<String>> = u
            .models
            .iter()
            .zip(known)
            .map(|(m, k)| {
                vec![
                    m.name.clone(),
                    m.store.name().into(),
                    size(m.bytes),
                    day(k.last_used),
                    if k.lock.is_empty() {
                        "-".into()
                    } else {
                        k.lock.join(", ")
                    },
                ]
            })
            .collect();
        let head = ["MODEL", "STORE", "SIZE", "LAST USE", "IN LOCK AS"];
        table(&mut o, style, &head, &rows);
        for m in u.models.iter().filter(|m| m.shared_bytes > 0) {
            let line = format!(
                "{} shares {} of its {} with {}; counted once",
                m.name,
                size(m.shared_bytes),
                size(m.size_bytes),
                m.shared_with.join(", ")
            );
            let _ = writeln!(o, "{}", style.dim(&line));
        }
        let _ = writeln!(
            o,
            "{}",
            style.dim("LAST USE is the last request through loadmaster; other use is not seen")
        );
    }
    if !u.other.is_empty() {
        o.push('\n');
        // Refs and texts that a scanned repo leaves: in the totals, and not worth a row.
        let (rows, small): (Vec<_>, Vec<_>) = u
            .other
            .iter()
            .partition(|x| x.bytes >= 1 << 20 || x.kind != Kind::Unlisted);
        let rows: Vec<Vec<String>> = rows
            .iter()
            .map(|x| {
                vec![
                    x.name.clone(),
                    x.store.name().into(),
                    x.kind.name().into(),
                    x.files.to_string(),
                    size(x.bytes),
                ]
            })
            .collect();
        let head = ["OTHER FILES", "STORE", "KIND", "FILES", "SIZE"];
        if !rows.is_empty() {
            table(&mut o, style, &head, &rows);
        }
        if !small.is_empty() {
            let bytes = small.iter().map(|x| x.bytes).sum();
            let n = super::console::text::plural(small.iter().map(|x| x.files).sum(), "small file");
            let line = format!("{n} that no listed model uses: {}", size(bytes));
            let _ = writeln!(o, "{}", style.dim(&line));
        }
        let _ = writeln!(
            o,
            "{}",
            style.dim(
                "unsupported or unreadable: not a model loadmaster can plan · partial: a download that did not finish · unlisted: no listed model uses it"
            )
        );
    }
    // No spaces at the end of a line.
    o.lines().map(|l| format!("{}\n", l.trim_end())).collect()
}

fn to_json(u: &Usage, known: &[Known]) -> anyhow::Result<Value> {
    let mut v = serde_json::to_value(u)?;
    v["disk"] = json!(1);
    for (i, k) in known.iter().enumerate() {
        v["models"][i]["last_used"] = json!(k.last_used.map(|t| rfc3339(t as u64)));
        v["models"][i]["lock"] = json!(k.lock);
    }
    Ok(v)
}

pub fn run(a: Args) -> anyhow::Result<ExitCode> {
    let roots = super::roots(a.path);
    let scan = loadmaster_store::scan(&roots);
    let u = usage::usage(&roots, &scan);
    let lock = local::lockfile(&a.lock.lock)?;
    let last = local::last_used(a.state.open_existing()?.as_ref())?;
    let by_entry = local::known(&scan, lock.as_ref(), &last);
    // In the order of the report. The path and the name together are one entry.
    let known: Vec<Known> = u
        .models
        .iter()
        .map(|m| {
            let same = |e: &loadmaster_store::Entry| e.name == m.name && e.path == m.path;
            let i = scan.entries.iter().position(same);
            i.map(|i| by_entry[i].clone()).unwrap_or_default()
        })
        .collect();
    if a.json {
        println!("{}", serde_json::to_string_pretty(&to_json(&u, &known)?)?);
    } else {
        crate::ui::print(&text(&u, &known, crate::ui::style()));
    }
    Ok(ExitCode::SUCCESS)
}
