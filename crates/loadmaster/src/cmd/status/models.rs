//! The model table: state, process, resident memory, restarts and the probe verdict.

use std::collections::HashMap;
use std::fmt::Write;

use loadmaster_plan::gib;

use super::Context;
use crate::cmd::{probe, verify};

pub(super) fn render(cx: &Context) -> String {
    let verdicts: HashMap<&str, &loadmaster_lock::Verify> = cx
        .lock
        .models
        .iter()
        .filter_map(|m| m.verify.as_ref().map(|v| (m.name.as_str(), v)))
        .collect();
    // A verdict holds for the runtime version it was measured on; for running models,
    // compare with what the backend reports now.
    let verdict_cell = |name: &str, port: Option<u64>| -> String {
        let Some(v) = verdicts.get(name) else {
            return "-".into();
        };
        let now = port.and_then(|p| {
            let c = probe::client(&format!("http://127.0.0.1:{p}"), None);
            let d = cx.rt.block_on(loadmaster_probe::detect::detect(&c));
            (d.runtime != "unknown").then(|| verify::runtime_label(&d))
        });
        match (now, &v.runtime_version) {
            (Some(now), Some(then)) if now != *then => {
                format!(
                    "{} (stale: verified on {then}, running {now}; re-run `up --verify`)",
                    v.verdict
                )
            }
            _ => v.verdict.clone(),
        }
    };
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{:<28} {:<9} {:>7} {:>6} {:>10} {:>8}  {:<8}",
        "NAME", "STATE", "PID", "PORT", "RESIDENT", "RESTARTS", "VERIFY"
    );
    for s in cx.models {
        let name = s["name"].as_str().unwrap_or("?");
        let _ = writeln!(
            out,
            "{:<28} {:<9} {:>7} {:>6} {:>10} {:>8}  {:<8}",
            name,
            s["state"].as_str().unwrap_or("?"),
            s["pid"].as_u64().map_or("-".into(), |p| p.to_string()),
            s["port"].as_u64().map_or("-".into(), |p| p.to_string()),
            gib(s["resident_bytes"].as_u64().unwrap_or(0)),
            s["restarts"].as_u64().unwrap_or(0),
            verdict_cell(name, s["port"].as_u64()),
        );
        if s["state"] == "failed" {
            let _ = writeln!(
                out,
                "  {}; log: {}",
                s["error"].as_str().unwrap_or("failed"),
                s["log"].as_str().unwrap_or("?")
            );
        }
    }
    out
}
