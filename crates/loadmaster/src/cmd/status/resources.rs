//! What each loaded model uses now: measured memory next to the planned footprint, GPU
//! memory, CPU and GPU use, then a total and the machine (ADR 0020). A number that the
//! platform cannot give is printed as `unknown`. With no model sampled, the section prints
//! nothing.

use std::fmt::Write;

use loadmaster_plan::gib;
use serde_json::Value;

use super::Context;

const UNKNOWN: &str = "unknown";

fn bytes(v: Option<u64>) -> String {
    v.map_or(UNKNOWN.into(), gib)
}

fn percent(v: Option<f64>) -> String {
    v.map_or(UNKNOWN.into(), |p| format!("{p:.0}%"))
}

/// The sum, or unknown when any part is unknown: a partial sum would be a guess.
fn sum<T: std::iter::Sum<T>>(parts: impl Iterator<Item = Option<T>>) -> Option<T> {
    parts.sum()
}

pub(super) fn render(cx: &Context) -> String {
    render_on(cx, loadmaster_hw::sample::unsupported())
}

/// `unsupported`: why this platform has no sampler, when it has none.
fn render_on(cx: &Context, unsupported: Option<&str>) -> String {
    let rows: Vec<(&str, &Value, u64)> = cx
        .models
        .iter()
        .filter(|m| m["resources"]["sampled"] == true)
        .map(|m| {
            (
                m["name"].as_str().unwrap_or("?"),
                &m["resources"],
                m["resident_bytes"].as_u64().unwrap_or(0),
            )
        })
        .collect();
    if rows.is_empty() {
        // With a model loaded and no sampler, say why the section is not there. A server
        // from before 0.4.0 sends no `resources` at all, and gets no note.
        let loaded = cx
            .models
            .iter()
            .any(|m| m["state"] == "ready" && m["resources"]["sampled"] == false);
        return match unsupported {
            Some(why) if loaded => format!("\nRESOURCES  not measured: {why}\n"),
            _ => String::new(),
        };
    }
    let mut out = String::from("\n");
    let line = |out: &mut String, cells: [&str; 6]| {
        let _ = writeln!(
            out,
            "{:<28} {:>10} {:>10} {:>10} {:>8} {:>8}",
            cells[0], cells[1], cells[2], cells[3], cells[4], cells[5]
        );
    };
    line(
        &mut out,
        ["RESOURCES", "MEMORY", "GPU MEM", "PLANNED", "CPU", "GPU"],
    );
    for (name, r, planned) in &rows {
        line(
            &mut out,
            [
                name,
                &bytes(r["memory_bytes"].as_u64()),
                &bytes(r["gpu_memory_bytes"].as_u64()),
                &gib(*planned),
                &percent(r["cpu_percent"].as_f64()),
                &percent(r["gpu_percent"].as_f64()),
            ],
        );
    }
    let memory = sum(rows.iter().map(|(_, r, _)| r["memory_bytes"].as_u64()));
    let gpu_memory = sum(rows.iter().map(|(_, r, _)| r["gpu_memory_bytes"].as_u64()));
    line(
        &mut out,
        [
            "total",
            &bytes(memory),
            &bytes(gpu_memory),
            &gib(rows.iter().map(|(_, _, planned)| planned).sum()),
            &percent(sum(rows.iter().map(|(_, r, _)| r["cpu_percent"].as_f64()))),
            &percent(sum(rows.iter().map(|(_, r, _)| r["gpu_percent"].as_f64()))),
        ],
    );
    // The machine: capacity, what is in use, and how much of that is not the models.
    let machine = &rows[0].1["machine"];
    let split = |used: u64, models: Option<u64>| match models {
        Some(m) => format!(
            "models {}, other processes {}",
            gib(m),
            gib(used.saturating_sub(m))
        ),
        None => "the models' share is unknown".to_owned(),
    };
    if let (Some(total), Some(used)) = (
        machine["memory_total_bytes"].as_u64(),
        machine["memory_used_bytes"].as_u64(),
    ) {
        let _ = writeln!(
            out,
            "{:<28} memory {} of {} in use ({}){}",
            "machine",
            gib(used),
            gib(total),
            split(used, memory),
            machine["cpus"]
                .as_u64()
                .map_or(String::new(), |n| format!(", {n} CPUs")),
        );
    }
    for g in machine["gpus"].as_array().into_iter().flatten() {
        let label = format!("gpu {}", g["index"].as_u64().unwrap_or(0));
        let name = g["name"].as_str().unwrap_or("?");
        let use_now = match g["percent"].as_f64() {
            Some(p) => format!("{p:.0}% in use"),
            None => "use unknown".to_owned(),
        };
        let _ = match (g["total_bytes"].as_u64(), g["used_bytes"].as_u64()) {
            (Some(total), Some(used)) => writeln!(
                out,
                "{label:<28} {name}: memory {} of {} in use ({}), {use_now}",
                gib(used),
                gib(total),
                split(used, gpu_memory),
            ),
            // Unified memory: the GPU's memory is the machine's memory above.
            _ => writeln!(
                out,
                "{label:<28} {name}: memory is shared with the system, {use_now}"
            ),
        };
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(models: &Value) -> String {
        text_on(models, None)
    }

    fn text_on(models: &Value, unsupported: Option<&str>) -> String {
        let lock: loadmaster_lock::Lockfile =
            toml::from_str("version = 1\n[host]\ngpu = \"g\"\nvram_gb = 24.0\nheadroom_gb = 1.0\n")
                .unwrap();
        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let cx = Context {
            models: models.as_array().unwrap(),
            lock: &lock,
            rt: &rt,
        };
        render_on(&cx, unsupported)
    }

    #[test]
    fn a_platform_with_no_sampler_says_so_once_a_model_is_loaded() {
        let why = Some("no sampler here");
        let loaded = serde_json::json!([
            {"name": "a", "state": "ready", "resources": {"sampled": false}},
            {"name": "b", "state": "stopped", "resources": {"sampled": false}},
        ]);
        assert_eq!(
            text_on(&loaded, why),
            "\nRESOURCES  not measured: no sampler here\n"
        );
        // Nothing loaded: nothing to measure, on any platform.
        let stopped = serde_json::json!([
            {"name": "b", "state": "stopped", "resources": {"sampled": false}},
        ]);
        assert_eq!(text_on(&stopped, why), "");
        // An older server, which samples nothing on any platform.
        let old = serde_json::json!([{"name": "a", "state": "ready"}]);
        assert_eq!(text_on(&old, why), "");
        // Where the sampler works, the first sample is just not there yet.
        assert_eq!(text(&loaded), "");
        assert_eq!(loadmaster_hw::sample::unsupported().is_none(), cfg!(unix));
    }

    #[test]
    fn a_row_per_loaded_model_a_total_and_the_machine() {
        let machine = serde_json::json!({
            "memory_total_bytes": 64u64 << 30, "memory_used_bytes": 20u64 << 30, "cpus": 16,
            "gpus": [{"index": 0, "name": "RTX 4090", "total_bytes": 24u64 << 30,
                "used_bytes": 16u64 << 30, "percent": 87.0}],
        });
        let models = serde_json::json!([
            {"name": "alpha", "resident_bytes": 10u64 << 30, "resources": {"sampled": true,
                "memory_bytes": 3u64 << 30, "gpu_memory_bytes": 9u64 << 30,
                "cpu_percent": 312.4, "gpu_percent": 80.0, "processes": 1, "machine": machine}},
            {"name": "beta", "resident_bytes": 5u64 << 30, "resources": {"sampled": true,
                "memory_bytes": 1u64 << 30, "gpu_memory_bytes": 5u64 << 30,
                "cpu_percent": 12.0, "gpu_percent": 7.0, "processes": 2, "machine": machine}},
            {"name": "stopped", "resident_bytes": 0, "resources": {"sampled": false}},
            {"name": "old-server"},
        ]);
        let expected = concat!(
            "\n",
            "RESOURCES                        MEMORY    GPU MEM    PLANNED      CPU      GPU\n",
            "alpha                          3.00 GiB   9.00 GiB  10.00 GiB     312%      80%\n",
            "beta                           1.00 GiB   5.00 GiB   5.00 GiB      12%       7%\n",
            "total                          4.00 GiB  14.00 GiB  15.00 GiB     324%      87%\n",
            "machine                      memory 20.00 GiB of 64.00 GiB in use (models 4.00 GiB, other processes 16.00 GiB), 16 CPUs\n",
            "gpu 0                        RTX 4090: memory 16.00 GiB of 24.00 GiB in use (models 14.00 GiB, other processes 2.00 GiB), 87% in use\n",
        );
        assert_eq!(text(&models), expected, "\n{}", text(&models));
    }

    #[test]
    fn what_the_platform_cannot_give_is_unknown_not_a_guess() {
        // Apple Silicon: memory and CPU per process, nothing per process on the GPU. The
        // first sample of `beta` has no CPU percent yet, so the CPU total is unknown too.
        let machine = serde_json::json!({
            "memory_total_bytes": 48u64 << 30, "memory_used_bytes": 30u64 << 30, "cpus": 14,
            "gpus": [{"index": 0, "name": "Apple M4 Pro", "total_bytes": 48u64 << 30,
                "used_bytes": null, "percent": null}],
        });
        let models = serde_json::json!([
            {"name": "alpha", "resident_bytes": 6u64 << 30, "resources": {"sampled": true,
                "memory_bytes": 5u64 << 30, "gpu_memory_bytes": null, "cpu_percent": 250.0,
                "gpu_percent": null, "processes": 1, "machine": machine}},
            {"name": "beta", "resident_bytes": 2u64 << 30, "resources": {"sampled": true,
                "memory_bytes": 2u64 << 30, "gpu_memory_bytes": null, "cpu_percent": null,
                "gpu_percent": null, "processes": 1, "machine": machine}},
        ]);
        let expected = concat!(
            "\n",
            "RESOURCES                        MEMORY    GPU MEM    PLANNED      CPU      GPU\n",
            "alpha                          5.00 GiB    unknown   6.00 GiB     250%  unknown\n",
            "beta                           2.00 GiB    unknown   2.00 GiB  unknown  unknown\n",
            "total                          7.00 GiB    unknown   8.00 GiB  unknown  unknown\n",
            "machine                      memory 30.00 GiB of 48.00 GiB in use (models 7.00 GiB, other processes 23.00 GiB), 14 CPUs\n",
            "gpu 0                        Apple M4 Pro: memory is shared with the system, use unknown\n",
        );
        assert_eq!(text(&models), expected, "\n{}", text(&models));
        // Nothing sampled: nothing printed.
        let none = serde_json::json!([{"name": "a", "resources": {"sampled": false}}]);
        assert_eq!(text(&none), "");
    }
}
