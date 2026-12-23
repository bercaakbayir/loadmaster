//! How busy each loaded model keeps the CPUs and the GPUs, then a total and the machine (ADR
//! 0020). A number that the platform cannot give is printed as `unknown`. With no model
//! sampled, the section prints nothing. Memory has a section of its own (`memory.rs`).

use std::fmt::Write;

use serde_json::Value;

use super::Context;

const UNKNOWN: &str = "unknown";

fn percent(v: Option<f64>) -> String {
    v.map_or(UNKNOWN.into(), |p| format!("{p:.0}%"))
}

pub(super) fn render(cx: &Context) -> String {
    render_on(cx, loadmaster_hw::sample::unsupported())
}

/// `unsupported`: why this platform has no sampler, when it has none.
fn render_on(cx: &Context, unsupported: Option<&str>) -> String {
    let rows: Vec<(&str, &Value)> = cx
        .models
        .iter()
        .filter(|m| m["resources"]["sampled"] == true)
        .map(|m| {
            let name = m["name"].as_str().unwrap_or("?");
            (name, &m["resources"])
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
    let line = |out: &mut String, name: &str, cpu: &str, gpu: &str| {
        let _ = writeln!(out, "{name:<28} {cpu:>8} {gpu:>8}");
    };
    line(&mut out, "RESOURCES", "CPU", "GPU");
    for (name, r) in &rows {
        let (cpu, gpu) = (r["cpu_percent"].as_f64(), r["gpu_percent"].as_f64());
        line(&mut out, name, &percent(cpu), &percent(gpu));
    }
    // Unknown when any part is unknown: a partial sum would be a guess.
    let sum = |key: &str| -> Option<f64> { rows.iter().map(|(_, r)| r[key].as_f64()).sum() };
    line(
        &mut out,
        "total",
        &percent(sum("cpu_percent")),
        &percent(sum("gpu_percent")),
    );
    let machine = &rows[0].1["machine"];
    if let Some(n) = machine["cpus"].as_u64() {
        let _ = writeln!(out, "{:<28} {n} CPUs, 100% is one of them", "machine");
    }
    for g in machine["gpus"].as_array().into_iter().flatten() {
        let _ = writeln!(
            out,
            "{:<28} {}: {}",
            format!("gpu {}", g["index"].as_u64().unwrap_or(0)),
            g["name"].as_str().unwrap_or("?"),
            match g["percent"].as_f64() {
                Some(p) => format!("{p:.0}% in use"),
                None => "use unknown".to_owned(),
            }
        );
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
            style: crate::ui::Style::PLAIN,
            columns: None,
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
            "RESOURCES                         CPU      GPU\n",
            "alpha                            312%      80%\n",
            "beta                              12%       7%\n",
            "total                            324%      87%\n",
            "machine                      16 CPUs, 100% is one of them\n",
            "gpu 0                        RTX 4090: 87% in use\n",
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
            "RESOURCES                         CPU      GPU\n",
            "alpha                            250%  unknown\n",
            "beta                          unknown  unknown\n",
            "total                         unknown  unknown\n",
            "machine                      14 CPUs, 100% is one of them\n",
            "gpu 0                        Apple M4 Pro: use unknown\n",
        );
        assert_eq!(text(&models), expected, "\n{}", text(&models));
        // Nothing sampled: nothing printed.
        let none = serde_json::json!([{"name": "a", "resources": {"sampled": false}}]);
        assert_eq!(text(&none), "");
    }
}
