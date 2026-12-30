//! The request queue (ADR 0026): who waits for which model, for how long, and how long
//! requests waited before.

use std::fmt::Write;

use serde_json::Value;

use super::Context;

/// Milliseconds as seconds: `0.25s`, `12.0s`.
fn seconds(ms: &Value) -> String {
    let s = ms.as_u64().unwrap_or(0) as f64 / 1000.0;
    if s < 10.0 {
        format!("{s:.2}s")
    } else {
        format!("{s:.1}s")
    }
}

pub(super) fn render(cx: &Context) -> String {
    // A server from before the queue has no numbers to show.
    if !cx.models.iter().any(|s| s["queue"]["waiting"].is_u64()) {
        return String::new();
    }
    let mut out = String::new();
    let _ = writeln!(
        out,
        "\n{:<28} {:>7} {:>8} {:>9} {:>5} {:>9} {:>8} {:>8}",
        "QUEUE", "WAITING", "OLDEST", "IN FLIGHT", "SLOTS", "MEAN WAIT", "MAX WAIT", "TIMEOUTS"
    );
    for s in cx.models {
        let q = &s["queue"];
        let waiting = q["waiting"].as_u64().unwrap_or(0);
        let _ = writeln!(
            out,
            "{:<28} {:>7} {:>8} {:>9} {:>5} {:>9} {:>8} {:>8}",
            s["name"].as_str().unwrap_or("?"),
            waiting,
            if waiting == 0 {
                "-".into()
            } else {
                seconds(&q["oldest_wait_ms"])
            },
            s["in_flight"].as_u64().unwrap_or(0),
            s["slots"].as_u64().map_or("-".into(), |n| n.to_string()),
            seconds(&q["wait_ms_mean"]),
            seconds(&q["wait_ms_max"]),
            q["timeouts"].as_u64().unwrap_or(0),
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shows_depth_wait_and_slots_per_model() {
        let lock: loadmaster_lock::Lockfile =
            toml::from_str("version = 1\n[host]\ngpu = \"g\"\nvram_gb = 24.0\nheadroom_gb = 1.0\n")
                .unwrap();
        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let models = serde_json::json!([
            {"name": "alpha", "in_flight": 1, "slots": 1,
             "queue": {"waiting": 3, "oldest_wait_ms": 1250, "served": 7, "wait_ms_mean": 400,
                       "wait_ms_max": 12100, "timeouts": 2}},
            {"name": "beta", "in_flight": 0, "slots": null,
             "queue": {"waiting": 0, "oldest_wait_ms": 0, "served": 0, "wait_ms_mean": 0,
                       "wait_ms_max": 0, "timeouts": 0}},
        ]);
        let cx = Context {
            models: models.as_array().unwrap(),
            lock: &lock,
            rt: &rt,
            style: crate::ui::Style::PLAIN,
            columns: None,
        };
        let expected = concat!(
            "\n",
            "QUEUE                        WAITING   OLDEST IN FLIGHT SLOTS MEAN WAIT MAX WAIT TIMEOUTS\n",
            "alpha                              3    1.25s         1     1     0.40s    12.1s        2\n",
            "beta                               0        -         0     -     0.00s    0.00s        0\n",
        );
        assert_eq!(render(&cx), expected);
    }
}
