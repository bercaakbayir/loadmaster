//! Live traffic per model: requests in flight, generation speed and time to the first
//! token, with a total (ADR 0019). A model with no traffic since `up` started has no row,
//! and with no rows the section prints nothing.

use std::fmt::Write;

use serde_json::Value;

use super::Context;

fn speed(v: f64) -> String {
    if v >= 100.0 {
        format!("{v:.0}")
    } else {
        format!("{v:.1}")
    }
}

pub(super) fn render(cx: &Context) -> String {
    let rows: Vec<(&str, &Value)> = cx
        .models
        .iter()
        .map(|m| (m["name"].as_str().unwrap_or("?"), &m["traffic"]))
        .filter(|(_, t)| {
            t["requests"].as_u64().unwrap_or(0) > 0 || t["requests_total"].as_u64().unwrap_or(0) > 0
        })
        .collect();
    if rows.is_empty() {
        return String::new();
    }
    let mut out = String::new();
    let line = |out: &mut String, cells: [&str; 6]| {
        let _ = writeln!(
            out,
            "{:<28} {:>8} {:>12} {:>10} {:>12} {:>11}",
            cells[0], cells[1], cells[2], cells[3], cells[4], cells[5]
        );
    };
    out.push('\n');
    line(
        &mut out,
        [
            "TRAFFIC",
            "REQUESTS",
            "TOK/S",
            "AVG TOK/S",
            "FIRST TOKEN",
            "TOKENS OUT",
        ],
    );
    let (mut requests, mut tokens, mut live_sum, mut any_live) = (0, 0, 0.0, false);
    for (name, t) in rows {
        let in_flight = t["requests"].as_u64().unwrap_or(0);
        let out_tokens = t["gen_tokens_total"].as_u64().unwrap_or(0);
        // A live number while the model generates; else the last one, marked as such.
        let now = match (t["tok_s"].as_f64(), t["last_tok_s"].as_f64()) {
            (Some(v), _) if t["live"] == true => {
                live_sum += v;
                any_live = true;
                format!("{} live", speed(v))
            }
            (_, Some(v)) => format!("{} last", speed(v)),
            _ => "-".into(),
        };
        requests += in_flight;
        tokens += out_tokens;
        line(
            &mut out,
            [
                name,
                &in_flight.to_string(),
                &now,
                &t["avg_tok_s"].as_f64().map_or("-".into(), speed),
                &t["last_ttft_ms"]
                    .as_f64()
                    .map_or("-".into(), |ms| format!("{ms:.0} ms")),
                &out_tokens.to_string(),
            ],
        );
    }
    let total = if any_live {
        format!("{} live", speed(live_sum))
    } else {
        "-".into()
    };
    line(
        &mut out,
        [
            "total",
            &requests.to_string(),
            &total,
            "",
            "",
            &tokens.to_string(),
        ],
    );
    // No spaces at the end of a line.
    out.lines().map(|l| format!("{}\n", l.trim_end())).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_and_idle_models_and_a_total() {
        let lock: loadmaster_lock::Lockfile =
            toml::from_str("version = 1\n[host]\ngpu = \"g\"\nvram_gb = 24.0\nheadroom_gb = 1.0\n")
                .unwrap();
        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let models = serde_json::json!([
            {"name": "alpha", "traffic": {"live": true, "requests": 2, "tok_s": 83.1,
                "last_tok_s": 41.0, "avg_tok_s": 40.2, "last_ttft_ms": 35.4,
                "requests_total": 7, "gen_tokens_total": 12800}},
            {"name": "beta", "traffic": {"live": true, "requests": 1, "tok_s": 120.0,
                "last_tok_s": null, "avg_tok_s": null, "last_ttft_ms": null,
                "requests_total": 0, "gen_tokens_total": 0}},
            {"name": "idle", "traffic": {"live": false, "requests": 0, "tok_s": null,
                "last_tok_s": 41.0, "avg_tok_s": 40.8, "last_ttft_ms": 36.0,
                "requests_total": 2, "gen_tokens_total": 256}},
            {"name": "waiting", "traffic": {"live": false, "requests": 1, "tok_s": null,
                "last_tok_s": null, "avg_tok_s": null, "last_ttft_ms": null,
                "requests_total": 0, "gen_tokens_total": 0}},
            {"name": "never-used", "traffic": {"live": false, "requests": 0, "tok_s": null,
                "requests_total": 0, "gen_tokens_total": 0}},
            {"name": "old-server"},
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
            "TRAFFIC                      REQUESTS        TOK/S  AVG TOK/S  FIRST TOKEN  TOKENS OUT\n",
            "alpha                               2    83.1 live       40.2        35 ms       12800\n",
            "beta                                1     120 live          -            -           0\n",
            "idle                                0    41.0 last       40.8        36 ms         256\n",
            "waiting                             1            -          -            -           0\n",
            "total                               4     203 live                               13056\n",
        );
        assert_eq!(render(&cx), expected, "\n{}", render(&cx));
        // No traffic at all: the section prints nothing.
        let none = serde_json::json!([{"name": "never-used", "traffic": {"requests": 0}}]);
        let cx = Context {
            models: none.as_array().unwrap(),
            lock: &lock,
            rt: &rt,
            style: crate::ui::Style::PLAIN,
            columns: None,
        };
        assert_eq!(render(&cx), "");
    }
}
