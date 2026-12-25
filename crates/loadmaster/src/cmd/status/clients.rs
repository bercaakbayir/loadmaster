//! Requests per project and model since `up` started (ADR 0037). With no requests yet the
//! section prints nothing.

use std::fmt::Write;

use serde_json::Value;

use super::Context;

pub(super) fn render(cx: &Context) -> String {
    let mut rows: Vec<(&str, &str, &Value)> = cx
        .models
        .iter()
        .flat_map(|m| {
            let model = m["name"].as_str().unwrap_or("?");
            m["projects"]
                .as_array()
                .into_iter()
                .flatten()
                .map(move |p| (p["project"].as_str().unwrap_or("?"), model, p))
        })
        .collect();
    if rows.is_empty() {
        return String::new();
    }
    rows.sort_by_key(|(project, model, _)| (*project, *model));
    let mut out = String::new();
    let _ = writeln!(
        out,
        "\n{:<28} {:<28} {:>8} {:>7} {:>10} {:>10}",
        "PROJECT", "MODEL", "REQUESTS", "ERRORS", "TOKENS IN", "TOKENS OUT"
    );
    for (project, model, p) in rows {
        let n = |key: &str| p[key].as_u64().unwrap_or(0);
        let _ = writeln!(
            out,
            "{project:<28} {model:<28} {:>8} {:>7} {:>10} {:>10}",
            n("requests"),
            n("errors"),
            n("prompt_tokens"),
            n("gen_tokens")
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_row_per_project_and_model() {
        let lock: loadmaster_lock::Lockfile =
            toml::from_str("version = 1\n[host]\ngpu = \"g\"\nvram_gb = 24.0\nheadroom_gb = 1.0\n")
                .unwrap();
        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let render = |models: Value| {
            render(&Context {
                models: models.as_array().unwrap(),
                lock: &lock,
                rt: &rt,
                style: crate::ui::Style::PLAIN,
                columns: None,
            })
        };
        let shop = |n: u64| {
            serde_json::json!({"project": "shop", "requests": n, "errors": 1,
                "prompt_tokens": 20, "gen_tokens": 100})
        };
        let text = render(serde_json::json!([
            {"name": "beta", "projects": [shop(2)]},
            {"name": "alpha", "projects": [shop(7)]},
            {"name": "idle", "projects": []},
        ]));
        let expected = concat!(
            "\n",
            "PROJECT                      MODEL                        REQUESTS  ERRORS  TOKENS IN TOKENS OUT\n",
            "shop                         alpha                               7       1         20        100\n",
            "shop                         beta                                2       1         20        100\n",
        );
        assert_eq!(text, expected, "\n{text}");
        // An older server, or no requests yet.
        assert_eq!(render(serde_json::json!([{"name": "old"}])), "");
    }
}
