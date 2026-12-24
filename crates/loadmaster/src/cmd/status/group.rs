//! The active co-residency group (ADR 0029): its models, and which are loaded now.

use serde_json::Value;

use super::Context;

pub(super) fn render(cx: &Context) -> String {
    let members: Vec<&Value> = cx
        .models
        .iter()
        .filter(|s| s["group"].is_string())
        .collect();
    let Some(name) = members.first().and_then(|s| s["group"].as_str()) else {
        return String::new(); // `up` without --group
    };
    let ready = members.iter().filter(|s| s["state"] == "ready").count();
    let list: Vec<String> = members
        .iter()
        .map(|s| {
            let model = s["name"].as_str().unwrap_or("?");
            match s["state"].as_str() {
                Some("ready") => model.to_owned(),
                state => format!("{model} ({})", state.unwrap_or("?")),
            }
        })
        .collect();
    format!(
        "\nGROUP {name} is active, {ready} of {} ready: {}\n",
        members.len(),
        list.join(", ")
    )
}
