//! `status`: what the running supervisor has loaded.
//!
//! The text output is a list of sections, printed in the order of [`SECTIONS`]. Each
//! section has its own file and turns the `/loadmaster/status` answer into text. A feature
//! that adds to the output fills in its own section file and edits nothing else.

mod clients;
mod group;
pub(crate) mod memory;
mod models;
mod queue;
mod resources;
mod traffic;

use std::path::Path;
use std::process::ExitCode;

use loadmaster_lock::Lockfile;
use serde_json::Value;

use super::serve::{admin, runtime};
use crate::ui::{self, Style};

/// What a section renders from.
pub(crate) struct Context<'a> {
    /// The `/loadmaster/status` answer: one object per model.
    pub(crate) models: &'a [Value],
    pub(crate) lock: &'a Lockfile,
    /// For a section that must ask a backend something.
    pub(crate) rt: &'a tokio::runtime::Runtime,
    pub(crate) style: Style,
    /// The width of the terminal, if there is one.
    pub(crate) columns: Option<usize>,
}

/// A section's text, complete lines ending in `\n`. An empty string prints nothing; a
/// section that wants a blank line or a heading before it writes them itself.
type Section = fn(&Context) -> String;

const SECTIONS: [Section; 7] = [
    models::render,
    group::render,
    traffic::render,
    memory::render,
    resources::render,
    queue::render,
    clients::render,
];

pub fn run(lock_path: &Path, json: bool) -> anyhow::Result<ExitCode> {
    let lock = Lockfile::load(lock_path)?;
    let rt = runtime()?;
    let v = rt.block_on(admin(lock_path, reqwest::Method::GET, "/loadmaster/status"))?;
    if json {
        println!("{}", serde_json::to_string_pretty(&v)?);
        return Ok(ExitCode::SUCCESS);
    }
    let cx = Context {
        models: v.as_array().map_or(&[], Vec::as_slice),
        lock: &lock,
        rt: &rt,
        style: ui::style(),
        columns: ui::columns(std::io::stdout()),
    };
    for section in SECTIONS {
        ui::print(&section(&cx));
    }
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The text `status` printed before it was split into sections, byte for byte.
    #[test]
    fn text_output_is_the_model_table() {
        let lock: Lockfile =
            toml::from_str("version = 1\n[host]\ngpu = \"g\"\nvram_gb = 24.0\nheadroom_gb = 1.0\n")
                .unwrap();
        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let models = serde_json::json!([
            {"name": "alpha", "state": "ready", "pid": 4242, "port": 9001,
             "resident_bytes": 2147483648u64, "restarts": 1},
            {"name": "crashy", "state": "failed", "pid": null, "port": null,
             "resident_bytes": 0, "restarts": 3, "error": "exited", "log": "/tmp/crashy.log"},
        ]);
        let cx = Context {
            models: models.as_array().unwrap(),
            lock: &lock,
            rt: &rt,
            style: Style::PLAIN,
            columns: None,
        };
        let text: String = SECTIONS.iter().map(|s| s(&cx)).collect();
        let expected = concat!(
            "NAME                         STATE         PID   PORT   RESIDENT RESTARTS  VERIFY  \n",
            "alpha                        ready        4242   9001   2.00 GiB        1  -       \n",
            "crashy                       failed          -      -   0.00 GiB        3  -       \n",
            "  exited; log: /tmp/crashy.log\n",
        );
        assert_eq!(text, expected);
    }
}
