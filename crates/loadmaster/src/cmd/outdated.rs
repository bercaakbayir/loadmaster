//! `outdated`: compare the models in `models.lock` with what is upstream now. A changed
//! file is found by its sha256 in the Hub's file list, with no download; a changed chat
//! template is read from the remote header (ADR 0025).

use std::ops::ControlFlow;
use std::path::PathBuf;
use std::process::ExitCode;

use loadmaster_lock::{Lockfile, Model};
use loadmaster_model::{ModelInfo, Source};
use loadmaster_store::remote::{self, Hub};
use loadmaster_store::remote_ollama::{self, Registry};
use loadmaster_store::upstream::{self, named_sha256, template_diff};
use serde::Serialize;

use super::lock::Stores;

/// Report the models in models.lock whose upstream file or chat template changed.
///
/// Each `hf://` and `ollama://` model is checked against its source: the sha256 of the
/// file upstream against the one in the lockfile (or of the file on disk). Nothing is
/// downloaded but, for a changed file, its header. Exit 0 when nothing changed, 1 when
/// something did, 3 when a model could not be checked.
#[derive(clap::Args)]
pub struct Args {
    /// Only these models, by their names in the lockfile. Default: every model.
    names: Vec<String>,
    /// The lockfile.
    #[arg(long, default_value = loadmaster_lock::FILE_NAME)]
    lock: PathBuf,
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Status {
    Unchanged,
    /// The file's bytes changed; the chat template is the same, or could not be compared.
    FileChanged,
    /// The file changed and its chat template with it.
    TemplateChanged,
    /// The file or the repo is no longer upstream.
    Gone,
    /// Nothing to compare: no remote source, or no hash on either side.
    NotCheckable,
    /// The check itself failed (network, a gated repo with no token).
    Error,
}

impl Status {
    pub(crate) fn text(self) -> &'static str {
        match self {
            Status::Unchanged => "unchanged",
            Status::FileChanged => "file changed",
            Status::TemplateChanged => "template changed",
            Status::Gone => "gone upstream",
            Status::NotCheckable => "not checkable",
            Status::Error => "check failed",
        }
    }

    pub(crate) fn changed(self) -> bool {
        matches!(
            self,
            Status::FileChanged | Status::TemplateChanged | Status::Gone
        )
    }
}

#[derive(Debug, Serialize)]
pub(crate) struct Row {
    pub(crate) name: String,
    pub(crate) source: String,
    pub(crate) status: Status,
    /// Why, for every status but a plain change.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) reason: Option<String>,
    /// The sha256 the lockfile (or the file on disk) has; several for a split model.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) locked_sha256: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) upstream_sha256: Vec<String>,
    /// The upstream commit that was compared (Hub models).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) revision: Option<String>,
    /// `- ` and `+ ` lines, when the chat template changed.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) template_diff: Vec<String>,
}

impl Row {
    fn new(m: &Model, status: Status, reason: impl Into<Option<String>>) -> Row {
        Row {
            name: m.name.clone(),
            source: m.source.clone(),
            status,
            reason: reason.into(),
            locked_sha256: Vec::new(),
            upstream_sha256: Vec::new(),
            revision: None,
            template_diff: Vec::new(),
        }
    }

    /// What changed, or why it was not checked, line by line.
    pub(crate) fn details(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.status.changed() && !self.locked_sha256.is_empty() {
            out.push(format!(
                "file: sha256 {} is now {}{}",
                short(&self.locked_sha256),
                short(&self.upstream_sha256),
                self.revision
                    .as_ref()
                    .map(|c| format!(" (commit {})", c.chars().take(8).collect::<String>()))
                    .unwrap_or_default()
            ));
        }
        if !self.template_diff.is_empty() {
            out.push("chat template:".to_owned());
            out.extend(self.template_diff.iter().map(|l| format!("  {l}")));
        } else if self.status == Status::FileChanged && self.reason.is_none() {
            out.push("chat template: the same".to_owned());
        }
        out.extend(self.reason.clone());
        out
    }
}

pub fn run(args: Args) -> anyhow::Result<ExitCode> {
    let lock = Lockfile::load(&args.lock)?;
    for name in &args.names {
        if lock.model(name).is_none() {
            anyhow::bail!("no model `{name}` in {}", args.lock.display());
        }
    }
    let rows = check_all(&lock, &args.names, &mut |_, _, _| ControlFlow::Continue(()));
    let changed = rows.iter().filter(|r| r.status.changed()).count();
    let failed = rows.iter().filter(|r| r.status == Status::Error).count();
    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "lock": args.lock,
                "models": rows,
                "changed": changed,
                "failed": failed,
            }))?
        );
    } else {
        crate::ui::print(&table(&rows, changed));
    }
    if failed > 0 {
        anyhow::bail!("{failed} model(s) could not be checked");
    }
    Ok(ExitCode::from(if changed > 0 { 1 } else { 0 }))
}

/// Check the models with these `names`, or all when there are none. `next(i, n, name)` is
/// called before each check and can end the work: the rows so far come back.
pub(crate) fn check_all(
    lock: &Lockfile,
    names: &[String],
    next: &mut dyn FnMut(usize, usize, &str) -> ControlFlow<()>,
) -> Vec<Row> {
    let hub = super::hub(false);
    let registry = super::ollama_registry(false);
    let mut stores = Stores::default();
    let wanted: Vec<&Model> = lock
        .models
        .iter()
        .filter(|m| names.is_empty() || names.contains(&m.name))
        .collect();
    let mut rows = Vec::new();
    for (i, m) in wanted.iter().enumerate() {
        if next(i, wanted.len(), &m.name).is_break() {
            break;
        }
        rows.push(check(m, &hub, &registry, &mut stores));
    }
    rows
}

fn check(m: &Model, hub: &Hub, registry: &Registry, stores: &mut Stores) -> Row {
    if let Some(spec) = remote::Spec::parse(&m.source) {
        let local = stores.resolve(&m.source).ok();
        return check_hf(m, hub, &spec, local.as_ref());
    }
    if let Some(spec) = remote_ollama::Spec::parse(&m.source) {
        let local = stores.resolve(&m.source).ok();
        return check_ollama(m, registry, &spec, local.as_ref());
    }
    Row::new(
        m,
        Status::NotCheckable,
        "no remote source: a file path has no upstream to compare with".to_owned(),
    )
}

/// Compare two chat templates and set the row's status from the result. `upstream` failed
/// to load: the file change stands, with the reason.
fn compare_templates(
    row: &mut Row,
    local: Option<&ModelInfo>,
    upstream: Result<Option<String>, String>,
) {
    row.status = Status::FileChanged;
    let Some(local) = local else {
        row.reason = Some("the model is not on disk, so the chat template was not compared".into());
        return;
    };
    let old = local
        .chat_template
        .as_ref()
        .map_or("", |t| t.source.as_str());
    match upstream {
        Ok(new) => {
            row.template_diff = template_diff(old, new.as_deref().unwrap_or(""));
            if !row.template_diff.is_empty() {
                row.status = Status::TemplateChanged;
            }
        }
        Err(e) => row.reason = Some(format!("the chat template was not compared: {e}")),
    }
}

fn check_hf(m: &Model, hub: &Hub, spec: &remote::Spec, local: Option<&ModelInfo>) -> Row {
    let up = match upstream::hub_files(hub, spec) {
        Ok(up) => up,
        Err(remote::Error::NotFound(what)) => {
            return Row::new(m, Status::Gone, format!("{what}: not on the Hub any more"));
        }
        Err(e) => {
            let hint = if matches!(e, remote::Error::Gated(_)) && !hub.has_token() {
                " (HF_TOKEN is not set)"
            } else {
                ""
            };
            return Row::new(m, Status::Error, format!("{e}{hint}"));
        }
    };
    let mut row = Row::new(m, Status::Unchanged, None);
    row.revision = Some(up.commit.clone());
    if up.files.is_empty() {
        row.status = Status::Gone;
        row.reason = Some(match &spec.file {
            Some(f) => format!("`{f}` is no longer in the repo"),
            None => "the repo has no safetensors files any more".into(),
        });
        return row;
    }
    // What was locked: the lockfile's hash, else the names of the blobs on disk.
    let locked: Option<Vec<String>> = match (&m.sha256, local) {
        (Some(s), _) => Some(vec![s.to_ascii_lowercase()]),
        (None, Some(l)) if spec.file.is_some() => l.files.iter().map(|f| named_sha256(f)).collect(),
        (None, Some(l)) => up
            .files
            .iter()
            .map(|f| named_sha256(&l.path.join(&f.path)))
            .collect(),
        (None, None) => None,
    };
    let Some(mut locked) = locked else {
        row.status = Status::NotCheckable;
        row.reason = Some(
            "no sha256 in the lockfile, and the file on disk is not a Hugging Face cache blob named by its hash".into(),
        );
        return row;
    };
    let Some(mut upstream_hashes) = up
        .files
        .iter()
        .map(|f| f.sha256.as_ref().map(|s| s.to_ascii_lowercase()))
        .collect::<Option<Vec<String>>>()
    else {
        row.status = Status::NotCheckable;
        row.reason = Some("the Hub lists no sha256 for this file (it is not in LFS)".into());
        return row;
    };
    locked.sort();
    upstream_hashes.sort();
    let same = locked == upstream_hashes;
    row.locked_sha256 = locked;
    row.upstream_sha256 = upstream_hashes;
    if !same {
        let template = upstream::hub_template(hub, spec, &up).map_err(|e| e.to_string());
        compare_templates(&mut row, local, template);
    }
    row
}

fn check_ollama(
    m: &Model,
    registry: &Registry,
    spec: &remote_ollama::Spec,
    local: Option<&ModelInfo>,
) -> Row {
    let manifest = match registry.manifest(spec, true) {
        Ok(man) => man,
        Err(e @ remote_ollama::Error::NotFound(_)) => {
            return Row::new(m, Status::Gone, e.to_string());
        }
        Err(e) => return Row::new(m, Status::Error, e.to_string()),
    };
    let mut row = Row::new(m, Status::Unchanged, None);
    let Some(layer) = manifest.layer(remote_ollama::MODEL) else {
        row.status = Status::Gone;
        row.reason = Some("the tag has no GGUF model layer any more".into());
        return row;
    };
    let locked = m.sha256.clone().or_else(|| match local.map(|l| &l.source) {
        Some(Source::Ollama { digest, .. }) => digest.strip_prefix("sha256:").map(str::to_owned),
        _ => None,
    });
    let Some(locked) = locked else {
        row.status = Status::NotCheckable;
        row.reason =
            Some("no sha256 in the lockfile, and the model is not in the Ollama store".into());
        return row;
    };
    row.locked_sha256 = vec![locked.to_ascii_lowercase()];
    row.upstream_sha256 = vec![layer.hex().to_ascii_lowercase()];
    if row.locked_sha256 != row.upstream_sha256 {
        // The manifest was just cached: this reads the header of the new model layer.
        let template = registry
            .open(spec, false)
            .map(|r| r.info.chat_template.map(|t| t.source))
            .map_err(|e| e.to_string());
        compare_templates(&mut row, local, template);
    }
    row
}

fn short(hashes: &[String]) -> String {
    let one = |h: &String| h.chars().take(12).collect::<String>();
    match hashes {
        [h] => format!("{}…", one(h)),
        many => format!("{}… (+{} parts)", one(&many[0]), many.len() - 1),
    }
}

fn table(rows: &[Row], changed: usize) -> String {
    let style = crate::ui::style();
    let nw = rows.iter().map(|r| r.name.len()).max().unwrap_or(5).max(5);
    let mut out = format!("{:<nw$}  {:<16}  SOURCE\n", "MODEL", "STATUS");
    for r in rows {
        let line = format!("{:<nw$}  {:<16}  {}", r.name, r.status.text(), r.source);
        out.push_str(&match r.status {
            Status::Unchanged => line,
            Status::NotCheckable => style.dim(&line),
            _ => style.bold(&line),
        });
        out.push('\n');
        for l in r.details() {
            out.push_str(&format!("    {l}\n"));
        }
    }
    out.push('\n');
    if rows.is_empty() {
        out.push_str("no models in the lockfile\n");
    } else if changed == 0 {
        out.push_str("nothing changed upstream\n");
    } else {
        out.push_str(&format!(
            "{changed} of {} model(s) changed upstream. To take a new file: `loadmaster pull <source>`, then `loadmaster plan --update <name>`\n",
            rows.len()
        ));
    }
    out
}
