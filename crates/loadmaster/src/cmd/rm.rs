//! `rm`: remove models from their stores, one or all unused (ADR 0038).

use std::collections::BTreeSet;
use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::bail;
use loadmaster_lock::{DEFAULT_LISTEN, Lockfile};
use loadmaster_store::gc::Store;
use loadmaster_store::remove::{self, Plan};
use loadmaster_store::{Entry, Roots, Scan};
use serde_json::{Value, json};

use super::console::text::{plural, url};
use super::gc::{confirm, size};
use super::local::{self, Known};
use crate::ui::Style;

/// Remove models from this computer, after a confirmation.
///
/// It first shows each file that goes and the bytes that are free after it. A file that
/// another model needs stays. A model that is loaded is refused, and one in models.lock
/// too, unless `--force` is given. There is no undo: to get a model back, pull it again.
#[derive(clap::Args)]
pub struct Args {
    /// The models to remove, as `loadmaster scan` names them.
    #[arg(value_name = "MODEL", required_unless_present = "unused")]
    models: Vec<String>,
    /// Remove each model that `loadmaster history --unused DAYS` lists.
    #[arg(
        long,
        value_name = "DAYS",
        value_parser = clap::value_parser!(u32).range(1..),
        conflicts_with_all = ["models", "revision"]
    )]
    unused: Option<u32>,
    /// Remove only this revision of a model in the Hugging Face cache: a commit, or a ref
    /// such as `main` (default: every revision).
    #[arg(long, value_name = "REV")]
    revision: Option<String>,
    /// Extra directories to scan, as for `scan`.
    #[arg(long)]
    path: Vec<PathBuf>,
    /// Show what would go, and delete nothing.
    #[arg(long, conflicts_with = "yes")]
    dry_run: bool,
    /// Do not ask. Without it, and with no terminal to ask on, nothing is deleted.
    #[arg(long, short)]
    yes: bool,
    /// Also remove a model that is in models.lock. A loaded model is still refused.
    #[arg(long)]
    force: bool,
    /// Print what goes as JSON.
    #[arg(long)]
    json: bool,
    #[command(flatten)]
    lock: crate::LockArgs,
    #[command(flatten)]
    state: super::StateArgs,
    /// The one entry to remove, by name and path: the model that a user selected.
    #[arg(skip)]
    entry: Option<(String, PathBuf)>,
}

/// The entries that `query` names: more than one when two revisions in the Hugging Face
/// cache have a file of that name.
fn find(scan: &Scan, query: &str) -> anyhow::Result<Vec<usize>> {
    let q = ["hf://", "ollama://"]
        .iter()
        .find_map(|s| query.strip_prefix(s))
        .unwrap_or(query);
    let file = std::fs::canonicalize(query).ok();
    let which = |f: &dyn Fn(&Entry) -> bool| -> Vec<usize> {
        let all = scan.entries.iter().enumerate();
        all.filter(|(_, e)| f(e)).map(|(i, _)| i).collect()
    };
    let mut found = which(&|e| e.name == q);
    if found.is_empty() {
        found = which(&|e| file.is_some() && std::fs::canonicalize(&e.path).ok() == file);
    }
    if found.is_empty() {
        let e = loadmaster_store::resolve(&scan.entries, query).map_err(|e| {
            anyhow::anyhow!(if file.is_some() {
                format!("{query} is in no scanned store; add its directory with --path")
            } else {
                e
            })
        })?;
        // A short name of a file that has several names does not say which name goes.
        found = which(&|x| x.path == e.path);
    }
    let first = &scan.entries[found[0]];
    let one_model = |e: &Entry| e.name == first.name && Store::of(&e.source) == Store::Hf;
    if found.len() > 1 && !found.iter().all(|&i| one_model(&scan.entries[i])) {
        let names: Vec<String> = found
            .iter()
            .map(|&i| {
                let e = &scan.entries[i];
                format!("{} ({})", e.name, e.path.display())
            })
            .collect();
        bail!(
            "`{query}` can be each of {}; use the full name or the path",
            names.join(", ")
        );
    }
    Ok(found)
}

/// The names of the models that a running server has loaded or is loading.
fn loaded(lock: Option<&Lockfile>) -> BTreeSet<String> {
    let listen = lock.map_or(DEFAULT_LISTEN, |l| l.proxy.listen.as_str());
    super::connect::ask(&url(listen))
        .into_iter()
        .flatten()
        .filter(|m| !matches!(m["state"].as_str(), Some("stopped" | "failed")))
        .filter_map(|m| m["name"].as_str().map(str::to_owned))
        .collect()
}

/// Why `e` must not go; `None` when it may.
fn refusal(e: &Entry, k: &Known, loaded: &BTreeSet<String>, force: bool) -> Option<String> {
    // Without a lockfile entry, the name that `add` gives the model is the best guess.
    let guess = e.info.as_ref().ok().map(|m| super::lock::default_name(m));
    let served = k
        .lock
        .iter()
        .chain(guess.iter().filter(|_| k.lock.is_empty()));
    if let Some(name) = served.into_iter().find(|n| loaded.contains(*n)) {
        return Some(format!(
            "{} is loaded in the running server as `{name}`; stop the server first (`loadmaster down`)",
            e.name
        ));
    }
    if !force && !k.lock.is_empty() {
        let names: Vec<String> = k.lock.iter().map(|n| format!("`{n}`")).collect();
        return Some(format!(
            "{} is in models.lock as {}; --force removes it anyway",
            e.name,
            names.join(", ")
        ));
    }
    None
}

/// What one run removes, from the state of the disk at one moment.
struct Job {
    scan: Scan,
    chosen: Vec<usize>,
    known: Vec<Known>,
    /// With `--unused`: models that stay, and why.
    skipped: Vec<(String, String)>,
    warning: Option<String>,
    plan: Plan,
}

/// The entries that `plan` takes when `chosen` were asked for. Another revision of a model
/// goes with it, and with `--revision` the one that stays does not count.
fn taken(scan: &Scan, chosen: &[usize], plan: &Plan) -> Vec<usize> {
    let all = scan.entries.iter().enumerate();
    all.filter(|(i, e)| match Store::of(&e.source) {
        // The path of a tag is its blob, and that can stay when the tag goes.
        Store::Ollama => chosen.contains(i),
        // A safetensors model is a directory: its files go.
        _ => plan.files.iter().any(|f| f.path.starts_with(&e.path)),
    })
    .map(|(i, _)| i)
    .collect()
}

fn job(a: &Args, roots: &Roots, lock: Option<&Lockfile>) -> anyhow::Result<Job> {
    let scan = loadmaster_store::scan(roots);
    let db = a.state.open_existing()?;
    let known = local::known(&scan, lock, &local::last_used(db.as_ref())?);
    let loaded = loaded(lock);
    let mut skipped = Vec::new();
    let mut warning = None;
    let mut chosen: Vec<usize> = Vec::new();
    let plan_of = |chosen: &[usize]| {
        let entries: Vec<&Entry> = chosen.iter().map(|&i| &scan.entries[i]).collect();
        remove::plan(roots, &scan, &entries, a.revision.as_deref())
    };
    let refused = |i: &usize| refusal(&scan.entries[*i], &known[*i], &loaded, a.force);
    if let Some(days) = a.unused {
        let since = match &db {
            Some(db) => loadmaster_state::history::known_since(db)?,
            None => None,
        };
        // Each model would go, and not one of them is known to be unused.
        if since.is_none() {
            bail!(
                "nothing is recorded yet, so no model is known to be unused; name the models to remove"
            );
        }
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs() as i64);
        let unused = local::unused(roots, &scan, &known, since, days, now);
        warning = unused.warning;
        let listed: Vec<usize> = unused.models.iter().map(|m| m.0).collect();
        for &i in &listed {
            let name = &scan.entries[i].name;
            let goes = taken(&scan, &[i], &plan_of(&[i])?);
            let why = goes.iter().find_map(refused).or_else(|| {
                let used = goes.iter().any(|g| !listed.contains(g));
                used.then(|| format!("{name} has another revision that was used"))
            });
            match why {
                None => chosen.push(i),
                Some(why) => skipped.push((name.clone(), why)),
            }
        }
    } else if let Some((name, path)) = &a.entry {
        let all = scan.entries.iter().enumerate();
        let same = all.filter(|(_, e)| e.name == *name && e.path == *path);
        chosen.extend(same.map(|(i, _)| i));
        if chosen.is_empty() {
            bail!("{name} is not on this disk any more");
        }
    } else {
        for query in &a.models {
            for i in find(&scan, query)? {
                if !chosen.contains(&i) {
                    chosen.push(i);
                }
            }
        }
    }
    let plan = plan_of(&chosen)?;
    if a.unused.is_none() {
        let why: Vec<String> = taken(&scan, &chosen, &plan)
            .iter()
            .filter_map(refused)
            .collect();
        if !why.is_empty() {
            bail!("nothing was removed: {}", why.join("; "));
        }
    }
    Ok(Job {
        chosen,
        known,
        skipped,
        warning,
        plan,
        scan,
    })
}

impl Job {
    /// The models that go, each name once.
    fn names(&self) -> Vec<&str> {
        let mut out: Vec<&str> = Vec::new();
        for &i in &self.chosen {
            let name = self.scan.entries[i].name.as_str();
            if !out.contains(&name) {
                out.push(name);
            }
        }
        out
    }

    fn text(&self, style: Style) -> String {
        let mut o = String::new();
        for name in self.names() {
            let _ = writeln!(o, "{}", style.bold(name));
        }
        for f in &self.plan.files {
            let bytes = match f.freed_bytes {
                0 => "-".into(),
                b => size(b),
            };
            let _ = writeln!(o, "  remove  {bytes:>10}  {}", f.path.display());
        }
        for k in &self.plan.kept {
            let _ = writeln!(
                o,
                "  keep    {:>10}  {}  (used by {})",
                size(k.size_bytes),
                k.path.display(),
                k.used_by.join(", ")
            );
        }
        let _ = writeln!(
            o,
            "{}, {}: frees {}",
            plural(self.names().len(), "model"),
            plural(self.plan.files.len(), "file"),
            size(self.plan.freed_bytes)
        );
        o
    }

    /// What the user must know before saying yes.
    fn notes(&self, unused: bool, style: Style) -> String {
        let mut o = String::new();
        for (_, why) in &self.skipped {
            let _ = writeln!(o, "{} {why}", style.yellow("skipped:"));
        }
        if let Some(w) = &self.warning {
            let _ = writeln!(o, "{} {w}", style.yellow("warning:"));
        }
        if unused {
            let _ = writeln!(o, "{} {}", style.yellow("note:"), local::NOT_SEEN);
        }
        o
    }

    fn json(&self, a: &Args) -> Value {
        let models: Vec<Value> = self
            .chosen
            .iter()
            .map(|&i| {
                let (e, k) = (&self.scan.entries[i], &self.known[i]);
                json!({
                    "name": e.name,
                    "store": Store::of(&e.source),
                    "path": e.path,
                    "lock": k.lock,
                })
            })
            .collect();
        let skipped: Vec<Value> = self
            .skipped
            .iter()
            .map(|(name, why)| json!({ "name": name, "reason": why }))
            .collect();
        json!({
            "rm": 1,
            "dry_run": a.dry_run,
            "models": models,
            "files": self.plan.files,
            "kept": self.plan.kept,
            "skipped": skipped,
            "warning": self.warning,
        })
    }
}

/// The removal of one selected model, ready for a yes: `rm NAME` for the TUI.
pub(crate) struct Ready {
    args: Args,
    job: Job,
}

/// What a removal of the TUI did.
pub(crate) struct Removed {
    pub(crate) name: String,
    pub(crate) freed_bytes: u64,
    /// The files that stay, and why.
    pub(crate) failed: Vec<String>,
}

impl Ready {
    /// What goes with the entry `name` at `path`. An error when it must stay: the model is
    /// loaded or in the lockfile.
    pub(crate) fn new(
        name: String,
        path: PathBuf,
        dirs: Vec<PathBuf>,
        lock: PathBuf,
    ) -> anyhow::Result<Self> {
        let args = Args {
            models: Vec::new(),
            unused: None,
            revision: None,
            path: dirs,
            dry_run: false,
            yes: false,
            force: false,
            json: false,
            lock: crate::LockArgs { lock },
            state: super::StateArgs { state_db: None },
            entry: Some((name, path)),
        };
        let job = args.job()?;
        Ok(Ready { args, job })
    }

    pub(crate) fn name(&self) -> &str {
        self.args.entry.as_ref().map_or("", |e| &e.0)
    }

    /// Each file that goes or stays with its size, as `rm` prints it.
    pub(crate) fn text(&self, style: Style) -> String {
        self.job.text(style)
    }

    /// Delete the files, if a new look at the disk and the server finds the same.
    pub(crate) fn apply(self) -> anyhow::Result<Removed> {
        if self.args.job()?.plan != self.job.plan {
            bail!("nothing was removed: the files changed; try it again");
        }
        let outcomes = remove::apply(&self.job.plan);
        Ok(Removed {
            name: self.name().to_owned(),
            freed_bytes: outcomes.iter().map(|o| o.freed_bytes).sum(),
            failed: outcomes
                .iter()
                .filter_map(|o| Some(format!("{}: {}", o.path.display(), o.error.as_ref()?)))
                .collect(),
        })
    }
}

impl Args {
    fn job(&self) -> anyhow::Result<Job> {
        let lock = local::lockfile(&self.lock.lock)?;
        job(self, &super::roots(self.path.clone()), lock.as_ref())
    }
}

fn print_json(v: &Value) -> anyhow::Result<()> {
    println!("{}", serde_json::to_string_pretty(v)?);
    Ok(())
}

pub fn run(a: Args) -> anyhow::Result<ExitCode> {
    let roots = super::roots(a.path.clone());
    let lock = local::lockfile(&a.lock.lock)?;
    if lock.is_none() {
        no_lock(&a.lock.lock);
    }
    let job1 = job(&a, &roots, lock.as_ref())?;
    // Something asked for stays: not a clean result.
    let mut left = !job1.skipped.is_empty();
    if !a.json {
        if !job1.chosen.is_empty() {
            crate::ui::print(&job1.text(crate::ui::style()));
        } else {
            println!("nothing to remove");
        }
    }
    anstream::eprint!(
        "{}",
        job1.notes(a.unused.is_some(), crate::ui::stderr_style())
    );
    if job1.chosen.is_empty() || a.dry_run {
        if a.json {
            let mut v = job1.json(&a);
            v["freed_bytes"] = json!(if a.dry_run { job1.plan.freed_bytes } else { 0 });
            print_json(&v)?;
        } else if a.dry_run {
            println!("dry run: nothing was removed");
        }
        return Ok(ExitCode::from(u8::from(left && !a.dry_run)));
    }
    if !a.yes {
        let question = format!(
            "Remove {} and free {}? There is no undo.",
            plural(job1.names().len(), "model"),
            size(job1.plan.freed_bytes)
        );
        if !confirm(&question)? {
            bail!("nothing was removed; pass --yes to confirm");
        }
        // The question can wait for hours. The answer is for what it showed.
        if job(&a, &roots, lock.as_ref())?.plan != job1.plan {
            bail!("nothing was removed: the files or the loaded models changed; run it again");
        }
    }
    let outcomes = remove::apply(&job1.plan);
    let freed: u64 = outcomes.iter().map(|o| o.freed_bytes).sum();
    let failed: Vec<_> = outcomes.iter().filter(|o| o.error.is_some()).collect();
    left |= !failed.is_empty();
    if a.json {
        let mut v = job1.json(&a);
        v["freed_bytes"] = json!(freed);
        v["failed"] = json!(failed);
        print_json(&v)?;
    } else {
        for o in &failed {
            let why = o.error.as_deref().unwrap_or_default();
            println!("could not remove {}: {why}", o.path.display());
        }
        println!("freed {}", size(freed));
    }
    let locked: BTreeSet<&str> = job1
        .chosen
        .iter()
        .flat_map(|&i| &job1.known[i].lock)
        .map(String::as_str)
        .collect();
    if !locked.is_empty() {
        let names: Vec<&str> = locked.into_iter().collect();
        eprintln!(
            "note: models.lock still has {}; `loadmaster up` does not start until you delete the entry or pull the model again",
            names.join(", ")
        );
    }
    Ok(ExitCode::from(u8::from(left)))
}

/// Nothing protects a model then, and the user may be in the wrong directory.
fn no_lock(path: &Path) {
    eprintln!(
        "note: there is no {} here, so no model counts as locked; --lock names another file",
        path.display()
    );
}
