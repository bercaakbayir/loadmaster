//! Remove models from their stores (ADR 0038). [`plan`] reads and says what would go;
//! [`apply`] is the only function here that changes the disk, and only the files of the
//! plan it is handed.
//!
//! The rule for each store: a name goes, and the bytes behind it go only when no other name
//! in the store leads to them. Files outside the store are never deleted.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use loadmaster_model::Source;
use serde::Serialize;

use crate::gc::{Identity, Outcome, Store, identity};
use crate::usage::{dir_model_files, names, projector};
use crate::{Entry, Roots, Scan, is_gguf, is_later_split_part, is_mmproj, ollama, sorted_dir};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(
        "cannot tell which files other Ollama models need: {}: {reason}; repair or remove that manifest first",
        manifest.display()
    )]
    Manifest { manifest: PathBuf, reason: String },
    #[error(
        "{} is a link to a file of this model ({}); remove the link first",
        link.display(), file.display()
    )]
    Linked { link: PathBuf, file: PathBuf },
    #[error("{} is outside its store {}; remove it there", path.display(), root.display())]
    Outside { path: PathBuf, root: PathBuf },
    #[error("no revision `{0}` of this model in the Hugging Face cache")]
    NoRevision(String),
    #[error("a revision can only be given for a model in the Hugging Face cache")]
    RevisionOutsideHf,
}

/// One name to delete.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct File {
    pub path: PathBuf,
    /// What is free again when it is gone: 0 for a symlink, and for a file whose bytes
    /// another name keeps.
    pub freed_bytes: u64,
    /// It only names other files: a manifest, a ref, a snapshot link. These go first, so that
    /// a removal that stops half way leaves no name without its file.
    #[serde(skip)]
    name_only: bool,
    #[serde(skip)]
    seen: (u64, Option<SystemTime>),
}

/// A file of the models that stays.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Kept {
    pub path: PathBuf,
    pub size_bytes: u64,
    /// Who needs it: other models, or revisions.
    pub used_by: Vec<String>,
}

/// What a removal deletes.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct Plan {
    /// In the order in which they are deleted.
    pub files: Vec<File>,
    pub kept: Vec<Kept>,
    pub freed_bytes: u64,
    /// Directories to delete if they are empty then, the deepest first.
    #[serde(skip)]
    dirs: Vec<PathBuf>,
}

/// What the stores add to the plan.
#[derive(Default)]
struct Draft {
    /// Path, and whether it is only a name.
    files: BTreeMap<PathBuf, bool>,
    /// Path and who uses it.
    kept: BTreeMap<PathBuf, BTreeSet<String>>,
    dirs: BTreeSet<PathBuf>,
}

fn id_of(path: &Path) -> Option<Identity> {
    let real = std::fs::canonicalize(path).ok()?;
    let meta = real.metadata().ok()?;
    Some(identity(&real, &meta))
}

fn dirs_below(dir: &Path) -> Vec<PathBuf> {
    let mut out = vec![dir.to_owned()];
    for p in sorted_dir(dir) {
        if p.is_dir() && !p.is_symlink() {
            out.extend(dirs_below(&p));
        }
    }
    out
}

/// A file of a repo that is of no use without a model next to it: configs, texts,
/// projectors, and links to blobs that are not there.
fn is_companion(p: &Path) -> bool {
    let ext = p
        .extension()
        .map(|x| x.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    !p.exists()
        || (is_gguf(p) && is_mmproj(p))
        || matches!(
            ext.as_str(),
            "" | "json" | "md" | "txt" | "jinja" | "model" | "tiktoken" | "png" | "jpg"
        )
        || p.file_name()
            .is_some_and(|n| n.to_string_lossy().starts_with('.'))
}

/// `(repo directory, snapshot directory)` of a path in the HF cache.
fn snapshot_of(path: &Path) -> Option<(&Path, &Path)> {
    path.ancestors().find_map(|snap| {
        let snapshots = snap.parent()?;
        (snapshots.file_name()? == "snapshots").then_some((snapshots.parent()?, snap))
    })
}

fn file_name(p: &Path) -> String {
    p.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// The snapshot that `rev` names: a ref (`main`), or a commit or the start of one.
fn revision_dir(repo: &Path, rev: &str) -> Option<PathBuf> {
    let snapshots = repo.join("snapshots");
    let commit = names(&repo.join("refs"))
        .into_iter()
        .find(|r| {
            r.strip_prefix(repo.join("refs"))
                .is_ok_and(|r| r == Path::new(rev))
        })
        .and_then(|r| std::fs::read_to_string(r).ok())
        .map_or_else(|| rev.to_owned(), |c| c.trim().to_owned());
    if commit.is_empty() {
        return None;
    }
    let mut found = sorted_dir(&snapshots)
        .into_iter()
        .filter(|d| file_name(d).starts_with(&commit));
    match (found.next(), found.next()) {
        (Some(one), None) => Some(one),
        _ => None,
    }
}

/// The models of one repo in the HF cache. Without a revision, a model goes from each one:
/// else `scan` would list it again from another.
fn hf(
    repo: &Path,
    entries: &[&Entry],
    revision: Option<&str>,
    out: &mut Draft,
) -> Result<(), Error> {
    let snapshots: Vec<PathBuf> = sorted_dir(&repo.join("snapshots"))
        .into_iter()
        .filter(|d| d.is_dir())
        .collect();
    let chosen = match revision {
        Some(rev) => {
            vec![revision_dir(repo, rev).ok_or_else(|| Error::NoRevision(rev.to_owned()))?]
        }
        None => snapshots.clone(),
    };
    let mut gone: BTreeSet<PathBuf> = BTreeSet::new();
    for e in entries {
        let Some((_, own)) = snapshot_of(&e.path) else {
            continue;
        };
        for snap in &chosen {
            if e.path.is_dir() {
                gone.extend(names(snap).into_iter().filter(|p| !is_gguf(p)));
                continue;
            }
            let files = match &e.info {
                Ok(info) => info.files.clone(),
                Err(_) => vec![e.path.clone()],
            };
            for rel in files.iter().filter_map(|f| f.strip_prefix(own).ok()) {
                let there = snap.join(rel);
                if there.symlink_metadata().is_ok() {
                    gone.insert(there);
                }
            }
        }
    }
    // A snapshot without a model has no use, and `scan` would report it as broken.
    let mut empty: BTreeSet<&PathBuf> = BTreeSet::new();
    for snap in &chosen {
        let rest: Vec<PathBuf> = names(snap)
            .into_iter()
            .filter(|p| !gone.contains(p))
            .collect();
        if rest.iter().all(|p| is_companion(p)) {
            gone.extend(rest);
            empty.insert(snap);
        }
    }
    if snapshots.iter().all(|s| empty.contains(s)) {
        let inside = |p: &Path, dir: &str| p.starts_with(repo.join(dir));
        for p in names(repo) {
            let name_only = inside(&p, "snapshots") || inside(&p, "refs");
            out.files.insert(p, name_only);
        }
        out.dirs.extend(dirs_below(repo));
        return Ok(());
    }
    for snap in &empty {
        out.dirs.extend(dirs_below(snap));
        for r in names(&repo.join("refs")) {
            if std::fs::read_to_string(&r).is_ok_and(|c| c.trim() == file_name(snap)) {
                out.files.insert(r, true);
            }
        }
    }
    // A blob goes when only the names that go lead to it.
    let mut needed: HashMap<Identity, BTreeSet<String>> = HashMap::new();
    for snap in &snapshots {
        for p in names(snap).iter().filter(|p| !gone.contains(*p)) {
            if let Some(id) = id_of(p) {
                let who = format!("revision {}", file_name(snap));
                needed.entry(id).or_default().insert(who);
            }
        }
    }
    let targets: BTreeMap<_, _> = sorted_dir(&repo.join("blobs"))
        .into_iter()
        .filter_map(|b| Some((b.clone(), id_of(&b)?)))
        .collect();
    let led_to: std::collections::HashSet<Identity> =
        gone.iter().filter_map(|p| id_of(p)).collect();
    for (blob, id) in targets.into_iter().filter(|(_, id)| led_to.contains(id)) {
        match needed.get(&id) {
            Some(who) => {
                out.kept.entry(blob).or_default().extend(who.clone());
            }
            None => {
                out.files.insert(blob, false);
            }
        }
    }
    out.files.extend(gone.into_iter().map(|p| (p, true)));
    Ok(())
}

/// Tags go with the blobs that no other tag names. A manifest that cannot be read stops the
/// removal: its model may need one of the blobs.
fn ollama_tags(root: &Path, names: &BTreeSet<&str>, out: &mut Draft) -> Result<(), Error> {
    let mut mine: BTreeSet<PathBuf> = BTreeSet::new();
    let mut needed: BTreeMap<PathBuf, BTreeSet<String>> = BTreeMap::new();
    for tag in ollama::tags(root) {
        let blobs = ollama::blobs(root, &tag.manifest);
        if names.contains(tag.name.as_str()) {
            mine.extend(blobs.unwrap_or_default());
            let top = root.join("manifests");
            let above = tag.manifest.ancestors().skip(1);
            out.dirs
                .extend(above.take_while(|d| *d != top).map(Path::to_owned));
            out.files.insert(tag.manifest, true);
        } else {
            let blobs = blobs.map_err(|reason| Error::Manifest {
                manifest: tag.manifest,
                reason,
            })?;
            for b in blobs {
                needed.entry(b).or_default().insert(tag.name.clone());
            }
        }
    }
    for b in mine {
        match needed.remove(&b) {
            Some(who) => {
                out.kept.insert(b, who);
            }
            None => {
                out.files.insert(b, false);
            }
        }
    }
    Ok(())
}

/// LM Studio and loose directories: plain files.
fn plain(root: &Path, e: &Entry, entries: &[&Entry], out: &mut Draft) {
    let own = |e: &Entry| -> Vec<PathBuf> {
        match &e.info {
            _ if e.path.is_dir() => dir_model_files(&e.path),
            Ok(info) => info.files.clone(),
            Err(_) => vec![e.path.clone()],
        }
    };
    let dir = if e.path.is_dir() {
        Some(e.path.as_path())
    } else {
        e.path.parent()
    };
    out.files.extend(own(e).into_iter().map(|p| (p, false)));
    // The projector serves each model of its directory.
    if let (Some(mmproj), Some(dir)) = (projector(e), dir) {
        let going: BTreeSet<PathBuf> = entries.iter().flat_map(|e| own(e)).collect();
        let stay: BTreeSet<String> = sorted_dir(dir)
            .into_iter()
            .filter(|p| is_gguf(p) && !is_mmproj(p) && !is_later_split_part(p) && p.exists())
            .filter(|p| !going.contains(p))
            .map(|p| file_name(&p))
            .collect();
        if stay.is_empty() {
            out.files.insert(mmproj.to_owned(), false);
        } else {
            out.kept.insert(mmproj.to_owned(), stay);
        }
    }
    let Some(dir) = dir else { return };
    // LM Studio makes a directory per repo. A loose one is the user's own, unless it is the
    // model.
    if Store::of(&e.source) == Store::LmStudio {
        let above = dir.ancestors().take_while(|d| *d != root);
        out.dirs.extend(above.map(Path::to_owned));
    }
    if e.path.is_dir() && dir != root {
        out.dirs.extend(dirs_below(dir));
    }
}

#[cfg(unix)]
fn links(meta: &std::fs::Metadata) -> u64 {
    std::os::unix::fs::MetadataExt::nlink(meta)
}

/// Not known here, so a file is taken to have the names that the plan has.
#[cfg(not(unix))]
fn links(_meta: &std::fs::Metadata) -> u64 {
    0
}

/// What goes when `entries` of `scan` (the scan of the same `roots`) are removed together. A
/// `revision` limits it to one snapshot of a model in the HF cache.
pub fn plan(
    roots: &Roots,
    scan: &Scan,
    entries: &[&Entry],
    revision: Option<&str>,
) -> Result<Plan, Error> {
    let mut draft = Draft::default();
    let mut repos: BTreeMap<&Path, Vec<&Entry>> = BTreeMap::new();
    let mut tags: BTreeSet<&str> = BTreeSet::new();
    let root_of = |e: &Entry| -> PathBuf {
        let among = match Store::of(&e.source) {
            Store::Hf => roots.hf_hub.iter().collect::<Vec<_>>(),
            Store::Ollama => roots.ollama.iter().collect(),
            Store::LmStudio => roots.lmstudio.iter().collect(),
            Store::Loose => roots.extra.iter().collect(),
        };
        let mut all = among.into_iter();
        all.find(|r| e.path.starts_with(r))
            .cloned()
            .unwrap_or_default()
    };
    for &e in entries {
        if revision.is_some() && Store::of(&e.source) != Store::Hf {
            return Err(Error::RevisionOutsideHf);
        }
        match &e.source {
            Source::HfCache { .. } | Source::HfRemote { .. } => {
                if let Some((repo, _)) = snapshot_of(&e.path) {
                    repos.entry(repo).or_default().push(e);
                }
            }
            Source::Ollama { name, .. } => {
                tags.insert(name);
            }
            Source::LmStudio { .. } | Source::Loose => {
                plain(&root_of(e), e, entries, &mut draft);
            }
        }
    }
    for (repo, entries) in repos {
        hf(repo, &entries, revision, &mut draft)?;
    }
    if let (Some(root), false) = (&roots.ollama, tags.is_empty()) {
        ollama_tags(root, &tags, &mut draft)?;
    }
    finish(roots, scan, draft)
}

fn finish(roots: &Roots, scan: &Scan, draft: Draft) -> Result<Plan, Error> {
    let stores: Vec<PathBuf> = roots
        .hf_hub
        .iter()
        .chain(&roots.ollama)
        .chain(&roots.lmstudio)
        .chain(&roots.extra)
        .filter_map(|r| std::fs::canonicalize(r).ok())
        .collect();
    // The names that go, per file. Bytes are free when all names of a file go.
    let mut going: HashMap<Identity, u64> = HashMap::new();
    let mut metas = BTreeMap::new();
    for path in draft.files.keys() {
        let Ok(meta) = path.symlink_metadata() else {
            continue;
        };
        // A directory of the store that is a symlink can lead anywhere.
        let dir = path.parent().unwrap_or(path);
        let real = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_owned());
        if !stores.iter().any(|s| real.starts_with(s)) {
            return Err(Error::Outside {
                path: path.clone(),
                root: stores.first().cloned().unwrap_or_default(),
            });
        }
        if meta.is_file() {
            *going.entry(identity(path, &meta)).or_default() += 1;
        }
        metas.insert(path, meta);
    }
    // A link from another place would lead nowhere.
    let others = scan.entries.iter().map(|e| &e.path).chain(&scan.aliases);
    for link in others.filter(|p| p.is_symlink() && !draft.files.contains_key(*p)) {
        let Ok(file) = std::fs::canonicalize(link) else {
            continue;
        };
        let goes = metas
            .iter()
            .any(|(p, m)| m.is_file() && std::fs::canonicalize(p).is_ok_and(|real| real == file));
        if goes {
            return Err(Error::Linked {
                link: link.clone(),
                file,
            });
        }
    }
    let mut plan = Plan::default();
    let mut kept = draft.kept;
    for (path, name_only) in &draft.files {
        let Some(meta) = metas.get(path) else {
            continue;
        };
        let mut freed_bytes = 0;
        if meta.is_file() {
            let id = identity(path, meta);
            match going.get(&id).copied() {
                Some(n) if links(meta) > n => {
                    let same = |e: &&Entry| {
                        !draft.files.contains_key(&e.path) && id_of(&e.path).as_ref() == Some(&id)
                    };
                    let who = scan.entries.iter().filter(same).map(|e| e.name.clone());
                    let mut who: BTreeSet<String> = who.collect();
                    if who.is_empty() {
                        who.insert("another hard link".into());
                    }
                    kept.entry(path.clone()).or_default().extend(who);
                }
                // The first of the names that go counts the bytes.
                Some(_) => {
                    freed_bytes = meta.len();
                    going.remove(&id);
                }
                None => {}
            }
        }
        plan.freed_bytes += freed_bytes;
        plan.files.push(File {
            path: path.clone(),
            freed_bytes,
            name_only: *name_only,
            seen: (meta.len(), meta.modified().ok()),
        });
    }
    plan.files.sort_by_key(|f| !f.name_only);
    plan.kept = kept
        .into_iter()
        .map(|(path, who)| Kept {
            size_bytes: path.metadata().map_or(0, |m| m.len()),
            path,
            used_by: who.into_iter().collect(),
        })
        .collect();
    // The deepest first. A store's own root always stays.
    let is_root = |d: &PathBuf| std::fs::canonicalize(d).is_ok_and(|d| stores.contains(&d));
    plan.dirs = draft.dirs.into_iter().filter(|d| !is_root(d)).collect();
    plan.dirs
        .sort_by_key(|d| std::cmp::Reverse(d.components().count()));
    Ok(plan)
}

/// Delete what the plan says: the names first, then the files behind them, then the
/// directories that are empty. When a name cannot be deleted, no file behind one is. A file
/// that changed since the plan was made stays.
pub fn apply(plan: &Plan) -> Vec<Outcome> {
    let mut name_left = false;
    let mut out = Vec::new();
    for f in &plan.files {
        let error = if name_left && !f.name_only {
            Some("left, because a name that can lead to it could not be deleted".to_owned())
        } else {
            match f.path.symlink_metadata() {
                Err(e) => Some(e.to_string()),
                Ok(m) if (m.len(), m.modified().ok()) != f.seen => {
                    Some("the file changed; run the command again".into())
                }
                Ok(_) => std::fs::remove_file(&f.path).err().map(|e| e.to_string()),
            }
        };
        name_left |= f.name_only && error.is_some();
        out.push(Outcome {
            path: f.path.clone(),
            freed_bytes: if error.is_none() { f.freed_bytes } else { 0 },
            error,
        });
    }
    for d in &plan.dirs {
        // Only an empty directory can be deleted this way, and that is the point.
        let _ = std::fs::remove_dir(d);
    }
    out
}
