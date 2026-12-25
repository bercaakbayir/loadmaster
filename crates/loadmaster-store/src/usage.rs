//! How much disk the local models take (ADR 0038). It reads names and sizes, and changes
//! nothing.
//!
//! The rules: a size is the length of the file. Each file counts once, however many models,
//! snapshots or hard links lead to it, for the first model in the order of the report. A
//! file of a store that no model uses is in [`Usage::other`], so nothing in a store is left
//! out of the total.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};

use serde::Serialize;

use crate::disk::{Volume, volume};
use crate::gc::{Identity, Store, identity};
use crate::{Entry, Roots, Scan, is_gguf, ollama, sorted_dir};

/// One model of the scan, and its share of the disk.
#[derive(Debug, Clone, Serialize)]
pub struct Model {
    pub name: String,
    pub store: Store,
    /// The path that the scan shows.
    pub path: PathBuf,
    /// The bytes counted here: files that a model before this one counts are left out.
    pub bytes: u64,
    /// The size of all its files.
    pub size_bytes: u64,
    /// The bytes among them that other models use too.
    pub shared_bytes: u64,
    /// Those models.
    pub shared_with: Vec<String>,
}

/// Why files are in no model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    /// A model of a kind that loadmaster does not plan, for example speech-to-text.
    Unsupported,
    /// A model file that cannot be read.
    Unreadable,
    /// A download that did not finish.
    Partial,
    /// No model that `scan` lists uses it: an old revision, a blob without a manifest.
    Unlisted,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Unsupported => "unsupported",
            Kind::Unreadable => "unreadable",
            Kind::Partial => "partial",
            Kind::Unlisted => "unlisted",
        }
    }
}

/// Files that belong to no model that loadmaster can run.
#[derive(Debug, Clone, Serialize)]
pub struct Other {
    /// The model or repo they are in, else the directory.
    pub name: String,
    pub store: Store,
    pub kind: Kind,
    pub bytes: u64,
    pub files: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct StoreUse {
    pub store: Store,
    pub bytes: u64,
    /// Models that `scan` lists there and can read.
    pub models: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct VolumeUse {
    #[serde(flatten)]
    pub volume: Volume,
    /// The bytes of all files in this report that are on it.
    pub model_bytes: u64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Usage {
    pub total_bytes: u64,
    pub volumes: Vec<VolumeUse>,
    pub stores: Vec<StoreUse>,
    /// The largest first.
    pub models: Vec<Model>,
    pub other: Vec<Other>,
}

/// Every regular file below `dir`, at most `depth` directories down. Symlinks are not
/// followed.
pub(crate) fn walk(dir: &Path, depth: usize) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for p in sorted_dir(dir) {
        let Ok(meta) = p.symlink_metadata() else {
            continue;
        };
        if meta.is_dir() && depth > 0 {
            out.extend(walk(&p, depth - 1));
        } else if meta.is_file() {
            out.push(p);
        }
    }
    out
}

/// Every name in a directory tree that is not a directory: files and symlinks.
pub(crate) fn names(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for p in sorted_dir(dir) {
        if p.is_dir() && !p.is_symlink() {
            out.extend(names(&p));
        } else {
            out.push(p);
        }
    }
    out
}

/// The files of a model directory outside the HF cache. The directory can hold other things
/// of the user, so only names that a model repo has count: weights, configs and tokenizers,
/// also in the `1_Pooling` directories of sentence-transformers.
pub(crate) fn dir_model_files(dir: &Path) -> Vec<PathBuf> {
    let ours = |p: &PathBuf| {
        let name = p
            .file_name()
            .map(|n| n.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        let ext = name.rsplit_once('.').map_or("", |(_, e)| e);
        !p.is_dir()
            && (matches!(ext, "safetensors" | "json" | "jinja" | "model" | "tiktoken")
                || matches!(name.as_str(), "merges.txt" | "vocab.txt" | "readme.md"))
    };
    let mut out = Vec::new();
    for p in sorted_dir(dir) {
        let numbered = p
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(|n| n.split_once('_'))
            .is_some_and(|(n, _)| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()));
        if numbered && p.is_dir() && !p.is_symlink() {
            out.extend(sorted_dir(&p).into_iter().filter(ours));
        } else if ours(&p) {
            out.push(p);
        }
    }
    out
}

/// The paths of the files that an entry needs, as its store names them. For Ollama that is
/// the manifest and each blob it names.
pub(crate) fn files_of(e: &Entry, tags: &HashMap<String, Vec<PathBuf>>) -> Vec<PathBuf> {
    if Store::of(&e.source) == Store::Ollama {
        return tags
            .get(&e.name)
            .cloned()
            .unwrap_or_else(|| vec![e.path.clone()]);
    }
    if e.path.is_dir() {
        return match Store::of(&e.source) {
            Store::Hf => names(&e.path).into_iter().filter(|p| !is_gguf(p)).collect(),
            _ => dir_model_files(&e.path),
        };
    }
    let mut out = match &e.info {
        Ok(info) => info.files.clone(),
        Err(_) => vec![e.path.clone()],
    };
    out.extend(projector(e).map(Path::to_owned));
    out
}

/// The vision projector of an entry: from its store's record, or next to the model.
pub(crate) fn projector(e: &Entry) -> Option<&Path> {
    let next = || e.info.as_ref().ok()?.mmproj.as_ref().map(|m| &*m.path);
    e.mmproj.as_deref().or_else(next)
}

/// The manifest and the blobs of each Ollama tag. A tag whose manifest cannot be read has
/// only the manifest.
fn tag_files(root: &Path) -> HashMap<String, Vec<PathBuf>> {
    ollama::tags(root)
        .into_iter()
        .map(|t| {
            let mut files = ollama::blobs(root, &t.manifest).unwrap_or_default();
            files.push(t.manifest);
            (t.name, files)
        })
        .collect()
}

fn is_partial(p: &Path) -> bool {
    let name = p
        .file_name()
        .map(|n| n.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    [".incomplete", ".partial", ".part", ".downloading"]
        .iter()
        .any(|end| name.ends_with(end))
        // Ollama: `sha256-<hex>-partial`, and `-partial-0` for each piece.
        || name.contains("-partial")
}

/// The files of the stores that count even if no model uses them, with the name to show
/// them under. In a loose directory that is only what looks like a model, because the rest
/// is not ours to report.
fn all_files(roots: &Roots) -> Vec<(Store, String, PathBuf)> {
    const DEEP: usize = 16;
    let mut out = Vec::new();
    for repo in roots.hf_hub.iter().flat_map(|r| sorted_dir(r)) {
        let dir = repo.file_name().map(|n| n.to_string_lossy().into_owned());
        if let Some(name) = dir.as_deref().and_then(|d| d.strip_prefix("models--")) {
            let name = name.replacen("--", "/", 1);
            out.extend(
                walk(&repo, DEEP)
                    .into_iter()
                    .map(|f| (Store::Hf, name.clone(), f)),
            );
        }
    }
    if let Some(root) = &roots.ollama {
        for sub in ["blobs", "manifests"] {
            let files = walk(&root.join(sub), DEEP).into_iter();
            out.extend(files.map(|f| (Store::Ollama, sub.to_owned(), f)));
        }
    }
    let below = |root: &Path, f: &Path| {
        let dir = f.parent().unwrap_or(root);
        match dir.strip_prefix(root) {
            Ok(rel) if !rel.as_os_str().is_empty() => rel.display().to_string(),
            _ => dir.display().to_string(),
        }
    };
    for root in &roots.lmstudio {
        let files = walk(root, DEEP).into_iter();
        out.extend(files.map(|f| (Store::LmStudio, below(root, &f), f)));
    }
    for root in &roots.extra {
        let weights = |f: &PathBuf| {
            is_gguf(f) || is_partial(f) || f.extension().is_some_and(|x| x == "safetensors")
        };
        let files = walk(root, crate::loose::MAX_DEPTH + 1).into_iter();
        out.extend(
            files
                .filter(weights)
                .map(|f| (Store::Loose, below(root, &f), f)),
        );
    }
    out
}

/// The bytes that only the entries in `chosen` (indices into `scan.entries`) use: what is
/// free again when all of them are gone.
pub fn bytes_only_in(roots: &Roots, scan: &Scan, chosen: &HashSet<usize>) -> u64 {
    let tags: HashMap<String, Vec<PathBuf>> =
        roots.ollama.iter().flat_map(|r| tag_files(r)).collect();
    // Each file, with its size while only chosen entries use it.
    let mut files: HashMap<Identity, u64> = HashMap::new();
    for (i, e) in scan.entries.iter().enumerate() {
        for p in files_of(e, &tags) {
            let Ok(real) = std::fs::canonicalize(p) else {
                continue;
            };
            let Ok(meta) = real.metadata() else { continue };
            let size = files.entry(identity(&real, &meta)).or_insert(meta.len());
            if !chosen.contains(&i) {
                *size = 0;
            }
        }
    }
    files.values().sum()
}

/// Count what the stores hold. `scan` is the scan of the same `roots`.
pub fn usage(roots: &Roots, scan: &Scan) -> Usage {
    struct Counted {
        size: u64,
        /// The entries that use it.
        users: Vec<usize>,
        volume: Option<PathBuf>,
    }
    let mut volumes: BTreeMap<PathBuf, VolumeUse> = BTreeMap::new();
    let mut mount_of: HashMap<PathBuf, Option<PathBuf>> = HashMap::new();
    let mut mount = |real: &Path| {
        let dir = real.parent().unwrap_or(real).to_owned();
        let found = mount_of.entry(dir.clone()).or_insert_with(|| {
            let volume = volume(&dir)?;
            let mount = volume.mount.clone();
            volumes.entry(mount.clone()).or_insert(VolumeUse {
                volume,
                model_bytes: 0,
            });
            Some(mount)
        });
        found.clone()
    };
    // A root without files still shows how much is free there.
    let all_roots = roots.hf_hub.iter().chain(&roots.ollama);
    for root in all_roots.chain(&roots.lmstudio).chain(&roots.extra) {
        if root.exists() {
            mount(&root.join("."));
        }
    }
    let mut files: HashMap<Identity, Counted> = HashMap::new();
    let mut see = |path: &Path| -> Option<(Identity, u64, Option<PathBuf>)> {
        let real = std::fs::canonicalize(path).ok()?;
        let meta = real.metadata().ok().filter(|m| m.is_file())?;
        Some((identity(&real, &meta), meta.len(), mount(&real)))
    };

    let tags: HashMap<String, Vec<PathBuf>> =
        roots.ollama.iter().flat_map(|r| tag_files(r)).collect();
    let needs: Vec<Vec<PathBuf>> = scan.entries.iter().map(|e| files_of(e, &tags)).collect();
    for (i, paths) in needs.iter().enumerate() {
        for p in paths {
            if let Some((id, size, volume)) = see(p) {
                let f = files.entry(id).or_insert(Counted {
                    size,
                    users: Vec::new(),
                    volume,
                });
                if f.users.last() != Some(&i) {
                    f.users.push(i);
                }
            }
        }
    }

    // The order of the report decides who counts a shared file: models that can run before
    // the rest, then the largest.
    let mut sizes = vec![0; scan.entries.len()];
    for f in files.values() {
        for &i in &f.users {
            sizes[i] += f.size;
        }
    }
    let mut order: Vec<usize> = (0..scan.entries.len()).collect();
    order.sort_by(|&a, &b| {
        let key = |i: usize| (scan.entries[i].info.is_err(), std::cmp::Reverse(sizes[i]));
        (key(a), &scan.entries[a].name).cmp(&(key(b), &scan.entries[b].name))
    });
    let mut rank = vec![0; order.len()];
    for (r, &i) in order.iter().enumerate() {
        rank[i] = r;
    }

    let mut out = Usage::default();
    let mut stores: BTreeMap<Store, StoreUse> = BTreeMap::new();
    let mut store_adds = |store: Store, bytes: u64, models: usize| {
        let s = stores.entry(store).or_insert(StoreUse {
            store,
            bytes: 0,
            models: 0,
        });
        s.bytes += bytes;
        s.models += models;
    };
    #[derive(Default, Clone)]
    struct Share {
        bytes: u64,
        files: usize,
        shared: u64,
        with: BTreeSet<usize>,
    }
    let mut shares = vec![Share::default(); order.len()];
    let mut on_volume: HashMap<PathBuf, u64> = HashMap::new();
    let mut count = |size: u64, volume: &Option<PathBuf>| {
        out.total_bytes += size;
        if let Some(v) = volume {
            *on_volume.entry(v.clone()).or_default() += size;
        }
    };
    for f in files.values() {
        count(f.size, &f.volume);
        let first = f.users.iter().copied().min_by_key(|&i| rank[i]);
        for &i in &f.users {
            let s = &mut shares[i];
            if Some(i) == first {
                s.bytes += f.size;
                s.files += 1;
            }
            if f.users.len() > 1 {
                s.shared += f.size;
                s.with.extend(f.users.iter().filter(|&&j| j != i));
            }
        }
    }
    let mut other: BTreeMap<(Store, Kind, String), (u64, usize)> = BTreeMap::new();
    for &i in &order {
        let (e, s) = (&scan.entries[i], &shares[i]);
        let store = Store::of(&e.source);
        store_adds(store, s.bytes, usize::from(e.info.is_ok()));
        if e.info.is_err() {
            let kind = if e.unsupported {
                Kind::Unsupported
            } else {
                Kind::Unreadable
            };
            let o = other.entry((store, kind, e.name.clone())).or_default();
            o.0 += s.bytes;
            o.1 += s.files;
            continue;
        }
        let with: BTreeSet<&str> = s.with.iter().map(|&j| &*scan.entries[j].name).collect();
        out.models.push(Model {
            name: e.name.clone(),
            store,
            path: e.path.clone(),
            bytes: s.bytes,
            size_bytes: sizes[i],
            shared_bytes: s.shared,
            shared_with: with.into_iter().map(str::to_owned).collect(),
        });
    }

    // What no entry uses. A model kind that `scan` skips (a classifier) has an issue on its
    // directory.
    let skipped: HashSet<String> = roots
        .hf_hub
        .iter()
        .flat_map(|hub| scan.issues.iter().map(move |i| (hub, i)))
        .filter(|(_, i)| i.path.is_dir())
        .filter_map(|(hub, i)| {
            let rel = i.path.strip_prefix(hub).ok()?;
            // On the repo itself the issue is a download that never completed.
            rel.components().nth(1)?;
            let repo = rel.components().next()?.as_os_str().to_str()?;
            Some(repo.strip_prefix("models--")?.replacen("--", "/", 1))
        })
        .collect();
    let mut extra: HashSet<Identity> = HashSet::new();
    for (store, name, path) in all_files(roots) {
        let Some((id, size, volume)) = see(&path) else {
            continue;
        };
        // Lock files and markers have no bytes to report.
        if size == 0 || files.contains_key(&id) || !extra.insert(id) {
            continue;
        }
        let kind = if is_partial(&path) {
            Kind::Partial
        } else if store == Store::Hf && skipped.contains(&name) {
            Kind::Unsupported
        } else {
            Kind::Unlisted
        };
        count(size, &volume);
        store_adds(store, size, 0);
        let o = other.entry((store, kind, name)).or_default();
        o.0 += size;
        o.1 += 1;
    }
    out.other = other
        .into_iter()
        .map(|((store, kind, name), (bytes, files))| Other {
            name,
            store,
            kind,
            bytes,
            files,
        })
        .collect();
    out.other
        .sort_by(|a, b| (b.bytes, &a.name).cmp(&(a.bytes, &b.name)));
    out.stores = stores.into_values().collect();
    out.volumes = volumes
        .into_values()
        .map(|mut v| {
            v.model_bytes = on_volume.get(&v.volume.mount).copied().unwrap_or(0);
            v
        })
        .collect();
    out
}
