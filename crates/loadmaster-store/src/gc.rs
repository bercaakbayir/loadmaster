//! Duplicate model files across the stores: the same bytes in two places (a GGUF in the
//! Hugging Face cache and again under LM Studio, or copied to a loose directory). [`find`]
//! reads; [`reclaim`] is the only function here that changes the disk, and only for the
//! group it is handed.

use std::collections::{BTreeMap, HashSet};
use std::io::Read;
use std::path::{Path, PathBuf};

use loadmaster_model::Source;
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::Scan;

/// The store a file is in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Store {
    Hf,
    Ollama,
    LmStudio,
    Loose,
}

impl Store {
    pub fn name(self) -> &'static str {
        match self {
            Store::Hf => "hf",
            Store::Ollama => "ollama",
            Store::LmStudio => "lmstudio",
            Store::Loose => "loose",
        }
    }

    fn of(source: &Source) -> Store {
        match source {
            Source::HfCache { .. } | Source::HfRemote { .. } => Store::Hf,
            Source::Ollama { .. } => Store::Ollama,
            Source::LmStudio { .. } => Store::LmStudio,
            Source::Loose => Store::Loose,
        }
    }
}

/// One place a file's bytes are.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Copy {
    /// The path the store shows (in the HF cache, a snapshot symlink).
    pub path: PathBuf,
    /// The file itself, with symlinks resolved.
    pub real: PathBuf,
    pub store: Store,
    /// The model the file belongs to, as `loadmaster scan` names it.
    pub model: String,
    /// The copy that stays; the others are the waste.
    pub keep: bool,
}

/// The same bytes in more than one place.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Group {
    pub sha256: String,
    pub size_bytes: u64,
    /// Bytes the copies after the first take: `size_bytes` for each.
    pub wasted_bytes: u64,
    /// The copy to keep first.
    pub copies: Vec<Copy>,
}

#[derive(Debug, Default, Serialize)]
pub struct Report {
    pub duplicates: Vec<Group>,
    pub wasted_bytes: u64,
    /// Files that could not be read, with the reason; they are in no group.
    pub unreadable: Vec<(PathBuf, String)>,
}

/// A file as the operating system identifies it: two hard links to one file are one file,
/// and waste nothing.
#[cfg(unix)]
fn identity(real: &Path, meta: &std::fs::Metadata) -> (u64, u64, PathBuf) {
    use std::os::unix::fs::MetadataExt;
    let _ = real;
    (meta.dev(), meta.ino(), PathBuf::new())
}

#[cfg(not(unix))]
fn identity(real: &Path, _meta: &std::fs::Metadata) -> (u64, u64, PathBuf) {
    (0, 0, real.to_owned())
}

/// The sha256 a store already gives a blob in its name: `<64 hex>` in the HF cache (LFS
/// files), `sha256-<64 hex>` in Ollama.
fn named_hash(real: &Path) -> Option<String> {
    let name = real.file_name()?.to_str()?;
    let hex = name.strip_prefix("sha256-").unwrap_or(name);
    (hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
        .then(|| hex.to_ascii_lowercase())
}

fn hash_file(path: &Path) -> std::io::Result<String> {
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        match f.read(&mut buf)? {
            0 => break,
            n => h.update(&buf[..n]),
        }
    }
    Ok(crate::pull::hex(&h.finalize()))
}

/// Find the duplicates among the model files of a scan (every part of a split model, and
/// projectors). Files are compared by size first and hashed only when two have the same
/// size; `hashing(path, bytes)` is called before each file that is read. `keep` is the
/// order of preference for the copy that stays; stores not named come after, in the order
/// hf, ollama, lmstudio, loose.
pub fn find(scan: &Scan, keep: &[Store], hashing: &mut dyn FnMut(&Path, u64)) -> Report {
    struct File {
        copy: Copy,
        size: u64,
    }
    let mut report = Report::default();
    let mut seen = HashSet::new();
    let mut by_size: BTreeMap<u64, Vec<File>> = BTreeMap::new();
    for e in &scan.entries {
        let Ok(info) = &e.info else { continue };
        let projector = e.mmproj.iter().chain(info.mmproj.as_ref().map(|m| &m.path));
        for path in info.files.iter().chain(projector) {
            let Ok(real) = std::fs::canonicalize(path) else {
                continue;
            };
            let Ok(meta) = std::fs::metadata(&real) else {
                continue;
            };
            // Directories (safetensors models) are not compared.
            if !meta.is_file() || !seen.insert(identity(&real, &meta)) {
                continue;
            }
            by_size.entry(meta.len()).or_default().push(File {
                size: meta.len(),
                copy: Copy {
                    path: path.clone(),
                    real,
                    store: Store::of(&e.source),
                    model: e.name.clone(),
                    keep: false,
                },
            });
        }
    }
    let rank = |s: Store| {
        keep.iter()
            .position(|k| *k == s)
            .unwrap_or(keep.len() + s as usize)
    };
    for (size, files) in by_size {
        if files.len() < 2 || size == 0 {
            continue;
        }
        let mut by_hash: BTreeMap<String, Vec<Copy>> = BTreeMap::new();
        for f in files {
            let hash = match named_hash(&f.copy.real) {
                Some(h) => Ok(h),
                None => {
                    hashing(&f.copy.real, f.size);
                    hash_file(&f.copy.real)
                }
            };
            match hash {
                Ok(h) => by_hash.entry(h).or_default().push(f.copy),
                Err(e) => report.unreadable.push((f.copy.real, e.to_string())),
            }
        }
        for (sha256, mut copies) in by_hash {
            if copies.len() < 2 {
                continue;
            }
            copies.sort_by(|a, b| (rank(a.store), &a.path).cmp(&(rank(b.store), &b.path)));
            copies[0].keep = true;
            let wasted_bytes = size * (copies.len() as u64 - 1);
            report.wasted_bytes += wasted_bytes;
            report.duplicates.push(Group {
                sha256,
                size_bytes: size,
                wasted_bytes,
                copies,
            });
        }
    }
    // The biggest waste first.
    report
        .duplicates
        .sort_by(|a, b| (b.wasted_bytes, &a.sha256).cmp(&(a.wasted_bytes, &b.sha256)));
    report
}

/// How to get the space of a duplicate back.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Action {
    /// Replace each extra copy with a hard link to the kept one. Every store still has its
    /// file; the bytes are on disk once. Needs the copies on one filesystem.
    Link,
    /// Remove each extra copy. The store it was in no longer has the model.
    Delete,
}

/// What happened to one extra copy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Outcome {
    pub path: PathBuf,
    pub freed_bytes: u64,
    /// Why nothing was done to this copy.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Apply `action` to every copy of `group` that is not the kept one. A copy whose size
/// changed since the scan is left alone.
pub fn reclaim(group: &Group, action: Action) -> Vec<Outcome> {
    let Some(kept) = group.copies.iter().find(|c| c.keep) else {
        return Vec::new();
    };
    group
        .copies
        .iter()
        .filter(|c| !c.keep)
        .map(|c| {
            let done = (|| -> Result<(), String> {
                let same = |p: &Path| {
                    std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.len() == group.size_bytes)
                };
                if !same(&kept.real) || !same(&c.real) {
                    return Err("the file changed since the scan; run gc again".into());
                }
                match action {
                    Action::Link => {
                        // Link under a temporary name, then rename over the copy: the
                        // store never sees the file missing.
                        let mut name = c.real.file_name().unwrap_or_default().to_os_string();
                        name.push(".lm-gc");
                        let tmp = c.real.with_file_name(name);
                        let _ = std::fs::remove_file(&tmp);
                        std::fs::hard_link(&kept.real, &tmp).map_err(|e| {
                            format!(
                                "cannot hard-link to {} ({e}); copies on two filesystems can only be deleted",
                                kept.real.display()
                            )
                        })?;
                        std::fs::rename(&tmp, &c.real).map_err(|e| {
                            let _ = std::fs::remove_file(&tmp);
                            e.to_string()
                        })
                    }
                    Action::Delete => {
                        std::fs::remove_file(&c.real).map_err(|e| e.to_string())?;
                        // A snapshot symlink to the blob would be left dangling.
                        if c.path != c.real
                            && c.path.symlink_metadata().is_ok_and(|m| m.is_symlink())
                        {
                            let _ = std::fs::remove_file(&c.path);
                        }
                        Ok(())
                    }
                }
            })();
            Outcome {
                path: c.path.clone(),
                freed_bytes: if done.is_ok() { group.size_bytes } else { 0 },
                error: done.err(),
            }
        })
        .collect()
}
