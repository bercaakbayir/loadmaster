//! Duplicate model files across the stores: the same bytes in two places (a GGUF in the
//! Hugging Face cache and again under LM Studio, or copied to a loose directory). [`find`]
//! reads; [`reclaim`] is the only function here that changes the disk, and only for the
//! group it is handed.

use std::collections::{BTreeMap, HashSet};
use std::io::Read;
use std::ops::ControlFlow;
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

    pub fn of(source: &Source) -> Store {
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

#[cfg(unix)]
pub(crate) type Identity = (u64, u64, PathBuf);

/// A file as the operating system identifies it: two hard links to one file are one file,
/// and waste nothing.
#[cfg(unix)]
pub(crate) fn identity(real: &Path, meta: &std::fs::Metadata) -> Identity {
    use std::os::unix::fs::MetadataExt;
    let _ = real;
    (meta.dev(), meta.ino(), PathBuf::new())
}

/// Windows: the volume serial number and the file index. The index is only sure to stay the
/// same while the file is open, so each file stays open for as long as identities are
/// compared (ADR 0032).
#[cfg(not(unix))]
#[derive(PartialEq, Eq, Hash)]
pub(crate) enum Identity {
    File(same_file::Handle),
    /// A file that cannot be opened. It is reported as unreadable if its hash is needed.
    Path(PathBuf),
}

#[cfg(not(unix))]
pub(crate) fn identity(real: &Path, _meta: &std::fs::Metadata) -> Identity {
    match same_file::Handle::from_path(real) {
        Ok(file) => Identity::File(file),
        Err(_) => Identity::Path(real.to_owned()),
    }
}

/// The sha256 a store already gives a blob in its name: `<64 hex>` in the HF cache (LFS
/// files), `sha256-<64 hex>` in Ollama.
fn named_hash(real: &Path) -> Option<String> {
    let name = real.file_name()?.to_str()?;
    let hex = name.strip_prefix("sha256-").unwrap_or(name);
    (hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
        .then(|| hex.to_ascii_lowercase())
}

/// `None`: `progress` said stop.
fn hash_file(
    path: &Path,
    progress: &mut dyn FnMut(u64) -> ControlFlow<()>,
) -> std::io::Result<Option<String>> {
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut done = 0;
    loop {
        if progress(done).is_break() {
            return Ok(None);
        }
        match f.read(&mut buf)? {
            0 => break,
            n => {
                h.update(&buf[..n]);
                done += n as u64;
            }
        }
    }
    Ok(Some(crate::pull::hex(&h.finalize())))
}

/// Find the duplicates among the model files of a scan (every part of a split model, and
/// projectors). Files are compared by size first and hashed only when two have the same
/// size; `hashing(path, done, bytes)` is called before each file that is read (`done` is 0)
/// and while it is read, and can stop the search: the result is then `None`. `keep` is the
/// order of preference for the copy that stays; stores not named come after, in the order
/// hf, ollama, lmstudio, loose.
pub fn find(
    scan: &Scan,
    keep: &[Store],
    hashing: &mut dyn FnMut(&Path, u64, u64) -> ControlFlow<()>,
) -> Option<Report> {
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
    // No more files to compare: on Windows this closes them.
    drop(seen);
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
                    match hash_file(&f.copy.real, &mut |done| {
                        hashing(&f.copy.real, done, f.size)
                    }) {
                        Ok(Some(h)) => Ok(h),
                        Ok(None) => return None,
                        Err(e) => Err(e),
                    }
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
    Some(report)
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

// Here and not in `tests/`: the Windows CI job runs only unit tests, and the identity of a
// file is what differs there.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::Roots;

    fn model() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/gguf/qwen3-8b/Qwen3-8B-Q4_K_M.gguf")
    }

    fn run(roots: &Roots) -> Report {
        find(&crate::scan(roots), &[], &mut |_, _, _| {
            ControlFlow::Continue(())
        })
        .unwrap()
    }

    #[test]
    fn hard_links_are_one_file_and_a_copy_is_a_duplicate() {
        let dir = tempfile::tempdir().unwrap();
        let file = |name: &str| dir.path().join(name);
        let roots = Roots {
            extra: vec![dir.path().to_owned()],
            ..Roots::default()
        };
        std::fs::copy(model(), file("a.gguf")).unwrap();
        std::fs::hard_link(file("a.gguf"), file("b.gguf")).unwrap();
        assert_eq!(crate::scan(&roots).entries.len(), 2);
        let r = run(&roots);
        assert_eq!((r.duplicates.len(), r.wasted_bytes), (0, 0), "{r:?}");

        std::fs::copy(model(), file("c.gguf")).unwrap();
        let r = run(&roots);
        let size = std::fs::metadata(model()).unwrap().len();
        assert_eq!((r.duplicates.len(), r.wasted_bytes), (1, size), "{r:?}");
        assert_eq!(r.duplicates[0].copies.len(), 2, "{r:?}");
        assert!(r.unreadable.is_empty(), "{r:?}");

        // After `gc --link` nothing is wasted, and every name is still there.
        for done in reclaim(&r.duplicates[0], Action::Link) {
            assert_eq!((done.error, done.freed_bytes), (None, size));
        }
        let r = run(&roots);
        assert_eq!((r.duplicates.len(), r.wasted_bytes), (0, 0), "{r:?}");
        assert_eq!(crate::scan(&roots).entries.len(), 3);
    }

    #[test]
    fn a_search_can_be_stopped_while_it_hashes() {
        let dir = tempfile::tempdir().unwrap();
        for name in ["a.gguf", "b.gguf"] {
            std::fs::copy(model(), dir.path().join(name)).unwrap();
        }
        let roots = Roots {
            extra: vec![dir.path().to_owned()],
            ..Roots::default()
        };
        let stopped = find(&crate::scan(&roots), &[], &mut |_, _, _| {
            ControlFlow::Break(())
        });
        assert!(stopped.is_none());
    }

    /// `pull` on Windows puts a hard link to the blob in the snapshot.
    #[test]
    fn a_pulled_model_is_no_duplicate_of_its_own_blob() {
        let dir = tempfile::tempdir().unwrap();
        let hub = dir.path().join("hub");
        let repo = hub.join("models--org--repo");
        let (blobs, snapshot) = (repo.join("blobs"), repo.join("snapshots/abc"));
        for d in [&blobs, &snapshot, &repo.join("refs")] {
            std::fs::create_dir_all(d).unwrap();
        }
        std::fs::write(repo.join("refs/main"), "abc").unwrap();
        // The blob, under a name that a scan of the directory finds.
        let blob = blobs.join("blob.gguf");
        std::fs::copy(model(), &blob).unwrap();
        std::fs::hard_link(&blob, snapshot.join("m.gguf")).unwrap();
        let roots = Roots {
            hf_hub: Some(hub),
            extra: vec![blobs],
            ..Roots::default()
        };
        assert_eq!(crate::scan(&roots).entries.len(), 2);
        let r = run(&roots);
        assert_eq!((r.duplicates.len(), r.wasted_bytes), (0, 0), "{r:?}");
    }
}
