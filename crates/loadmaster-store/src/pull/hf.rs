//! Pull GGUF files from the Hugging Face Hub into the hub cache, in the layout
//! `huggingface_hub` and llama.cpp's `--hf-repo` use: `models--<org>--<name>/blobs/<hash>`,
//! `snapshots/<commit>/<path>` symlinks into the blobs, and `refs/<branch>` naming the
//! commit. `loadmaster scan`, `hf download` and `llama-server -hf` all find the result.

use std::ops::ControlFlow;
use std::path::{Path, PathBuf};

use loadmaster_model::ModelInfo;
use serde::Serialize;

use super::{Blob, Body, Error, Status, fetch_blob};
use crate::quants::repo_quants;
use crate::remote::{self, Hub, RemoteFile};

/// What a pull of one quant downloads: the model from its header, and its files.
#[derive(Debug)]
pub struct Selection {
    /// The model as `plan` sees it (headers only), with its projector when it has one.
    pub info: ModelInfo,
    /// Every part of the model, then the projector.
    pub files: Vec<RemoteFile>,
    /// The projector's path in the repo, when the model has one.
    pub projector: Option<String>,
}

impl Selection {
    pub fn total_bytes(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }
}

/// The files a pull of `file` needs: every part when the model is split (`file` can be any
/// part), and the vision or audio projector `plan` pairs with it. Reads headers only.
pub fn select(
    hub: &Hub,
    repo: &str,
    rev: &str,
    file: &str,
    files: &[RemoteFile],
) -> Result<Selection, remote::Error> {
    let quants = repo_quants(files);
    let quant = quants.iter().find(|q| q.parts.iter().any(|p| p == file));
    let first = quant.map_or(file, |q| q.file.as_str());
    let info = hub.open_gguf(repo, rev, first, files)?;
    let mut names: Vec<String> = quant.map_or_else(|| vec![file.to_owned()], |q| q.parts.clone());
    // The projector's path is the URL `open_gguf` read its header from.
    let prefix = hub.file_url(repo, rev, "");
    let projector = info.mmproj.as_ref().and_then(|m| {
        m.path
            .to_str()
            .and_then(|p| p.strip_prefix(prefix.as_str()))
            .map(str::to_owned)
    });
    names.extend(projector.clone());
    let files = names
        .iter()
        .filter_map(|n| files.iter().find(|f| f.path == *n).cloned())
        .collect();
    Ok(Selection {
        info,
        files,
        projector,
    })
}

/// One file after a pull.
#[derive(Debug, Clone, Serialize)]
pub struct Pulled {
    /// The path in the repo.
    pub file: String,
    pub size_bytes: u64,
    pub sha256: Option<String>,
    pub status: Status,
    /// The file in the snapshot: what a runtime or `loadmaster plan` is pointed at.
    pub path: PathBuf,
}

/// The cache directory of a repo: `<root>/models--org--name`.
pub fn repo_dir(root: &Path, repo: &str) -> PathBuf {
    root.join(format!("models--{}", repo.replace('/', "--")))
}

/// Where `file` of `repo` at `commit` is in the cache, whether or not it is there.
pub fn snapshot_path(root: &Path, repo: &str, commit: &str, file: &str) -> PathBuf {
    repo_dir(root, repo)
        .join("snapshots")
        .join(commit)
        .join(file)
}

/// Download `files` of `repo` at `commit` into the hub cache at `root`. `rev` is what the
/// user asked for; when it is a branch or tag, `refs/<rev>` is pointed at the commit.
/// `progress(index, bytes_on_disk)` reports the file being written, and can stop the pull.
pub fn pull(
    hub: &Hub,
    root: &Path,
    repo: &str,
    rev: &str,
    commit: &str,
    files: &[RemoteFile],
    progress: &mut dyn FnMut(usize, u64) -> ControlFlow<()>,
) -> Result<Vec<Pulled>, Error> {
    let dir = repo_dir(root, repo);
    let io = |path: &Path| {
        let path = path.to_owned();
        move |e: std::io::Error| Error::Io {
            path,
            reason: e.to_string(),
        }
    };
    let mut out = Vec::with_capacity(files.len());
    for (i, f) in files.iter().enumerate() {
        // `huggingface_hub` names a blob by the file's ETag: the sha256 for an LFS file,
        // the git blob id otherwise.
        let blob_name = f
            .sha256
            .as_deref()
            .or(f.oid.as_deref())
            .filter(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_hexdigit()))
            .ok_or_else(|| Error::NoDigest {
                name: f.path.clone(),
            })?;
        let dest = dir.join("blobs").join(blob_name);
        let status = fetch_blob(
            &Blob {
                name: &f.path,
                dest: &dest,
                size: f.size,
                sha256: f.sha256.as_deref(),
            },
            &mut |from| {
                let (resp, partial) = hub.stream(repo, commit, &f.path, from)?;
                Ok(Body {
                    reader: Box::new(resp),
                    partial,
                })
            },
            &mut |done| progress(i, done),
        )?;
        let link = snapshot_path(root, repo, commit, &f.path);
        if let Some(parent) = link.parent() {
            std::fs::create_dir_all(parent).map_err(io(parent))?;
        }
        // From `snapshots/<commit>/<dirs>/` up to the repo directory.
        let up = "../".repeat(2 + f.path.matches('/').count());
        let target = PathBuf::from(format!("{up}blobs/{blob_name}"));
        if link.symlink_metadata().is_ok() {
            std::fs::remove_file(&link).map_err(io(&link))?;
        }
        link_blob(&target, &dest, &link).map_err(io(&link))?;
        out.push(Pulled {
            file: f.path.clone(),
            size_bytes: f.size,
            sha256: f.sha256.clone(),
            status,
            path: link,
        });
    }
    if rev != commit {
        let r = dir.join("refs").join(rev);
        if let Some(parent) = r.parent() {
            std::fs::create_dir_all(parent).map_err(io(parent))?;
        }
        std::fs::write(&r, commit).map_err(io(&r))?;
    }
    Ok(out)
}

#[cfg(unix)]
fn link_blob(target: &Path, _blob: &Path, link: &Path) -> std::io::Result<()> {
    std::os::unix::fs::symlink(target, link)
}

/// Windows needs a privilege for symlinks; a hard link shows the same file.
#[cfg(not(unix))]
fn link_blob(_target: &Path, blob: &Path, link: &Path) -> std::io::Result<()> {
    std::fs::hard_link(blob, link).or_else(|_| std::fs::copy(blob, link).map(|_| ()))
}
