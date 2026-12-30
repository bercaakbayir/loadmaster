//! Whether a download fits on the disk it goes to: what `suggest` and `pull` show, and what
//! `pull` checks before it starts.

use std::path::{Path, PathBuf};

use loadmaster_store::pull;
use loadmaster_store::remote::RemoteFile;
use serde::Serialize;

use super::pull::size;

/// Tests set the free bytes with this variable, so that they do not depend on the machine.
const FAKE_FREE: &str = "LOADMASTER_TEST_DISK_FREE";

/// The store that downloads go into, and the free space of its volume.
pub(crate) struct Disk {
    pub(crate) root: PathBuf,
    /// `None` when the system does not say.
    pub(crate) free: Option<u64>,
}

/// One download on that disk, as `--json` shows it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub(crate) struct DiskFit {
    /// The bytes that are not on the disk yet.
    #[serde(rename = "disk_need_bytes")]
    pub(crate) need: u64,
    #[serde(rename = "disk_free_bytes")]
    pub(crate) free: Option<u64>,
    /// `None` when the free space is not known.
    #[serde(rename = "fits_disk")]
    pub(crate) fits: Option<bool>,
}

impl Disk {
    pub(crate) fn at(root: PathBuf) -> Self {
        let free = match std::env::var(FAKE_FREE) {
            Ok(v) => v.parse().ok(),
            Err(_) => loadmaster_store::disk::free_space(&root),
        };
        Disk { root, free }
    }

    pub(crate) fn check(&self, need: u64) -> DiskFit {
        DiskFit {
            need,
            free: self.free,
            fits: self.free.map(|f| need <= f),
        }
    }

    /// `disk: 120.3 GiB free in ~/.cache/huggingface/hub`.
    pub(crate) fn line(&self) -> Option<String> {
        Some(format!(
            "disk: {} free in {}",
            size(self.free?),
            self.root.display()
        ))
    }

    /// The error for a download of `need` missing bytes that does not fit.
    pub(crate) fn refuse(&self, need: u64) -> anyhow::Result<()> {
        let Some(free) = self.free.filter(|f| *f < need) else {
            return Ok(());
        };
        anyhow::bail!(
            "not enough disk space in {}: the download needs {}, {} free. Free {} more, or pass --force; nothing was downloaded",
            self.root.display(),
            size(need),
            size(free),
            size(match need - free {
                // Rounded up, so that freeing it is enough.
                more if more >= 1 << 30 => more.next_multiple_of((1 << 30) / 10),
                more => more,
            })
        )
    }
}

impl DiskFit {
    pub(crate) fn too_large(&self) -> bool {
        self.fits == Some(false)
    }

    /// `disk: needs 8.4 GiB, 3.0 GiB free`, when it does not fit.
    pub(crate) fn reason(&self) -> Option<String> {
        let free = self.free.filter(|_| self.too_large())?;
        Some(format!(
            "disk: needs {}, {} free",
            size(self.need),
            size(free)
        ))
    }

    /// A FIT cell: `why` it does not fit in memory, if so, and that it does not fit on the
    /// disk; else `ok`.
    pub(crate) fn cell(&self, ok: String, why: Option<String>) -> String {
        match (why, self.reason()) {
            (None, None) => ok,
            (Some(a), Some(b)) => format!("✗ {a}; {b}"),
            (a, b) => format!("✗ {}", a.or(b).unwrap_or_default()),
        }
    }
}

/// The bytes of `files` of a Hub repo that are not in the cache at `root` yet.
pub(crate) fn missing_hf(root: &Path, repo: &str, files: &[RemoteFile]) -> u64 {
    let blobs = pull::hf::repo_dir(root, repo).join("blobs");
    files
        .iter()
        .map(|f| match f.sha256.as_ref().or(f.oid.as_ref()) {
            Some(name) => pull::missing(&blobs.join(name), f.size),
            None => f.size,
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    #[test]
    fn a_partial_download_counts_only_what_is_missing() {
        let dir = tempfile::tempdir().unwrap();
        let blobs = pull::hf::repo_dir(dir.path(), "org/repo").join("blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        let file = |name: &str| RemoteFile {
            sha256: Some(name.into()),
            ..RemoteFile::new(format!("{name}.gguf"), 100)
        };
        let files = [file("aa"), file("bb"), file("cc")];
        assert_eq!(missing_hf(dir.path(), "org/repo", &files), 300);
        std::fs::write(blobs.join("aa"), [0; 100]).unwrap();
        std::fs::write(blobs.join("bb.incomplete"), [0; 30]).unwrap();
        assert_eq!(missing_hf(dir.path(), "org/repo", &files), 170);
    }

    #[test]
    fn a_download_that_does_not_fit_is_refused_with_what_to_free() {
        let disk = |free| Disk {
            root: "/hub".into(),
            free,
        };
        let e = disk(Some(3 * GIB)).refuse(8 * GIB).unwrap_err().to_string();
        assert!(e.contains("needs 8.0 GiB, 3.0 GiB free. Free 5."), "{e}");
        assert!(disk(Some(8 * GIB)).refuse(8 * GIB).is_ok());
        assert!(disk(None).refuse(8 * GIB).is_ok());
        let d = disk(Some(3 * GIB)).check(8 * GIB);
        let cell = |why: Option<&str>| d.cell("gpu".into(), why.map(str::to_owned));
        assert_eq!(cell(None), "✗ disk: needs 8.0 GiB, 3.0 GiB free");
        assert_eq!(
            cell(Some("2.0 GiB short")),
            "✗ 2.0 GiB short; disk: needs 8.0 GiB, 3.0 GiB free"
        );
        assert_eq!(disk(None).check(8 * GIB).cell("gpu".into(), None), "gpu");
    }
}
