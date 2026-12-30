//! How much can still be written to the disks that hold the model stores.

use std::path::{Path, PathBuf};

use crate::Roots;

/// The free space at one store root.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RootSpace {
    pub root: PathBuf,
    /// Free bytes of the volume that holds `root`. `None` when the system does not say.
    /// Roots on one volume each report the same free bytes, so do not add them up.
    pub free: Option<u64>,
}

/// The free bytes of the volume of each store root, in the order that [`crate::scan`] reads
/// the roots. A root that does not exist yet reports the volume it would be on.
pub fn free_per_root(roots: &Roots) -> Vec<RootSpace> {
    roots
        .hf_hub
        .iter()
        .chain(&roots.ollama)
        .chain(&roots.lmstudio)
        .chain(&roots.extra)
        .map(|root| RootSpace {
            root: root.clone(),
            free: free_space(root),
        })
        .collect()
}

/// The bytes that can still be written to the disk that holds `path`, which need not exist
/// yet. `None` when the system does not say.
#[cfg(unix)]
pub fn free_space(path: &Path) -> Option<u64> {
    let there = path.ancestors().find(|p| p.exists())?;
    let v = rustix::fs::statvfs(there).ok()?;
    Some(v.f_bavail * v.f_frsize)
}

#[cfg(not(unix))]
pub fn free_space(_path: &Path) -> Option<u64> {
    None
}

/// One volume (a mounted disk) that holds model stores.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct Volume {
    /// The topmost directory of the volume above the store, for example `/`.
    pub mount: PathBuf,
    /// `None` when the system does not say.
    pub total_bytes: Option<u64>,
    /// What can still be written.
    pub free_bytes: Option<u64>,
}

/// The volume that holds `path`, which need not exist yet. Two paths on one volume give the
/// same `mount`, so it also tells volumes apart.
#[cfg(unix)]
pub fn volume(path: &Path) -> Option<Volume> {
    use std::os::unix::fs::MetadataExt;
    let there = path.ancestors().find(|p| p.exists())?;
    let there = std::fs::canonicalize(there).ok()?;
    let dev = |p: &Path| p.metadata().ok().map(|m| m.dev());
    let id = dev(&there)?;
    let mount = there
        .ancestors()
        .take_while(|p| dev(p) == Some(id))
        .last()?;
    let v = rustix::fs::statvfs(&there).ok()?;
    Some(Volume {
        mount: mount.to_owned(),
        total_bytes: Some(v.f_blocks * v.f_frsize),
        free_bytes: Some(v.f_bavail * v.f_frsize),
    })
}

/// Without a system call for the sizes, only the drive is known.
#[cfg(not(unix))]
pub fn volume(path: &Path) -> Option<Volume> {
    let there = path.ancestors().find(|p| p.exists())?;
    let there = std::fs::canonicalize(there).ok()?;
    Some(Volume {
        mount: there.ancestors().last()?.to_owned(),
        total_bytes: None,
        free_bytes: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn a_path_that_does_not_exist_yet_reports_the_volume_it_would_be_on() {
        let dir = tempfile::tempdir().unwrap();
        let v = rustix::fs::statvfs(dir.path()).unwrap();
        let free = free_space(&dir.path().join("not/there/yet.gguf")).unwrap();
        assert!(free > 0);
        assert!(free <= v.f_blocks * v.f_frsize, "{free} is over the volume");
    }

    #[test]
    fn every_root_is_reported_in_scan_order() {
        let dir = tempfile::tempdir().unwrap();
        let at = |n: &str| dir.path().join(n);
        let roots = Roots {
            hf_hub: Some(at("hub")),
            ollama: Some(at("ollama")),
            lmstudio: vec![at("lms-a"), at("lms-b")],
            extra: vec![at("extra")],
        };
        let got = free_per_root(&roots);
        let names: Vec<_> = got.iter().map(|r| r.root.clone()).collect();
        assert_eq!(names, ["hub", "ollama", "lms-a", "lms-b", "extra"].map(at));
        assert!(got.iter().all(|r| r.free.is_some() == cfg!(unix)));
        assert!(free_per_root(&Roots::default()).is_empty());
    }
}
