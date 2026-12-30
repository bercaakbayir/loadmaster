//! `gc` on a fake machine: the same GGUF in the HF cache, under LM Studio and in a loose
//! directory, next to files that only look alike.
#![cfg(unix)]

use std::os::unix::fs::{MetadataExt, symlink};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn fixture(rel: &str) -> Vec<u8> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/gguf");
    std::fs::read(root.join(rel)).unwrap()
}

struct Machine {
    home: tempfile::TempDir,
    blob: PathBuf,
    snapshot: PathBuf,
    lmstudio: PathBuf,
    loose: PathBuf,
}

fn write(path: &Path, bytes: &[u8]) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, bytes).unwrap();
}

fn machine() -> Machine {
    let home = tempfile::tempdir().unwrap();
    let h = home.path();
    let qwen = fixture("qwen3-8b/Qwen3-8B-Q4_K_M.gguf");
    let repo = h.join(".cache/huggingface/hub/models--fx--qwen3-8b-GGUF");
    let blob = repo.join("blobs/aaaa");
    write(&blob, &qwen);
    let snapshot = repo.join("snapshots/rev1/Qwen3-8B-Q4_K_M.gguf");
    std::fs::create_dir_all(snapshot.parent().unwrap()).unwrap();
    symlink("../../blobs/aaaa", &snapshot).unwrap();
    write(&repo.join("refs/main"), b"rev1");
    let lmstudio = h.join(".lmstudio/models/fx/qwen3-8b-GGUF/Qwen3-8B-Q4_K_M.gguf");
    write(&lmstudio, &qwen);
    let loose = h.join("models/copy-of-qwen.gguf");
    write(&loose, &qwen);
    // The same size, other bytes: not a duplicate. And a model that is there once.
    let mut other = qwen.clone();
    let last = other.len() - 1;
    other[last] ^= 1;
    write(&h.join("models/qwen-edited.gguf"), &other);
    write(
        &h.join("models/gemma.gguf"),
        &fixture("gemma-3-12b/gemma-3-12b-it-Q4_K_M.gguf"),
    );
    Machine {
        home,
        blob,
        snapshot,
        lmstudio,
        loose,
    }
}

fn gc(m: &Machine, args: &[&str]) -> (Option<i32>, String, String) {
    let models = m.home.path().join("models");
    let o = Command::new(env!("CARGO_BIN_EXE_loadmaster"))
        .arg("gc")
        .arg("--path")
        .arg(&models)
        .args(args)
        .env("HOME", m.home.path())
        .env("LOADMASTER_HOME", m.home.path().join("state"))
        .env_remove("HF_HOME")
        .env_remove("HF_HUB_CACHE")
        .env_remove("OLLAMA_MODELS")
        .stdin(Stdio::null())
        .output()
        .unwrap();
    (
        o.status.code(),
        String::from_utf8_lossy(&o.stdout).into_owned(),
        String::from_utf8_lossy(&o.stderr).into_owned(),
    )
}

fn inode(p: &Path) -> u64 {
    std::fs::metadata(p).unwrap().ino()
}

#[test]
fn lists_duplicates_with_the_bytes_wasted_and_changes_nothing() {
    let m = machine();
    let size = std::fs::metadata(&m.blob).unwrap().len();
    let (code, out, err) = gc(&m, &["--json"]);
    assert_eq!(code, Some(0), "{out}{err}");
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["action"], "none");
    assert_eq!(v["wasted_bytes"].as_u64(), Some(2 * size));
    let groups = v["duplicates"].as_array().unwrap();
    assert_eq!(groups.len(), 1, "{out}");
    let g = &groups[0];
    assert_eq!(g["size_bytes"].as_u64(), Some(size));
    assert_eq!(g["wasted_bytes"].as_u64(), Some(2 * size));
    assert_eq!(g["sha256"].as_str().unwrap().len(), 64);
    let stores: Vec<_> = g["copies"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| (c["store"].as_str().unwrap(), c["keep"].as_bool().unwrap()))
        .collect();
    assert_eq!(
        stores,
        [("hf", true), ("lmstudio", false), ("loose", false)]
    );

    let (code, out, err) = gc(&m, &[]);
    assert_eq!(code, Some(0), "{out}{err}");
    assert!(
        out.contains("3 copies") && out.contains("nothing was changed"),
        "{out}"
    );
    assert!(
        out.contains("copy-of-qwen.gguf") && !out.contains("qwen-edited"),
        "{out}"
    );
    assert!(!out.contains("gemma"), "{out}");

    // Asking to delete or link with nobody to confirm changes nothing either.
    for flag in ["--delete", "--link"] {
        let (code, out, err) = gc(&m, &[flag]);
        assert_eq!(code, Some(3), "{out}{err}");
        assert!(err.contains("nothing was changed; pass --yes"), "{err}");
    }
    for p in [&m.blob, &m.lmstudio, &m.loose] {
        assert_eq!(std::fs::metadata(p).unwrap().len(), size);
    }
    let all = [inode(&m.blob), inode(&m.lmstudio), inode(&m.loose)];
    assert!(all[0] != all[1] && all[1] != all[2], "{all:?}");
}

#[test]
fn link_stores_the_bytes_once_and_every_store_keeps_its_file() {
    let m = machine();
    let size = std::fs::metadata(&m.blob).unwrap().len();
    let (code, out, err) = gc(&m, &["--link", "--yes", "--json"]);
    assert_eq!(code, Some(0), "{out}{err}");
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["action"], "link");
    assert_eq!(v["freed_bytes"].as_u64(), Some(2 * size));
    assert_eq!(inode(&m.lmstudio), inode(&m.blob));
    assert_eq!(inode(&m.loose), inode(&m.blob));
    assert_eq!(
        std::fs::read(&m.snapshot).unwrap(),
        std::fs::read(&m.loose).unwrap()
    );
    // One file now: nothing left to report.
    let (_, out, _) = gc(&m, &[]);
    assert!(out.contains("no duplicate model files"), "{out}");
}

#[test]
fn delete_removes_the_extra_copies_and_keep_picks_the_store() {
    let m = machine();
    let (code, out, err) = gc(&m, &["--delete", "--yes", "--keep", "loose"]);
    assert_eq!(code, Some(0), "{out}{err}");
    assert!(out.contains("deleted") && out.contains("freed"), "{out}");
    assert!(m.loose.exists());
    assert!(!m.lmstudio.exists() && !m.blob.exists());
    // The snapshot link went with its blob.
    assert!(m.snapshot.symlink_metadata().is_err());
    assert!(m.home.path().join("models/qwen-edited.gguf").exists());
}
