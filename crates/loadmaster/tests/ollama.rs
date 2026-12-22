//! `plan ollama://...` and `pull ollama://...` against a fake Ollama registry (shared with
//! the store's tests), so no test touches the network.
#![cfg(unix)]

#[path = "../../loadmaster-store/tests/support/registry.rs"]
mod registry;

use std::path::Path;
use std::process::{Command, Stdio};

use registry::{fixture, serve, sha};

fn run(url: &str, home: &Path, args: &[&str]) -> (Option<i32>, String, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_loadmaster"))
        .args(args)
        .env("LOADMASTER_OLLAMA_REGISTRY", url)
        .env("HF_ENDPOINT", "http://127.0.0.1:9")
        .env("LOADMASTER_HOME", home.join("state"))
        .env("HOME", home)
        .env_remove("HF_HOME")
        .env_remove("HF_HUB_CACHE")
        .env_remove("OLLAMA_MODELS")
        .env_remove("HF_TOKEN")
        .stdin(Stdio::null())
        .output()
        .unwrap();
    (
        o.status.code(),
        String::from_utf8_lossy(&o.stdout).into_owned(),
        String::from_utf8_lossy(&o.stderr).into_owned(),
    )
}

const PLAN: [&str; 5] = ["plan", "--pretend", "rtx 4090", "--ctx", "8192"];

#[test]
fn plan_gives_the_same_plan_as_for_the_local_file_with_no_download() {
    let (url, reg) = serve(registry::registry());
    let home = tempfile::tempdir().unwrap();
    let (code, out, err) = run(
        &url,
        home.path(),
        &[&PLAN[..], &["ollama://qwen3:8b", "--json"]].concat(),
    );
    assert_eq!(code, Some(0), "{out}{err}");
    let remote: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(remote["result"], "fits");

    let file = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/gguf/qwen3-8b/Qwen3-8B-Q4_K_M.gguf");
    let (code, out, err) = run(
        &url,
        home.path(),
        &[&PLAN[..], &[file.to_str().unwrap(), "--json"]].concat(),
    );
    assert_eq!(code, Some(0), "{out}{err}");
    let local: serde_json::Value = serde_json::from_str(&out).unwrap();
    for key in ["footprint", "ctx", "kv", "placement", "speed"] {
        assert_eq!(remote["plan"][key], local["plan"][key], "{key}");
    }

    // The launch command names the blob a pull would write into Ollama's store.
    let bytes = fixture("qwen3-8b/Qwen3-8B-Q4_K_M.gguf");
    let (code, out, err) = run(
        &url,
        home.path(),
        &[&PLAN[..], &["ollama://qwen3:8b", "--command"]].concat(),
    );
    assert_eq!(code, Some(0), "{out}{err}");
    let blob = home
        .path()
        .join(".ollama/models/blobs")
        .join(format!("sha256-{}", sha(&bytes)));
    assert!(out.contains(blob.to_str().unwrap()), "{out}");
    // What Ollama would do differently goes to stderr.
    assert!(
        err.contains("note:") && err.contains("num_ctx=8192"),
        "{err}"
    );

    // Headers only: no whole-blob request, and nothing in Ollama's store.
    assert!(reg.downloads_of(&sha(&bytes)).is_empty());
    assert!(!home.path().join(".ollama").exists());
}

#[test]
fn plan_reports_what_llama_server_cannot_load_and_registry_errors_exit_3() {
    let (url, _reg) = serve(registry::registry());
    let home = tempfile::tempdir().unwrap();
    let (code, out, err) = run(
        &url,
        home.path(),
        &[&PLAN[..], &["ollama://newvision"]].concat(),
    );
    assert_eq!(code, Some(0), "{out}{err}");
    assert!(
        err.contains("warning: stock llama-server cannot load this model"),
        "{err}"
    );
    let (code, _, err) = run(
        &url,
        home.path(),
        &[&PLAN[..], &["ollama://someone/qwen3-inst"]].concat(),
    );
    assert_eq!(code, Some(0), "{err}");
    assert!(
        err.contains("differs from the chat template in the GGUF"),
        "{err}"
    );

    for (name, says) in [
        ("ollama://nope:1b", "not in the Ollama registry"),
        (
            "ollama://schema1",
            "a manifest this version of loadmaster does not understand",
        ),
        ("ollama://down", "HTTP 503"),
        (
            "ollama://tensors",
            "stock llama-server cannot load this model",
        ),
    ] {
        let (code, out, err) = run(&url, home.path(), &[&PLAN[..], &[name]].concat());
        assert_eq!(code, Some(3), "{name}: {out}{err}");
        assert!(out.is_empty() && err.contains(says), "{name}: {out}{err}");
    }
}
