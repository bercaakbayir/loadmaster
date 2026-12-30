//! `outdated` against a fake Hub and a fake Ollama registry: a lockfile whose models are
//! on disk in one version, and upstream in the same or another. No test touches the
//! network.
#![cfg(unix)]

#[path = "../../loadmaster-store/tests/support/registry.rs"]
mod registry;
mod support;

use std::collections::HashMap;
use std::os::unix::fs::symlink;
use std::path::Path;
use std::process::{Command, Stdio};

use loadmaster_model::gguf::writer::GgufWriter;
use loadmaster_model::gguf::{GgmlType, Value};
use support::hub::{Hub, Repo, sha};

const OLD: &str =
    "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}";
const NEW: &str = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content | trim }}<|im_end|>\n{% endfor %}";

/// A tiny complete model with a chat template.
fn model(name: &str, template: &str) -> Vec<u8> {
    let mut w = GgufWriter::new();
    w.kv("general.architecture", Value::String("llama".into()));
    w.kv("general.name", Value::String(name.into()));
    w.kv("llama.block_count", Value::U32(2));
    w.kv("llama.context_length", Value::U32(4096));
    w.kv("llama.embedding_length", Value::U32(256));
    w.kv("llama.attention.head_count", Value::U32(4));
    w.kv("tokenizer.chat_template", Value::String(template.into()));
    for (tensor, dims) in [
        ("token_embd.weight", [256u64, 1000]),
        ("blk.0.attn_q.weight", [256, 256]),
        ("blk.1.attn_q.weight", [256, 256]),
        ("output.weight", [256, 1000]),
    ] {
        w.tensor(tensor, &dims, GgmlType::F16);
    }
    w.finish_with_data()
}

struct World {
    home: tempfile::TempDir,
    hub_url: String,
    hub: std::sync::Arc<Hub>,
    registry_url: String,
}

fn write(path: &Path, bytes: &[u8]) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, bytes).unwrap();
}

/// `v1` is what is on disk everywhere; each repo serves what its name says.
fn world() -> World {
    let v1 = model("tiny", OLD);
    let new_template = model("tiny", NEW);
    let new_bytes = model("tiny, uploaded again", OLD);
    let repo = |file: &str, bytes: &[u8], private: bool| Repo {
        files: vec![(file.to_owned(), bytes.to_vec())],
        private,
        ..Repo::default()
    };
    let mut repos = HashMap::new();
    repos.insert("fx/same-GGUF".to_owned(), repo("m.gguf", &v1, false));
    repos.insert(
        "fx/template-GGUF".to_owned(),
        repo("m.gguf", &new_template, false),
    );
    repos.insert(
        "fx/bytes-GGUF".to_owned(),
        repo("m.gguf", &new_bytes, false),
    );
    repos.insert("fx/renamed-GGUF".to_owned(), repo("other.gguf", &v1, false));
    repos.insert(
        "fx/notdisk-GGUF".to_owned(),
        repo("m.gguf", &new_template, false),
    );
    repos.insert("fx/private".to_owned(), repo("m.gguf", &v1, true));
    let (hub_url, hub) = support::hub::serve(Hub {
        repos,
        ..Hub::default()
    });
    let mut reg = registry::Registry::default();
    reg.add("library/tiny:latest", vec![(registry::MODEL, new_template)]);
    // Its own bytes: `scan` lists a blob once, so two tags on one blob show as one model.
    let steady = model("steady", OLD);
    reg.add("library/steady:1b", vec![(registry::MODEL, steady.clone())]);
    let (registry_url, _reg) = registry::serve(reg);

    let home = tempfile::tempdir().unwrap();
    let h = home.path();
    // The HF cache, as `pull` or `hf download` left it at an older commit.
    for name in ["same", "template", "bytes", "renamed", "private"] {
        let dir = h.join(format!(
            ".cache/huggingface/hub/models--fx--{name}{}",
            if name == "private" { "" } else { "-GGUF" }
        ));
        write(&dir.join("blobs").join(sha(&v1)), &v1);
        std::fs::create_dir_all(dir.join("snapshots/oldrev")).unwrap();
        symlink(
            format!("../../blobs/{}", sha(&v1)),
            dir.join("snapshots/oldrev/m.gguf"),
        )
        .unwrap();
        write(&dir.join("refs/main"), b"oldrev");
    }
    // The Ollama store, as `ollama pull` left it.
    let o = h.join(".ollama/models");
    for (name, tag, bytes) in [("tiny", "latest", &v1), ("steady", "1b", &steady)] {
        write(
            &o.join("blobs").join(format!("sha256-{}", sha(bytes))),
            bytes,
        );
        write(
            &o.join("manifests/registry.ollama.ai/library")
                .join(name)
                .join(tag),
            format!(
                r#"{{"schemaVersion":2,"layers":[{{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:{}","size":{}}}]}}"#,
                sha(bytes),
                bytes.len()
            )
            .as_bytes(),
        );
    }
    write(&h.join("loose/mine.gguf"), &v1);

    let entry = |name: &str, source: &str, sha256: Option<&str>| {
        format!(
            "[[model]]\nname = \"{name}\"\nsource = \"{source}\"\n{}runtime = \"llama.cpp\"\nruntime_bin = \"llama-server\"\nctx = 4096\n\n",
            sha256
                .map(|s| format!("sha256 = \"{s}\"\n"))
                .unwrap_or_default()
        )
    };
    let mut lock = "version = 1\n\n[host]\ngpu = \"NVIDIA GeForce RTX 4090\"\nvram_gb = 24.0\nheadroom_gb = 1.0\n\n".to_owned();
    lock += &entry("same", "hf://fx/same-GGUF/m.gguf", None);
    lock += &entry("template", "hf://fx/template-GGUF/m.gguf", None);
    lock += &entry("bytes", "hf://fx/bytes-GGUF/m.gguf", Some(&sha(&v1)));
    lock += &entry("renamed", "hf://fx/renamed-GGUF/m.gguf", None);
    lock += &entry("notdisk", "hf://fx/notdisk-GGUF/m.gguf", Some(&sha(&v1)));
    lock += &entry("ollama-tiny", "ollama://tiny:latest", None);
    lock += &entry("ollama-steady", "ollama://steady:1b", None);
    lock += &entry("mine", h.join("loose/mine.gguf").to_str().unwrap(), None);
    lock += &entry("private", "hf://fx/private/m.gguf", None);
    write(&h.join("models.lock"), lock.as_bytes());
    World {
        home,
        hub_url,
        hub,
        registry_url,
    }
}

fn outdated(w: &World, args: &[&str]) -> (Option<i32>, String, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_loadmaster"))
        .arg("outdated")
        .arg("--lock")
        .arg(w.home.path().join("models.lock"))
        .args(args)
        .env("HF_ENDPOINT", &w.hub_url)
        .env("LOADMASTER_OLLAMA_REGISTRY", &w.registry_url)
        .env("HOME", w.home.path())
        .env("LOADMASTER_HOME", w.home.path().join("state"))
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

const PUBLIC: [&str; 8] = [
    "same",
    "template",
    "bytes",
    "renamed",
    "notdisk",
    "ollama-tiny",
    "ollama-steady",
    "mine",
];

#[test]
fn reports_each_model_as_unchanged_changed_or_not_checkable() {
    let w = world();
    let (code, out, err) = outdated(&w, &[&PUBLIC[..], &["--json"]].concat());
    assert_eq!(code, Some(1), "something changed: {out}{err}");
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    let row = |name: &str| {
        v["models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["name"] == name)
            .unwrap_or_else(|| panic!("{name}: {out}"))
            .clone()
    };
    assert_eq!(v["changed"], 5, "{out}");
    assert_eq!(row("same")["status"], "unchanged");
    assert_eq!(row("same")["locked_sha256"], row("same")["upstream_sha256"]);
    assert_eq!(row("same")["revision"], support::hub::COMMIT);

    // The file changed and the template with it: the diff is the two lines that differ.
    let t = row("template");
    assert_eq!(t["status"], "template_changed");
    assert_ne!(t["locked_sha256"], t["upstream_sha256"]);
    let diff: Vec<&str> = t["template_diff"]
        .as_array()
        .unwrap()
        .iter()
        .map(|l| l.as_str().unwrap())
        .collect();
    assert_eq!(
        diff,
        [
            "- {{ m.content }}<|im_end|>",
            "+ {{ m.content | trim }}<|im_end|>"
        ]
    );

    // New bytes, the same template (the lockfile's own sha256 is what is compared).
    let b = row("bytes");
    assert_eq!(b["status"], "file_changed");
    assert!(
        b.get("template_diff").is_none() && b.get("reason").is_none(),
        "{b}"
    );

    assert_eq!(row("renamed")["status"], "gone");
    assert!(
        row("renamed")["reason"]
            .as_str()
            .unwrap()
            .contains("no longer in the repo")
    );
    // Not on disk: the file change is found from the lockfile's hash alone.
    assert_eq!(row("notdisk")["status"], "file_changed");
    assert!(
        row("notdisk")["reason"]
            .as_str()
            .unwrap()
            .contains("not on disk")
    );

    assert_eq!(row("ollama-tiny")["status"], "template_changed");
    assert_eq!(row("ollama-steady")["status"], "unchanged");
    assert_eq!(row("mine")["status"], "not_checkable");
    assert!(
        row("mine")["reason"]
            .as_str()
            .unwrap()
            .contains("no remote source")
    );

    // No model file was downloaded: only closed ranges (headers) were asked for.
    let log = w.hub.log.lock().unwrap().clone();
    let files: Vec<_> = log.iter().filter(|l| l.contains("/resolve/")).collect();
    assert!(
        !files.is_empty() && files.iter().all(|l| l.contains(" bytes=0-")),
        "{log:?}"
    );
    // An unchanged model costs no header at all.
    assert!(
        !files.iter().any(|l| l.contains("fx/same-GGUF")),
        "{files:?}"
    );

    let (code, out, err) = outdated(&w, &PUBLIC);
    assert_eq!(code, Some(1), "{out}{err}");
    assert!(out.contains("5 of 8 model(s) changed upstream"), "{out}");
    assert!(
        out.contains("      + {{ m.content | trim }}<|im_end|>"),
        "{out}"
    );
    assert!(out.contains("chat template: the same"), "{out}");
}

#[test]
fn the_exit_code_is_0_when_nothing_changed_and_3_when_a_check_failed() {
    let w = world();
    let (code, out, err) = outdated(&w, &["same", "ollama-steady", "mine"]);
    assert_eq!(code, Some(0), "{out}{err}");
    assert!(out.contains("nothing changed upstream"), "{out}");

    // A gated repo with no token cannot be checked: the report is printed, the exit is 3.
    let (code, out, err) = outdated(&w, &[]);
    assert_eq!(code, Some(3), "{out}{err}");
    assert!(
        out.contains("check failed") && out.contains("HF_TOKEN is not set"),
        "{out}"
    );
    assert!(out.contains("template changed"), "{out}");
    assert!(err.contains("1 model(s) could not be checked"), "{err}");

    let (code, _, err) = outdated(&w, &["nope"]);
    assert_eq!(code, Some(3));
    assert!(err.contains("no model `nope`"), "{err}");
}
