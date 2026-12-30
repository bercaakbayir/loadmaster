//! `plan ollama://...` and `pull ollama://...` against a fake Ollama registry (shared with
//! the store's tests), so no test touches the network.
#![cfg(unix)]

#[path = "../../loadmaster-store/tests/support/registry.rs"]
mod registry;

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use registry::{MODEL, TENSOR, digest, fixture, serve, sha};

/// The free disk space that the command sees: what the test wrote in `<home>/disk-free`, else
/// 1 TiB.
fn free(home: &Path) -> String {
    std::fs::read_to_string(home.join("disk-free")).unwrap_or_else(|_| (1u64 << 40).to_string())
}

fn run(url: &str, home: &Path, args: &[&str]) -> (Option<i32>, String, String) {
    run_with(url, home, args, "")
}

fn run_with(url: &str, home: &Path, args: &[&str], stdin: &str) -> (Option<i32>, String, String) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_loadmaster"))
        .args(args)
        .env("LOADMASTER_OLLAMA_REGISTRY", url)
        .env("HF_ENDPOINT", "http://127.0.0.1:9")
        .env("LOADMASTER_HOME", home.join("state"))
        .env("LOADMASTER_TEST_DISK_FREE", free(home))
        .env("HOME", home)
        .env_remove("HF_HOME")
        .env_remove("HF_HUB_CACHE")
        .env_remove("OLLAMA_MODELS")
        .env_remove("HF_TOKEN")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // A command that does not read its stdin may close it first.
    let _ = child.stdin.take().unwrap().write_all(stdin.as_bytes());
    let o = child.wait_with_output().unwrap();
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

const RTX: [&str; 2] = ["--pretend", "rtx 4090"];

fn store(home: &Path) -> PathBuf {
    home.join(".ollama/models")
}

fn blob(home: &Path, bytes: &[u8]) -> PathBuf {
    store(home)
        .join("blobs")
        .join(format!("sha256-{}", sha(bytes)))
}

#[test]
fn pull_writes_ollamas_store_layout_and_scan_lists_the_model() {
    let (url, reg) = serve(registry::registry());
    let home = tempfile::tempdir().unwrap();
    let h = home.path();
    let args = [&["pull", "ollama://qwen3:8b", "--json"], &RTX[..]].concat();
    let (code, out, err) = run(&url, h, &args);
    assert_eq!(code, Some(0), "{out}{err}");
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    // The stable machine format, with this test's home directory named.
    let real = h.canonicalize().unwrap();
    insta::assert_snapshot!(
        "pull_ollama",
        serde_json::to_string_pretty(&v)
            .unwrap()
            .replace(real.to_str().unwrap(), "[HOME]")
            .replace(h.to_str().unwrap(), "[HOME]")
    );
    let model = fixture("qwen3-8b/Qwen3-8B-Q4_K_M.gguf");
    assert_eq!(
        (&v["result"], &v["source"], &v["name"], &v["fit"]),
        (
            &"pulled".into(),
            &"ollama".into(),
            &"qwen3:8b".into(),
            &"gpu".into()
        )
    );
    assert_eq!(v["revision"], digest(&model));
    assert_eq!(v["path"].as_str(), blob(h, &model).to_str());
    // Model, template, license, params and the config.
    let files = v["files"].as_array().unwrap();
    assert_eq!(files.len(), 5);
    for f in files {
        assert_eq!(f["status"], "downloaded");
        let bytes = std::fs::read(f["path"].as_str().unwrap()).unwrap();
        assert_eq!(f["digest"], digest(&bytes));
    }
    // The manifest is byte for byte what the registry sent.
    let registry::Tag::Layers(layers) = &reg.tags["library/qwen3:8b"] else {
        panic!()
    };
    assert_eq!(
        std::fs::read(store(h).join("manifests/registry.ollama.ai/library/qwen3/8b")).unwrap(),
        registry::Registry::manifest("library/qwen3:8b", layers)
    );

    let (code, out, err) = run(&url, h, &["scan", "--json"]);
    assert_eq!(code, Some(0), "{out}{err}");
    assert!(out.contains("\"qwen3:8b\""), "{out}");

    // Again: every blob is there, and none is asked for.
    let before = reg.downloads_of(&sha(&model)).len();
    assert_eq!(before, 1);
    let (code, out, err) = run(
        &url,
        h,
        &[&["pull", "ollama://qwen3:8b"], &RTX[..]].concat(),
    );
    assert_eq!(code, Some(0), "{out}{err}");
    assert_eq!(out.matches("already on disk").count(), 5, "{out}");
    // Another tag on the same model blob downloads only its own small layers.
    let (code, out, err) = run(
        &url,
        h,
        &[&["pull", "ollama://someone/qwen3-inst:latest"], &RTX[..]].concat(),
    );
    assert_eq!(code, Some(0), "{out}{err}");
    assert!(
        store(h)
            .join("manifests/registry.ollama.ai/someone/qwen3-inst/latest")
            .exists()
    );
    assert_eq!(reg.downloads_of(&sha(&model)).len(), before);
}

#[test]
fn a_broken_pull_resumes_and_a_projector_comes_with_the_model() {
    let (url, reg) = serve(registry::registry());
    let home = tempfile::tempdir().unwrap();
    let h = home.path();
    let model = fixture("gemma-3-12b/gemma-3-12b-it-Q4_K_M.gguf");
    let projector = fixture("gemma-3-12b/mmproj-gemma-3-12b-it-F16.gguf");
    // One blob is left half done by an earlier run; the other breaks in this one.
    let partial = blob(h, &model).with_file_name(format!("sha256-{}.incomplete", sha(&model)));
    std::fs::create_dir_all(partial.parent().unwrap()).unwrap();
    std::fs::write(&partial, &model[..1000]).unwrap();
    reg.cut.lock().unwrap().insert(sha(&projector));
    let (code, out, err) = run(
        &url,
        h,
        &[&["pull", "ollama://gemma3:12b"], &RTX[..]].concat(),
    );
    assert_eq!(code, Some(0), "{out}{err}");
    assert!(out.contains("resumed and finished, sha256 ok"), "{out}");
    assert_eq!(std::fs::read(blob(h, &model)).unwrap(), model);
    assert_eq!(std::fs::read(blob(h, &projector)).unwrap(), projector);
    assert!(!partial.exists());
    assert!(reg.downloads_of(&sha(&model))[0].ends_with(" bytes=1000-"));
    assert!(
        reg.downloads_of(&sha(&projector))[1]
            .ends_with(&format!(" bytes={}-", projector.len() / 2))
    );

    // A partial file with wrong bytes fails the hash: no blob and no manifest.
    let home = tempfile::tempdir().unwrap();
    let h = home.path();
    let partial = blob(h, &model).with_file_name(format!("sha256-{}.incomplete", sha(&model)));
    std::fs::create_dir_all(partial.parent().unwrap()).unwrap();
    std::fs::write(&partial, vec![7; 1000]).unwrap();
    let (code, _, err) = run(
        &url,
        h,
        &[&["pull", "ollama://gemma3:12b"], &RTX[..]].concat(),
    );
    assert_eq!(code, Some(3));
    assert!(err.contains("sha256 is"), "{err}");
    assert!(!blob(h, &model).exists() && !store(h).join("manifests").exists());
}

#[test]
fn a_model_only_ollama_runs_is_reported_first_and_the_user_can_stop() {
    let (url, reg) = serve(registry::registry());
    let home = tempfile::tempdir().unwrap();
    let h = home.path();
    let model = sha(&registry::embedded_vision_model());
    let args = [&["pull", "ollama://newvision:latest"], &RTX[..]].concat();
    // "n", no answer at all, and `--json`, which cannot ask.
    for (stdin, extra) in [("n\n", None), ("", None), ("y\n", Some("--json"))] {
        let args: Vec<&str> = args.iter().copied().chain(extra).collect();
        let (code, out, err) = run_with(&url, h, &args, stdin);
        assert_eq!(code, Some(3), "{out}{err}");
        assert!(
            err.contains("stock llama-server cannot load this model")
                && err.contains("nothing downloaded"),
            "{err}"
        );
    }
    assert!(reg.downloads_of(&model).is_empty() && !store(h).exists());

    let (code, out, err) = run_with(&url, h, &args, "y\n");
    assert_eq!(code, Some(0), "{out}{err}");
    assert!(out.contains("next: ollama run newvision:latest"), "{out}");
    assert_eq!(reg.downloads_of(&model).len(), 1);

    // No GGUF at all: refused, whatever the answer.
    let (code, _, err) = run(
        &url,
        h,
        &[&["pull", "ollama://tensors:latest", "--yes"], &RTX[..]].concat(),
    );
    assert_eq!(code, Some(3));
    assert!(err.contains("stored as 2 tensor layers"), "{err}");
}

/// `qwen3` with several tags: two names for one model, a bigger quant, one that cannot
/// fit, a text-only base model and a tag with no GGUF.
fn many_tags() -> registry::Registry {
    let mut r = registry::registry();
    let q4 = fixture("qwen3-8b/Qwen3-8B-Q4_K_M.gguf");
    let padded = |tenths: usize| {
        let mut b = q4.clone();
        b.resize(q4.len() * tenths / 10, 0);
        b
    };
    r.add(
        "library/qwen3:8b-instruct-q4_K_M",
        vec![(MODEL, q4.clone())],
    );
    r.add("library/qwen3:8b-instruct-q8_0", vec![(MODEL, padded(17))]);
    r.add("library/qwen3:8b-instruct-fp16", vec![(MODEL, padded(400))]);
    r.add("library/qwen3:8b-text-q8_0", vec![(MODEL, padded(18))]);
    r.add("library/qwen3:cloud", vec![(TENSOR, vec![1; 64])]);
    r
}

#[test]
fn list_shows_the_tags_with_size_and_fit() {
    let (url, reg) = serve(many_tags());
    let home = tempfile::tempdir().unwrap();
    let h = home.path();
    let list = [&["pull", "ollama://qwen3", "--list"], &RTX[..]].concat();
    let (code, out, err) = run(&url, h, &list);
    assert_eq!(code, Some(0), "{out}{err}");
    let row = |name: &str| {
        out.lines()
            .find(|l| l.contains(name))
            .unwrap_or_else(|| panic!("{name}: {out}"))
    };
    assert!(out.contains("6 tags, 4 models"), "{out}");
    assert!(row("8b, 8b-instruct-q4_K_M").contains("✓ gpu"), "{out}");
    assert!(row("8b-instruct-q8_0").contains("← recommended"), "{out}");
    assert!(row("8b-instruct-fp16").contains("✗ ~needs"), "{out}");
    // It fits and is larger, but it is not a chat model.
    assert!(row("8b-text-q8_0").contains("✓ gpu"), "{out}");
    assert_eq!(out.matches("← recommended").count(), 1, "{out}");
    assert!(out.contains("skipped cloud: no GGUF model layer"), "{out}");

    let (code, out, err) = run(&url, h, &[&list[..], &["--json"]].concat());
    assert_eq!(code, Some(0), "{out}{err}");
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    insta::assert_snapshot!(
        "pull_ollama_list",
        serde_json::to_string_pretty(&v).unwrap()
    );
    assert_eq!(v["quants"].as_array().unwrap().len(), 4);
    assert_eq!(v["quants"][0]["file"], "8b");
    assert_eq!(v["quants"][0]["quant"], "q4_K_M");
    assert_eq!(
        v["quants"][0]["tags"],
        serde_json::json!(["8b", "8b-instruct-q4_K_M"])
    );
    let q4 = sha(&fixture("qwen3-8b/Qwen3-8B-Q4_K_M.gguf"));
    assert!(reg.downloads_of(&q4).is_empty() && !store(h).exists());

    // With no tag named it asks; the answer is pulled and then marked.
    let (code, out, err) = run_with(
        &url,
        h,
        &[&["pull", "ollama://qwen3"], &RTX[..]].concat(),
        "1\n",
    );
    assert_eq!(code, Some(0), "{out}{err}");
    let (_, out, _) = run(&url, h, &list);
    let first = out
        .lines()
        .find(|l| l.contains("8b-instruct-q4_K_M"))
        .unwrap();
    assert!(first.ends_with("on disk"), "{out}");
    // `--quant` names the tag.
    let args = ["pull", "ollama://qwen3", "--quant", "8b-instruct-q8_0"];
    let (code, out, err) = run(&url, h, &[&args[..], &RTX[..]].concat());
    assert_eq!(code, Some(0), "{out}{err}");
    assert!(
        store(h)
            .join("manifests/registry.ollama.ai/library/qwen3/8b-instruct-q8_0")
            .exists()
    );

    let (code, _, err) = run(
        &url,
        h,
        &[&["pull", "ollama://nope", "--list"], &RTX[..]].concat(),
    );
    assert_eq!(code, Some(3));
    assert!(
        err.contains("ollama://nope: not in the Ollama registry"),
        "{err}"
    );
}

#[test]
fn two_tags_on_one_file_work_by_name_in_every_command() {
    let q4 = fixture("qwen3-8b/Qwen3-8B-Q4_K_M.gguf");
    let mut reg = registry::Registry::default();
    for tag in ["8b", "latest"] {
        reg.add(&format!("library/qwen3:{tag}"), vec![(MODEL, q4.clone())]);
    }
    let (url, _reg) = serve(reg);
    let home = tempfile::tempdir().unwrap();
    let h = home.path();
    let ok = |args: &[&str]| {
        let (code, out, err) = run(&url, h, &[args, &RTX[..]].concat());
        assert_eq!(code, Some(0), "{args:?}: {out}{err}");
        out
    };
    let lock = h.join("models.lock");
    let lock = lock.to_str().unwrap();
    ok(&["pull", "ollama://qwen3:8b"]);
    ok(&["pull", "ollama://qwen3:latest"]);
    assert!(ok(&["scan"]).contains("same file"));
    for tag in ["qwen3:8b", "qwen3:latest"] {
        ok(&["plan", tag]);
    }
    // `init --all` serves the file once; `add` takes the other tag by name.
    let out = ok(&["init", "--all", "--lock", lock]);
    assert!(out.contains("(1 models)"), "{out}");
    ok(&["add", "qwen3:latest", "--as", "other", "--lock", lock]);
    // Without a locked sha256, `outdated` needs both tags to resolve on disk.
    let text = std::fs::read_to_string(lock).unwrap();
    let text: String = text
        .lines()
        .filter(|l| !l.starts_with("sha256"))
        .map(|l| format!("{l}\n"))
        .collect();
    std::fs::write(lock, text).unwrap();
    let (code, out, err) = run(&url, h, &["outdated", "--lock", lock]);
    assert_eq!(code, Some(0), "{out}{err}");
    assert_eq!(out.matches("  unchanged  ").count(), 2, "{out}");
}

#[test]
fn a_tag_larger_than_the_free_disk_space_is_marked_and_not_pulled() {
    let (url, _reg) = serve(many_tags());
    let home = tempfile::tempdir().unwrap();
    let h = home.path();
    std::fs::write(h.join("disk-free"), "1000").unwrap();
    let (code, out, err) = run(
        &url,
        h,
        &[&["pull", "ollama://qwen3", "--list"], &RTX[..]].concat(),
    );
    assert_eq!(code, Some(0), "{out}{err}");
    assert!(
        out.contains("disk: 1.0 KiB free in ") && out.contains("✗ disk: needs"),
        "{out}"
    );
    assert!(!out.contains("← recommended"), "{out}");
    let pull = [&["pull", "ollama://qwen3:8b"], &RTX[..]].concat();
    let (code, _, err) = run(&url, h, &pull);
    assert_eq!(code, Some(3), "{err}");
    assert!(
        err.contains("not enough disk space") && !store(h).exists(),
        "{err}"
    );
    let (code, out, err) = run(&url, h, &[&pull[..], &["--force"]].concat());
    assert_eq!(code, Some(0), "{out}{err}");
}
