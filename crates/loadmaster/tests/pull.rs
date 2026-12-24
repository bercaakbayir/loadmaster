//! `pull hf://...` against a fake Hugging Face Hub: the model info, tree and search APIs
//! and `resolve` downloads with `Range`, served from the fixtures. No test touches the
//! network.
#![cfg(unix)]

mod support;

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::Arc;

use loadmaster_model::gguf::writer::GgufWriter;
use loadmaster_model::gguf::{GgmlType, Value};
use support::hub::{COMMIT, Hub, Repo, fixture, sha};

fn serve() -> (String, Arc<Hub>) {
    support::hub::serve(hub())
}

/// `bytes` with zeros after it up to `times` its length: a bigger file with the same header.
fn padded(bytes: &[u8], tenths: usize) -> Vec<u8> {
    let mut out = bytes.to_vec();
    out.resize(bytes.len() * tenths / 10, 0);
    out
}

fn split_part(no: u16, tensors: &[&str]) -> Vec<u8> {
    let mut w = GgufWriter::new();
    w.kv("general.architecture", Value::String("llama".into()));
    w.kv("llama.block_count", Value::U32(2));
    w.kv("llama.context_length", Value::U32(4096));
    w.kv("llama.embedding_length", Value::U32(256));
    w.kv("llama.attention.head_count", Value::U32(4));
    w.kv("split.no", Value::U16(no));
    w.kv("split.count", Value::U16(3));
    for name in tensors {
        let dims: &[u64] = if name.starts_with("token_embd") || name.starts_with("output.") {
            &[256, 1000]
        } else {
            &[256, 256]
        };
        w.tensor(name, dims, GgmlType::F16);
    }
    w.finish_with_data()
}

fn hub() -> Hub {
    let mut repos = HashMap::new();
    let q4 = fixture("qwen3-8b/Qwen3-8B-Q4_K_M.gguf");
    let quantized = vec!["gguf".to_owned(), "base_model:quantized:fx/Qwen3-8B".into()];
    // The fixture is a header with no tensor data, so it is the whole file here. The other
    // quants carry the same header and are planned from their size: 1.7x and 40x.
    repos.insert(
        "fx/qwen3-8b-GGUF".to_owned(),
        Repo {
            files: vec![
                ("Qwen3-8B-Q4_K_M.gguf".into(), q4.clone()),
                ("Qwen3-8B-Q8_0.gguf".into(), padded(&q4, 17)),
                ("Qwen3-8B-BF16.gguf".into(), padded(&q4, 400)),
                ("README.md".into(), b"# Qwen3 8B".to_vec()),
            ],
            tags: quantized.clone(),
            ..Repo::default()
        },
    );
    repos.insert(
        "other/qwen3-8b-GGUF".to_owned(),
        Repo {
            files: vec![("qwen3-8b-Q5_K_M.gguf".into(), padded(&q4, 12))],
            tags: quantized.clone(),
            ..Repo::default()
        },
    );
    repos.insert(
        "fx/private".to_owned(),
        Repo {
            files: vec![("Qwen3-8B-Q4_K_M.gguf".into(), q4.clone())],
            tags: quantized,
            private: true,
            ..Repo::default()
        },
    );
    repos.insert(
        "fx/corrupt-GGUF".to_owned(),
        Repo {
            files: vec![("Qwen3-8B-Q4_K_M.gguf".into(), q4.clone())],
            wrong_sha: true,
            ..Repo::default()
        },
    );
    repos.insert(
        "fx/gemma-3-12b-GGUF".to_owned(),
        Repo {
            files: vec![
                (
                    "gemma-3-12b-it-Q4_K_M.gguf".into(),
                    fixture("gemma-3-12b/gemma-3-12b-it-Q4_K_M.gguf"),
                ),
                (
                    "mmproj-gemma-3-12b-it-F16.gguf".into(),
                    fixture("gemma-3-12b/mmproj-gemma-3-12b-it-F16.gguf"),
                ),
            ],
            ..Repo::default()
        },
    );
    repos.insert(
        "fx/split-GGUF".to_owned(),
        Repo {
            files: vec![
                (
                    "BF16/m-BF16-00001-of-00003.gguf".into(),
                    split_part(0, &["token_embd.weight", "blk.0.attn_q.weight"]),
                ),
                (
                    "BF16/m-BF16-00002-of-00003.gguf".into(),
                    split_part(1, &["blk.1.attn_q.weight"]),
                ),
                (
                    "BF16/m-BF16-00003-of-00003.gguf".into(),
                    split_part(2, &["output.weight"]),
                ),
            ],
            ..Repo::default()
        },
    );
    repos.insert(
        "fx/Qwen3-8B".to_owned(),
        Repo {
            files: vec![("config.json".into(), b"{}".to_vec())],
            ..Repo::default()
        },
    );
    Hub {
        repos,
        ..Hub::default()
    }
}

/// The free disk space that the command sees: what the test wrote in `<home>/disk-free`, else
/// 1 TiB.
fn free(home: &Path) -> String {
    std::fs::read_to_string(home.join("disk-free")).unwrap_or_else(|_| (1u64 << 40).to_string())
}

struct Run<'a> {
    url: &'a str,
    home: &'a Path,
    token: Option<&'a str>,
    /// What to type; `None` closes stdin.
    stdin: Option<&'a str>,
}

impl Run<'_> {
    fn run(&self, args: &[&str]) -> (Option<i32>, String, String) {
        let mut c = Command::new(env!("CARGO_BIN_EXE_loadmaster"));
        c.args(args)
            .env("HF_ENDPOINT", self.url)
            .env("LOADMASTER_HOME", self.home.join("state"))
            .env("LOADMASTER_TEST_DISK_FREE", free(self.home))
            .env("HOME", self.home)
            .env_remove("HF_HOME")
            .env_remove("HF_HUB_CACHE")
            .env_remove("OLLAMA_MODELS")
            .env_remove("HF_TOKEN")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(t) = self.token {
            c.env("HF_TOKEN", t);
        }
        let mut child = c.spawn().unwrap();
        let mut stdin = child.stdin.take().unwrap();
        if let Some(text) = self.stdin {
            stdin.write_all(text.as_bytes()).unwrap();
        }
        drop(stdin);
        let o: Output = child.wait_with_output().unwrap();
        (
            o.status.code(),
            String::from_utf8_lossy(&o.stdout).into_owned(),
            String::from_utf8_lossy(&o.stderr).into_owned(),
        )
    }
}

fn runner<'a>(url: &'a str, home: &'a Path) -> Run<'a> {
    Run {
        url,
        home,
        token: None,
        stdin: None,
    }
}

fn cache(home: &Path, repo: &str) -> PathBuf {
    home.join(".cache/huggingface/hub")
        .join(format!("models--{}", repo.replace('/', "--")))
}

fn snapshot(home: &Path, repo: &str, file: &str) -> PathBuf {
    cache(home, repo).join("snapshots").join(COMMIT).join(file)
}

/// Whole-file downloads the server saw (an open-ended range, or none).
fn downloads(hub: &Hub) -> Vec<String> {
    hub.log
        .lock()
        .unwrap()
        .iter()
        .filter(|l| l.contains("/resolve/") && (l.ends_with(" -") || l.ends_with('-')))
        .cloned()
        .collect()
}

const QWEN: &str = "hf://fx/qwen3-8b-GGUF";
const RTX: [&str; 2] = ["--pretend", "rtx 4090"];

#[test]
fn the_list_shows_every_quant_with_fit_speed_and_marks_and_downloads_nothing() {
    let (url, hub) = serve();
    let home = tempfile::tempdir().unwrap();
    let r = runner(&url, home.path());
    let (code, out, err) = r.run(&[&["pull", QWEN, "--list"], &RTX[..]].concat());
    assert_eq!(code, Some(0), "{out}{err}");
    let row = |name: &str| {
        out.lines()
            .find(|l| l.contains(name))
            .unwrap_or_else(|| panic!("no row for {name}: {out}"))
    };
    assert!(out.contains("3 quants"), "{out}");
    assert!(row("Qwen3-8B-Q4_K_M.gguf").contains("✓ gpu"), "{out}");
    // Estimated from the Q4_K_M header, and the largest that runs on the GPU.
    let q8 = row("Qwen3-8B-Q8_0.gguf");
    assert!(
        q8.contains("✓ ~gpu") && q8.contains("← recommended"),
        "{out}"
    );
    assert_eq!(out.matches("← recommended").count(), 1, "{out}");
    // Too big for the card and the RAM together: still listed, with the reason.
    let bf16 = row("Qwen3-8B-BF16.gguf");
    assert!(bf16.contains("✗") && bf16.contains("needs"), "{out}");
    assert!(
        bf16.contains("more RAM") || bf16.contains("more GPU memory"),
        "{out}"
    );
    assert!(out.contains("TOK/S") && q8.contains(" ~"), "{out}");
    assert!(!out.contains("on disk"), "{out}");
    assert!(
        out.contains("SCORE") && out.contains("FIT/SPEED/CTX/CAP"),
        "{out}"
    );
    let (_, why, _) = r.run(&[&["pull", QWEN, "--list", "--explain"], &RTX[..]].concat());
    assert!(why.contains("bits per weight"), "{why}");
    assert!(why.contains("no score: it does not fit"), "{why}");

    let (code, out, err) = r.run(&[&["pull", QWEN, "--list", "--json"], &RTX[..]].concat());
    assert_eq!(code, Some(0), "{out}{err}");
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    let q = v["quants"].as_array().unwrap();
    assert_eq!(q.len(), 3);
    assert_eq!(q[0]["file"], "Qwen3-8B-Q4_K_M.gguf");
    assert_eq!(q[0]["size_bytes"].as_u64(), Some(24224));
    assert_eq!(
        (&q[0]["fit"], &q[0]["exact"]),
        (&"gpu".into(), &true.into())
    );
    assert!(q[0]["tok_s_x10"][0].as_u64().unwrap() > 0, "{out}");
    assert_eq!(q[1]["recommended"], true);
    assert_eq!(q[2]["fit"], "no");
    assert!(q[2]["reason"].as_str().unwrap().starts_with("needs "));
    for row in &q[..2] {
        assert!(row["score"].as_u64().unwrap() <= 100, "{out}");
        for part in ["fit", "speed", "context", "capability"] {
            assert!(row["score_parts"][part].as_u64().unwrap() <= 100, "{out}");
        }
    }
    assert!(
        q[2]["score"].is_null() && q[2]["score_parts"].is_null(),
        "{out}"
    );
    assert_eq!(v["for"], "balanced");
    assert_eq!(q[2]["on_disk"], false);

    assert!(downloads(&hub).is_empty(), "{:?}", downloads(&hub));
    assert!(!home.path().join(".cache").exists());
}

#[test]
fn a_named_quant_goes_into_the_hub_cache_and_scan_finds_it() {
    let (url, hub) = serve();
    let home = tempfile::tempdir().unwrap();
    let r = runner(&url, home.path());
    let spec = format!("{QWEN}/Qwen3-8B-Q4_K_M.gguf");
    let (code, out, err) = r.run(&[&["pull", &spec, "--json"], &RTX[..]].concat());
    assert_eq!(code, Some(0), "{out}{err}");
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["result"], "pulled");
    assert_eq!(v["revision"], COMMIT);
    assert_eq!(v["fit"], "gpu");
    assert_eq!(v["name"], "fx/qwen3-8b-GGUF/Qwen3-8B-Q4_K_M.gguf");
    assert_eq!(v["files"][0]["status"], "downloaded");

    // The hub cache layout: a blob named by its sha256, a snapshot symlink, a ref.
    let bytes = fixture("qwen3-8b/Qwen3-8B-Q4_K_M.gguf");
    let file = snapshot(home.path(), "fx/qwen3-8b-GGUF", "Qwen3-8B-Q4_K_M.gguf");
    assert_eq!(v["path"].as_str(), file.to_str());
    assert_eq!(std::fs::read(&file).unwrap(), bytes);
    assert_eq!(
        std::fs::read_link(&file).unwrap(),
        PathBuf::from(format!("../../blobs/{}", sha(&bytes)))
    );
    let dir = cache(home.path(), "fx/qwen3-8b-GGUF");
    assert_eq!(
        std::fs::read_to_string(dir.join("refs/main")).unwrap(),
        COMMIT
    );
    assert_eq!(std::fs::read_dir(dir.join("blobs")).unwrap().count(), 1);

    let (code, out, err) = r.run(&["scan", "--json"]);
    assert_eq!(code, Some(0), "{out}{err}");
    assert!(
        out.contains("fx/qwen3-8b-GGUF/Qwen3-8B-Q4_K_M.gguf"),
        "{out}"
    );

    let (_, out, _) = r.run(&[&["pull", QWEN, "--list"], &RTX[..]].concat());
    let q4 = out.lines().find(|l| l.contains("Q4_K_M.gguf")).unwrap();
    assert!(q4.ends_with("on disk"), "{out}");

    // A second pull downloads nothing.
    let before = downloads(&hub).len();
    assert_eq!(before, 1);
    let (code, out, err) = r.run(&[&["pull", &spec], &RTX[..]].concat());
    assert_eq!(code, Some(0), "{out}{err}");
    assert!(out.contains("already on disk"), "{out}");
    assert_eq!(downloads(&hub).len(), before);
}

#[test]
fn a_broken_download_resumes_and_the_hash_is_checked() {
    let (url, hub) = serve();
    let home = tempfile::tempdir().unwrap();
    let r = runner(&url, home.path());
    let bytes = fixture("qwen3-8b/Qwen3-8B-Q4_K_M.gguf");
    let pull = [&["pull", QWEN, "--quant", "q4_k_m"], &RTX[..]].concat();

    // The connection drops half way: the same run picks it up from there.
    hub.cut
        .lock()
        .unwrap()
        .insert("fx/qwen3-8b-GGUF/Qwen3-8B-Q4_K_M.gguf".into());
    let (code, out, err) = r.run(&pull);
    assert_eq!(code, Some(0), "{out}{err}");
    assert!(out.contains("sha256 ok"), "{out}");
    let seen = downloads(&hub);
    assert_eq!(seen.len(), 2, "{seen:?}");
    assert!(
        seen[1].ends_with(&format!(" bytes={}-", bytes.len() / 2)),
        "{seen:?}"
    );
    let file = snapshot(home.path(), "fx/qwen3-8b-GGUF", "Qwen3-8B-Q4_K_M.gguf");
    assert_eq!(std::fs::read(&file).unwrap(), bytes);

    // A partial file left by an earlier run: the next run asks only for the rest.
    let home = tempfile::tempdir().unwrap();
    let r = runner(&url, home.path());
    let blobs = cache(home.path(), "fx/qwen3-8b-GGUF").join("blobs");
    std::fs::create_dir_all(&blobs).unwrap();
    let partial = blobs.join(format!("{}.incomplete", sha(&bytes)));
    std::fs::write(&partial, &bytes[..1000]).unwrap();
    let (code, out, err) = r.run(&pull);
    assert_eq!(code, Some(0), "{out}{err}");
    assert!(out.contains("resumed and finished, sha256 ok"), "{out}");
    assert!(downloads(&hub).last().unwrap().ends_with(" bytes=1000-"));
    assert!(!partial.exists());
    let file = snapshot(home.path(), "fx/qwen3-8b-GGUF", "Qwen3-8B-Q4_K_M.gguf");
    assert_eq!(std::fs::read(&file).unwrap(), bytes);

    // The bytes do not match the sha256 the Hub lists: an error, and nothing is kept.
    let (code, out, err) = r.run(
        &[
            &["pull", "hf://fx/corrupt-GGUF", "--quant", "Q4_K_M"],
            &RTX[..],
        ]
        .concat(),
    );
    assert_eq!(code, Some(3), "{out}{err}");
    assert!(
        err.contains("sha256 is") && err.contains("expected"),
        "{err}"
    );
    let dir = cache(home.path(), "fx/corrupt-GGUF");
    assert!(!dir.join("snapshots").exists());
    assert_eq!(std::fs::read_dir(dir.join("blobs")).unwrap().count(), 0);
}

#[test]
fn with_no_quant_named_it_asks_which_one() {
    let (url, hub) = serve();
    let home = tempfile::tempdir().unwrap();
    let args = [&["pull", QWEN], &RTX[..]].concat();
    let has = |file: &str| snapshot(home.path(), "fx/qwen3-8b-GGUF", file).exists();

    // A number picks that row.
    let r = Run {
        stdin: Some("1\n"),
        ..runner(&url, home.path())
    };
    let (code, out, err) = r.run(&args);
    assert_eq!(code, Some(0), "{out}{err}");
    assert!(
        out.contains("3 quants") && err.contains("Download which quant? [1-3"),
        "{out}{err}"
    );
    assert!(has("Qwen3-8B-Q4_K_M.gguf") && !has("Qwen3-8B-Q8_0.gguf"));

    // Enter takes the recommended one.
    let r = Run {
        stdin: Some("\n"),
        ..runner(&url, home.path())
    };
    let (code, out, err) = r.run(&args);
    assert_eq!(code, Some(0), "{out}{err}");
    assert!(err.contains("Enter = 2 (recommended)"), "{err}");
    assert!(has("Qwen3-8B-Q8_0.gguf"));

    // `q`, a wrong answer and a closed stdin download nothing.
    let before = downloads(&hub).len();
    for (stdin, says) in [
        (Some("q\n"), "nothing downloaded"),
        (Some("9\n"), "not a number from 1 to 3"),
        (None, "--quant"),
    ] {
        let r = Run {
            stdin,
            ..runner(&url, home.path())
        };
        let (code, out, err) = r.run(&args);
        assert_eq!(code, Some(3), "{out}{err}");
        assert!(err.contains(says), "{err}");
    }
    assert_eq!(downloads(&hub).len(), before);
    assert!(!has("Qwen3-8B-BF16.gguf"));

    // `--yes` takes the recommended one without a question; `--json` cannot ask.
    let home = tempfile::tempdir().unwrap();
    let r = runner(&url, home.path());
    let (code, out, err) = r.run(&[&args[..], &["--yes", "--json"]].concat());
    assert_eq!(code, Some(0), "{out}{err}");
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["name"], "fx/qwen3-8b-GGUF/Qwen3-8B-Q8_0.gguf");
    let (code, _, err) = r.run(&[&args[..], &["--json"]].concat());
    assert_eq!(code, Some(3));
    assert!(err.contains("--list, --quant <QUANT> or --yes"), "{err}");
}

#[test]
fn split_models_and_projectors_come_whole() {
    let (url, _hub) = serve();
    let home = tempfile::tempdir().unwrap();
    let r = runner(&url, home.path());
    // Any part names the model; every part is downloaded.
    let (code, out, err) = r.run(
        &[
            &[
                "pull",
                "hf://fx/split-GGUF/BF16/m-BF16-00002-of-00003.gguf",
                "--json",
            ],
            &RTX[..],
        ]
        .concat(),
    );
    assert_eq!(code, Some(0), "{out}{err}");
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["files"].as_array().unwrap().len(), 3);
    assert_eq!(v["name"], "fx/split-GGUF/BF16/m-BF16-00001-of-00003.gguf");
    for n in 1..=3 {
        let part = format!("BF16/m-BF16-0000{n}-of-00003.gguf");
        let file = snapshot(home.path(), "fx/split-GGUF", &part);
        assert!(file.exists(), "{part}");
        // One directory deeper, one more `..` to the blobs.
        assert!(
            std::fs::read_link(&file)
                .unwrap()
                .starts_with("../../../blobs")
        );
    }
    let (_, out, _) = r.run(&["scan", "--json"]);
    assert!(
        out.contains("fx/split-GGUF/BF16/m-BF16-00001-of-00003.gguf"),
        "{out}"
    );

    // A vision model: the projector `plan` pairs with it comes too.
    let (code, out, err) = r.run(
        &[
            &["pull", "hf://fx/gemma-3-12b-GGUF", "--quant", "Q4_K_M"],
            &RTX[..],
        ]
        .concat(),
    );
    assert_eq!(code, Some(0), "{out}{err}");
    assert!(out.contains("mmproj-gemma-3-12b-it-F16.gguf"), "{out}");
    assert!(out.contains("the projector came with it"), "{out}");
    for f in [
        "gemma-3-12b-it-Q4_K_M.gguf",
        "mmproj-gemma-3-12b-it-F16.gguf",
    ] {
        assert!(
            snapshot(home.path(), "fx/gemma-3-12b-GGUF", f).exists(),
            "{f}"
        );
    }
}

#[test]
fn gated_repos_need_the_token() {
    let (url, _hub) = serve();
    let home = tempfile::tempdir().unwrap();
    let args = [&["pull", "hf://fx/private", "--quant", "Q4_K_M"], &RTX[..]].concat();
    let (code, out, err) = runner(&url, home.path()).run(&args);
    assert_eq!(code, Some(3), "{out}{err}");
    assert!(
        err.contains("HF_TOKEN is not set") && err.contains("gated or private"),
        "{err}"
    );
    assert!(!cache(home.path(), "fx/private").exists());

    let r = Run {
        token: Some("secret"),
        ..runner(&url, home.path())
    };
    let (code, out, err) = r.run(&args);
    assert_eq!(code, Some(0), "{out}{err}");
    assert!(snapshot(home.path(), "fx/private", "Qwen3-8B-Q4_K_M.gguf").exists());
}

#[test]
fn a_model_that_does_not_fit_warns_before_the_download() {
    let (url, _hub) = serve();
    let home = tempfile::tempdir().unwrap();
    let (code, out, err) = runner(&url, home.path()).run(&[
        "pull",
        QWEN,
        "--quant",
        "Q4_K_M",
        "--json",
        "--pretend",
        "2GB+2GB",
    ]);
    assert_eq!(code, Some(0), "{out}{err}");
    let warning = err.find("does not fit").unwrap_or_else(|| panic!("{err}"));
    assert!(warning < err.find("pulling hf://").unwrap(), "{err}");
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["fit"], "no");
    assert!(snapshot(home.path(), "fx/qwen3-8b-GGUF", "Qwen3-8B-Q4_K_M.gguf").exists());
}

#[test]
fn all_repos_lists_the_quants_of_every_gguf_repo_of_the_base_model() {
    let (url, _hub) = serve();
    let home = tempfile::tempdir().unwrap();
    let r = runner(&url, home.path());
    let (code, out, err) = r.run(&[&["pull", QWEN, "--list", "--all-repos"], &RTX[..]].concat());
    assert_eq!(code, Some(0), "{out}{err}");
    assert!(out.contains("4 quants in 2 repos"), "{out}");
    assert!(
        out.contains("fx/qwen3-8b-GGUF/Qwen3-8B-Q4_K_M.gguf"),
        "{out}"
    );
    assert!(
        out.contains("other/qwen3-8b-GGUF/qwen3-8b-Q5_K_M.gguf"),
        "{out}"
    );
    assert_eq!(out.matches("← recommended").count(), 1, "{out}");
    // A repo that cannot be read is named, not dropped silently.
    assert!(out.contains("skipped fx/private"), "{out}");

    // A pick from another repo is pulled from that repo.
    let r = Run {
        stdin: Some("2\n"),
        ..runner(&url, home.path())
    };
    let (code, out, err) = r.run(&[&["pull", QWEN, "--all-repos"], &RTX[..]].concat());
    assert_eq!(code, Some(0), "{out}{err}");
    assert!(snapshot(home.path(), "other/qwen3-8b-GGUF", "qwen3-8b-Q5_K_M.gguf").exists());
}

#[test]
fn what_cannot_be_pulled_says_why() {
    let (url, _hub) = serve();
    let home = tempfile::tempdir().unwrap();
    let r = runner(&url, home.path());
    for (args, says) in [
        (
            vec!["pull", QWEN, "--quant", "Q9"],
            "no quant `Q9`; the repo has Q4_K_M, Q8_0, BF16",
        ),
        (vec!["pull", "hf://fx/Qwen3-8B", "--list"], "no GGUF files"),
        (vec!["pull", "qwen3"], "is not a model to pull"),
        (vec!["pull", "hf://fx/nope", "--list"], "gated or private"),
    ] {
        let (code, out, err) = r.run(&[&args[..], &RTX[..]].concat());
        assert_eq!(code, Some(3), "{args:?}: {out}{err}");
        assert!(err.contains(says), "{args:?}: {err}");
    }
}

/// 30,000 bytes free: Q4_K_M (24,224) fits; Q8_0 (1.7x) and BF16 (40x) do not.
#[test]
fn the_list_and_the_download_respect_the_free_disk_space() {
    let (url, hub) = serve();
    let home = tempfile::tempdir().unwrap();
    let r = runner(&url, home.path());
    let set_free = |n: u64| std::fs::write(home.path().join("disk-free"), n.to_string()).unwrap();
    let list = [&["pull", QWEN, "--list"], &RTX[..]].concat();
    set_free(30_000);
    let (code, out, err) = r.run(&list);
    assert_eq!(code, Some(0), "{out}{err}");
    assert!(out.contains("disk: 29.3 KiB free in "), "{out}");
    let row = |name: &str| out.lines().find(|l| l.contains(name)).unwrap();
    // The best quant is too large for the disk, so the one that fits is recommended.
    assert!(
        row("Q8_0").contains("✗ disk: needs 40.2 KiB, 29.3 KiB free"),
        "{out}"
    );
    assert!(row("Q4_K_M").contains("← recommended"), "{out}");
    let bf16 = row("BF16");
    assert!(
        bf16.contains("more RAM; disk: needs") || bf16.contains("more GPU memory; disk: needs"),
        "{out}"
    );
    let (_, out, _) = r.run(&[&list[..], &["--json"]].concat());
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    let fits: Vec<_> = v["quants"]
        .as_array()
        .unwrap()
        .iter()
        .map(|q| {
            assert_eq!(q["disk_free_bytes"], 30_000);
            q["fits_disk"].as_bool().unwrap()
        })
        .collect();
    assert_eq!(fits, [true, false, false]);

    // A download that cannot fit does not start.
    let pull = [&["pull", QWEN, "--quant", "Q8_0"], &RTX[..]].concat();
    let (code, out, err) = r.run(&pull);
    assert_eq!(code, Some(3), "{out}{err}");
    assert!(
        err.contains("not enough disk space")
            && err.contains("needs 40.2 KiB, 29.3 KiB free. Free 10.9 KiB more, or pass --force"),
        "{err}"
    );
    assert!(downloads(&hub).is_empty());

    // With 20,000 bytes on disk already, only the rest counts.
    let bytes = padded(&fixture("qwen3-8b/Qwen3-8B-Q4_K_M.gguf"), 17);
    let blobs = cache(home.path(), "fx/qwen3-8b-GGUF").join("blobs");
    std::fs::create_dir_all(&blobs).unwrap();
    let partial = blobs.join(format!("{}.incomplete", sha(&bytes)));
    std::fs::write(&partial, &bytes[..20_000]).unwrap();
    let (code, out, err) = r.run(&pull);
    assert_eq!(code, Some(0), "{out}{err}");

    // `--force` starts anyway.
    set_free(10);
    let bf16 = ["pull", QWEN, "--quant", "BF16", "--force"];
    let (code, out, err) = r.run(&[&bf16[..], &RTX[..]].concat());
    assert_eq!(code, Some(0), "{out}{err}");
}
