//! `disk`, `history --unused` and `rm` on a fake machine: every kind of store in a
//! temporary home, with files that models share.
#![cfg(unix)]

use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde_json::Value;

const QWEN: &str = "qwen3-8b/Qwen3-8B-Q4_K_M.gguf";
const GEMMA: &str = "gemma-3-12b/gemma-3-12b-it-Q4_K_M.gguf";
const MMPROJ: &str = "gemma-3-12b/mmproj-gemma-3-12b-it-F16.gguf";
const MOE: &str = "qwen3-30b-a3b/Qwen3-30B-A3B-Q4_K_M.gguf";
const DEEPSEEK: &str = "deepseek-v2-lite/DeepSeek-V2-Lite-Chat-Q4_K_M.gguf";

const QWEN_NAME: &str = "fx/qwen-GGUF/Qwen3-8B-Q4_K_M.gguf";
const MOE_NAME: &str = "fx/moe-GGUF/Qwen3-30B-A3B-Q4_K_M.gguf";

fn fixture(rel: &str) -> Vec<u8> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/gguf");
    std::fs::read(root.join(rel)).unwrap()
}

fn len(rel: &str) -> u64 {
    fixture(rel).len() as u64
}

fn write(path: &Path, bytes: &[u8]) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, bytes).unwrap();
}

struct Machine {
    home: tempfile::TempDir,
}

fn manifest(blobs: &[(&str, &str)]) -> Vec<u8> {
    let layers: Vec<String> = blobs
        .iter()
        .map(|(kind, hex)| {
            format!(
                r#"{{"mediaType":"application/vnd.ollama.image.{kind}","digest":"sha256:{hex}","size":1}}"#
            )
        })
        .collect();
    format!(
        r#"{{"schemaVersion":2,"config":{{"digest":"sha256:cfg"}},"layers":[{}]}}"#,
        layers.join(",")
    )
    .into_bytes()
}

impl Machine {
    /// - HF: `fx/qwen-GGUF`, one blob in two revisions, and a download that did not finish.
    /// - Ollama: `gemma:a` and `gemma:b` on one model blob; each has a template of its own.
    /// - LM Studio: `fx/gemma-GGUF`, a vision model with its projector.
    /// - Loose: `deepseek.gguf`, and a hard link to it; a text of the user.
    fn new() -> Machine {
        let m = Machine {
            home: tempfile::tempdir().unwrap(),
        };
        let repo = m.at(".cache/huggingface/hub/models--fx--qwen-GGUF");
        write(&repo.join("blobs/q4"), &fixture(QWEN));
        write(&repo.join("blobs/readme"), b"about qwen");
        write(&repo.join("blobs/q8.incomplete"), &[7; 1000]);
        for rev in ["rev1", "rev2"] {
            m.link(&repo, rev, "Qwen3-8B-Q4_K_M.gguf", "q4");
            m.link(&repo, rev, "README.md", "readme");
        }
        write(&repo.join("refs/main"), b"rev2");
        write(&repo.join("refs/old"), b"rev1");

        for (hex, bytes) in [
            ("model", fixture(GEMMA)),
            ("ta", vec![b'a'; 100]),
            ("tb", vec![b'b'; 200]),
            ("cfg", vec![b'c'; 50]),
            ("orphan", vec![b'o'; 300]),
        ] {
            write(&m.ollama(&format!("blobs/sha256-{hex}")), &bytes);
        }
        write(
            &m.tag("a"),
            &manifest(&[("model", "model"), ("template", "ta")]),
        );
        write(
            &m.tag("b"),
            &manifest(&[("model", "model"), ("template", "tb")]),
        );

        let lms = m.at(".lmstudio/models/fx/moe-GGUF");
        write(&lms.join("Qwen3-30B-A3B-Q4_K_M.gguf"), &fixture(MOE));
        write(&lms.join("mmproj-F16.gguf"), &fixture(MMPROJ));

        write(&m.at("models/deepseek.gguf"), &fixture(DEEPSEEK));
        std::fs::hard_link(m.at("models/deepseek.gguf"), m.at("models/same.gguf")).unwrap();
        write(&m.at("models/notes.txt"), b"mine");
        m
    }

    fn at(&self, rel: &str) -> PathBuf {
        self.home.path().join(rel)
    }

    fn ollama(&self, rel: &str) -> PathBuf {
        self.at(".ollama/models").join(rel)
    }

    fn tag(&self, tag: &str) -> PathBuf {
        self.ollama(&format!("manifests/registry.ollama.ai/library/gemma/{tag}"))
    }

    fn link(&self, repo: &Path, rev: &str, name: &str, blob: &str) {
        let link = repo.join("snapshots").join(rev).join(name);
        std::fs::create_dir_all(link.parent().unwrap()).unwrap();
        symlink(format!("../../blobs/{blob}"), link).unwrap();
    }

    fn run(&self, args: &[&str]) -> (Option<i32>, String, String) {
        let o = Command::new(env!("CARGO_BIN_EXE_loadmaster"))
            .args(args)
            .current_dir(self.home.path())
            .env("HOME", self.home.path())
            .env("LOADMASTER_HOME", self.at("state"))
            .env_remove("LOADMASTER_STATE_DB")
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

    fn json(&self, args: &[&str]) -> Value {
        let (code, out, err) = self.run(args);
        assert_eq!(code, Some(0), "{out}{err}");
        serde_json::from_str(&out).unwrap()
    }

    /// A `models.lock` with one entry per `(name, source)`.
    fn lock(&self, entries: &[(&str, &str)]) {
        let mut text = String::from(
            "version = 1\n[host]\ngpu = \"g\"\nvram_gb = 24.0\nheadroom_gb = 1.0\n[proxy]\nlisten = \"127.0.0.1:1\"\n",
        );
        for (name, source) in entries {
            text += &format!(
                "[[model]]\nname = \"{name}\"\nsource = \"{source}\"\nruntime = \"llama.cpp\"\nruntime_bin = \"llama-server\"\nctx = 4096\nfootprint_gb = 5.0\n"
            );
        }
        std::fs::write(self.at("models.lock"), text).unwrap();
    }

    /// One request to the model `name` of models.lock, `days` ago.
    fn used(&self, name: &str, days: i64) {
        use loadmaster_state::history::{Batch, Usage, record};
        let mut db = loadmaster_state::Db::open(&self.at("state/state.db")).unwrap();
        let batch = Batch {
            at: now() - days * 86_400,
            usage: vec![Usage {
                model: name.into(),
                requests: 1,
                ..Usage::default()
            }],
            ..Batch::default()
        };
        record(&mut db, &batch).unwrap();
    }
}

fn now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs() as i64
}

fn named<'a>(list: &'a Value, name: &str) -> &'a Value {
    let all = list.as_array().unwrap();
    all.iter()
        .find(|m| m["name"] == name)
        .unwrap_or_else(|| panic!("no {name} in {list:#}"))
}

/// The bytes of each file under the stores, hard links once.
fn unique_bytes(m: &Machine) -> u64 {
    use std::os::unix::fs::MetadataExt;
    fn add(dir: &Path, seen: &mut std::collections::HashMap<u64, u64>) {
        for e in std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()) {
            let meta = e.symlink_metadata().unwrap();
            if meta.is_dir() {
                add(&e, seen);
            } else if meta.is_file() && !e.ends_with("notes.txt") {
                seen.insert(meta.ino(), meta.len());
            }
        }
    }
    let mut seen = std::collections::HashMap::new();
    for root in [
        ".cache/huggingface/hub",
        ".ollama/models",
        ".lmstudio/models",
        "models",
    ] {
        add(&m.at(root), &mut seen);
    }
    seen.values().sum()
}

#[test]
fn disk_counts_each_file_once_and_names_who_shares_it() {
    let m = Machine::new();
    // A model of a kind that loadmaster does not plan.
    let sd = m.at("models/sd");
    write(
        &sd.join("model_index.json"),
        br#"{"_class_name":"FluxPipeline"}"#,
    );
    write(&sd.join("weights.safetensors"), &[1; 500]);
    m.lock(&[("gemma", "ollama://gemma:b"), ("ds", "models/same.gguf")]);
    m.used("gemma", 3);

    let v = m.json(&["disk", "--path", "models", "--json"]);
    assert_eq!(v["total_bytes"], unique_bytes(&m), "{v:#}");
    let sum = |key: &str, field: &str| -> u64 {
        let all = v[key].as_array().unwrap();
        all.iter().map(|x| x[field].as_u64().unwrap()).sum()
    };
    assert_eq!(sum("stores", "bytes"), unique_bytes(&m));
    assert_eq!(
        sum("models", "bytes") + sum("other", "bytes"),
        unique_bytes(&m)
    );
    assert_eq!(sum("volumes", "model_bytes"), unique_bytes(&m));
    let volume = &v["volumes"][0];
    assert!(volume["total_bytes"].as_u64() > volume["free_bytes"].as_u64());

    // Two tags on one blob: both rows name the other, and one counts the bytes.
    let (a, b) = (
        named(&v["models"], "gemma:a"),
        named(&v["models"], "gemma:b"),
    );
    assert_eq!(a["shared_with"], serde_json::json!(["gemma:b"]));
    assert_eq!(b["shared_with"], serde_json::json!(["gemma:a"]));
    let shared = len(GEMMA) + 50;
    assert_eq!(
        (&a["shared_bytes"], &b["shared_bytes"]),
        (&shared.into(), &shared.into())
    );
    assert!(a["size_bytes"].as_u64().unwrap() > shared);
    let counted = [a, b].map(|x| x["bytes"].as_u64().unwrap() > shared);
    assert_eq!(counted.iter().filter(|c| **c).count(), 1);
    // Two hard links to one file.
    let same = named(&v["models"], "same.gguf");
    assert_eq!(same["shared_with"], serde_json::json!(["deepseek.gguf"]));
    // Two revisions are one model, and its projector counts for the vision model.
    assert!(named(&v["models"], QWEN_NAME)["bytes"].as_u64() >= Some(len(QWEN)));
    assert_eq!(
        named(&v["models"], MOE_NAME)["bytes"],
        len(MOE) + len(MMPROJ)
    );

    // Lock state and last use.
    assert_eq!(b["lock"], serde_json::json!(["gemma"]));
    assert!(b["last_used"].is_string());
    assert_eq!(
        (&a["lock"], &a["last_used"]),
        (&serde_json::json!([]), &Value::Null)
    );
    // By path, a lockfile entry holds the file under each of its names.
    assert_eq!(same["lock"], serde_json::json!(["ds"]));

    // The rest has its own group.
    let other = |kind: &str| {
        let all = v["other"].as_array().unwrap();
        let of: Vec<_> = all.iter().filter(|o| o["kind"] == kind).collect();
        of.iter().map(|o| o["bytes"].as_u64().unwrap()).sum::<u64>()
    };
    assert_eq!(other("partial"), 1000);
    assert!(other("unsupported") >= 500, "{v:#}");
    assert!(other("unlisted") >= 300, "the orphan blob: {v:#}");

    let (_, text, _) = m.run(&["disk", "--path", "models"]);
    for want in [
        "VOLUME",
        "FREE",
        "STORE",
        "gemma:a shares",
        "counted once",
        "OTHER FILES",
        "partial",
        "other use is not seen",
    ] {
        assert!(text.contains(want), "no `{want}` in:\n{text}");
    }
}

#[test]
fn unused_lists_the_models_without_a_request_and_what_it_cannot_see() {
    let m = Machine::new();
    // A classifier-like model that loadmaster does not plan is never called unused.
    write(
        &m.at("models/sd/model_index.json"),
        br#"{"_class_name":"FluxPipeline"}"#,
    );
    // Nothing recorded: each model is unused, and the output says why.
    let v = m.json(&["history", "--unused", "30", "--json"]);
    assert_eq!(v["models"].as_array().unwrap().len(), 4, "{v:#}");
    assert!(
        v["warning"]
            .as_str()
            .unwrap()
            .contains("nothing is recorded")
    );

    m.lock(&[
        ("gemma", "ollama://gemma:b"),
        ("qwen", &format!("hf://{QWEN_NAME}")),
    ]);
    m.used("gemma", 3);
    let v = m.json(&["history", "--unused", "30", "--json"]);
    let w = v["warning"].as_str().unwrap();
    assert!(w.contains("less than 30 days ago"), "{w}");

    // Longer ago than the hour rows are kept, and after the model left the lockfile: the
    // name that `add` gives it still finds it.
    m.used("qwen", 200);
    m.used("qwen3-30b-a3b-q4_k_m", 40);
    let v = m.json(&["history", "--unused", "30", "--path", "models", "--json"]);
    assert_eq!(v["warning"], Value::Null, "{v:#}");
    let names: Vec<&str> = v["models"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x["name"].as_str().unwrap())
        .collect();
    let mut want = vec!["gemma:a", "deepseek.gguf", "same.gguf", MOE_NAME, QWEN_NAME];
    want.sort_unstable();
    let mut got = names.clone();
    got.sort_unstable();
    assert_eq!(got, want, "gemma:b was used 3 days ago");
    let sizes: Vec<u64> = v["models"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x["bytes"].as_u64().unwrap())
        .collect();
    assert!(sizes.is_sorted_by(|a, b| a >= b), "{sizes:?}");
    let qwen = named(&v["models"], QWEN_NAME);
    assert_eq!(qwen["lock"], serde_json::json!(["qwen"]));
    assert!(qwen["last_used"].is_string());
    assert!(named(&v["models"], MOE_NAME)["last_used"].is_string());
    assert_eq!(named(&v["models"], "gemma:a")["last_used"], Value::Null);
    // The blob that gemma:a shares with a used tag, and the second name of a file, add
    // nothing to the total.
    let a_only = 100 + std::fs::metadata(m.tag("a")).unwrap().len();
    let total = len(QWEN) + 10 + len(MOE) + len(MMPROJ) + len(DEEPSEEK) + a_only;
    let got = v["total_bytes"].as_u64().unwrap();
    assert!(got == total || got == total - 10, "{got} {total}");

    let (_, text, _) = m.run(&["history", "--unused", "30"]);
    for want in [
        "never through loadmaster",
        "IN LOCK AS",
        "only requests through `loadmaster up` are seen",
        "loadmaster rm --unused 30",
    ] {
        assert!(text.contains(want), "no `{want}` in:\n{text}");
    }
    // One question at a time.
    let (code, _, _) = m.run(&["history", "--unused", "30", "--by", "project"]);
    assert_ne!(code, Some(0));
}

#[test]
fn history_shows_projects_by_model_and_how_often() {
    use loadmaster_state::clients::{ProjectUsage, record};
    let m = Machine::new();
    let mut db = loadmaster_state::Db::open(&m.at("state/state.db")).unwrap();
    let used = |project: &str, model: &str, requests| ProjectUsage {
        project: project.into(),
        model: model.into(),
        requests,
        prompt_tokens: 10 * requests,
        gen_tokens: 100 * requests,
        ..ProjectUsage::default()
    };
    let day = 86_400;
    record(&mut db, now() - 4 * day, &[used("shop", "gemma", 30)]).unwrap();
    record(
        &mut db,
        now() - day,
        &[used("shop", "qwen", 5), used("blog", "gemma", 2)],
    )
    .unwrap();
    drop(db);
    m.used("gemma", 4);

    let v = m.json(&["history", "--by", "project", "--json"]);
    let projects = v["projects"].as_array().unwrap();
    let names: Vec<_> = projects.iter().map(|p| &p["project"]).collect();
    assert_eq!(names, ["blog", "shop"]);
    let shop = &projects[1];
    assert_eq!(
        (&shop["requests"], &shop["gen_tokens"]),
        (&35.into(), &3500.into())
    );
    let gemma = named(&shop["models"], "gemma");
    assert_eq!(
        (&gemma["requests"], &gemma["prompt_tokens"]),
        (&30.into(), &300.into())
    );
    // The history is 4 days old, so that is what a day's share is counted over.
    let per_day = gemma["requests_per_day"].as_f64().unwrap();
    assert!((7.0..=7.5).contains(&per_day), "{per_day}");

    // One project, in any case, and one model of it.
    let v = m.json(&["history", "--project", "Shop", "--json"]);
    assert_eq!(v["projects"].as_array().unwrap().len(), 1);
    let v = m.json(&["history", "gemma", "--by", "project", "--json"]);
    assert_eq!(v["projects"].as_array().unwrap().len(), 2);
    let (code, _, err) = m.run(&["history", "--project", "nope"]);
    assert_eq!(code, Some(3));
    assert!(err.contains("there are some for: blog, shop"), "{err}");
    let (_, text, _) = m.run(&["history", "--by", "project"]);
    assert!(
        text.contains("PER DAY") && text.contains("LAST USED"),
        "{text}"
    );

    // Per model: the frequency and the last use.
    let v = m.json(&["history", "--json"]);
    let u = &named(&v["models"], "gemma")["usage"];
    assert!(
        u["requests_per_day"].is_number() && u["last_used"].is_string(),
        "{v:#}"
    );
}

/// Every path under the home directory except the state, with the length of each file.
fn tree(m: &Machine) -> Vec<(PathBuf, u64)> {
    fn add(dir: &Path, out: &mut Vec<(PathBuf, u64)>) {
        for e in std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()) {
            let meta = e.symlink_metadata().unwrap();
            out.push((e.clone(), if meta.is_dir() { 0 } else { meta.len() }));
            if meta.is_dir() && !e.ends_with("state") {
                add(&e, out);
            }
        }
    }
    let mut out = Vec::new();
    add(m.home.path(), &mut out);
    out.sort();
    out
}

/// The names that `scan` lists. It must report nothing broken.
fn scanned(m: &Machine) -> Vec<String> {
    let v = m.json(&["scan", "--path", "models", "--json"]);
    assert_eq!(v["issues"], serde_json::json!([]), "{v:#}");
    let models = v["models"].as_array().unwrap();
    assert!(models.iter().all(|m| m["error"].is_null()), "{v:#}");
    let names = models
        .iter()
        .map(|m| m["name"].as_str().unwrap().to_owned());
    names.collect()
}

#[test]
fn rm_shows_first_and_deletes_only_after_a_yes() {
    let m = Machine::new();
    m.lock(&[("other", "models/none.gguf")]);
    let before = tree(&m);
    // A dry run, and a run with nobody to ask.
    let (code, out, _) = m.run(&["rm", QWEN_NAME, "--dry-run"]);
    assert_eq!(code, Some(0));
    for want in ["blobs/q4", "snapshots/rev1", "frees", "nothing was removed"] {
        assert!(out.contains(want), "no `{want}` in:\n{out}");
    }
    let v = m.json(&["rm", QWEN_NAME, "gemma:a", "--dry-run", "--json"]);
    assert!(v["freed_bytes"].as_u64().unwrap() > len(QWEN));
    let (code, out, err) = m.run(&["rm", QWEN_NAME]);
    assert_eq!(code, Some(3), "{out}{err}");
    assert!(err.contains("pass --yes"), "{err}");
    let (code, _, _) = m.run(&["rm", "--unused", "30", "--dry-run"]);
    assert_eq!(
        code,
        Some(3),
        "no history yet: nothing is known to be unused"
    );
    // Not a model, and a name that could be two.
    assert_eq!(m.run(&["rm", "nope", "--yes"]).0, Some(3));
    let (code, _, err) = m.run(&["rm", "sha256-model", "--yes"]);
    assert_eq!(code, Some(3));
    assert!(err.contains("gemma:a") && err.contains("gemma:b"), "{err}");
    let without_state = |t: Vec<(PathBuf, u64)>| -> Vec<_> {
        t.into_iter()
            .filter(|(p, _)| !p.ends_with("state"))
            .collect()
    };
    assert_eq!(without_state(tree(&m)), without_state(before));

    // The last model of the repo takes the whole repo with it.
    let v = m.json(&["rm", QWEN_NAME, "--yes", "--json"]);
    assert_eq!(v["failed"], serde_json::json!([]));
    assert!(v["freed_bytes"].as_u64().unwrap() >= len(QWEN) + 1000);
    assert!(
        !m.at(".cache/huggingface/hub/models--fx--qwen-GGUF")
            .exists()
    );
    assert!(!scanned(&m).contains(&QWEN_NAME.to_owned()));
}

#[test]
fn rm_of_one_ollama_tag_keeps_the_blob_of_the_other() {
    let m = Machine::new();
    m.lock(&[]);
    let v = m.json(&["rm", "gemma:a", "--yes", "--json"]);
    let shared = named_path(&v["kept"], "sha256-model");
    assert_eq!(shared["used_by"], serde_json::json!(["gemma:b"]));
    assert!(v["freed_bytes"].as_u64().unwrap() < 1000, "{v:#}");
    assert!(!m.tag("a").exists());
    assert!(
        !m.ollama("blobs/sha256-ta").exists(),
        "only gemma:a used it"
    );
    for blob in ["model", "tb", "cfg", "orphan"] {
        assert!(m.ollama(&format!("blobs/sha256-{blob}")).exists(), "{blob}");
    }
    // The other tag still works: it plans from the same file.
    assert!(scanned(&m).contains(&"gemma:b".to_owned()));
    let (code, out, err) = m.run(&["plan", "gemma:b", "--pretend", "rtx 3090"]);
    assert_eq!(code, Some(0), "{out}{err}");

    // An unreadable manifest: nobody knows which blobs it needs.
    write(&m.tag("broken"), b"{");
    let (code, _, err) = m.run(&["rm", "gemma:b", "--yes"]);
    assert_eq!(code, Some(3));
    assert!(err.contains("broken"), "{err}");
    assert!(m.ollama("blobs/sha256-model").exists() && m.tag("b").exists());
    std::fs::remove_file(m.tag("broken")).unwrap();

    // The last tag takes the blob, and leaves what is not its own.
    m.json(&["rm", "gemma:b", "--yes", "--json"]);
    assert!(!m.ollama("blobs/sha256-model").exists());
    assert!(m.ollama("blobs/sha256-orphan").exists());
    assert!(!scanned(&m).iter().any(|n| n.starts_with("gemma")));
}

fn named_path<'a>(list: &'a Value, end: &str) -> &'a Value {
    let all = list.as_array().unwrap();
    all.iter()
        .find(|f| f["path"].as_str().unwrap().ends_with(end))
        .unwrap_or_else(|| panic!("no {end} in {list:#}"))
}

#[test]
fn rm_of_one_revision_keeps_the_blobs_of_the_other() {
    let m = Machine::new();
    m.lock(&[]);
    let repo = m.at(".cache/huggingface/hub/models--fx--qwen-GGUF");
    // Something that only the old revision has.
    write(&repo.join("blobs/oldjson"), b"{\"old\":1}");
    m.link(&repo, "rev1", "config.old.json", "oldjson");
    let (code, _, err) = m.run(&["rm", QWEN_NAME, "--revision", "rev9", "--yes"]);
    assert_eq!(code, Some(3));
    assert!(err.contains("no revision `rev9`"), "{err}");
    let v = m.json(&["rm", QWEN_NAME, "--revision", "old", "--yes", "--json"]);
    assert_eq!(
        named_path(&v["kept"], "blobs/q4")["used_by"],
        serde_json::json!(["revision rev2"])
    );
    assert!(!repo.join("snapshots/rev1").exists() && !repo.join("refs/old").exists());
    assert!(!repo.join("blobs/oldjson").exists());
    assert!(repo.join("blobs/q4").exists() && repo.join("refs/main").exists());
    assert!(scanned(&m).contains(&QWEN_NAME.to_owned()));

    // A second quant in the repo: only the blob of the model that goes is deleted.
    write(&repo.join("blobs/moe"), &fixture(DEEPSEEK));
    m.link(&repo, "rev2", "Other-Q8_0.gguf", "moe");
    m.json(&["rm", QWEN_NAME, "--yes", "--json"]);
    assert!(!repo.join("blobs/q4").exists());
    assert!(repo.join("blobs/moe").exists() && repo.join("blobs/readme").exists());
    assert!(scanned(&m).contains(&"fx/qwen-GGUF/Other-Q8_0.gguf".to_owned()));
}

#[test]
fn rm_looks_at_each_revision_that_goes() {
    let m = Machine::new();
    let repo = m.at(".cache/huggingface/hub/models--fx--qwen-GGUF");
    // The same name in the old revision, with other bytes.
    let old = repo.join("snapshots/rev1/Qwen3-8B-Q4_K_M.gguf");
    std::fs::remove_file(&old).unwrap();
    let mut bytes = fixture(QWEN);
    bytes.push(0);
    write(&repo.join("blobs/q4old"), &bytes);
    m.link(&repo, "rev1", "Qwen3-8B-Q4_K_M.gguf", "q4old");
    let new = repo.join("snapshots/rev2/Qwen3-8B-Q4_K_M.gguf");
    m.lock(&[
        ("main", new.to_str().unwrap()),
        ("gemma", "ollama://gemma:b"),
    ]);
    m.used("gemma", 60);

    // The one in models.lock would go too, also when only the other is unused.
    let (code, _, err) = m.run(&["rm", QWEN_NAME, "--yes"]);
    assert_eq!(code, Some(3));
    assert!(err.contains("in models.lock as `main`"), "{err}");
    let (code, _, err) = m.run(&["rm", "--unused", "30", "--yes"]);
    assert_eq!(code, Some(1), "{err}");
    assert!(err.contains("in models.lock as `main`"), "{err}");
    assert!(new.exists() && old.exists());

    // The old revision alone is not in models.lock.
    let v = m.json(&["rm", QWEN_NAME, "--revision", "old", "--yes", "--json"]);
    assert!(v["freed_bytes"].as_u64().unwrap() >= len(QWEN));
    assert!(new.exists() && !old.exists() && !repo.join("blobs/q4old").exists());
}

#[test]
fn rm_of_plain_files_takes_the_projector_and_nothing_else() {
    let m = Machine::new();
    m.lock(&[]);
    // A second model beside the vision model: the projector stays for it.
    let dir = m.at(".lmstudio/models/fx/moe-GGUF");
    write(&dir.join("second.gguf"), &fixture(QWEN));
    let v = m.json(&["rm", MOE_NAME, "--yes", "--json"]);
    assert_eq!(v["freed_bytes"], len(MOE));
    assert!(dir.join("mmproj-F16.gguf").exists());
    m.json(&["rm", "fx/moe-GGUF/second.gguf", "--yes", "--json"]);
    assert!(!m.at(".lmstudio/models/fx").exists());
    assert!(m.at(".lmstudio/models").exists());

    // One of two hard links: the bytes stay, and the output says why.
    let v = m.json(&["rm", "deepseek.gguf", "--path", "models", "--yes", "--json"]);
    assert_eq!(v["freed_bytes"], 0);
    assert_eq!(v["kept"][0]["used_by"], serde_json::json!(["same.gguf"]));
    // A symlink elsewhere to the file: it would lead nowhere.
    symlink(m.at("models/same.gguf"), m.at("models/zz-link.gguf")).unwrap();
    let (code, _, err) = m.run(&["rm", "same.gguf", "--path", "models", "--yes"]);
    assert_eq!(code, Some(3));
    assert!(err.contains("zz-link.gguf"), "{err}");
    std::fs::remove_file(m.at("models/zz-link.gguf")).unwrap();
    m.json(&["rm", "same.gguf", "--path", "models", "--yes", "--json"]);
    assert_eq!(std::fs::read(m.at("models/notes.txt")).unwrap(), b"mine");

    // A model directory: the files of the user in it stay.
    let hf = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/hf/Qwen3-8B-AWQ");
    for f in std::fs::read_dir(hf).unwrap().map(|f| f.unwrap().path()) {
        let to = m.at("models/awq").join(f.file_name().unwrap());
        write(&to, &std::fs::read(&f).unwrap());
    }
    write(&m.at("models/awq/results.csv"), b"mine");
    m.json(&["rm", "awq", "--path", "models", "--yes", "--json"]);
    let left: Vec<_> = std::fs::read_dir(m.at("models/awq")).unwrap().collect();
    assert_eq!(left.len(), 1);
    assert!(
        scanned(&m)
            .iter()
            .all(|n| n.starts_with("gemma") || n == QWEN_NAME)
    );
}

#[test]
fn rm_refuses_a_locked_model_and_a_loaded_one() {
    let m = Machine::new();
    m.lock(&[("vision", "ollama://gemma:b")]);
    let (code, _, err) = m.run(&["rm", "gemma:b", "--yes"]);
    assert_eq!(code, Some(3));
    assert!(err.contains("in models.lock as `vision`"), "{err}");
    // One of two is locked: neither goes.
    assert_eq!(m.run(&["rm", "gemma:a", "gemma:b", "--yes"]).0, Some(3));
    assert!(m.tag("a").exists() && m.tag("b").exists());

    // A server that has it loaded. `--force` does not help.
    let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = server.local_addr().unwrap().to_string();
    std::thread::spawn(move || {
        use std::io::{Read, Write};
        for mut s in server.incoming().flatten() {
            let _ = s.read(&mut [0; 4096]);
            let body = r#"[{"name":"vision","state":"ready"},{"name":"x","state":"stopped"}]"#;
            let _ = write!(
                s,
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
        }
    });
    let path = m.at("models.lock");
    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::write(&path, text.replace("127.0.0.1:1", &address)).unwrap();
    let (code, _, err) = m.run(&["rm", "gemma:b", "--force", "--yes"]);
    assert_eq!(code, Some(3));
    assert!(
        err.contains("loaded in the running server as `vision`"),
        "{err}"
    );
    assert!(m.tag("b").exists());

    // Not loaded, and forced.
    m.lock(&[("vision", "ollama://gemma:b")]);
    let (code, out, err) = m.run(&["rm", "gemma:b", "--force", "--yes"]);
    assert_eq!(code, Some(0), "{out}{err}");
    assert!(err.contains("models.lock still has vision"), "{err}");
    assert!(!m.tag("b").exists());
}

#[test]
fn rm_unused_removes_what_history_unused_lists() {
    let m = Machine::new();
    m.lock(&[
        ("gemma", "ollama://gemma:b"),
        ("qwen", &format!("hf://{QWEN_NAME}")),
    ]);
    m.used("gemma", 3);
    m.used("qwen", 60);
    let list = m.json(&["history", "--unused", "30", "--path", "models", "--json"]);
    let listed = list["models"].as_array().unwrap();
    let dry = m.json(&[
        "rm",
        "--unused",
        "30",
        "--path",
        "models",
        "--force",
        "--dry-run",
        "--json",
    ]);
    let names = |v: &Value| -> Vec<String> {
        let all = v["models"].as_array().unwrap();
        all.iter()
            .map(|m| m["name"].as_str().unwrap().into())
            .collect()
    };
    assert_eq!(names(&dry), names(&list), "the same query");
    assert_eq!(listed.len(), 5);

    // Without --force the locked model stays, and the exit code says that something did.
    let (code, out, err) = m.run(&["rm", "--unused", "30", "--path", "models", "--yes"]);
    assert_eq!(code, Some(1), "{out}{err}");
    assert!(
        err.contains("skipped:") && err.contains("as `qwen`"),
        "{err}"
    );
    assert!(
        err.contains("only requests through `loadmaster up` are seen"),
        "{err}"
    );
    let mut left = scanned(&m);
    left.sort();
    assert_eq!(left, [QWEN_NAME, "gemma:b"]);
    m.json(&[
        "rm", "--unused", "30", "--path", "models", "--yes", "--force", "--json",
    ]);
    assert_eq!(scanned(&m), ["gemma:b"]);
    let (code, out, _) = m.run(&["rm", "--unused", "30", "--path", "models", "--yes"]);
    assert_eq!((code, out.trim()), (Some(0), "nothing to remove"));
}
