//! `loadmaster compare` over fixture models, with measured numbers written to the state
//! database and references served by a fake Hub. Nothing is started and no GPU is needed.

mod support;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use loadmaster_hw::FakeHw;
use loadmaster_state::{Db, bench, history, tests};
use serde_json::Value;
use support::hub::{Hub, Repo, fixture};

const QWEN: &str = "fixtures/gguf/qwen3-8b/Qwen3-8B-Q4_K_M.gguf";
const LLAMA: &str = "fixtures/gguf/llama-3.1-8b/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf";
const QWEN_MOE: &str = "fixtures/gguf/qwen3-30b-a3b/Qwen3-30B-A3B-Q4_K_M.gguf";
const REMOTE: &str = "hf://fx/gemma-GGUF/gemma-3-12b-it-Q4_K_M.gguf";

fn workspace() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

struct World {
    home: tempfile::TempDir,
    hub_url: String,
}

impl World {
    fn new() -> Self {
        let home = tempfile::tempdir().unwrap();
        let mut card = FakeHw::rtx_4090();
        card.0.gpus[0].bandwidth_bytes_s = Some(1_008_000_000_000);
        let hw = serde_json::to_string(&card.0).unwrap();
        std::fs::write(home.path().join("hw.json"), hw).unwrap();
        let repo = Repo {
            files: vec![(
                "gemma-3-12b-it-Q4_K_M.gguf".into(),
                fixture("gemma-3-12b/gemma-3-12b-it-Q4_K_M.gguf"),
            )],
            ..Repo::default()
        };
        let mut hub = Hub::default();
        hub.repos.insert("fx/gemma-GGUF".into(), repo);
        let (hub_url, _) = support::hub::serve(hub);
        World { home, hub_url }
    }

    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_loadmaster"))
            .arg("compare")
            .args(args)
            .arg("--hw-file")
            .arg(self.home.path().join("hw.json"))
            .arg("--lock")
            .arg(self.home.path().join("models.lock"))
            .current_dir(workspace())
            .env("HOME", self.home.path())
            .env("LOADMASTER_HOME", self.home.path().join("state"))
            .env("HF_ENDPOINT", &self.hub_url)
            .env_remove("LOADMASTER_STATE_DB")
            .env_remove("HF_HOME")
            .env_remove("HF_HUB_CACHE")
            .env_remove("OLLAMA_MODELS")
            .output()
            .unwrap()
    }

    fn text(&self, args: &[&str]) -> String {
        let o = self.run(args);
        let err = String::from_utf8_lossy(&o.stderr);
        assert_eq!(o.status.code(), Some(0), "{err}");
        String::from_utf8(o.stdout).unwrap()
    }

    fn json(&self, args: &[&str]) -> Value {
        serde_json::from_str(&self.text(&[args, &["--json"]].concat())).unwrap()
    }

    fn db(&self) -> Db {
        Db::open(&self.home.path().join("state/state.db")).unwrap()
    }

    /// Store what `loadmaster test` stores for `model` on `gpu`.
    fn tested(&self, model: &str, gpu: &str, tok_s: f64, tools: (&str, f64)) {
        // As the command sees it: absolute, from the workspace root.
        let path = workspace().canonicalize().unwrap().join(model);
        let path = path.display().to_string();
        let part = |name: &str, verdict: &str, numbers: &[(&str, f64)]| tests::Part {
            part: name.into(),
            verdict: verdict.into(),
            reason: None,
            numbers: numbers.iter().map(|(k, v)| ((*k).into(), *v)).collect(),
            checks: Vec::new(),
        };
        let mut db = self.db();
        tests::insert(
            &mut db,
            &tests::Record {
                at: 100,
                model: "m".into(),
                quant: "Q4_K_M".into(),
                path: path.clone(),
                gpu: gpu.into(),
                runtime: "llama.cpp".into(),
                runtime_build: None,
                ctx: 32768,
                verdict: tools.0.into(),
                parts: vec![
                    part("load", "pass", &[("seconds", 2.5)]),
                    part("speed", "pass", &[("gen_tok_s", tok_s)]),
                    part("tools", tools.0, &[("passed", tools.1), ("checks", 7.0)]),
                    part("output", "pass", &[("passed", 3.0), ("checks", 3.0)]),
                ],
            },
        )
        .unwrap();
        let row = |prompt: &str, ttft_ms| bench::Row {
            ctx: 32768,
            prompt: prompt.into(),
            load_ms: 2500,
            planned_gpu_bytes: 1,
            estimate_x10: None,
            ttft_ms,
            prompt_tokens: None,
            gen_tokens: None,
            prompt_tok_s: None,
            gen_tok_s: Some(tok_s),
            source: "backend".into(),
        };
        bench::insert(
            &mut db,
            &bench::Run {
                at: 100,
                model: "m".into(),
                quant: "Q4_K_M".into(),
                path,
                gpu: gpu.into(),
                runtime: "llama.cpp".into(),
                runtime_build: None,
                prompt_set: 1,
                prompt_digest: "x".into(),
                repeat: 3,
                rows: vec![row("short", 35.0), row("long", 512.0)],
            },
        )
        .unwrap();
    }
}

fn row<'a>(v: &'a Value, name: &str) -> &'a Value {
    let rows = v["rows"].as_array().unwrap();
    &rows.iter().find(|r| r["row"] == name).unwrap()["values"]
}

fn axis(v: &Value, name: &str) -> Vec<Option<f64>> {
    let axes = v["axes"].as_array().unwrap();
    let a = axes.iter().find(|a| a["axis"] == name).unwrap();
    let values = a["values"].as_array().unwrap();
    values.iter().map(Value::as_f64).collect()
}

#[test]
fn two_models_side_by_side_with_the_better_value_marked() {
    let w = World::new();
    w.tested(QWEN, "RTX 4090", 118.0, ("partial", 6.0));
    let out = w.text(&[QWEN, LLAMA, "--ctx", "32768"]);
    insta::assert_snapshot!(out);
    // One model is not tested: its rows say so, and the output ends with the command.
    assert!(out.contains("not tested"), "{out}");
    let last = out.lines().last().unwrap();
    assert_eq!(last, format!("  lm test {LLAMA}"));
}

#[test]
fn json_has_rows_and_axes_where_more_is_better() {
    let w = World::new();
    w.tested(QWEN, "RTX 4090", 60.0, ("partial", 6.0));
    w.tested(LLAMA, "RTX 4090", 120.0, ("pass", 7.0));
    let v = w.json(&[QWEN, LLAMA, "--ctx", "32768"]);
    assert_eq!(v["compare"], 1);
    let memory = row(&v, "memory");
    let (qwen, llama) = (&memory[0], &memory[1]);
    assert_ne!(qwen["value"], llama["value"]);
    let lighter = usize::from(qwen["value"].as_f64() > llama["value"].as_f64());
    assert_eq!(memory[lighter]["best"], true);
    assert_eq!(memory[1 - lighter]["best"], false);
    let a = axis(&v, "memory");
    assert_eq!(a[lighter], Some(100.0));
    assert!(a[1 - lighter] < a[lighter], "{a:?}");
    assert_eq!(axis(&v, "speed"), [Some(50.0), Some(100.0)]);
    assert_eq!(axis(&v, "tools"), [Some(85.7), Some(100.0)]);
    for a in v["axes"].as_array().unwrap() {
        for x in a["values"].as_array().unwrap() {
            let x = x.as_f64().expect("every axis has a value here");
            assert!((0.0..=100.0).contains(&x), "{a}");
        }
    }
    assert_eq!(row(&v, "speed")[0]["source"], "measured");
    assert_eq!(v["commands"].as_array().unwrap().len(), 0);
}

#[test]
fn the_default_context_is_the_largest_that_every_model_takes() {
    let w = World::new();
    let picked = |m: &str| -> u64 {
        let v = w.json(&[m, m]);
        v["ctx"].as_u64().unwrap()
    };
    let (a, b) = (picked(QWEN), picked(LLAMA));
    assert_ne!(a, b, "the fixtures must differ for this test");
    assert_eq!(w.json(&[QWEN, LLAMA])["ctx"], a.min(b));
    assert_eq!(w.json(&[QWEN, LLAMA, "--ctx", "8192"])["ctx"], 8192);
    // A mixture of experts uses a part of its parameters for each token.
    let v = w.json(&[QWEN, QWEN_MOE]);
    let (all, active) = (row(&v, "params"), row(&v, "active_params"));
    assert_eq!(all[0]["value"], active[0]["value"]);
    let active = active[1]["value"].as_f64().unwrap() / 1e9;
    assert!((3.2..3.5).contains(&active), "{active}");
}

#[test]
fn a_reference_that_is_not_on_disk_has_facts_and_planned_numbers() {
    let w = World::new();
    let out = w.text(&[QWEN, REMOTE, "--ctx", "8192"]);
    assert!(
        out.ends_with(&format!("  lm pull {REMOTE}\n  lm test {REMOTE}\n")),
        "{out}"
    );
    let v = w.json(&[QWEN, REMOTE, "--ctx", "8192"]);
    assert_eq!(v["models"][1]["on_disk"], false);
    for name in ["params", "size", "memory"] {
        assert!(row(&v, name)[1]["value"].as_f64().unwrap() > 1e9, "{name}");
    }
    assert_eq!(row(&v, "fit")[1]["text"], "GPU");
    assert_eq!(row(&v, "speed")[1]["source"], "estimated");
    for name in ["first_token", "load_time", "tools", "output"] {
        assert_eq!(row(&v, name)[1]["text"], "not tested", "{name}");
        assert_eq!(row(&v, name)[1]["value"], Value::Null, "{name}");
        assert_eq!(axis(&v, name)[1], None, "{name}");
    }
}

#[test]
fn numbers_of_another_gpu_are_not_used() {
    let w = World::new();
    w.tested(QWEN, "RTX 3060", 40.0, ("pass", 7.0));
    let v = w.json(&[QWEN, LLAMA]);
    assert_eq!(row(&v, "speed")[0]["source"], "estimated");
    assert_eq!(row(&v, "tools")[0]["text"], "not tested");
}

#[test]
fn requests_are_those_of_the_names_in_the_lockfile() {
    let w = World::new();
    // A model in the Hugging Face cache: the lockfile names it `hf://...`.
    let snapshot = w
        .home
        .path()
        .join(".cache/huggingface/hub/models--fx--q/snapshots/c0ffee");
    std::fs::create_dir_all(&snapshot).unwrap();
    let file = snapshot.join("Qwen3-8B-Q4_K_M.gguf");
    std::fs::write(&file, fixture("qwen3-8b/Qwen3-8B-Q4_K_M.gguf")).unwrap();
    let lock = w.home.path().join("models.lock");
    let o = Command::new(env!("CARGO_BIN_EXE_loadmaster"))
        .args(["init", "--all", "--no-hash", "--ctx", "8192", "--lock"])
        .arg(&lock)
        .arg("--hw-file")
        .arg(w.home.path().join("hw.json"))
        .env("HOME", w.home.path())
        .env("LOADMASTER_HOME", w.home.path().join("state"))
        .env_remove("HF_HOME")
        .env_remove("HF_HUB_CACHE")
        .env_remove("OLLAMA_MODELS")
        .output()
        .unwrap();
    assert!(lock.exists(), "{}", String::from_utf8_lossy(&o.stderr));
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs() as i64;
    let name = loadmaster_lock::Lockfile::load(&lock).unwrap().models[0]
        .name
        .clone();
    let usage = |at, requests| history::Batch {
        at,
        usage: vec![history::Usage {
            model: name.clone(),
            requests,
            ..history::Usage::default()
        }],
        ..history::Batch::default()
    };
    let mut db = w.db();
    history::record(&mut db, &usage(now, 12)).unwrap();
    // Too long ago.
    history::record(&mut db, &usage(now - 40 * 24 * 3600, 500)).unwrap();
    let v = w.json(&["fx/q/Qwen3-8B-Q4_K_M.gguf", LLAMA]);
    assert_eq!(row(&v, "requests")[0]["value"], 12.0);
    assert_eq!(row(&v, "requests")[1]["text"], "-");
}

#[test]
fn a_comparison_takes_two_to_six_models() {
    let w = World::new();
    assert_ne!(w.run(&[QWEN]).status.code(), Some(0));
    assert_ne!(w.run(&[QWEN; 7]).status.code(), Some(0));
    assert_eq!(w.run(&[QWEN; 6]).status.code(), Some(0));
}
