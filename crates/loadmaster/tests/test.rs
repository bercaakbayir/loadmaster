#![cfg(unix)]
//! `loadmaster test` end to end against the fake runtime: no model is ever loaded and no
//! GPU is needed.

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

use loadmaster_hw::FakeHw;
use loadmaster_model::gguf::GgmlType;
use loadmaster_model::gguf::Value as Kv;
use loadmaster_model::gguf::writer::GgufWriter;
use serde_json::Value;

const BIN: &str = env!("CARGO_BIN_EXE_loadmaster");
const QWEN3_8B: &str = "fixtures/gguf/qwen3-8b/Qwen3-8B-Q4_K_M.gguf";

fn workspace() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// One test's home: a hardware file, a `llama-server` stand-in, and the pids it started.
struct Bench {
    home: tempfile::TempDir,
    hw: PathBuf,
}

impl Bench {
    fn new() -> Self {
        let home = tempfile::tempdir().unwrap();
        // The memory bandwidth of the card is what `plan` estimates speed from.
        let mut card = FakeHw::rtx_4090();
        card.0.gpus[0].bandwidth_bytes_s = Some(1_008_000_000_000);
        let hw = home.path().join("hw.json");
        std::fs::write(&hw, serde_json::to_string(&card.0).unwrap()).unwrap();
        Bench { home, hw }
    }

    /// The fake runtime with `extra` options. It notes its pid: `exec` keeps it.
    fn runtime(&self, extra: &str) -> PathBuf {
        let p = self.home.path().join("llama-server.sh");
        std::fs::write(
            &p,
            format!(
                "#!/bin/sh\necho $$ >> {}\nexec {BIN} __fake-runtime {extra} \"$@\"\n",
                self.pid_file().display()
            ),
        )
        .unwrap();
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
        p
    }

    /// A runtime that loads as planned and generates at the speed of the estimate.
    fn good(&self, extra: &str) -> PathBuf {
        let log = workspace().join("fixtures/llama-log/cuda-fits.log");
        self.runtime(&format!(
            "--log-fixture {} --speed 1830,120 {extra}",
            log.display()
        ))
    }

    fn pid_file(&self) -> PathBuf {
        self.home.path().join("pids")
    }

    /// Every runtime that was started, and that none of them is there any more.
    fn started_and_gone(&self) -> usize {
        let pids = std::fs::read_to_string(self.pid_file()).unwrap_or_default();
        for pid in pids.lines() {
            let pid = rustix::process::Pid::from_raw(pid.parse().unwrap()).unwrap();
            assert!(
                rustix::process::test_kill_process(pid).is_err(),
                "runtime {pid:?} is still running"
            );
        }
        pids.lines().count()
    }

    fn command(&self, model: &str, rt: &Path, extra: &[&str]) -> Command {
        let mut c = Command::new(BIN);
        c.args(["test", model, "--runtime-bin"])
            .arg(rt)
            .arg("--hw-file")
            .arg(&self.hw)
            .args(extra)
            .current_dir(workspace())
            .env("HOME", self.home.path())
            .env("LOADMASTER_HOME", self.home.path().join("state"))
            .env_remove("LOADMASTER_STATE_DB")
            .env_remove("HF_HOME")
            .env_remove("HF_HUB_CACHE")
            .env_remove("OLLAMA_MODELS")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        c
    }

    fn run(&self, rt: &Path, extra: &[&str]) -> Output {
        self.command(QWEN3_8B, rt, extra).output().unwrap()
    }

    fn db_path(&self) -> PathBuf {
        self.home.path().join("state/state.db")
    }
}

fn text(o: &Output) -> (String, String) {
    (
        String::from_utf8_lossy(&o.stdout).into_owned(),
        String::from_utf8_lossy(&o.stderr).into_owned(),
    )
}

fn json(o: &Output) -> Value {
    let (stdout, stderr) = text(o);
    serde_json::from_str(&stdout).unwrap_or_else(|e| panic!("{e}: {stdout}{stderr}"))
}

fn verdicts(v: &Value) -> Vec<(&str, &str)> {
    v["parts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| (p["part"].as_str().unwrap(), p["verdict"].as_str().unwrap()))
        .collect()
}

#[test]
fn one_start_tests_every_part_and_last_shows_it_again() {
    let b = Bench::new();
    let rt = b.good("");
    let o = b.run(&rt, &["--ctx", "32768"]);
    let (stdout, stderr) = text(&o);
    assert_eq!(o.status.code(), Some(0), "{stdout}{stderr}");
    for want in [
        "load    pass",
        "ready in",
        "9.1 GiB on the GPU, plan",
        "speed   pass",
        "120 tok/s (plan",
        "first token",
        "tools   pass     7 of 7 checks",
        "output  pass     3 of 3 checks",
        "verdict: pass (every part passed)",
        "stored in",
    ] {
        assert!(stdout.contains(want), "no `{want}` in:\n{stdout}");
    }
    assert_eq!(b.started_and_gone(), 1);

    // `--last`: the same sheet, with its date, and no second start.
    let last = b.run(&rt, &["--last"]);
    let (again, stderr) = text(&last);
    assert_eq!(last.status.code(), Some(0), "{again}{stderr}");
    assert!(stdout.starts_with(&again), "{stdout}\n{again}");
    assert!(again.lines().next().unwrap().ends_with(" UTC"), "{again}");
    let v = json(&b.run(&rt, &["--last", "--json"]));
    assert_eq!(v["test"], 1);
    assert_eq!(v["ctx"], 32768);
    let real = v["parts"][0]["numbers"]["real_gpu_bytes"].as_u64().unwrap();
    assert_eq!(real >> 20, 9368);
    assert_eq!(b.started_and_gone(), 1);

    // The speed is where the bench results are read, under the same model file.
    let db = loadmaster_state::Db::open(&b.db_path()).unwrap();
    let path = v["model"]["path"].as_str().unwrap();
    assert!(Path::new(path).is_absolute(), "{path}");
    let run = loadmaster_state::bench::latest(&db, path)
        .unwrap()
        .expect("a bench run");
    assert_eq!(run.at, v["at"].as_i64().unwrap());
    let rows: Vec<_> = run
        .rows
        .iter()
        .map(|r| (r.ctx, r.prompt.as_str(), r.gen_tok_s))
        .collect();
    assert_eq!(
        rows,
        [(32768, "short", Some(120.0)), (32768, "long", Some(120.0))]
    );
}

#[test]
fn only_runs_a_subset_and_json_has_every_part() {
    let b = Bench::new();
    let o = b.run(&b.good(""), &["--only", "speed,tools", "--json"]);
    let v = json(&o);
    assert_eq!(o.status.code(), Some(0), "{v:#}");
    assert_eq!(
        verdicts(&v),
        [
            ("load", "not_run"),
            ("speed", "pass"),
            ("tools", "pass"),
            ("output", "not_run")
        ]
    );
    assert_eq!(b.started_and_gone(), 1);
}

#[test]
fn a_weak_part_is_partial_and_exits_1() {
    let b = Bench::new();
    // Slower than the estimate, and a non-core schema fixture fails.
    let log = workspace().join("fixtures/llama-log/cuda-fits.log");
    let rt = b.runtime(&format!(
        "--log-fixture {} --speed 1830,4 --misbehave enum_ignored",
        log.display()
    ));
    let o = b.run(&rt, &["--ctx", "32768", "--json"]);
    let v = json(&o);
    assert_eq!(o.status.code(), Some(1), "{v:#}");
    assert_eq!(
        verdicts(&v),
        [
            ("load", "pass"),
            ("speed", "partial"),
            ("tools", "pass"),
            ("output", "partial")
        ]
    );
    let why = v["parts"][3]["reason"].as_str().unwrap();
    assert!(why.starts_with("schema.enum_pattern: "), "{why}");
}

#[test]
fn a_failed_part_exits_2_and_the_other_parts_still_run() {
    let b = Bench::new();
    let o = b.run(
        &b.good("--misbehave no_call"),
        &["--ctx", "32768", "--json"],
    );
    let v = json(&o);
    assert_eq!(o.status.code(), Some(2), "{v:#}");
    assert_eq!(
        verdicts(&v),
        [
            ("load", "pass"),
            ("speed", "pass"),
            ("tools", "fail"),
            ("output", "pass")
        ]
    );
    assert_eq!(b.started_and_gone(), 1);
    // `--last` gives the same exit code.
    let last = b.run(&b.good(""), &["--last"]);
    assert_eq!(last.status.code(), Some(2));
}

#[test]
fn a_model_that_does_not_load_fails_with_the_reason() {
    let b = Bench::new();
    let log = workspace().join("fixtures/llama-log/cuda-oom.log");
    let rt = b.runtime(&format!("--log-fixture {} --oom-after 0.1", log.display()));
    // Also when the load part was not asked for: it is why nothing else ran.
    let o = b.run(&rt, &["--only", "tools", "--json"]);
    let v = json(&o);
    assert_eq!(o.status.code(), Some(2), "{v:#}");
    assert_eq!(verdicts(&v)[0], ("load", "fail"));
    assert_eq!(verdicts(&v)[2], ("tools", "not_run"));
    let why = v["parts"][0]["reason"].as_str().unwrap();
    assert!(why.contains("did not load (oom"), "{why}");
    assert_eq!(b.started_and_gone(), 1);
}

#[test]
fn a_test_that_cannot_run_exits_3_and_stores_nothing() {
    let b = Bench::new();
    let fails_with = |o: Output, want: &str| {
        let (stdout, stderr) = text(&o);
        assert_eq!(o.status.code(), Some(3), "{stdout}{stderr}");
        assert!(stderr.contains(want), "no `{want}` in:\n{stderr}");
    };
    let rt = b.good("");
    fails_with(b.run(Path::new("/no/such/llama-server"), &[]), "starting");
    fails_with(
        b.run(&rt, &["--last"]),
        "is not tested yet; run `loadmaster test",
    );
    let none = b.command("no-such-model", &rt, &[]).output().unwrap();
    fails_with(none, "no-such-model");
    assert_eq!(b.started_and_gone(), 0);
    assert!(!b.db_path().exists());
}

/// Send `signal` to a running test once `ready` holds, and give its output.
fn interrupt(b: &Bench, extra: &str, ready: impl Fn(&Bench) -> bool) -> Output {
    let child = b
        .command(QWEN3_8B, &b.good(extra), &["--ctx", "32768"])
        .spawn()
        .unwrap();
    let start = Instant::now();
    while !ready(b) {
        assert!(start.elapsed() < Duration::from_secs(20), "never ready");
        std::thread::sleep(Duration::from_millis(20));
    }
    let pid = rustix::process::Pid::from_child(&child);
    rustix::process::kill_process(pid, rustix::process::Signal::INT).unwrap();
    child.wait_with_output().unwrap()
}

#[test]
fn ctrl_c_stops_the_model_while_it_loads_and_while_it_answers() {
    let started = |b: &Bench| b.pid_file().exists();
    // The runtime's log is empty until it is loaded.
    let loaded = |b: &Bench| {
        std::fs::read_dir(b.home.path().join("state/test"))
            .into_iter()
            .flatten()
            .any(|e| {
                std::fs::read_to_string(e.unwrap().path())
                    .is_ok_and(|log| log.contains("listening on"))
            })
    };
    check_interrupt("--load-delay 60", started);
    check_interrupt("--reply-delay 60", loaded);
}

fn check_interrupt(extra: &str, ready: impl Fn(&Bench) -> bool) {
    let b = Bench::new();
    let o = interrupt(&b, extra, ready);
    let (stdout, stderr) = text(&o);
    assert_eq!(o.status.code(), Some(3), "{extra}: {stdout}{stderr}");
    assert!(stderr.contains("cancelled"), "{extra}: {stderr}");
    assert_eq!(b.started_and_gone(), 1, "{extra}");
    assert!(!b.db_path().exists(), "{extra}");
}

/// A small BERT-style embedding model on disk: a real header and empty weights.
fn embedding_model(dir: &Path) -> PathBuf {
    let (e, ff, vocab) = (384u64, 1536u64, 30522u64);
    let mut w = GgufWriter::new();
    w.kv("general.architecture", Kv::String("bert".into()));
    w.kv("general.name", Kv::String("Tiny Embed".into()));
    for (k, v) in [
        ("block_count", 2),
        ("embedding_length", e as u32),
        ("feed_forward_length", ff as u32),
        ("context_length", 512),
        ("attention.head_count", 12),
    ] {
        w.kv(&format!("bert.{k}"), Kv::U32(v));
    }
    w.kv("bert.pooling_type", Kv::I32(2));
    w.tensor("token_embd.weight", &[e, vocab], GgmlType::F16);
    for il in 0..2 {
        for t in ["attn_q", "attn_k", "attn_v", "attn_output"] {
            w.tensor(&format!("blk.{il}.{t}.weight"), &[e, e], GgmlType::F16);
        }
        w.tensor(&format!("blk.{il}.ffn_up.weight"), &[e, ff], GgmlType::F16);
        w.tensor(
            &format!("blk.{il}.ffn_down.weight"),
            &[ff, e],
            GgmlType::F16,
        );
    }
    let path = dir.join("tiny-embed-f16.gguf");
    std::fs::write(&path, w.finish_header_only()).unwrap();
    // Sparse: as long as its tensors say.
    let file = std::fs::File::options().write(true).open(&path).unwrap();
    file.set_len(64 << 20).unwrap();
    path
}

#[test]
fn an_embedding_model_has_a_load_and_an_embedding_speed_part() {
    let b = Bench::new();
    let model = embedding_model(b.home.path());
    let model = model.to_str().unwrap();
    let rt = b.good("");
    let o = b.command(model, &rt, &["--json"]).output().unwrap();
    let v = json(&o);
    // The log fixture is of a bigger model, so the memory is over the plan here.
    assert_eq!(o.status.code(), Some(1), "{v:#}");
    assert_eq!(
        verdicts(&v),
        [
            ("load", "partial"),
            ("speed", "pass"),
            ("tools", "not_run"),
            ("output", "not_run")
        ]
    );
    assert!(v["parts"][1]["numbers"]["texts_s"].as_f64().unwrap() > 0.0);
    let o = b
        .command(model, &rt, &["--only", "tools"])
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(3));
    assert!(text(&o).1.contains("embedding model"), "{}", text(&o).1);
    assert_eq!(b.started_and_gone(), 1);
}
