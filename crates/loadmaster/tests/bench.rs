#![cfg(unix)]
//! `loadmaster bench` end to end against the fake runtime: no model is ever loaded and no
//! GPU is needed.

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use loadmaster_hw::FakeHw;

const BIN: &str = env!("CARGO_BIN_EXE_loadmaster");
const QWEN3_8B: &str = "fixtures/gguf/qwen3-8b/Qwen3-8B-Q4_K_M.gguf";

fn workspace() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// A `llama-server` stand-in: the fake runtime at a fixed speed.
fn runtime(dir: &Path, extra: &str) -> PathBuf {
    runtime_at(dir, "41.2", extra)
}

fn runtime_at(dir: &Path, gen_tok_s: &str, extra: &str) -> PathBuf {
    let p = dir.join("llama-server.sh");
    std::fs::write(
        &p,
        format!("#!/bin/sh\nexec {BIN} __fake-runtime --speed 1830,{gen_tok_s} {extra} \"$@\"\n"),
    )
    .unwrap();
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
    p
}

fn hw(dir: &Path, hw: FakeHw) -> PathBuf {
    let p = dir.join("hw.json");
    std::fs::write(&p, serde_json::to_string(&hw.0).unwrap()).unwrap();
    p
}

fn run(home: &Path, args: &[&str]) -> Output {
    Command::new(BIN)
        .args(args)
        .current_dir(workspace())
        .env("HOME", home)
        .env("LOADMASTER_HOME", home.join("state"))
        .env_remove("LOADMASTER_STATE_DB")
        .env_remove("HF_HOME")
        .env_remove("HF_HUB_CACHE")
        .env_remove("OLLAMA_MODELS")
        .stdin(Stdio::null())
        .output()
        .unwrap()
}

fn text(o: &Output) -> (String, String) {
    (
        String::from_utf8_lossy(&o.stdout).into_owned(),
        String::from_utf8_lossy(&o.stderr).into_owned(),
    )
}

#[test]
fn bench_measures_two_context_sizes_and_stores_them() {
    let home = tempfile::tempdir().unwrap();
    let rt = runtime(home.path(), "");
    // The memory bandwidth of the card is what `plan` estimates speed from.
    let mut card = FakeHw::rtx_4090();
    card.0.gpus[0].bandwidth_bytes_s = Some(1_008_000_000_000);
    let hw = hw(home.path(), card);
    let args = |extra: &[&str]| {
        let mut v = vec![
            "bench",
            QWEN3_8B,
            "--ctx",
            "4096,8192",
            "--repeat",
            "2",
            "--runtime-bin",
            rt.to_str().unwrap(),
            "--hw-file",
            hw.to_str().unwrap(),
        ];
        v.extend(extra);
        run(home.path(), &v)
    };

    // `--json`: the stable machine format, alone on stdout.
    let o = args(&["--json"]);
    let (stdout, stderr) = text(&o);
    assert_eq!(o.status.code(), Some(0), "{stdout}{stderr}");
    let v: serde_json::Value = serde_json::from_str(&stdout).expect("stdout is JSON");
    assert_eq!(v["bench"], 1);
    assert_eq!(v["runtime"], "llama.cpp");
    assert_eq!(v["model"]["quant"], "Q4_K_M");
    assert_eq!(v["prompt_set"]["version"], 1);
    assert_eq!(v["repeat"], 2);
    let contexts = v["contexts"].as_array().unwrap();
    assert_eq!(contexts.len(), 2);
    for (c, ctx) in contexts.iter().zip([4096, 8192]) {
        assert_eq!(c["ctx"], ctx);
        // The fake runtime can be ready in less than what the one decimal shows.
        assert!(c["load_seconds"].as_f64().unwrap() >= 0.0);
        // The `plan` estimate is next to the measured numbers.
        let est = c["plan"]["tok_s"].as_array().expect("an estimate");
        assert!(est[0].as_f64().unwrap() < est[1].as_f64().unwrap());
        assert!(c["plan"]["gpu_bytes"].as_u64().unwrap() > 0);
        let results = c["results"].as_array().unwrap();
        let ids: Vec<&str> = results
            .iter()
            .map(|r| r["prompt"].as_str().unwrap())
            .collect();
        assert_eq!(ids, ["short", "long"]);
        for r in results {
            assert_eq!(r["gen_tok_s"], 41.2);
            assert_eq!(r["prompt_tok_s"], 1830.0);
            assert_eq!(r["gen_tokens"], 128);
            assert_eq!(r["source"], "backend");
            assert_eq!(r["runs"], 2);
            assert!(r["ttft_ms"].as_f64().unwrap() > 0.0);
        }
    }

    // The table: the same numbers, with the estimate beside them.
    let o = args(&[]);
    let (stdout, stderr) = text(&o);
    assert_eq!(o.status.code(), Some(0), "{stdout}{stderr}");
    for want in [
        "first token",
        "prompt tok/s",
        "gen tok/s",
        "plan estimate",
        "load",
        "41.2",
        "1830",
        "stored in",
    ] {
        assert!(stdout.contains(want), "no `{want}` in:\n{stdout}");
    }
    // One row per context size and prompt.
    assert_eq!(
        stdout.lines().filter(|l| l.contains("41.2")).count(),
        4,
        "{stdout}"
    );

    // Both runs are in the state database, for other commands to read.
    let db_path = home.path().join("state/state.db");
    let db = loadmaster_state::Db::open(&db_path).unwrap();
    let runs = loadmaster_state::bench::runs(&db, 10).unwrap();
    assert_eq!(runs.len(), 2);
    let model_path = v["model"]["path"].as_str().unwrap();
    let latest = loadmaster_state::bench::latest(&db, model_path)
        .unwrap()
        .expect("a stored run");
    assert_eq!(latest.rows.len(), 4);
    assert_eq!(latest.prompt_set, 1);
    assert!(
        latest
            .rows
            .iter()
            .all(|r| r.gen_tok_s == Some(41.2) && r.estimate_x10.is_some() && r.load_ms > 0)
    );
    // The database holds no prompt text: the briefing of the `long` prompt is not in it.
    drop(db);
    for f in ["state.db", "state.db-wal"] {
        let bytes = std::fs::read(home.path().join("state").join(f)).unwrap_or_default();
        let text = String::from_utf8_lossy(&bytes);
        assert!(!text.contains("LOADING A CARGO AIRCRAFT"), "{f}");
        assert!(!text.contains("loadmaster decides"), "{f}");
    }
}

#[test]
fn bench_refuses_what_it_cannot_measure() {
    let home = tempfile::tempdir().unwrap();
    let rt = runtime(home.path(), "");
    let hw4090 = hw(home.path(), FakeHw::rtx_4090());
    let args = |extra: &[&str]| {
        let mut v = vec!["bench", QWEN3_8B, "--runtime-bin", rt.to_str().unwrap()];
        v.extend(extra);
        run(home.path(), &v)
    };
    let fails_with = |o: Output, want: &str| {
        let (stdout, stderr) = text(&o);
        assert_eq!(o.status.code(), Some(3), "{stdout}{stderr}");
        assert!(stderr.contains(want), "no `{want}` in:\n{stderr}");
    };
    fails_with(args(&["--pretend", "rtx 4090"]), "real hardware");
    fails_with(
        args(&["--hw-file", hw4090.to_str().unwrap(), "--ctx", "8192"]),
        "two or more",
    );
    // Nothing was measured, so nothing was stored.
    assert!(!home.path().join("state/state.db").exists());
}

#[test]
fn a_model_that_does_not_load_is_an_error_with_the_log() {
    let home = tempfile::tempdir().unwrap();
    let log = workspace().join("fixtures/llama-log/cuda-oom.log");
    let rt = runtime(
        home.path(),
        &format!("--log-fixture {} --oom-after 0.1", log.display()),
    );
    let hw = hw(home.path(), FakeHw::rtx_4090());
    let o = run(
        home.path(),
        &[
            "bench",
            QWEN3_8B,
            "--ctx",
            "4096,8192",
            "--runtime-bin",
            rt.to_str().unwrap(),
            "--hw-file",
            hw.to_str().unwrap(),
        ],
    );
    let (stdout, stderr) = text(&o);
    assert_eq!(o.status.code(), Some(3), "{stdout}{stderr}");
    assert!(stderr.contains("did not load (oom"), "{stderr}");
    assert!(stderr.contains("runtime log:"), "{stderr}");
    assert!(!home.path().join("state/state.db").exists());
}

/// After a bench run, the other commands show the measured speed for that file, and correct
/// the estimates of the others (ADR 0036).
#[test]
fn a_bench_result_is_the_speed_that_plan_and_scan_show() {
    let home = tempfile::tempdir().unwrap();
    let rt = runtime_at(home.path(), "150", "");
    let mut card = FakeHw::rtx_4090();
    card.0.gpus[0].bandwidth_bytes_s = Some(1_008_000_000_000);
    let hw = hw(home.path(), card);
    let hw = hw.to_str().unwrap();
    let ok = |args: &[&str]| {
        let o = run(home.path(), args);
        let (stdout, stderr) = text(&o);
        assert_eq!(o.status.code(), Some(0), "{stdout}{stderr}");
        stdout
    };
    let gemma = "fixtures/gguf/gemma-3-12b/gemma-3-12b-it-Q4_K_M.gguf";
    let plan = |model: &str, extra: &[&str]| {
        let args = ["plan", model, "--ctx", "8192", "--hw-file", hw];
        ok(&[&args[..], extra].concat())
    };
    let scan = |extra: &[&str]| {
        let args = ["scan", "--path", "fixtures/gguf/qwen3-8b", "--hw-file", hw];
        ok(&[&args[..], extra].concat())
    };
    let before = (
        plan(QWEN3_8B, &[]),
        plan(gemma, &[]),
        scan(&[]),
        scan(&["--json"]),
    );
    assert!(before.0.contains("(estimate)"), "{}", before.0);
    assert!(!before.2.contains("TOK/S") && !before.3.contains("tok_s"));
    assert!(!ok(&["gpu", "--hw-file", hw]).contains("corrected"));

    ok(&[
        "bench",
        QWEN3_8B,
        "--ctx",
        "4096,8192",
        "--repeat",
        "1",
        "--runtime-bin",
        rt.to_str().unwrap(),
        "--hw-file",
        hw,
    ]);

    let p = plan(QWEN3_8B, &[]);
    assert!(p.contains("150 tok/s (measured on this machine"), "{p}");
    let v: serde_json::Value = serde_json::from_str(&plan(QWEN3_8B, &["--json"])).unwrap();
    assert_eq!(v["plan"]["speed_source"], "measured");
    assert_eq!(v["plan"]["speed"]["measured"]["tok_s_x10"][0], 1500);

    let s = scan(&[]);
    assert!(
        s.contains("TOK/S") && s.contains("150*") && s.contains("* = tok/s measured"),
        "{s}"
    );
    let v: serde_json::Value = serde_json::from_str(&scan(&["--json"])).unwrap();
    assert!(
        v.to_string().contains("\"speed_source\":\"measured\""),
        "{v}"
    );

    // Another model: its estimate is corrected, and says so.
    let g = plan(gemma, &[]);
    assert!(
        g.contains("(estimate, corrected x1.") && g != before.1,
        "{g}"
    );
    assert_eq!(plan(gemma, &["--no-calibration"]), before.1);
    let gpu = ok(&["gpu", "--hw-file", hw]);
    assert!(gpu.contains("from 1 bench run of 1 model"), "{gpu}");
    assert!(!ok(&["gpu", "--no-calibration", "--hw-file", hw]).contains("corrected"));

    // Hardware that is not this machine has no measurements.
    let other = ok(&["plan", QWEN3_8B, "--ctx", "8192", "--pretend", "rtx 4090"]);
    assert!(other.contains("(estimate)"), "{other}");
}
