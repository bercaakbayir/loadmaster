#![cfg(unix)]
//! The 0.4.0 management layer in one run, against fake backends: `pull --list` and `pull`
//! from a fake Hub, `plan` for a set, `up` with that group, concurrent requests through the
//! queue, `status` with live tok/s and measured resources, `history`, `gc`, `outdated` and
//! `bench`.
//!
//! The 0.5.0 path in a second run: `suggest` with scores, `pull`, `test`, `up` with requests
//! of two projects, `history --by project`, `compare`, `disk`, and `rm` of the unused model.
//!
//! Nothing touches the network, a GPU or a real runtime.
//!
//! Each `--json` output has a snapshot of its shape: what is measured (times, speeds,
//! bytes of a live process) and what is the machine's (paths, ports) is replaced by a
//! placeholder; every other value is the real one.

mod support;

use std::collections::HashMap;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant};

use loadmaster_hw::FakeHw;
use serde_json::Value;
use support::hub::{Hub, Repo, fixture};

const BIN: &str = env!("CARGO_BIN_EXE_loadmaster");
const QWEN: &str = "Qwen3-8B-Q4_K_M.gguf";
const GEMMA: &str = "gemma-3-12b-it-Q4_K_M.gguf";

/// A `llama-server` at `path`: the fake runtime with `args`.
fn runtime(path: &Path, args: &str) {
    let script = format!("#!/bin/sh\nexec {BIN} __fake-runtime {args} \"$@\"\n");
    std::fs::write(path, script).unwrap();
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
}

struct World {
    home: tempfile::TempDir,
    hub_url: String,
    port: u16,
    path_env: String,
}

impl World {
    fn new() -> Self {
        let home = tempfile::tempdir().unwrap();
        let h = home.path();
        let qwen = fixture(&format!("qwen3-8b/{QWEN}"));
        // The fixtures are headers with no tensor data. A second quant carries the same
        // header and is planned from its size (1.7x).
        let mut q8 = qwen.clone();
        q8.resize(qwen.len() * 17 / 10, 0);
        let tags = |base: &str| vec!["gguf".to_owned(), format!("base_model:quantized:{base}")];
        let mut repos = HashMap::new();
        repos.insert(
            "fx/qwen3-8b-GGUF".to_owned(),
            Repo {
                files: vec![(QWEN.into(), qwen), ("Qwen3-8B-Q8_0.gguf".into(), q8)],
                tags: tags("fx/Qwen3-8B"),
                ..Repo::default()
            },
        );
        repos.insert(
            "fx/gemma-3-12b-GGUF".to_owned(),
            Repo {
                files: vec![(GEMMA.into(), fixture(&format!("gemma-3-12b/{GEMMA}")))],
                tags: tags("fx/gemma-3-12b"),
                ..Repo::default()
            },
        );
        let (hub_url, _hub) = support::hub::serve(Hub {
            repos,
            ..Hub::default()
        });
        // `llama-server` on PATH is the fake runtime: 2000 prompt and 50 generated tokens/s
        // in real time, one token per streamed chunk.
        let bin = h.join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        runtime(&bin.join("llama-server"), "--pace --speed 2000,50");
        let mut card = FakeHw::rtx_4090();
        // The memory bandwidth of the card is what `plan` estimates speed from.
        card.0.gpus[0].bandwidth_bytes_s = Some(1_008_000_000_000);
        std::fs::write(h.join("hw.json"), serde_json::to_string(&card.0).unwrap()).unwrap();
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        World {
            path_env: format!(
                "{}:{}",
                bin.display(),
                std::env::var("PATH").unwrap_or_default()
            ),
            home,
            hub_url,
            port,
        }
    }

    fn home(&self) -> &Path {
        self.home.path()
    }

    fn lock(&self) -> PathBuf {
        self.home().join("models.lock")
    }

    fn base(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut c = Command::new(BIN);
        c.args(args);
        // The commands that look at the hardware get the fake RTX 4090.
        let without = [
            "status", "down", "history", "outdated", "gc", "disk", "rm", "connect",
        ];
        if !without.contains(&args[0]) {
            c.args(["--hw-file", self.home().join("hw.json").to_str().unwrap()]);
        }
        c.current_dir(self.home())
            .env("PATH", &self.path_env)
            .env("HOME", self.home())
            .env("LOADMASTER_HOME", self.home().join("state"))
            .env("LOADMASTER_TEST_DISK_FREE", "1099511627776")
            .env("HF_ENDPOINT", &self.hub_url)
            .env("NO_COLOR", "1")
            .env_remove("LOADMASTER_STATE_DB")
            .env_remove("HF_HOME")
            .env_remove("HF_HUB_CACHE")
            .env_remove("HF_TOKEN")
            .env_remove("OLLAMA_MODELS")
            .stdin(Stdio::null());
        c
    }

    /// Run to the end; the exit code must be `code`.
    fn run(&self, code: i32, args: &[&str]) -> (String, String) {
        let o: Output = self.command(args).output().unwrap();
        let (out, err) = (
            String::from_utf8_lossy(&o.stdout).into_owned(),
            String::from_utf8_lossy(&o.stderr).into_owned(),
        );
        assert_eq!(o.status.code(), Some(code), "{args:?}\n{out}{err}");
        (out, err)
    }

    /// The `--json` output of a command that exits with 0.
    fn json(&self, args: &[&str]) -> Value {
        self.json_with(0, args)
    }

    fn json_with(&self, code: i32, args: &[&str]) -> Value {
        let (out, err) = self.run(code, &[args, &["--json"]].concat());
        serde_json::from_str(&out).unwrap_or_else(|e| panic!("{args:?}: {e}\n{out}{err}"))
    }

    /// `up` listens where the lockfile says: give it this test's free port.
    fn listen_on_free_port(&self) {
        let text = std::fs::read_to_string(self.lock()).unwrap();
        let listen = text
            .lines()
            .find(|l| l.starts_with("listen = "))
            .unwrap_or_else(|| panic!("no listen address in:\n{text}"));
        let with_port = format!("listen = \"127.0.0.1:{}\"", self.port);
        std::fs::write(self.lock(), text.replace(listen, &with_port)).unwrap();
    }

    /// Start `loadmaster up` with `args`. What it prints is in `up.log`.
    fn up(&self, args: &[&str]) -> Guard {
        let log = std::fs::File::create(self.home().join("up.log")).unwrap();
        let mut up = self.command(&[&["up"], args].concat());
        Guard(up.stdout(Stdio::null()).stderr(log).spawn().unwrap())
    }

    /// `v` for a snapshot: the value of each `measured` key becomes a placeholder, and this
    /// machine's paths, Hub and port are named.
    fn shape(&self, v: &Value, measured: &[&str]) -> String {
        fn walk(v: &mut Value, key: &str, measured: &[&str], fix: &dyn Fn(&str) -> String) {
            let hide = measured.contains(&key);
            match v {
                Value::Object(m) if !hide => {
                    for (k, v) in m.iter_mut() {
                        walk(v, k, measured, fix);
                    }
                }
                // An array has the key of its field.
                Value::Array(a) if !hide => a.iter_mut().for_each(|v| walk(v, key, measured, fix)),
                _ if hide => *v = "[measured]".into(),
                Value::String(s) => *s = fix(s),
                _ => {}
            }
        }
        // macOS: the temporary directory is reached through a symlink.
        let real = self.home().canonicalize().unwrap();
        let fix = |s: &str| {
            s.replace(real.to_str().unwrap(), "[HOME]")
                .replace(self.home().to_str().unwrap(), "[HOME]")
                .replace(&self.hub_url, "[HUB]")
                .replace(&format!("127.0.0.1:{}", self.port), "127.0.0.1:[PORT]")
        };
        let mut v = v.clone();
        walk(&mut v, "", measured, &fix);
        serde_json::to_string_pretty(&v).unwrap()
    }
}

/// Stops `loadmaster up` (SIGTERM, so it stops its runtimes) if the test panics.
struct Guard(Child);

impl Drop for Guard {
    fn drop(&mut self) {
        if self.0.try_wait().ok().flatten().is_none() {
            let _ = Command::new("kill").arg(self.0.id().to_string()).status();
            let _ = self.0.wait();
        }
    }
}

fn client() -> reqwest::blocking::Client {
    reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(60))
        .build()
        .unwrap()
}

/// Poll `get` until `ok` says yes, and give that value.
fn until(what: &str, get: impl Fn() -> Value, ok: impl Fn(&Value) -> bool) -> Value {
    let start = Instant::now();
    loop {
        let v = get();
        if ok(&v) {
            return v;
        }
        assert!(
            start.elapsed() < Duration::from_secs(30),
            "never: {what}\n{v}"
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

#[test]
fn pull_plan_up_serve_status_history_and_bench_work_together() {
    let w = World::new();
    let lock = w.lock();
    let lock = lock.to_str().unwrap();

    // 1. `pull --list`: the quants of a repo with their fit on this machine. No download.
    let list = w.json(&["pull", "hf://fx/qwen3-8b-GGUF", "--list"]);
    insta::assert_snapshot!("pull_list", w.shape(&list, &[]));
    assert_eq!(list["quants"].as_array().unwrap().len(), 2, "{list}");
    assert!(!w.home().join(".cache").exists());

    // 2. `pull`: two models into the Hub cache, where `scan` finds them.
    let pulled = w.json(&["pull", &format!("hf://fx/qwen3-8b-GGUF/{QWEN}")]);
    insta::assert_snapshot!("pull", w.shape(&pulled, &[]));
    w.run(0, &["pull", "hf://fx/gemma-3-12b-GGUF", "--yes"]);
    let scan = w.json(&["scan"]);

    // 3. `plan` for the set, by the names `scan` gives: one budget, written as a group.
    let qwen = format!("fx/qwen3-8b-GGUF/{QWEN}");
    let gemma = format!("fx/gemma-3-12b-GGUF/{GEMMA}");
    let scanned: Vec<&str> = scan["models"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["name"].as_str().unwrap())
        .collect();
    assert_eq!(scanned, [gemma.as_str(), qwen.as_str()], "{scan}");
    let plan_args = ["plan", &qwen, &gemma, "--ctx", "8192", "--lock", lock];
    let plan = w.json(&plan_args);
    insta::assert_snapshot!("plan_set", w.shape(&plan, &[]));
    assert_eq!(plan["result"], "fits", "{plan}");
    let (_, err) = w.run(0, &[&plan_args[..], &["--group", "desk"]].concat());
    assert!(err.contains("+ group desk"), "{err}");
    let text = std::fs::read_to_string(lock).unwrap();
    let names: Vec<String> = toml_names(&text);
    assert_eq!(names.len(), 2, "{text}");
    let (a, b) = (names[0].as_str(), names[1].as_str());
    w.listen_on_free_port();

    // 4. `up --group`: both models load and stay.
    let up = std::cell::RefCell::new(w.up(&["--group", "desk", "--lock", lock]));
    let http = client();
    let status = || -> Value {
        if let Ok(Some(code)) = up.borrow_mut().0.try_wait() {
            let log = std::fs::read_to_string(w.home().join("up.log")).unwrap_or_default();
            panic!("`up` stopped ({code}):\n{log}");
        }
        http.get(format!("{}/loadmaster/status", w.base()))
            .send()
            .ok()
            .and_then(|r| r.json().ok())
            .unwrap_or(Value::Null)
    };

    // 5. Twelve streamed requests at once, six per model, 100 tokens each at 50 tok/s. They
    //    are sent before the models are ready, so each one waits in the queue for its load.
    let streams: Vec<_> = (0..12)
        .map(|i| {
            let model = if i % 2 == 0 { a } else { b }.to_owned();
            let (http, url) = (http.clone(), format!("{}/v1/chat/completions", w.base()));
            std::thread::spawn(move || {
                let body = serde_json::json!({ "model": model, "stream": true, "max_tokens": 100,
                    "messages": [{ "role": "user", "content": "one two three four" }] });
                // `up` may still be starting: connect again until it listens.
                let start = Instant::now();
                loop {
                    match http.post(&url).json(&body).send() {
                        Ok(r) => return (r.status().as_u16(), r.text().unwrap()),
                        Err(e) if e.is_connect() && start.elapsed() < Duration::from_secs(30) => {
                            std::thread::sleep(Duration::from_millis(50));
                        }
                        Err(e) => panic!("{e}"),
                    }
                }
            })
        })
        .collect();

    // 6. `status` while they stream: live tok/s and measured resources for both models.
    let live = until("both models live and sampled", status, |v| {
        v.as_array().is_some_and(|models| {
            models.len() == 2
                && models.iter().all(|m| {
                    m["traffic"]["live"] == true
                        && m["traffic"]["tok_s"].as_f64().unwrap_or(0.0) > 25.0
                        && m["resources"]["sampled"] == true
                })
        })
    });
    for m in live.as_array().unwrap() {
        assert_eq!(m["state"], "ready", "{live}");
        assert_eq!(m["group"], "desk", "{live}");
        // One slot per model: one request streams, the others wait their turn.
        assert_eq!(m["traffic"]["requests"], 1, "{live}");
        assert_eq!(m["slots"], 1, "{live}");
        assert!(
            m["resources"]["memory_bytes"].as_u64().unwrap() > 0,
            "{live}"
        );
    }
    let json = w.json(&["status", "--lock", lock]);
    insta::assert_snapshot!("status", w.shape(&json, STATUS_MEASURED));
    // The split of memory, in every model the same. The last pool is the machine's memory; a
    // machine with an NVIDIA GPU has one more pool per GPU before it.
    let memory = &json[0]["memory"];
    assert_eq!(memory, &json[1]["memory"]);
    let machine = memory["pools"].as_array().unwrap().last().unwrap();
    insta::assert_snapshot!("status_memory_pool", w.shape(machine, POOL_MEASURED));
    for part in [&machine["total_bytes"], &machine["used_bytes"]] {
        assert!(part.as_u64().unwrap() > 0, "{machine}");
    }
    for m in machine["models"].as_array().unwrap() {
        assert!(m["bytes"].as_u64().unwrap() > 0, "{machine}");
    }
    let (text, _) = w.run(0, &["status", "--lock", lock]);
    for want in [
        "TRAFFIC",
        " live",
        "MEMORY",
        "RESOURCES",
        "QUEUE",
        "GROUP desk is active, 2 of 2 ready",
    ] {
        assert!(text.contains(want), "no `{want}` in:\n{text}");
    }

    // Every request finished whole: nothing was dropped or cut by the queue.
    for s in streams {
        let (code, body) = s.join().unwrap();
        assert_eq!(code, 200, "{body}");
        assert_eq!(body.matches("\"content\":\"tok \"").count(), 100);
        assert!(body.ends_with("data: [DONE]\n\n"));
    }
    let done = until("the traffic is counted", status, |v| {
        v.as_array()
            .is_some_and(|m| m.iter().all(|m| m["traffic"]["requests"] == 0))
    });
    for m in done.as_array().unwrap() {
        assert_eq!(m["traffic"]["requests_total"], 6, "{done}");
        assert_eq!(m["traffic"]["gen_tokens_total"], 600, "{done}");
        assert_eq!(m["traffic"]["last_tok_s"], 50.0, "{done}");
        // The queue served each one in turn: the last waited for the five before it.
        let q = &m["queue"];
        assert!(q["served"].as_u64().unwrap() >= 6, "{done}");
        assert!(q["wait_ms_max"].as_u64().unwrap() >= 5000, "{done}");
        assert_eq!((&q["waiting"], &q["timeouts"]), (&0.into(), &0.into()));
    }
    let metrics = http
        .get(format!("{}/metrics", w.base()))
        .send()
        .unwrap()
        .text()
        .unwrap();
    for name in [a, b] {
        for line in [
            format!("loadmaster_model_generated_tokens_total{{model=\"{name}\"}} 600"),
            format!("loadmaster_model_evictions_total{{model=\"{name}\"}} 0"),
        ] {
            assert!(
                metrics.lines().any(|l| l == line),
                "no `{line}` in:\n{metrics}"
            );
        }
        assert!(
            metrics.contains(&format!(
                "loadmaster_model_memory_bytes{{model=\"{name}\"}} "
            )),
            "{metrics}"
        );
    }

    // 7. `down`, then `history`: what `up` measured is in the state database.
    w.run(0, &["down", "--lock", lock]);
    assert!(up.borrow_mut().0.wait().unwrap().success());
    let history = w.json(&["history"]);
    insta::assert_snapshot!("history", w.shape(&history, HISTORY_MEASURED));
    assert_eq!(history["models"].as_array().unwrap().len(), 2, "{history}");
    assert_eq!(history["total"]["usage"]["requests"], 12, "{history}");
    assert_eq!(history["total"]["usage"]["gen_tokens"], 1200, "{history}");
    assert_eq!(history["total"]["usage"]["loads"], 2, "{history}");
    let one = w.json(&["history", a, "--samples"]);
    assert_eq!(one["models"][0]["fingerprint"]["tok_s"], 50.0, "{one}");

    // 8. `outdated` and `gc` read the same lockfile and stores.
    let outdated = w.json(&["outdated", "--lock", lock]);
    insta::assert_snapshot!("outdated", w.shape(&outdated, &[]));
    let copy = w.home().join("models").join(QWEN);
    std::fs::create_dir_all(copy.parent().unwrap()).unwrap();
    std::fs::write(&copy, fixture(&format!("qwen3-8b/{QWEN}"))).unwrap();
    let gc = w.json(&["gc", "--path", copy.parent().unwrap().to_str().unwrap()]);
    insta::assert_snapshot!("gc", w.shape(&gc, &[]));

    // 9. `bench`: the measured speed of a pulled model next to the `plan` estimate, stored
    //    in the same database as the history.
    let bench = w.json(&["bench", &qwen, "--ctx", "4096,8192", "--repeat", "1"]);
    insta::assert_snapshot!("bench", w.shape(&bench, BENCH_MEASURED));
    for c in bench["contexts"].as_array().unwrap() {
        for r in c["results"].as_array().unwrap() {
            assert_eq!(r["gen_tok_s"], 50.0, "{bench}");
            assert_eq!(r["prompt_tok_s"], 2000.0, "{bench}");
        }
    }
    let db = loadmaster_state::Db::open(&w.home().join("state/state.db")).unwrap();
    assert_eq!(loadmaster_state::bench::runs(&db, 10).unwrap().len(), 1);
    // The history is still there after the bench wrote to the database.
    assert_eq!(w.json(&["history"])["total"]["usage"]["requests"], 12);
}

/// The path of 0.5.0: find a model by its score, get it, test it, serve it to two projects,
/// see who used it, compare it, and remove the one that nobody used.
#[test]
fn find_get_test_serve_watch_and_clean_work_together() {
    let w = World::new();
    let lock = w.lock();
    let lock = lock.to_str().unwrap();
    let qwen = format!("fx/qwen3-8b-GGUF/{QWEN}");
    let gemma = format!("fx/gemma-3-12b-GGUF/{GEMMA}");

    // 1. Find: each row has a score from 0 to 100 with its four parts, the best one first.
    let found = w.json(&["suggest", "--any-publisher", "--ctx", "32768"]);
    let rows = found["results"].as_array().unwrap();
    let scores: Vec<u64> = rows.iter().map(|r| r["score"].as_u64().unwrap()).collect();
    assert_eq!(rows.len(), 2, "{found}");
    assert!(scores[0] >= scores[1] && scores[0] <= 100, "{found}");
    for r in rows {
        for part in ["fit", "speed", "context", "capability"] {
            assert!(r["score_parts"][part].as_u64().unwrap() <= 100, "{found}");
        }
        assert_eq!(r["fits_disk"], true, "{found}");
    }

    // 2. Get: two models into the Hub cache.
    for m in [&qwen, &gemma] {
        w.json(&["pull", &format!("hf://{m}")]);
    }

    // 3. Test one: it loads as planned, at the speed of the estimate, and calls tools. This
    //    runtime does not take the time that it reports.
    let quick = w.home().join("quick-server");
    let log = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/llama-log/cuda-fits.log");
    runtime(
        &quick,
        &format!("--speed 2000,120 --log-fixture {}", log.display()),
    );
    let quick = quick.to_str().unwrap();
    let tested = w.json(&["test", &qwen, "--ctx", "32768", "--runtime-bin", quick]);
    assert_eq!(tested["verdict"], "pass", "{tested}");
    let parts: Vec<&str> = tested["parts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["part"].as_str().unwrap())
        .collect();
    assert_eq!(parts, ["load", "speed", "tools", "output"], "{tested}");

    // 4. Serve it. `connect` gives a project its key; the other one sends the header.
    let listen = format!("127.0.0.1:{}", w.port);
    w.run(
        0,
        &[
            "init", &qwen, "--ctx", "32768", "--listen", &listen, "--lock", lock,
        ],
    );
    let name = toml_names(&std::fs::read_to_string(lock).unwrap()).remove(0);
    let connect = w.json(&["connect", "--project", "shop", "--lock", lock]);
    assert_eq!(connect["base_url"], format!("{}/v1", w.base()));
    let key = connect["api_key"].as_str().unwrap();
    let mut up = w.up(&["--lock", lock]);
    let http = client();
    until(
        "`up` listens",
        || {
            let up = http.get(format!("{}/health", w.base())).send().is_ok();
            Value::Bool(up)
        },
        |v| *v == true,
    );
    let ask = |label: (&str, &str)| {
        let r = http
            .post(format!("{}/v1/chat/completions", w.base()))
            .header(label.0, label.1)
            .json(&serde_json::json!({ "model": name, "max_tokens": 5,
                "messages": [{ "role": "user", "content": "one two three four" }] }))
            .send()
            .unwrap();
        assert_eq!(r.status().as_u16(), 200);
    };
    for _ in 0..2 {
        ask(("Authorization", &format!("Bearer {key}")));
    }
    ask(("X-Loadmaster-Project", "notes"));
    let (text, _) = w.run(0, &["status", "--lock", lock]);
    let projects = text.split("\nPROJECT ").nth(1).expect(&text);
    assert!(projects.contains("\nnotes ") && projects.contains("\nshop "));
    // A loaded model stays, also with --force.
    let (_, err) = w.run(3, &["rm", &qwen, "--yes", "--force", "--lock", lock]);
    assert!(err.contains("is loaded in the running server"), "{err}");
    w.run(0, &["down", "--lock", lock]);
    assert!(up.0.wait().unwrap().success());

    // 5. Watch: which project used which model, and how the two models compare.
    let history = w.json(&["history", "--by", "project"]);
    let used: Vec<(&str, &str, u64)> = history["projects"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| {
            let models = p["models"].as_array().unwrap();
            assert_eq!(models.len(), 1, "{history}");
            (
                p["project"].as_str().unwrap(),
                models[0]["name"].as_str().unwrap(),
                models[0]["requests"].as_u64().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        used,
        [("notes", name.as_str(), 1), ("shop", name.as_str(), 2)]
    );
    let compare = w.json(&["compare", &qwen, &gemma, "--lock", lock]);
    let row = |id: &str| {
        let mut rows = compare["rows"].as_array().unwrap().iter();
        rows.find(|r| r["row"] == id).unwrap()["values"].clone()
    };
    // The test and the requests of above are in it. The other model has no number, not a 0.
    assert_eq!(row("speed")[0]["source"], "measured", "{compare}");
    assert_eq!(row("speed")[1]["source"], "estimated", "{compare}");
    assert_eq!(row("tools")[0]["text"], "pass 7/7", "{compare}");
    assert_eq!(row("tools")[1]["source"], "not_tested", "{compare}");
    assert!(row("tools")[1]["value"].is_null(), "{compare}");
    assert_eq!(row("requests")[0]["value"], 3.0, "{compare}");

    // 6. Clean: `disk` counts both, and `rm` removes only the one without a request.
    let on_disk = || {
        let disk = w.json(&["disk", "--lock", lock]);
        let models = disk["models"].as_array().unwrap().iter();
        let mut names: Vec<String> = models
            .map(|m| m["name"].as_str().unwrap().to_owned())
            .collect();
        names.sort();
        (names, disk["total_bytes"].as_u64().unwrap())
    };
    let (names, before) = on_disk();
    assert_eq!(names, [gemma.clone(), qwen.clone()]);
    let clean = ["rm", "--unused", "30", "--lock", lock];
    let plan = w.json(&[&clean[..], &["--dry-run"]].concat());
    assert_eq!(on_disk(), (names, before), "{plan}");
    let removed = w.json(&[&clean[..], &["--yes"]].concat());
    assert_eq!(removed["models"].as_array().unwrap().len(), 1, "{removed}");
    assert_eq!(removed["models"][0]["name"], gemma, "{removed}");
    assert_eq!(removed["freed_bytes"], plan["freed_bytes"]);
    let (names, after) = on_disk();
    assert_eq!(names, [qwen]);
    assert_eq!(before - after, removed["freed_bytes"].as_u64().unwrap());
}

/// The `name` of each `[[model]]` in a lockfile, in order.
fn toml_names(lock: &str) -> Vec<String> {
    lock.lines()
        .filter_map(|l| l.strip_prefix("name = \""))
        .map(|l| l.trim_end_matches('"').to_owned())
        .take(2)
        .collect()
}

/// What `status --json` measures on a live process, and what is this machine's.
const STATUS_MEASURED: &[&str] = &[
    "pid",
    "port",
    "in_flight",
    // the requests that finished until now
    "projects",
    // queue
    "oldest_wait_ms",
    "served",
    "wait_ms_max",
    "wait_ms_mean",
    "waiting",
    // resources
    "cpu_percent",
    "gpu_memory",
    "gpu_memory_bytes",
    "gpu_percent",
    "machine",
    // memory: the budget is the plan, the pools are measured
    "pools",
    "memory_bytes",
    "processes",
    // traffic
    "avg_tok_s",
    "avg_ttft_ms",
    "gen_tokens_total",
    "last_tok_s",
    "last_ttft_ms",
    "live",
    "prompt_tokens_total",
    "requests",
    "requests_total",
    "tok_s",
];

/// What is measured in one pool of `memory`.
const POOL_MEASURED: &[&str] = &[
    "total_bytes",
    "used_bytes",
    "other_bytes",
    "free_bytes",
    "bytes",
];

/// The same for `history --json`. The usage counts and the speed of the fake runtime are
/// exact, and stay.
const HISTORY_MEASURED: &[&str] = &[
    "since",
    "until",
    "first_hour",
    "last_hour",
    "last_used",
    "loaded_seconds",
    "load_seconds",
    "ttft_ms",
    "samples",
    "cpu",
    "gpu",
    "gpu_memory",
    "memory",
    "peak_basis",
    "peak_of_planned_percent",
];

const BENCH_MEASURED: &[&str] = &["load_seconds", "ttft_ms"];
