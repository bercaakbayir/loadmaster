#![cfg(unix)]
//! End-to-end supervisor: `loadmaster up` with fake runtimes (`loadmaster __fake-runtime`
//! behind wrapper scripts), driven over HTTP and through `status`/`swap`/`down`.

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use loadmaster_hw::{FakeHw, GIB};

const BIN: &str = env!("CARGO_BIN_EXE_loadmaster");

fn workspace() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

/// An executable wrapper so a lockfile's `runtime_bin` can be the fake runtime.
fn script(dir: &Path, name: &str, body: &str) -> PathBuf {
    let p = dir.join(name);
    std::fs::write(&p, format!("#!/bin/sh\n{body}\n")).unwrap();
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
    p
}

struct Env {
    dir: tempfile::TempDir,
    lock: PathBuf,
    hw: PathBuf,
    base: String,
}

impl Env {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let fake = script(
            dir.path(),
            "fake.sh",
            &format!("exec {BIN} __fake-runtime \"$@\""),
        );
        let slow = script(
            dir.path(),
            "slow.sh",
            &format!("exec {BIN} __fake-runtime --load-delay 30 \"$@\""),
        );
        let crash = script(
            dir.path(),
            "crash.sh",
            "echo 'fake runtime: out of memory' >&2; exit 1",
        );
        let model = workspace().join("fixtures/gguf/qwen3-8b/Qwen3-8B-Q4_K_M.gguf");
        let port = free_port();
        // 21 GiB budget after 1 GiB headroom: two of the 10 GiB models fit, not three.
        let mut snap = FakeHw::rtx_4090().0;
        snap.gpus[0].usable_bytes = 22 * GIB;
        let hw = dir.path().join("hw.json");
        std::fs::write(&hw, serde_json::to_string(&snap).unwrap()).unwrap();
        let entry = |name: &str, bin: &Path, keep_warm: bool, aliases: &str| {
            format!(
                "[[model]]\nname = \"{name}\"\nsource = \"{}\"\nruntime = \"llama.cpp\"\nruntime_bin = \"{}\"\nctx = 4096\nfootprint_gb = 10.0\nflags = [\"--name\", \"{name}\"]\nkeep_warm = {keep_warm}\naliases = [{aliases}]\n\n",
                model.display(),
                bin.display()
            )
        };
        let mut text = format!(
            "version = 1\n\n[host]\ngpu = \"NVIDIA GeForce RTX 4090\"\nvram_gb = 24.0\nheadroom_gb = 1.0\n\n[proxy]\nlisten = \"127.0.0.1:{port}\"\nidle_unload_s = 0\nload_timeout_s = 2\n\n"
        );
        text += &entry("warm", &fake, true, "");
        text += &entry("alpha", &fake, false, "\"gpt-4o\"");
        text += &entry("beta", &fake, false, "");
        text += &entry("slow", &slow, false, "");
        text += &entry("crashy", &crash, false, "");
        let lock = dir.path().join("models.lock");
        std::fs::write(&lock, text).unwrap();
        Env {
            dir,
            lock,
            hw,
            base: format!("http://127.0.0.1:{port}"),
        }
    }

    fn cli(&self, args: &[&str]) -> std::process::Output {
        Command::new(BIN)
            .args(args)
            .args(["--lock", self.lock.to_str().unwrap()])
            .env("LOADMASTER_HOME", self.dir.path())
            .output()
            .unwrap()
    }

    /// For a command that takes no `--lock`.
    fn cli_without_lock(&self, args: &[&str]) -> std::process::Output {
        Command::new(BIN)
            .args(args)
            .env("LOADMASTER_HOME", self.dir.path())
            .env_remove("LOADMASTER_STATE_DB")
            .output()
            .unwrap()
    }

    fn up(&self) -> Guard {
        Guard(
            Command::new(BIN)
                .args([
                    "up",
                    "--lock",
                    self.lock.to_str().unwrap(),
                    "--hw-file",
                    self.hw.to_str().unwrap(),
                ])
                .env("LOADMASTER_HOME", self.dir.path())
                .env_remove("LOADMASTER_STATE_DB")
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .unwrap(),
        )
    }
}

/// Kills `loadmaster up` (SIGTERM, so it stops its runtimes) if the test panics.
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
        .timeout(Duration::from_secs(30))
        .build()
        .unwrap()
}

fn wait_for(url: &str) {
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(20) {
        if client()
            .get(url)
            .send()
            .is_ok_and(|r| r.status().is_success())
        {
            return;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    panic!("{url} never came up");
}

fn chat(model: &str, stream: bool) -> serde_json::Value {
    serde_json::json!({ "model": model, "stream": stream, "messages": [{ "role": "user", "content": "hi" }] })
}

fn states(env: &Env) -> std::collections::HashMap<String, String> {
    let v: serde_json::Value = client()
        .get(format!("{}/loadmaster/status", env.base))
        .send()
        .unwrap()
        .json()
        .unwrap();
    v.as_array()
        .unwrap()
        .iter()
        .map(|s| {
            (
                s["name"].as_str().unwrap().to_owned(),
                s["state"].as_str().unwrap().to_owned(),
            )
        })
        .collect()
}

#[test]
fn supervisor_end_to_end() {
    let env = Env::new();
    let mut up = env.up();
    wait_for(&format!("{}/health", env.base));
    let http = client();
    let post = |body: serde_json::Value| {
        http.post(format!("{}/v1/chat/completions", env.base))
            .json(&body)
            .send()
            .unwrap()
    };

    // keep_warm models are preloaded.
    let start = Instant::now();
    while states(&env)["warm"] != "ready" {
        assert!(
            start.elapsed() < Duration::from_secs(20),
            "warm never preloaded"
        );
        std::thread::sleep(Duration::from_millis(100));
    }

    // Route by alias; non-streamed response.
    let r = post(chat("gpt-4o", false));
    assert_eq!(r.status(), 200);
    let v: serde_json::Value = r.json().unwrap();
    assert_eq!(v["model"], "alpha", "backend sees the lockfile name");
    assert_eq!(states(&env)["alpha"], "ready");

    // Streaming passes through byte for byte: compare with a direct request to an
    // identical fake runtime (both answer their first chat request).
    let direct_port = free_port();
    let mut direct = Command::new(BIN)
        .args([
            "__fake-runtime",
            "--port",
            &direct_port.to_string(),
            "--name",
            "beta",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    wait_for(&format!("http://127.0.0.1:{direct_port}/health"));
    let via_proxy = post(chat("beta", true)).bytes().unwrap();
    let straight = http
        .post(format!(
            "http://127.0.0.1:{direct_port}/v1/chat/completions"
        ))
        .json(&chat("beta", true))
        .send()
        .unwrap()
        .bytes()
        .unwrap();
    assert!(via_proxy.ends_with(b"data: [DONE]\n\n"));
    assert_eq!(via_proxy, straight, "SSE bytes identical through the proxy");
    // The same for a response that is not streamed (both answer their second request).
    let via_proxy = post(chat("beta", false)).bytes().unwrap();
    let straight = http
        .post(format!(
            "http://127.0.0.1:{direct_port}/v1/chat/completions"
        ))
        .json(&chat("beta", false))
        .send()
        .unwrap()
        .bytes()
        .unwrap();
    direct.kill().unwrap();
    direct.wait().unwrap();
    assert!(via_proxy.starts_with(b"{"));
    assert_eq!(
        via_proxy, straight,
        "JSON bytes identical through the proxy"
    );

    // beta made room by evicting alpha (LRU), not warm (keep_warm), and exactly one model.
    let s = states(&env);
    assert_eq!(
        (s["warm"].as_str(), s["alpha"].as_str(), s["beta"].as_str()),
        ("ready", "stopped", "ready"),
        "{s:?}"
    );

    // Unknown model: 404 in OpenAI error shape.
    let r = post(chat("nope", false));
    assert_eq!(r.status(), 404);
    assert_eq!(
        r.json::<serde_json::Value>().unwrap()["error"]["code"],
        "model_not_found"
    );

    // A slow load: 503 with Retry-After once load_timeout_s passes.
    let r = post(chat("slow", false));
    assert_eq!(r.status(), 503);
    assert_eq!(r.headers()["retry-after"], "5");

    // Make room again: a model still loading is never evicted, so unload it explicitly.
    let r = http
        .post(format!("{}/loadmaster/unload/slow", env.base))
        .send()
        .unwrap();
    assert!(r.status().is_success());

    // A crash-looping runtime: while it restarts with backoff, requests see 503; after
    // three restarts it is failed and requests get 502 naming the log.
    assert_eq!(post(chat("crashy", false)).status(), 503);
    let start = Instant::now();
    while states(&env)["crashy"] != "failed" {
        assert!(
            start.elapsed() < Duration::from_secs(30),
            "crashy never failed"
        );
        std::thread::sleep(Duration::from_millis(200));
    }
    let r = post(chat("crashy", false));
    assert_eq!(r.status(), 502);
    let msg = r.json::<serde_json::Value>().unwrap()["error"]["message"]
        .as_str()
        .unwrap()
        .to_owned();
    assert!(
        msg.contains("gave up after 3 restarts") && msg.contains("crashy.log"),
        "{msg}"
    );
    let log = std::fs::read_to_string(env.dir.path().join("logs/crashy.log")).unwrap();
    assert_eq!(
        log.lines().filter(|l| l.contains("out of memory")).count(),
        4
    );

    // /v1/models and /metrics.
    let v: serde_json::Value = http
        .get(format!("{}/v1/models", env.base))
        .send()
        .unwrap()
        .json()
        .unwrap();
    // Each model's status entry has a section per metric source.
    let v_status: serde_json::Value = http
        .get(format!("{}/loadmaster/status", env.base))
        .send()
        .unwrap()
        .json()
        .unwrap();
    for m in v_status.as_array().unwrap() {
        for section in ["traffic", "resources", "queue"] {
            assert!(m[section].is_object(), "{m}");
        }
    }
    let ids: Vec<&str> = v["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, ["warm", "alpha", "beta", "slow", "crashy"]);
    let metrics = http
        .get(format!("{}/metrics", env.base))
        .send()
        .unwrap()
        .text()
        .unwrap();
    assert!(
        metrics.contains("loadmaster_model_evictions_total{model=\"alpha\"} 1"),
        "{metrics}"
    );
    assert!(
        metrics.contains("loadmaster_model_loads_total{model=\"beta\"} 1"),
        "{metrics}"
    );

    // CLI: status shows the failure and log; swap loads alpha back; down stops everything.
    let out = env.cli(&["status"]);
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        text.contains("crashy") && text.contains("failed") && text.contains("crashy.log"),
        "{text}"
    );
    let out = env.cli(&["swap", "alpha"]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let s = states(&env);
    assert_eq!(
        (s["alpha"].as_str(), s["warm"].as_str()),
        ("ready", "ready"),
        "{s:?}"
    );
    assert!(env.cli(&["down"]).status.success());
    let start = Instant::now();
    loop {
        if let Some(status) = up.0.try_wait().unwrap() {
            assert!(status.success());
            break;
        }
        assert!(
            start.elapsed() < Duration::from_secs(30),
            "up did not exit after down"
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// One model behind `loadmaster up` whose fake runtime takes real time: 2000 prompt
/// tokens/s and 50 generated tokens/s, one token per streamed chunk.
fn paced_env() -> Env {
    let dir = tempfile::tempdir().unwrap();
    let paced = script(
        dir.path(),
        "paced.sh",
        &format!("exec {BIN} __fake-runtime --pace --speed 2000,50 \"$@\""),
    );
    let model = workspace().join("fixtures/gguf/qwen3-8b/Qwen3-8B-Q4_K_M.gguf");
    let port = free_port();
    let hw = dir.path().join("hw.json");
    std::fs::write(&hw, serde_json::to_string(&FakeHw::rtx_4090().0).unwrap()).unwrap();
    let mut text = format!(
        "version = 1\n\n[host]\ngpu = \"NVIDIA GeForce RTX 4090\"\nvram_gb = 24.0\nheadroom_gb = 1.0\n\n[proxy]\nlisten = \"127.0.0.1:{port}\"\nidle_unload_s = 0\nload_timeout_s = 20\n\n"
    );
    for name in ["alpha", "beta"] {
        text += &format!(
            "[[model]]\nname = \"{name}\"\nsource = \"{}\"\nruntime = \"llama.cpp\"\nruntime_bin = \"{}\"\nctx = 4096\nfootprint_gb = 5.0\nflags = [\"--name\", \"{name}\"]\n\n",
            model.display(),
            paced.display()
        );
    }
    let lock = dir.path().join("models.lock");
    std::fs::write(&lock, text).unwrap();
    Env {
        dir,
        lock,
        hw,
        base: format!("http://127.0.0.1:{port}"),
    }
}

fn traffic(env: &Env, model: &str) -> serde_json::Value {
    let v: serde_json::Value = client()
        .get(format!("{}/loadmaster/status", env.base))
        .send()
        .unwrap()
        .json()
        .unwrap();
    v.as_array()
        .unwrap()
        .iter()
        .find(|m| m["name"] == model)
        .unwrap_or_else(|| panic!("no {model} in {v}"))["traffic"]
        .clone()
}

#[test]
fn status_shows_live_tok_s_while_a_response_streams() {
    let env = paced_env();
    let _up = env.up();
    wait_for(&format!("{}/health", env.base));
    let http = client();
    let body = |model: &str, stream: bool, max_tokens: u32| {
        serde_json::json!({ "model": model, "stream": stream, "max_tokens": max_tokens,
            "messages": [{ "role": "user", "content": "one two three four" }] })
    };
    let url = format!("{}/v1/chat/completions", env.base);

    // Nothing ran yet: no traffic, and `status` has no traffic section.
    let t = traffic(&env, "alpha");
    assert_eq!(
        (&t["live"], &t["requests"]),
        (&false.into(), &0.into()),
        "{t}"
    );
    let out = env.cli(&["status"]);
    assert!(!String::from_utf8_lossy(&out.stdout).contains("TRAFFIC"));

    // Two streams to alpha at once, 4 s each at 50 tok/s. Read them in the background and
    // keep the bytes, to compare with what the backend sent.
    let streams: Vec<_> = (0..2)
        .map(|_| {
            let (http, url, body) = (http.clone(), url.clone(), body("alpha", true, 200));
            std::thread::spawn(move || http.post(url).json(&body).send().unwrap().bytes().unwrap())
        })
        .collect();

    // While they stream: live, two requests, and about 2 x 50 tok/s.
    let start = Instant::now();
    let live = loop {
        let t = traffic(&env, "alpha");
        if t["live"] == true && t["requests"] == 2 && t["tok_s"].as_f64().unwrap_or(0.0) > 60.0 {
            break t;
        }
        assert!(
            start.elapsed() < Duration::from_secs(15),
            "alpha never showed two live streams: {t}"
        );
        std::thread::sleep(Duration::from_millis(100));
    };
    let tok_s = live["tok_s"].as_f64().unwrap();
    assert!((60.0..=140.0).contains(&tok_s), "{live}");
    // The other model is idle and says so.
    let t = traffic(&env, "beta");
    assert_eq!(
        (&t["live"], &t["tok_s"]),
        (&false.into(), &serde_json::Value::Null),
        "{t}"
    );

    // `status` prints the live number per model and the total; `--json` has the same.
    let text = String::from_utf8_lossy(&env.cli(&["status"]).stdout).into_owned();
    let row = |name: &str| {
        text.lines()
            .skip_while(|l| !l.starts_with("TRAFFIC"))
            .find(|l| l.starts_with(name))
            .unwrap_or_else(|| panic!("no {name} traffic row in:\n{text}"))
            .to_owned()
    };
    assert!(row("alpha").contains(" live"), "{text}");
    assert!(row("total").contains(" live"), "{text}");
    assert_eq!(row("alpha").split_whitespace().nth(1), Some("2"), "{text}");
    let json: serde_json::Value =
        serde_json::from_slice(&env.cli(&["status", "--json"]).stdout).unwrap();
    assert_eq!(json[0]["traffic"]["requests"], 2, "{json}");
    // `/metrics` has the live gauge too.
    let metrics = http
        .get(format!("{}/metrics", env.base))
        .send()
        .unwrap()
        .text()
        .unwrap();
    let gauge = |name: &str, model: &str| -> f64 {
        let prefix = format!("{name}{{model=\"{model}\"}} ");
        metrics
            .lines()
            .find_map(|l| l.strip_prefix(&prefix))
            .unwrap_or_else(|| panic!("no {prefix} in:\n{metrics}"))
            .parse()
            .unwrap()
    };
    assert_eq!(gauge("loadmaster_model_requests_in_flight", "alpha"), 2.0);
    assert!(gauge("loadmaster_model_generation_tokens_per_second", "alpha") > 30.0);

    // The proxy forwarded the stream as it was: 200 one-token chunks and the end marker.
    for s in streams {
        let bytes = s.join().unwrap();
        let text = String::from_utf8_lossy(&bytes);
        assert_eq!(text.matches("\"content\":\"tok \"").count(), 200);
        assert!(text.ends_with("data: [DONE]\n\n"));
    }

    // Afterwards: not live, and the last and average speed are the backend's own 50 tok/s.
    let start = Instant::now();
    let idle = loop {
        let t = traffic(&env, "alpha");
        if t["requests"] == 0 {
            break t;
        }
        assert!(start.elapsed() < Duration::from_secs(10), "{t}");
        std::thread::sleep(Duration::from_millis(50));
    };
    assert_eq!(idle["live"], false, "{idle}");
    assert_eq!(idle["tok_s"], serde_json::Value::Null, "{idle}");
    assert_eq!(idle["last_tok_s"], 50.0, "{idle}");
    assert_eq!(idle["avg_tok_s"], 50.0, "{idle}");
    assert_eq!(idle["requests_total"], 2, "{idle}");
    assert_eq!(idle["gen_tokens_total"], 400, "{idle}");
    assert_eq!(idle["prompt_tokens_total"], 8, "{idle}");
    // The first token came after the prompt (4 tokens at 2000/s) and one token (20 ms).
    let ttft = idle["last_ttft_ms"].as_f64().unwrap();
    assert!((15.0..2000.0).contains(&ttft), "{idle}");
    let text = String::from_utf8_lossy(&env.cli(&["status"]).stdout).into_owned();
    assert!(
        text.lines()
            .any(|l| l.starts_with("alpha") && l.contains("50.0 last")),
        "{text}"
    );

    // A response that is not streamed is measured too: tokens and speed, no first token.
    let r = http
        .post(&url)
        .json(&body("beta", false, 20))
        .send()
        .unwrap();
    assert_eq!(r.status(), 200);
    let t = traffic(&env, "beta");
    assert_eq!(t["gen_tokens_total"], 20, "{t}");
    assert_eq!(t["last_tok_s"], 50.0, "{t}");
    assert_eq!(t["last_ttft_ms"], serde_json::Value::Null, "{t}");
    let metrics = http
        .get(format!("{}/metrics", env.base))
        .send()
        .unwrap()
        .text()
        .unwrap();
    for line in [
        "loadmaster_model_generated_tokens_total{model=\"alpha\"} 400",
        "loadmaster_model_generated_tokens_total{model=\"beta\"} 20",
        "loadmaster_model_time_to_first_token_seconds_count{model=\"alpha\"} 2",
        "loadmaster_model_last_generation_tokens_per_second{model=\"alpha\"} 50.0",
    ] {
        assert!(
            metrics.lines().any(|l| l == line),
            "no `{line}` in:\n{metrics}"
        );
    }
}

#[test]
fn status_shows_measured_resources_per_loaded_model() {
    let env = paced_env();
    let _up = env.up();
    wait_for(&format!("{}/health", env.base));
    let http = client();
    let resources = |model: &str| -> serde_json::Value {
        let v: serde_json::Value = http
            .get(format!("{}/loadmaster/status", env.base))
            .send()
            .unwrap()
            .json()
            .unwrap();
        v.as_array()
            .unwrap()
            .iter()
            .find(|m| m["name"] == model)
            .unwrap()["resources"]
            .clone()
    };
    // Nothing is loaded: nothing is sampled, and `status` has only the budget.
    assert_eq!(resources("alpha"), serde_json::json!({ "sampled": false }));
    let text = String::from_utf8_lossy(&env.cli(&["status"]).stdout).into_owned();
    assert!(!text.contains("RESOURCES"), "{text}");
    assert!(
        text.contains("MEMORY  budget 22.50 GiB, 22.50 GiB left by plan · not measured while"),
        "{text}"
    );

    // Load alpha. The sampler reads its process within a few seconds; the second sample
    // has a CPU percent.
    let r = http
        .post(format!("{}/loadmaster/swap/alpha", env.base))
        .send()
        .unwrap();
    assert!(r.status().is_success());
    let start = Instant::now();
    let sampled = loop {
        let r = resources("alpha");
        if r["sampled"] == true && r["cpu_percent"].is_number() {
            break r;
        }
        assert!(
            start.elapsed() < Duration::from_secs(20),
            "alpha was never sampled twice: {r}"
        );
        std::thread::sleep(Duration::from_millis(200));
    };
    // The fake runtime is a real process: its memory is measured, and it is not the
    // planned 5 GiB.
    let memory = sampled["memory_bytes"].as_u64().expect("measured memory");
    assert!(memory > 1 << 20 && memory < 1 << 30, "{sampled}");
    assert!(sampled["processes"].as_u64().unwrap() >= 1, "{sampled}");
    // The GPU numbers are a number where the platform gives them, else null. Never a guess.
    for key in ["gpu_memory_bytes", "gpu_percent"] {
        assert!(
            sampled[key].is_null() || sampled[key].is_number(),
            "{sampled}"
        );
    }
    let machine = &sampled["machine"];
    assert!(
        machine["memory_total_bytes"].as_u64().unwrap()
            >= machine["memory_used_bytes"].as_u64().unwrap(),
        "{sampled}"
    );
    // The model that is not loaded has no numbers.
    assert_eq!(resources("beta"), serde_json::json!({ "sampled": false }));

    // `status`: memory as a bar with a row per part, and the CPU and GPU use after it.
    let out = env.cli(&["--color", "auto", "status"]).stdout;
    let text = String::from_utf8_lossy(&out).into_owned();
    assert!(!text.contains('\x1b'), "escape codes in a pipe: {text}");
    let section = |head: &str| -> Vec<&str> {
        text.lines()
            .skip_while(|l| !l.starts_with(head))
            // A section ends at the first blank line.
            .take_while(|l| !l.trim().is_empty())
            .collect()
    };
    let memory = section("MEMORY");
    // Planned: 22.5 GiB for models, 4 of them for alpha.
    assert!(
        memory[0].contains("budget 22.50 GiB, 18.50 GiB left by plan"),
        "{text}"
    );
    // The machine of this test can have a GPU: its memory comes last.
    let system = memory
        .iter()
        .rposition(|l| l.contains(" measured"))
        .unwrap();
    let system = &memory[system..];
    assert!(
        system[1].starts_with("  [#") && system[1].ends_with(']') && system[1].len() == 80,
        "{text}"
    );
    assert!(system[2].starts_with("  # alpha "), "{text}");
    assert!(!memory.iter().any(|l| l.contains("beta")), "{text}");
    let resources_rows = section("RESOURCES");
    assert!(!resources_rows[0].contains("MEM"), "{text}");
    assert!(resources_rows[1].starts_with("alpha"), "{text}");
    assert!(resources_rows[2].starts_with("total"), "{text}");
    assert!(resources_rows[3].starts_with("machine"), "{text}");

    // `--json` has the numbers of the bar: the parts add up to the total.
    let json: serde_json::Value =
        serde_json::from_slice(&env.cli(&["status", "--json"]).stdout).unwrap();
    let m = &json[0]["memory"];
    assert_eq!(m["budget"]["bytes"], 45 * GIB / 2, "{m}");
    assert_eq!(m["budget"]["planned_bytes"], 4 * GIB, "{m}");
    assert_eq!(m["budget"]["left_bytes"], 37 * GIB / 2, "{m}");
    let pool = m["pools"].as_array().unwrap().last().unwrap();
    let n = |v: &serde_json::Value| v.as_u64().unwrap_or_else(|| panic!("{pool}"));
    assert_eq!(pool["models"][0]["name"], "alpha");
    assert_eq!(
        n(&pool["models"][0]["bytes"]) + n(&pool["other_bytes"]) + n(&pool["free_bytes"]),
        n(&pool["total_bytes"])
    );

    // `/metrics`: the measured memory of alpha, no sample for beta, and the machine.
    let metrics = http
        .get(format!("{}/metrics", env.base))
        .send()
        .unwrap()
        .text()
        .unwrap();
    assert!(
        metrics.contains("loadmaster_model_memory_bytes{model=\"alpha\"} "),
        "{metrics}"
    );
    assert!(
        !metrics.contains("loadmaster_model_memory_bytes{model=\"beta\"}"),
        "{metrics}"
    );
    assert!(
        metrics.contains("loadmaster_host_memory_total_bytes "),
        "{metrics}"
    );

    // After an unload the numbers go away.
    let r = http
        .post(format!("{}/loadmaster/unload/alpha", env.base))
        .send()
        .unwrap();
    assert!(r.status().is_success());
    let start = Instant::now();
    while resources("alpha")["sampled"] == true {
        assert!(start.elapsed() < Duration::from_secs(10));
        std::thread::sleep(Duration::from_millis(200));
    }
}

#[test]
fn history_survives_a_restart_and_holds_no_text() {
    let env = paced_env();
    let http = client();
    let history = |args: &[&str]| -> serde_json::Value {
        let o = env.cli_without_lock(&[&["history", "--json"], args].concat());
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        serde_json::from_slice(&o.stdout).unwrap()
    };
    // Two runs of `up`. Each serves one request with alpha and stops in the normal way.
    for run in 1..=2 {
        let mut up = env.up();
        wait_for(&format!("{}/health", env.base));
        let r = http
            .post(format!("{}/v1/chat/completions", env.base))
            .json(
                &serde_json::json!({ "model": "alpha", "stream": true, "max_tokens": 20,
                "messages": [{ "role": "user", "content": "zebracorn umbrella sentence" }] }),
            )
            .send()
            .unwrap();
        assert!(r.bytes().unwrap().ends_with(b"data: [DONE]\n\n"));
        // Wait for a resource sample, so the last write has one.
        let start = Instant::now();
        loop {
            let v: serde_json::Value = http
                .get(format!("{}/loadmaster/status", env.base))
                .send()
                .unwrap()
                .json()
                .unwrap();
            if v[0]["resources"]["cpu_percent"].is_number() {
                break;
            }
            assert!(start.elapsed() < Duration::from_secs(20), "{v}");
            std::thread::sleep(Duration::from_millis(200));
        }
        assert!(env.cli(&["down"]).status.success());
        assert!(up.0.wait().unwrap().success());

        // With `up` stopped, the history has this run and the runs before it.
        let v = history(&[]);
        assert_eq!(v["history"], 1);
        assert_eq!(v["models"].as_array().unwrap().len(), 1, "{v}");
        for s in [&v["models"][0], &v["total"]] {
            let u = &s["usage"];
            assert_eq!(u["requests"], run, "{v}");
            assert_eq!(u["gen_tokens"], 20 * run, "{v}");
            assert_eq!(u["prompt_tokens"], 3 * run, "{v}");
            assert_eq!((&u["loads"], &u["unloads"]), (&run.into(), &run.into()));
            assert!(u["loaded_seconds"].as_f64().unwrap() > 1.0, "{v}");
        }
    }
    let v = history(&["alpha", "--since", "24h", "--samples"]);
    let alpha = &v["models"][0];
    let f = &alpha["fingerprint"];
    assert_eq!(f["samples"], 2, "{v}");
    assert_eq!(f["tok_s"], 50.0, "{v}");
    assert!(f["load_seconds"].as_f64().unwrap() > 0.0, "{v}");
    assert!(f["cpu"]["typical_percent"].is_number(), "{v}");
    let (peak, steady) = (
        f["memory"]["peak_bytes"].as_u64().unwrap(),
        f["memory"]["steady_bytes"].as_u64().unwrap(),
    );
    assert!(peak >= steady && steady > 1 << 20, "{v}");
    // Planned: 5 GiB less the 1 GiB of shared headroom.
    assert_eq!(f["planned_bytes"], 4 * GIB, "{v}");
    assert!(f["peak_of_planned_percent"].is_number(), "{v}");
    assert_eq!(alpha["samples"].as_array().unwrap().len(), 2, "{v}");
    let kinds: Vec<&str> = alpha["events"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["kind"].as_str().unwrap())
        .collect();
    assert_eq!(kinds, ["load", "unload", "load", "unload"]);

    // The text output, and a range with nothing in it.
    let o = env.cli_without_lock(&["history"]);
    let text = String::from_utf8_lossy(&o.stdout).into_owned();
    for want in ["USAGE", "FINGERPRINT", "OF PLAN", "alpha", "total"] {
        assert!(text.contains(want), "no `{want}` in:\n{text}");
    }
    assert_eq!(
        history(&["--since", "2020-01-01", "--until", "2020-02-01"])["models"],
        serde_json::json!([])
    );
    let o = env.cli_without_lock(&["history", "nope"]);
    assert_eq!(o.status.code(), Some(3));
    assert!(String::from_utf8_lossy(&o.stderr).contains("there is some for: alpha"));

    // The file holds no word of the prompt and none of the answer (`tok tok ...`).
    for f in ["state.db", "state.db-wal"] {
        let bytes = std::fs::read(env.dir.path().join(f)).unwrap_or_default();
        let text = String::from_utf8_lossy(&bytes);
        assert!(
            !text.contains("zebracorn") && !text.contains("tok tok"),
            "{f}"
        );
    }
}

#[test]
fn requests_are_counted_per_project_and_no_key_is_stored() {
    let env = paced_env();
    let http = client();
    let mut up = env.up();
    wait_for(&format!("{}/health", env.base));
    let ask = |headers: &[(&'static str, &str)]| {
        let mut r = http.post(format!("{}/v1/chat/completions", env.base)).json(
            &serde_json::json!({ "model": "alpha", "stream": true, "max_tokens": 5,
                "messages": [{ "role": "user", "content": "zebracorn umbrella" }] }),
        );
        for (k, v) in headers {
            r = r.header(*k, *v);
        }
        assert!(r.send().unwrap().bytes().unwrap().ends_with(b"[DONE]\n\n"));
    };
    let secret = ("authorization", "Bearer sk-Qx7fVerySecretValue42");
    ask(&[("x-loadmaster-project", "shop"), secret]);
    ask(&[("authorization", "Bearer lm-shop")]);
    ask(&[("user-agent", "curl/8.7.1"), secret]);
    ask(&[secret, ("x-api-key", "Zk9OtherSecret")]);
    ask(&[]);

    let project = |v: &serde_json::Value, name: &str| {
        let all = v[0]["projects"].as_array().unwrap();
        all.iter().find(|p| p["project"] == name).cloned()
    };
    let o = env.cli(&["status", "--json"]);
    let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    let shop = project(&v, "shop").unwrap();
    assert_eq!((&shop["requests"], &shop["errors"]), (&2.into(), &0.into()));
    assert_eq!(shop["gen_tokens"], 10, "{v}");
    assert_eq!(project(&v, "curl").unwrap()["requests"], 1);
    assert_eq!(project(&v, "unknown").unwrap()["requests"], 2);
    let get = |path: &str| {
        let r = http.get(format!("{}{path}", env.base)).send().unwrap();
        r.text().unwrap()
    };
    let metrics = get("/metrics");
    assert!(
        metrics.contains("loadmaster_project_requests_total{model=\"alpha\",project=\"shop\"} 2"),
        "{metrics}"
    );
    let events = get("/loadmaster/events");
    assert!(events.contains("\"project\":\"shop\""), "{events}");
    let no_secret = |what: &str, text: &str| {
        for part in [
            "Qx7f",
            "VerySecret",
            "Zk9O",
            "OtherSecret",
            "zebracorn",
            "tok tok",
        ] {
            assert!(!text.contains(part), "{part} in {what}");
        }
    };
    no_secret("events", &events);
    no_secret("metrics", &metrics);

    // The database is searched while `up` runs, when the WAL still holds the rows.
    let db_file = env.dir.path().join("state.db");
    let stored = || {
        let db = loadmaster_state::Db::open(&db_file).unwrap();
        loadmaster_state::clients::usage(&db, 0, i64::MAX / 2).unwrap()
    };
    let start = Instant::now();
    while stored().iter().map(|u| u.requests).sum::<u64>() < 5 {
        assert!(start.elapsed() < Duration::from_secs(30), "{:?}", stored());
        std::thread::sleep(Duration::from_millis(300));
    }
    let search = || {
        for f in ["state.db", "state.db-wal"] {
            let bytes = std::fs::read(env.dir.path().join(f)).unwrap_or_default();
            no_secret(f, &String::from_utf8_lossy(&bytes));
        }
    };
    search();
    assert!(env.cli(&["down"]).status.success());
    assert!(up.0.wait().unwrap().success());
    search();
    let rows: Vec<_> = stored()
        .into_iter()
        .map(|u| (u.project, u.model, u.requests, u.gen_tokens))
        .collect();
    let row = |p: &str, n: u64| (p.to_owned(), "alpha".to_owned(), n, 5 * n);
    assert_eq!(rows, [row("curl", 1), row("shop", 2), row("unknown", 2)]);
}

#[test]
fn the_curl_line_of_connect_is_counted_under_its_project() {
    let env = paced_env();
    let connect = |args: &[&str]| -> serde_json::Value {
        let o = env.cli(&[&["connect", "--json"], args].concat());
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        serde_json::from_slice(&o.stdout).unwrap()
    };
    // No server: the same details from models.lock, and how to start it.
    let base = format!("{}/v1", env.base);
    let v = connect(&["--project", "shop"]);
    assert_eq!(v["running"], false);
    assert_eq!(v["base_url"], base);
    assert_eq!(v["models"][0]["name"], "alpha");
    assert_eq!(v["models"][0]["kind"], "chat");
    assert_eq!(v["models"][0]["state"], serde_json::Value::Null);
    assert!(v["start"].as_str().unwrap().starts_with("loadmaster up"));
    let o = env.cli(&["connect"]);
    let text = String::from_utf8_lossy(&o.stdout).into_owned();
    for want in [
        base.as_str(),
        "the server is not running; start it with `loadmaster up --lock",
        "OPENAI_API_KEY=lm-my-project",
        "is a placeholder",
    ] {
        assert!(text.contains(want), "no `{want}` in:\n{text}");
    }

    let mut up = env.up();
    wait_for(&format!("{}/health", env.base));
    let v = connect(&["--project", "Shop"]);
    assert_eq!(
        (&v["running"], &v["start"]),
        (&true.into(), &serde_json::Value::Null)
    );
    assert_eq!(
        (&v["project"], &v["api_key"]),
        (&"shop".into(), &"lm-shop".into())
    );
    assert!(v["models"][1]["state"].is_string(), "{v}");
    assert_eq!(v["env"]["OPENAI_BASE_URL"], base);
    assert_eq!(v["env"]["OPENAI_API_KEY"], "lm-shop");
    assert!(
        v["python"]
            .as_str()
            .unwrap()
            .contains("api_key=\"lm-shop\"")
    );

    // Run the printed line as it is.
    let curl = v["curl"].as_str().unwrap();
    let o = Command::new("sh").args(["-c", curl]).output().unwrap();
    let answer: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    assert!(answer["choices"][0]["message"].is_object(), "{answer}");
    let o = env.cli(&["status", "--json"]);
    let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    let shop = &v[0]["projects"][0];
    assert_eq!(
        (&shop["project"], &shop["requests"]),
        (&"shop".into(), &1.into())
    );

    // And the same in the history, once `up` has written it.
    assert!(env.cli(&["down"]).status.success());
    assert!(up.0.wait().unwrap().success());
    let o = env.cli(&["history", "--project", "shop", "--json"]);
    let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(v["projects"][0]["models"][0]["name"], "alpha", "{v}");
    assert_eq!(v["projects"][0]["requests"], 1, "{v}");
}
