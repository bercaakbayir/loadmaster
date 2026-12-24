#![cfg(unix)]
//! The request queue, end to end (ADR 0026): `loadmaster up` with two fake runtimes that do
//! not fit in memory together, and many clients at once.

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use loadmaster_hw::{FakeHw, GIB};

const BIN: &str = env!("CARGO_BIN_EXE_loadmaster");

struct Env {
    dir: tempfile::TempDir,
    lock: PathBuf,
    base: String,
    up: Child,
}

impl Env {
    /// Models `a` and `b`, 10 GiB each, on a GPU that holds one of them. `proxy` and `flags`
    /// are TOML fragments: extra `[proxy]` lines, and extra runtime flags for both models.
    fn up(proxy: &str, flags: &str) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let fake = dir.path().join("fake.sh");
        std::fs::write(
            &fake,
            format!("#!/bin/sh\nexec {BIN} __fake-runtime \"$@\"\n"),
        )
        .unwrap();
        std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o755)).unwrap();
        let model = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/gguf/qwen3-8b/Qwen3-8B-Q4_K_M.gguf");
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        // 11 GiB budget after 1 GiB headroom: one 10 GiB model, never two.
        let mut snap = FakeHw::rtx_4090().0;
        snap.gpus[0].usable_bytes = 12 * GIB;
        let hw = dir.path().join("hw.json");
        std::fs::write(&hw, serde_json::to_string(&snap).unwrap()).unwrap();
        let mut text = format!(
            "version = 1\n\n[host]\ngpu = \"NVIDIA GeForce RTX 4090\"\nvram_gb = 24.0\nheadroom_gb = 1.0\n\n[proxy]\nlisten = \"127.0.0.1:{port}\"\nidle_unload_s = 0\nload_timeout_s = 20\n{proxy}\n"
        );
        for name in ["a", "b"] {
            text += &format!(
                "[[model]]\nname = \"{name}\"\nsource = \"{}\"\nruntime = \"llama.cpp\"\nruntime_bin = \"{}\"\nctx = 4096\nfootprint_gb = 10.0\nflags = [\"--name\", \"{name}\", {flags}]\nkeep_warm = false\naliases = []\n\n",
                model.display(),
                fake.display()
            );
        }
        let lock = dir.path().join("models.lock");
        std::fs::write(&lock, text).unwrap();
        let up = Command::new(BIN)
            .args(["up", "--lock", lock.to_str().unwrap(), "--hw-file"])
            .arg(&hw)
            .env("LOADMASTER_HOME", dir.path())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let env = Env {
            base: format!("http://127.0.0.1:{port}"),
            dir,
            lock,
            up,
        };
        let start = Instant::now();
        while !client()
            .get(format!("{}/health", env.base))
            .send()
            .is_ok_and(|r| r.status().is_success())
        {
            assert!(start.elapsed() < Duration::from_secs(20), "never came up");
            std::thread::sleep(Duration::from_millis(50));
        }
        env
    }

    fn post(&self, model: &str, stream: bool) -> reqwest::blocking::Response {
        client()
            .post(format!("{}/v1/chat/completions", self.base))
            .json(&serde_json::json!({
                "model": model, "stream": stream,
                "messages": [{ "role": "user", "content": "hi" }],
            }))
            .send()
            .unwrap()
    }

    fn status(&self) -> serde_json::Value {
        client()
            .get(format!("{}/loadmaster/status", self.base))
            .send()
            .unwrap()
            .json()
            .unwrap()
    }

    fn metric(&self, line_start: &str) -> f64 {
        let text = client()
            .get(format!("{}/metrics", self.base))
            .send()
            .unwrap()
            .text()
            .unwrap();
        text.lines()
            .find_map(|l| l.strip_prefix(line_start))
            .unwrap_or_else(|| panic!("no `{line_start}` in /metrics:\n{text}"))
            .trim()
            .parse()
            .unwrap()
    }
}

/// Stops `loadmaster up` (SIGTERM, so it stops its runtimes), also when the test panics.
impl Drop for Env {
    fn drop(&mut self) {
        if self.up.try_wait().ok().flatten().is_none() {
            let _ = Command::new("kill").arg(self.up.id().to_string()).status();
            let _ = self.up.wait();
        }
    }
}

fn client() -> reqwest::blocking::Client {
    reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(60))
        .build()
        .unwrap()
}

#[test]
fn twenty_requests_for_two_models_that_do_not_fit_together_all_finish() {
    // Each backend takes two requests at once, and a reply takes a while: a streamed one
    // sleeps before each event, so a swap in the middle would cut it short.
    let env = Arc::new(Env::up(
        "queue_timeout_s = 60",
        "\"-np\", \"2\", \"--reply-delay\", \"0.05\"",
    ));

    // Watch the queue while the requests run.
    let done = Arc::new(AtomicBool::new(false));
    let deepest = Arc::new(AtomicU64::new(0));
    let most_in_flight = Arc::new(AtomicU64::new(0));
    let watcher = {
        let (env, done) = (Arc::clone(&env), Arc::clone(&done));
        let (deepest, most_in_flight) = (Arc::clone(&deepest), Arc::clone(&most_in_flight));
        std::thread::spawn(move || {
            while !done.load(Ordering::SeqCst) {
                let status = env.status();
                let models = status.as_array().unwrap();
                let waiting: u64 = models
                    .iter()
                    .map(|m| m["queue"]["waiting"].as_u64().unwrap())
                    .sum();
                deepest.fetch_max(waiting, Ordering::SeqCst);
                for m in models {
                    most_in_flight.fetch_max(m["in_flight"].as_u64().unwrap(), Ordering::SeqCst);
                    // A model that is going away or gone serves nobody.
                    if m["state"] == "stopped" {
                        assert_eq!(m["in_flight"], 0, "{m}");
                    }
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        })
    };

    let clients: Vec<_> = (0..20)
        .map(|i| {
            let env = Arc::clone(&env);
            std::thread::spawn(move || {
                let (model, stream) = (if i % 2 == 0 { "a" } else { "b" }, i % 4 < 2);
                let r = env.post(model, stream);
                (model, stream, r.status().as_u16(), r.text().unwrap())
            })
        })
        .collect();
    for c in clients {
        let (model, stream, status, body) = c.join().unwrap();
        assert_eq!(status, 200, "{model}: {body}");
        if stream {
            assert!(
                body.ends_with("data: [DONE]\n\n"),
                "{model}: stream cut short: {body}"
            );
        } else {
            let v: serde_json::Value = serde_json::from_str(&body).unwrap();
            assert_eq!(v["model"], model, "answered by the wrong backend: {body}");
        }
    }
    done.store(true, Ordering::SeqCst);
    watcher.join().unwrap();

    assert!(
        deepest.load(Ordering::SeqCst) > 0,
        "the queue never showed a waiting request"
    );
    assert!(
        most_in_flight.load(Ordering::SeqCst) <= 2,
        "more requests in flight than the model has slots"
    );
    for model in ["a", "b"] {
        let served = env.metric(&format!(
            "loadmaster_queue_wait_seconds_count{{model=\"{model}\"}}"
        ));
        assert_eq!(served, 10.0, "{model}");
        assert_eq!(
            env.metric(&format!(
                "loadmaster_queue_timeouts_total{{model=\"{model}\"}}"
            )),
            0.0
        );
        assert_eq!(
            env.metric(&format!("loadmaster_queue_depth{{model=\"{model}\"}}")),
            0.0
        );
    }
    // The models took turns: at least one swap, and far fewer than one per request.
    let swaps = env.metric("loadmaster_model_evictions_total{model=\"a\"}")
        + env.metric("loadmaster_model_evictions_total{model=\"b\"}");
    assert!((1.0..=6.0).contains(&swaps), "{swaps} evictions");
    assert!(
        env.metric("loadmaster_queue_wait_seconds_sum{model=\"b\"}") > 0.0,
        "wait time is recorded"
    );

    // `status` shows the queue.
    let out = Command::new(BIN)
        .args(["status", "--lock", env.lock.to_str().unwrap()])
        .env("LOADMASTER_HOME", env.dir.path())
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{text}");
    let queue = text
        .split("\nQUEUE")
        .nth(1)
        // The section ends at a blank line.
        .and_then(|rest| rest.split("\n\n").next())
        .unwrap_or_else(|| panic!("no queue section: {text}"));
    assert!(
        queue.contains("WAITING") && queue.contains("MEAN WAIT"),
        "{text}"
    );
    assert_eq!(
        queue.lines().count(),
        3,
        "a header and one line per model: {text}"
    );
}

#[test]
fn a_request_past_the_wait_limit_gets_a_clear_error_and_the_busy_model_is_not_stopped() {
    let env = Arc::new(Env::up("queue_timeout_s = 1", "\"--reply-delay\", \"3\""));
    // `a` loads and starts a slow answer.
    let slow = {
        let env = Arc::clone(&env);
        std::thread::spawn(move || {
            let r = env.post("a", false);
            (r.status().as_u16(), r.text().unwrap())
        })
    };
    let start = Instant::now();
    while env.status()[0]["in_flight"] != 1 {
        assert!(start.elapsed() < Duration::from_secs(20), "a never served");
        std::thread::sleep(Duration::from_millis(20));
    }

    // `b` cannot load while `a` answers: it waits its limit, then gets a 503 that says why.
    let asked = Instant::now();
    let r = env.post("b", false);
    let waited = asked.elapsed();
    assert_eq!(r.status(), 503);
    assert_eq!(r.headers()["retry-after"], "5");
    let body: serde_json::Value = r.json().unwrap();
    assert_eq!(body["error"]["code"], "queue_timeout", "{body}");
    assert_eq!(
        body["error"]["message"],
        "`b` waited 1s in the queue, the limit: it does not fit beside `a` (1 request in flight), which must finish first; retry in 5s"
    );
    assert!(
        (Duration::from_millis(900)..Duration::from_millis(2500)).contains(&waited),
        "{waited:?}"
    );
    assert_eq!(
        env.metric("loadmaster_queue_timeouts_total{model=\"b\"}"),
        1.0
    );

    // `a` was not touched: its answer arrives whole.
    let (status, body) = slow.join().unwrap();
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        env.metric("loadmaster_model_evictions_total{model=\"a\"}"),
        0.0
    );
    let status = env.status();
    assert_eq!(
        (&status[0]["state"], &status[1]["state"]),
        (&"ready".into(), &"stopped".into())
    );
}
