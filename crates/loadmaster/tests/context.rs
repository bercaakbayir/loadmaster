#![cfg(unix)]
//! Context fit at request time, end to end (ADR 0028): `loadmaster up` with fake runtimes,
//! and prompts under, at and over the context a model is loaded with.

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use loadmaster_hw::FakeHw;

const BIN: &str = env!("CARGO_BIN_EXE_loadmaster");

struct Env {
    _dir: tempfile::TempDir,
    base: String,
    up: Child,
}

impl Env {
    /// `small` (context 2048) and `large` (8192) are the same model file; `solo` (2048) is
    /// another model. `proxy` is extra `[proxy]` lines.
    fn up(proxy: &str) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let fake = dir.path().join("fake.sh");
        std::fs::write(
            &fake,
            format!("#!/bin/sh\nexec {BIN} __fake-runtime \"$@\"\n"),
        )
        .unwrap();
        std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o755)).unwrap();
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/gguf");
        let qwen = fixtures.join("qwen3-8b/Qwen3-8B-Q4_K_M.gguf");
        let llama = fixtures.join("llama-3.1-8b/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf");
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let hw = dir.path().join("hw.json");
        std::fs::write(&hw, serde_json::to_string(&FakeHw::rtx_4090().0).unwrap()).unwrap();
        let mut text = format!(
            "version = 1\n\n[host]\ngpu = \"NVIDIA GeForce RTX 4090\"\nvram_gb = 24.0\nheadroom_gb = 1.0\n\n[proxy]\nlisten = \"127.0.0.1:{port}\"\nidle_unload_s = 0\nload_timeout_s = 20\n{proxy}\n"
        );
        for (name, source, ctx) in [
            ("small", &qwen, 2048),
            ("large", &qwen, 8192),
            ("solo", &llama, 2048),
        ] {
            text += &format!(
                "[[model]]\nname = \"{name}\"\nsource = \"{}\"\nruntime = \"llama.cpp\"\nruntime_bin = \"{}\"\nctx = {ctx}\nfootprint_gb = 6.0\nflags = [\"--name\", \"{name}\"]\nkeep_warm = false\naliases = []\n\n",
                source.display(),
                fake.display()
            );
        }
        let lock: PathBuf = dir.path().join("models.lock");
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
            _dir: dir,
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

    /// A chat request for `model` with `bytes` bytes of prompt text. The status, and the
    /// body as JSON.
    fn chat(&self, model: &str, bytes: usize) -> (u16, serde_json::Value) {
        let r = client()
            .post(format!("{}/v1/chat/completions", self.base))
            .json(&serde_json::json!({
                "model": model,
                "messages": [{ "role": "user", "content": "a".repeat(bytes) }],
            }))
            .send()
            .unwrap();
        (r.status().as_u16(), r.json().unwrap())
    }

    fn state(&self, model: &str) -> String {
        let v: serde_json::Value = client()
            .get(format!("{}/loadmaster/status", self.base))
            .send()
            .unwrap()
            .json()
            .unwrap();
        let m = v.as_array().unwrap().iter().find(|m| m["name"] == model);
        m.unwrap()["state"].as_str().unwrap().to_owned()
    }
}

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
        .timeout(Duration::from_secs(30))
        .build()
        .unwrap()
}

#[test]
fn a_prompt_under_at_and_over_the_loaded_context() {
    let env = Env::up("");
    // 4 bytes per token: 8192 bytes are the 2048 tokens `small` holds.
    for bytes in [400, 8192] {
        let (status, body) = env.chat("small", bytes);
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["model"], "small", "{bytes} bytes fit: no change");
    }
    assert_eq!(env.state("large"), "stopped");

    // One token over: the larger-context entry of the same model file answers.
    let (status, body) = env.chat("small", 8193);
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["model"], "large");

    // Over every entry of that model: refused, with the three numbers.
    let (status, body) = env.chat("small", 40_000);
    assert_eq!(status, 400, "{body}");
    assert_eq!(body["error"]["code"], "context_length_exceeded");
    let msg = body["error"]["message"].as_str().unwrap();
    let rest = msg
        .strip_prefix(
            "the prompt is about 10000 tokens (estimated from 40000 bytes of text at 4 bytes per token), but `small` is loaded with a context of 2048 tokens. The largest context that fits this machine for this model is ",
        )
        .unwrap_or_else(|| panic!("{msg}"));
    let max: u32 = rest.split(' ').next().unwrap().parse().unwrap();
    assert!(max > 10_000, "a 4090 holds far more for an 8B model: {msg}");
    assert!(
        rest.ends_with("`loadmaster plan small --update --ctx N`"),
        "{msg}"
    );
    // The same request, the same answer.
    assert_eq!(env.chat("small", 40_000), (status, body));

    // A model with no larger entry is refused before it is loaded.
    let (status, body) = env.chat("solo", 8193);
    assert_eq!(status, 400, "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("about 2049 tokens (estimated from 8193 bytes"),
        "{body}"
    );
    assert_eq!(
        env.state("solo"),
        "stopped",
        "a refused request loads nothing"
    );
}

#[test]
fn the_lockfile_can_refuse_without_routing_or_turn_the_check_off() {
    let env = Env::up("context_fit = \"reject\"");
    let (status, body) = env.chat("small", 8193);
    assert_eq!(status, 400, "{body}");
    assert_eq!(env.state("large"), "stopped");
    drop(env);

    let env = Env::up("context_fit = \"off\"");
    let (status, body) = env.chat("small", 40_000);
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["model"], "small");
}
