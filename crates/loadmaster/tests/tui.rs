#![cfg(unix)]
//! `loadmaster tui` as its user has it: the real program on a pseudo-terminal, with a fake
//! Hub and a fake runtime (ADR 0042).

#[path = "support/hub.rs"]
mod hub;
#[path = "support/tty.rs"]
mod tty;

use std::path::Path;
use std::process::Command;
use std::time::Duration;

use tty::Tty;

const BIN: &str = env!("CARGO_BIN_EXE_loadmaster");

/// See [`tty::become_program`].
#[test]
fn on_a_terminal() {
    tty::become_program();
}

/// A machine with nothing on it: no model file, and a `models.lock` without a model.
struct Machine {
    dir: tempfile::TempDir,
    hub: String,
    listen: String,
}

impl Machine {
    fn new(hub: String) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let hw = serde_json::to_string(&loadmaster_hw::FakeHw::rtx_4090().0).unwrap();
        std::fs::write(dir.path().join("hw.json"), hw).unwrap();
        // A free port. The lockfile is empty besides it.
        let free = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let listen = free.local_addr().unwrap().to_string();
        let lock = format!(
            "version = 1\n\n[host]\ngpu = \"NVIDIA GeForce RTX 4090\"\nvram_gb = 24.0\nheadroom_gb = 1.0\n\n[proxy]\nlisten = \"{listen}\"\n"
        );
        std::fs::write(dir.path().join("models.lock"), lock).unwrap();
        Machine { dir, hub, listen }
    }

    fn home(&self) -> &Path {
        self.dir.path()
    }

    fn set(&self, cmd: &mut Command) {
        let tools = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/support");
        cmd.env("HOME", self.home())
            .env("LOADMASTER_HOME", self.home().join("state"))
            .env("HF_HUB_CACHE", self.home().join("hub"))
            .env("OLLAMA_MODELS", self.home().join("ollama"))
            .env("HF_ENDPOINT", &self.hub)
            .env("LOADMASTER_OLLAMA_REGISTRY", "http://127.0.0.1:9")
            .env("LM_TEST_BIN", BIN)
            .env(
                "PATH",
                format!("{}:/usr/bin:/bin:/usr/sbin:/sbin", tools.display()),
            )
            .env_remove("NO_COLOR")
            .env_remove("LOADMASTER_STATE_DB")
            .env_remove("LOADMASTER_LOG")
            .env_remove("HF_HOME")
            .env_remove("HF_TOKEN")
            .current_dir(self.home());
    }

    fn tui(&self) -> Tty {
        Tty::start(BIN, &["tui", "--hw-file", "hw.json"], (80, 24), |c| {
            self.set(c)
        })
    }
}

/// No server stays behind, also when a test fails.
impl Drop for Machine {
    fn drop(&mut self) {
        let mut down = Command::new(BIN);
        self.set(&mut down);
        let _ = down.arg("down").output();
    }
}

/// Press a key that the screen names with what it does: `Enter open`, `[1 Find`, `u starts`.
#[track_caller]
fn press_shown(t: &mut Tty, hint: &str, key: &str) {
    t.wait_for(hint);
    t.send(key);
}

/// A new user finds, downloads, adds and serves a model. Nobody told them a key: each one is
/// on the screen, with what it does, when it is pressed.
#[test]
fn a_new_user_serves_a_model_with_the_keys_on_the_screen() {
    let mut fake = hub::Hub::default();
    fake.repos.insert(
        "fx/qwen3-8b-GGUF".into(),
        hub::Repo {
            files: vec![(
                "Qwen3-8B-Q4_K_M.gguf".into(),
                hub::fixture("qwen3-8b/Qwen3-8B-Q4_K_M.gguf"),
            )],
            ..Default::default()
        },
    );
    let m = Machine::new(hub::serve(fake).0);
    let mut t = m.tui();
    t.wait_for("No model on this machine yet");
    press_shown(&mut t, "Press 1 for Find", "1");
    press_shown(&mut t, "press / and type a name, hf://org/repo", "/");
    t.wait_for("Enter search");
    t.send("hf://fx/qwen3-8b-GGUF");
    press_shown(&mut t, "Enter search", "\r");
    t.wait_for("← recommended");
    press_shown(&mut t, "Enter download", "\r");
    t.wait_for("download it?");
    press_shown(&mut t, "y yes", "y");
    press_shown(&mut t, "press 2 for Library to use it", "2");
    t.wait_for("● GPU");
    press_shown(&mut t, "a adds it, then 3 serves it", "a");
    press_shown(&mut t, "press 3 to serve it", "3");
    t.wait_for("○ stopped");
    press_shown(&mut t, "u starts it", "u");
    t.wait_for("● serving");
    press_shown(&mut t, "Enter load", "\r");
    t.wait_for("● ready");
    // The address on the screen answers with the name on the screen.
    let screen = t.wait_for(&format!("http://{}/v1", m.listen));
    let name = "qwen3-8b-q4_k_m";
    assert!(screen.contains(name), "{screen}");
    let r = reqwest::blocking::Client::new()
        .post(format!("http://{}/v1/chat/completions", m.listen))
        .json(&serde_json::json!({"model": name, "messages": [{"role": "user", "content": "Hi"}]}))
        .send()
        .unwrap();
    assert_eq!(r.status().as_u16(), 200);

    press_shown(&mut t, "? all keys", "?");
    t.wait_for("quit; it asks first when work is running");
    press_shown(&mut t, "Esc close", "\x1b");
    t.wait_for("Enter load");
    t.send("q");
    let (status, _) = t.ends_within(Duration::from_secs(5));
    assert!(status.success(), "{status}");
    assert!(!t.is_taken());
    // The server goes on.
    assert!(reqwest::blocking::get(format!("http://{}/health", m.listen)).is_ok());
}
