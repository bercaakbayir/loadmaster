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
            .env("LM_TEST_CLIPBOARD", self.home().join("clipboard"))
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

    /// With one model in the directory `models`.
    fn with_model(self) -> Self {
        let file = hub::fixture("qwen3-8b/Qwen3-8B-Q4_K_M.gguf");
        std::fs::create_dir(self.home().join("models")).unwrap();
        std::fs::write(self.home().join("models/Qwen3-8B-Q4_K_M.gguf"), file).unwrap();
        self
    }

    /// The TUI with the models of [`Self::with_model`].
    fn tui_of_models(&self, set: impl FnOnce(&mut Command)) -> Tty {
        let args = ["tui", "--hw-file", "hw.json", "--path", "models"];
        let mut t = Tty::start(BIN, &args, (100, 30), |c| {
            self.set(c);
            set(c);
        });
        t.wait_for("● GPU");
        t
    }

    fn answers(&self) -> bool {
        reqwest::blocking::get(format!("http://{}/health", self.listen)).is_ok()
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
        tty::output(down.arg("down"));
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
    // Together with the next key it would be Alt and that key.
    t.wait_until("the keys are closed", |s| !s.contains("Esc close"));
    t.send("q");
    let (status, _) = t.ends_within(Duration::from_secs(5));
    assert!(status.success(), "{status}");
    assert!(!t.is_taken());
    // The server goes on.
    assert!(reqwest::blocking::get(format!("http://{}/health", m.listen)).is_ok());
}

/// The whole path in one session: find a model by its score, download, test and serve it, see
/// which project uses it, compare it with a second model, and remove that one, which nobody used.
#[test]
fn one_model_is_found_tested_served_and_compared_and_an_unused_one_goes() {
    let mut fake = hub::Hub::default();
    let small = "Qwen3.5-0.8B-Q4_K_M.gguf";
    for (repo, dir, file) in [
        ("unsloth/Qwen3-8B-GGUF", "qwen3-8b", "Qwen3-8B-Q4_K_M.gguf"),
        ("unsloth/Qwen3.5-0.8B-GGUF", "qwen3.5-0.8b", small),
    ] {
        let repo_of = hub::Repo {
            files: vec![(file.into(), hub::fixture(&format!("{dir}/{file}")))],
            tags: vec!["gguf".into()],
            ..Default::default()
        };
        fake.repos.insert(repo.into(), repo_of);
    }
    let m = Machine::new(hub::serve(fake).0);
    let mut card = loadmaster_hw::FakeHw::rtx_4090();
    card.0.gpus[0].bandwidth_bytes_s = Some(1_008_000_000_000);
    std::fs::write(
        m.home().join("hw.json"),
        serde_json::to_string(&card.0).unwrap(),
    )
    .unwrap();
    let mut t = Tty::start(BIN, &["tui", "--hw-file", "hw.json"], (140, 40), |c| {
        m.set(c);
        c.env("LM_TEST_RUNTIME_ARGS", "--speed 2000,120");
    });
    t.wait_for("No model on this machine yet");
    press_shown(&mut t, "Press 1 for Find", "1");
    // Find opens with the models that run here and their scores: no key, no search.
    let found = t.wait_for("2 of 2 repos");
    assert!(
        found.contains("SCORE") && found.contains("capability") && found.contains("GiB free"),
        "{found}"
    );
    for _ in 0..2 {
        press_shown(&mut t, "Enter quants", "\r");
        t.wait_for("← recommended");
        press_shown(&mut t, "Enter download", "\r");
        let question = t.wait_for("download it?");
        assert!(
            question.contains("GiB free,") && question.contains("after it"),
            "{question}"
        );
        press_shown(&mut t, "y yes", "y");
        t.wait_for("← recommended, on disk");
        press_shown(&mut t, "Esc back", "\x1b");
        t.wait_for("2 of 2 repos");
        t.send("\x1b[B");
    }

    // Library: test the larger model, which is the first one.
    t.send("2");
    t.wait_for("2 of 2");
    t.send("\x1b[H");
    press_shown(&mut t, "t test", "t");
    t.wait_for("test the model?");
    press_shown(&mut t, "y yes", "y");
    let result = t.wait_for("verdict: ");
    for part in ["load", "speed", "tools   pass", "output  pass"] {
        assert!(result.contains(part), "{result}");
    }
    press_shown(&mut t, "Esc close", "\x1b");
    t.wait_until("the result is closed", |s| !s.contains("Esc close"));

    // Serve it to two projects.
    t.send("a");
    press_shown(&mut t, "press 3 to serve it", "3");
    press_shown(&mut t, "u starts it", "u");
    t.wait_for("● serving");
    let http = reqwest::blocking::Client::new();
    for project in ["shop", "notes"] {
        let r = http
            .post(format!("http://{}/v1/chat/completions", m.listen))
            .header("X-Loadmaster-Project", project)
            .json(&serde_json::json!({"model": "qwen3-8b-q4_k_m",
                "messages": [{"role": "user", "content": "Hi"}]}))
            .send()
            .unwrap();
        assert_eq!(r.status().as_u16(), 200);
    }
    t.wait_for("projects notes (1), shop (1)");
    // The server writes the last of the history when it stops.
    press_shown(&mut t, "d stop", "d");
    press_shown(&mut t, "y yes", "y");
    t.wait_for("○ stopped");

    // History: a row for each project and its model.
    t.send("4");
    press_shown(&mut t, "p by project", "p");
    t.wait_for("history · by project");
    t.wait_until("a row for each project", |s| {
        ["shop", "notes"].iter().all(|p| {
            let mut rows = s.lines().filter(|l| l.contains("qwen3-8b-q4_k_m"));
            rows.any(|l| l.contains(p))
        })
    });

    // Compare: the numbers of the test, a chart, and no number for the model without a test.
    t.send("2");
    t.wait_for("2 of 2");
    t.send("\x1b[H \x1b[B ");
    press_shown(&mut t, "C compare the marked", "C");
    let compare = t.wait_for("further out is better");
    for text in ["compare · 2 models", "pass 7/7", "tool calls", "capability"] {
        assert!(compare.contains(text), "no {text} in:\n{compare}");
    }
    assert!(compare.contains("not tested: tool calls"), "{compare}");
    press_shown(&mut t, "Esc back", "\x1b");

    // Clean: only the model without a request is in the list of the unused ones, and it goes.
    press_shown(&mut t, "f show all", "fff");
    t.wait_for("1 of 2");
    let file = m
        .home()
        .join("hub/models--unsloth--Qwen3.5-0.8B-GGUF/snapshots")
        .join(hub::COMMIT)
        .join(small);
    assert!(file.exists());
    press_shown(&mut t, "D remove", "D");
    let question = t.wait_for("remove these files?");
    assert!(question.contains(small), "{question}");
    press_shown(&mut t, "y yes", "y");
    t.wait_for("0 of 1");
    assert!(!file.exists());
    t.send("q");
    let (status, _) = t.ends_within(Duration::from_secs(5));
    assert!(status.success(), "{status}");
}

/// Serve tells what a client needs, also of a server that this TUI did not start, and the
/// line that it copies works in a shell.
#[test]
fn a_server_from_another_terminal_shows_and_its_curl_line_works() {
    let m = Machine::new("http://127.0.0.1:9".into()).with_model();
    let mut first = m.tui_of_models(|_| {});
    first.send("a");
    press_shown(&mut first, "press 3 to serve it", "3");
    first.wait_for("○ stopped");
    first.send("q");
    first.ends_within(Duration::from_secs(5));

    let log = std::fs::File::create(m.home().join("up.log")).unwrap();
    let mut up = Command::new(BIN);
    m.set(&mut up);
    up.args(["up", "--hw-file", "hw.json"])
        .stdin(std::process::Stdio::null())
        .stdout(log.try_clone().unwrap())
        .stderr(log);
    let mut up = tty::spawn(&mut up);
    let mut t = m.tui_of_models(|_| {});
    t.send("3");
    t.wait_for("● serving");
    t.wait_for(&format!("http://{}/v1", m.listen));
    let screen = t.wait_for("○ idle");
    let row = screen.lines().find(|l| l.contains("○ idle")).unwrap();
    assert!(
        row.contains("qwen3-8b-q4_k_m") && row.contains("chat") && row.contains("○ idle"),
        "{screen}"
    );
    press_shown(&mut t, "c copy curl", "c");
    t.wait_for("copied");
    let line = std::fs::read_to_string(m.home().join("clipboard")).unwrap();
    assert!(line.starts_with("curl http://"), "{line}");
    let out = tty::output(Command::new("sh").args(["-c", &line]));
    let answer: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert!(
        answer["choices"][0]["message"]["content"].is_string(),
        "{answer}"
    );
    t.wait_for("● ready");
    drop(t);
    let mut down = Command::new(BIN);
    m.set(&mut down);
    tty::output(down.arg("down"));
    up.wait().unwrap();
}

/// The Library lists the unused models, and removes one from its store after a question with
/// each file. A model of `models.lock` stays.
#[test]
fn an_unused_model_leaves_the_hugging_face_cache_and_a_locked_one_stays() {
    let m = Machine::new("http://127.0.0.1:9".into()).with_model();
    let repo = m.home().join("hub/models--fx--small-GGUF");
    let (blobs, snapshot) = (repo.join("blobs"), repo.join("snapshots/0123abcd"));
    for dir in [&blobs, &snapshot, &repo.join("refs")] {
        std::fs::create_dir_all(dir).unwrap();
    }
    let bytes = hub::fixture("qwen3.5-0.8b/Qwen3.5-0.8B-Q4_K_M.gguf");
    let sha = hub::sha(&bytes);
    std::fs::write(blobs.join(&sha), bytes).unwrap();
    std::fs::write(repo.join("refs/main"), "0123abcd").unwrap();
    let link = snapshot.join("Qwen3.5-0.8B-Q4_K_M.gguf");
    std::os::unix::fs::symlink(format!("../../blobs/{sha}"), &link).unwrap();

    let mut t = m.tui_of_models(|_| {});
    t.wait_for("2 of 2");
    t.wait_for("never through loadmaster");
    // The larger model is the first one. It goes into models.lock, so it cannot go.
    t.send("a");
    t.wait_for("◆ in models.lock");
    press_shown(&mut t, "D remove", "D");
    t.wait_for("is in models.lock as");
    assert!(m.home().join("models/Qwen3-8B-Q4_K_M.gguf").exists());

    press_shown(&mut t, "f show all", "fff");
    t.wait_for("no request in 30 days");
    t.send("\x1b[B");
    t.wait_until("the other model is selected", |s| {
        s.lines().any(|l| l.contains('▌') && l.contains("0.8B"))
    });
    press_shown(&mut t, "D remove", "D");
    // The terminal can have a part of the question only.
    t.wait_until("the whole question", |s| {
        ["remove these files?", "frees", "There is no undo"]
            .iter()
            .all(|w| s.contains(w))
    });
    assert!(link.exists());
    press_shown(&mut t, "y yes", "y");
    t.wait_for("1 of 1");
    assert!(!link.exists() && !blobs.join(&sha).exists());
    assert!(m.home().join("models/Qwen3-8B-Q4_K_M.gguf").exists());
    t.send("q");
    let (status, _) = t.ends_within(Duration::from_secs(5));
    assert!(status.success(), "{status}");
}

/// How the TUI is told to end.
#[derive(Clone, Copy, Debug, PartialEq)]
enum End {
    Term,
    Hup,
    /// The window closes. The system tells it with a SIGHUP.
    Closed,
    /// The same without the signal, as for a program that has no controlling terminal.
    ClosedSilently,
    /// SIGTERM while the terminal takes no text.
    Stuck,
}

const ENDS: [End; 5] = [
    End::Term,
    End::Hup,
    End::Closed,
    End::ClosedSilently,
    End::Stuck,
];

/// The processes that `parent` started.
fn children(parent: u32) -> Vec<u32> {
    let out = tty::output(Command::new("ps").args(["-axo", "pid=,ppid="]));
    let text = String::from_utf8(out.stdout).unwrap();
    text.lines()
        .filter_map(|l| {
            let mut n = l.split_whitespace().map(|n| n.parse::<u32>().unwrap());
            let (pid, ppid) = (n.next()?, n.next()?);
            (ppid == parent).then_some(pid)
        })
        .collect()
}

fn runs(pid: u32) -> bool {
    let pid = pid.to_string();
    let out = tty::output(Command::new("ps").args(["-o", "stat=", "-p", &pid]));
    let stat = String::from_utf8(out.stdout).unwrap();
    !stat.trim().is_empty() && !stat.contains('Z')
}

/// End the TUI in one way: it is gone in a second, and gives the terminal back.
#[track_caller]
fn ends(t: &mut Tty, end: End) {
    match end {
        End::Term => t.signal("-TERM"),
        End::Hup => t.signal("-HUP"),
        End::Closed | End::ClosedSilently => t.close(),
        End::Stuck => {
            t.stop_reading();
            // Text for the whole screen again and again: more than the terminal keeps.
            for _ in 0..60 {
                t.send("\t");
                std::thread::sleep(Duration::from_millis(10));
            }
            t.signal("-TERM");
        }
    }
    println!("{end:?}");
    let (_, time) = t.ends_within(Duration::from_secs(1));
    println!("{end:?}: {time:?}");
    std::thread::sleep(Duration::from_millis(50));
    match end {
        End::Term | End::Hup => assert!(!t.is_taken(), "{end:?} left the terminal taken"),
        // It took no text, so it was not told to show its first screen again.
        End::Stuck => assert!(!t.is_raw(), "the keys still come without Enter"),
        End::Closed | End::ClosedSilently => {}
    }
}

/// For each way to end: a TUI on a new machine that does `work`, then its end.
fn ends_while(hub: impl Fn() -> String + Sync, args: &str, work: impl Fn(&mut Tty) + Sync) {
    std::thread::scope(|s| {
        for end in ENDS {
            let (hub, work) = (&hub, &work);
            s.spawn(move || {
                let m = Machine::new(hub()).with_model();
                let mut t = m.tui_of_models(|c| {
                    c.env("LM_TEST_RUNTIME_ARGS", args);
                    if end == End::ClosedSilently {
                        c.env(tty::NO_HANGUP, "1");
                    }
                });
                work(&mut t);
                let had = children(t.child.id());
                ends(&mut t, end);
                std::thread::sleep(Duration::from_millis(100));
                for pid in had {
                    assert!(!runs(pid), "{end:?} left the process {pid}");
                }
            });
        }
    });
}

#[test]
fn it_ends_in_a_second_with_nothing_to_do() {
    ends_while(|| "http://127.0.0.1:9".into(), "", |_| {});
}

#[test]
fn it_ends_in_a_second_while_a_search_runs() {
    // It takes the connection and never answers.
    let silent = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", silent.local_addr().unwrap());
    ends_while(
        || url.clone(),
        "",
        |t| {
            t.send("1/qwen\r");
            t.wait_for("searching and reading headers");
        },
    );
}

#[test]
fn it_ends_in_a_second_while_a_download_runs() {
    let hub = || {
        let mut fake = hub::Hub {
            stall: true,
            ..Default::default()
        };
        let file = (
            "Qwen3-8B-Q4_K_M.gguf".into(),
            hub::fixture("qwen3-8b/Qwen3-8B-Q4_K_M.gguf"),
        );
        let repo = hub::Repo {
            files: vec![file],
            ..Default::default()
        };
        fake.repos.insert("fx/qwen3-8b-GGUF".into(), repo);
        hub::serve(fake).0
    };
    ends_while(hub, "", |t| {
        t.send("1/hf://fx/qwen3-8b-GGUF\r");
        t.wait_for("← recommended");
        t.send("\r");
        press_shown(t, "download it?", "y");
        t.wait_for("K stops it");
    });
}

/// A bench has a runtime of its own, which ends with the TUI.
#[test]
fn it_ends_in_a_second_while_a_bench_runs_and_leaves_no_runtime() {
    ends_while(
        || "http://127.0.0.1:9".into(),
        "--load-delay 60",
        |t| {
            press_shown(t, "b bench", "b");
            press_shown(t, "measure the speed?", "y");
            t.wait_for("loading");
            let start = std::time::Instant::now();
            while children(t.child.id()).is_empty() {
                assert!(start.elapsed() < Duration::from_secs(10), "no runtime");
                std::thread::sleep(Duration::from_millis(20));
            }
        },
    );
}

#[test]
fn the_server_goes_on_when_the_tui_that_started_it_is_ended() {
    std::thread::scope(|s| {
        for end in ENDS {
            s.spawn(move || {
                let m = Machine::new("http://127.0.0.1:9".into()).with_model();
                let mut t = m.tui_of_models(|c| {
                    if end == End::ClosedSilently {
                        c.env(tty::NO_HANGUP, "1");
                    }
                });
                t.send("a");
                press_shown(&mut t, "press 3 to serve it", "3");
                press_shown(&mut t, "u starts it", "u");
                t.wait_for("● serving");
                press_shown(&mut t, "Enter load", "\r");
                t.wait_for("● ready");
                ends(&mut t, end);
                std::thread::sleep(Duration::from_millis(500));
                assert!(m.answers(), "{end:?} stopped the server");
            });
        }
    });
}
