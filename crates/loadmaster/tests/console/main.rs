#![cfg(unix)]
//! What `loadmaster up` prints while it runs (ADR 0030), with fake runtimes: to a file, with
//! `--quiet`, to a reader that never reads, and on a pseudo-terminal.

mod events;
mod stop;

use std::io::Read;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use loadmaster_hw::{FakeHw, GIB};
use reqwest::blocking::Response;

const BIN: &str = env!("CARGO_BIN_EXE_loadmaster");
const PROMPT: &str = "zebracorn umbrella sentence";
/// A runtime that loads in one second and answers at 50 tokens/s.
const PACED: &str = "--pace --speed 2000,50 --load-delay 1";

struct Env {
    dir: tempfile::TempDir,
    lock: PathBuf,
    base: String,
}

/// Stops `loadmaster up` (SIGTERM, so it stops its runtimes) if the test panics.
struct Up(Child);

impl Drop for Up {
    fn drop(&mut self) {
        if self.0.try_wait().ok().flatten().is_none() {
            self.signal("-TERM");
            let _ = self.0.wait();
        }
    }
}

impl Up {
    fn signal(&self, name: &str) {
        let pid = self.0.id().to_string();
        let _ = Command::new("kill").args([name, &pid]).status();
    }

    fn ends_well(&mut self) {
        let start = Instant::now();
        loop {
            if let Some(status) = self.0.try_wait().unwrap() {
                assert!(status.success(), "{status}");
                return;
            }
            assert!(start.elapsed() < Duration::from_secs(20), "never ended");
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}

fn client() -> reqwest::blocking::Client {
    reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()
        .unwrap()
}

impl Env {
    /// `alpha` and `beta` do not fit together. They answer at 50 tokens/s after a load of
    /// one second. `broken` crashes at once.
    fn new() -> Self {
        Self::with(&format!("exec {BIN} __fake-runtime {PACED} \"$@\""))
    }

    /// The same, with another script that runs `alpha` and `beta`.
    fn with(runtime: &str) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let script = |name: &str, body: &str| {
            let p = dir.path().join(name);
            std::fs::write(&p, format!("#!/bin/sh\n{body}\n")).unwrap();
            std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
            p
        };
        let good = script("good.sh", runtime);
        let broken = script("broken.sh", "exit 1");
        let model = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/gguf/qwen3-8b/Qwen3-8B-Q4_K_M.gguf");
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut snap = FakeHw::rtx_4090().0;
        snap.gpus[0].usable_bytes = 12 * GIB;
        std::fs::write(
            dir.path().join("hw.json"),
            serde_json::to_string(&snap).unwrap(),
        )
        .unwrap();
        let mut text = format!(
            "version = 1\n\n[host]\ngpu = \"NVIDIA GeForce RTX 4090\"\nvram_gb = 24.0\nheadroom_gb = 1.0\n\n[proxy]\nlisten = \"127.0.0.1:{port}\"\nidle_unload_s = 0\nload_timeout_s = 20\n\n"
        );
        for (name, bin, gb) in [
            ("alpha", &good, 10.0),
            ("beta", &good, 10.0),
            ("broken", &broken, 1.5),
        ] {
            text += &format!(
                "[[model]]\nname = \"{name}\"\nsource = \"{}\"\nruntime = \"llama.cpp\"\nruntime_bin = \"{}\"\nctx = 4096\nfootprint_gb = {gb:.1}\nflags = [\"--name\", \"{name}\", \"-np\", \"1\"]\n\n",
                model.display(),
                bin.display()
            );
        }
        let lock = dir.path().join("models.lock");
        std::fs::write(&lock, text).unwrap();
        Env {
            dir,
            lock,
            base: format!("http://127.0.0.1:{port}"),
        }
    }

    fn up(&self, args: &[&str], stderr: Stdio) -> Up {
        self.start(Command::new(BIN), args, stderr)
    }

    /// `up` through `program`, in a process group of its own: a signal to that group goes to
    /// the processes that Ctrl-C in a terminal reaches.
    fn start(&self, mut program: Command, args: &[&str], stderr: Stdio) -> Up {
        let up = program
            .process_group(0)
            .arg("up")
            .args(args)
            .args(["--lock", self.lock.to_str().unwrap(), "--hw-file"])
            .arg(self.dir.path().join("hw.json"))
            .env("LOADMASTER_HOME", self.dir.path())
            .env("TERM", "xterm-256color")
            .env_remove("NO_COLOR")
            .env_remove("LOADMASTER_STATE_DB")
            .env_remove("LOADMASTER_LOG")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(stderr)
            .spawn()
            .unwrap();
        let up = Up(up);
        let start = Instant::now();
        while client()
            .get(format!("{}/health", self.base))
            .send()
            .is_err()
        {
            assert!(start.elapsed() < Duration::from_secs(20), "never came up");
            std::thread::sleep(Duration::from_millis(50));
        }
        up
    }

    fn log(&self) -> std::fs::File {
        std::fs::File::create(self.dir.path().join("up.log")).unwrap()
    }

    fn printed(&self) -> String {
        std::fs::read_to_string(self.dir.path().join("up.log")).unwrap()
    }

    /// The line with the split of memory once only `model` is loaded, and ready.
    fn memory_line(&self, model: &str) -> String {
        let start = Instant::now();
        loop {
            let text = self.printed();
            let part = format!("  memory      {model} ");
            let mut lines = text.lines();
            if let Some(l) = lines.find(|l| l.contains(&part) && !l.contains("(loading)")) {
                return l.to_owned();
            }
            assert!(start.elapsed() < Duration::from_secs(20), "{text}");
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    fn ask(&self, model: &str, max_tokens: u32, prompt: &str) -> Response {
        client()
            .post(format!("{}/v1/chat/completions", self.base))
            .json(
                &serde_json::json!({ "model": model, "stream": true, "max_tokens": max_tokens,
                "messages": [{ "role": "user", "content": prompt }] }),
            )
            .send()
            .unwrap()
    }

    fn down(&self) {
        let o = Command::new(BIN)
            .args(["down", "--lock", self.lock.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(o.status.success());
    }
}

/// `text` has each of `wanted`, in this order, each on a line of its own.
fn in_order(text: &str, wanted: &[&str]) {
    let mut lines = text.lines();
    for w in wanted {
        assert!(
            lines.any(|l| l.contains(w)),
            "no `{w}` (in this order) in:\n{text}"
        );
    }
}

#[test]
fn a_run_without_a_terminal_prints_one_plain_line_per_event() {
    let env = Env::new();
    let mut up = env.up(&[], env.log().into());

    // alpha loads and answers. While it answers, a request for beta waits for it, and then
    // alpha is evicted.
    let first = env.ask("alpha", 100, PROMPT);
    let mut second = env.ask("beta", 20, PROMPT);
    let mut bytes = Vec::new();
    second.read_to_end(&mut bytes).unwrap();
    assert!(bytes.ends_with(b"data: [DONE]\n\n"));
    assert!(first.bytes().unwrap().ends_with(b"data: [DONE]\n\n"));
    // Refused: a name that is not in the lockfile, and a prompt that is too long.
    assert_eq!(env.ask("nope", 1, PROMPT).status(), 404);
    assert_eq!(env.ask("beta", 1, &PROMPT.repeat(1000)).status(), 400);
    // The split of memory follows with the next sample.
    let memory = env.memory_line("beta");
    // Swap back by hand, and stop a model.
    for path in ["swap/alpha", "unload/alpha"] {
        let r = client()
            .post(format!("{}/loadmaster/{path}", env.base))
            .send()
            .unwrap();
        assert_eq!(r.status(), 200);
    }
    // A runtime that crashes: three restarts, then the model has failed.
    assert_eq!(env.ask("broken", 1, PROMPT).status(), 502);
    env.ask("alpha", 1, PROMPT).bytes().unwrap();
    env.down();
    up.ends_well();

    let text = env.printed();
    let url = &env.base;
    in_order(
        &text,
        &[
            &format!("loadmaster: serving 3 models on {url}"),
            "  alpha       ctx 4096    9.0 GiB planned",
            "memory  11.0 GiB budget on NVIDIA GeForce RTX 4090",
            "now     no model is loaded yet; a model loads on its first request",
            "lm status --lock ",
            &format!("curl {url}/v1/chat/completions "),
            "  alpha       loading for a request · 9.0 GiB planned",
            "  alpha       request waits · the model is loading",
            "  alpha       ready · loaded in ",
            "  beta        request waits · alpha must finish 1 request and unload first",
            "  alpha       finished · 100 tokens · 50.0 tok/s · first token ",
            "  alpha       unloading · evicted to make room for beta",
            "  beta        loading for a request",
            "  beta        ready",
            "  beta        finished · 20 tokens",
            "  nope        request refused · not in models.lock",
            "  beta        request refused · the prompt is about 6750 tokens, the context is 4096",
            "  beta        unloading · evicted to make room for alpha",
            "  alpha       loading for a swap command",
            "  alpha       unloading · an unload command",
            "  broken      crashed · exited before ready (exit code 1) · restart 1 of 3 in 1 s · log ",
            "  broken      failed · ",
            "  broken      request refused · the model failed: ",
            "  loadmaster  stopping · lm down",
            "  alpha       unloading · the server stops",
            "loadmaster: stopped",
        ],
    );
    assert!(
        memory.ends_with(" GiB · budget 11.00 GiB, 2.00 GiB left by plan"),
        "{memory}"
    );
    // Plain text: no escape code, no carriage return, no live line, and nothing twice.
    assert!(!text.contains(['\x1b', '\r']), "{text}");
    assert!(!text.contains("waiting for requests on"), "{text}");
    assert_eq!(text.matches("restart 1 of 3").count(), 1, "{text}");
    // Never a word of a prompt or an answer.
    assert!(!text.contains("zebracorn") && !text.contains("tok tok"));
    // Each event has the time of day.
    let event = text.lines().find(|l| l.contains("ready ·")).unwrap();
    let time: Vec<&str> = event[..8].split(':').collect();
    assert!(time.len() == 3 && time.iter().all(|t| t.parse::<u8>().is_ok()));
}

#[test]
fn a_preloaded_model_is_announced_as_loading() {
    let env = Env::new();
    let text = std::fs::read_to_string(&env.lock).unwrap();
    std::fs::write(
        &env.lock,
        text + "[[group]]\nname = \"desk\"\nmodels = [\"alpha\", \"broken\"]\n",
    )
    .unwrap();
    let mut up = env.up(&["--group", "desk"], env.log().into());
    let start = Instant::now();
    while !env.printed().contains("ready ·") {
        assert!(start.elapsed() < Duration::from_secs(20));
        std::thread::sleep(Duration::from_millis(50));
    }
    env.down();
    up.ends_well();
    let text = env.printed();
    in_order(
        &text,
        &[
            "now     loading alpha, broken (group desk)",
            "the other models load on their first request",
            "alpha       loading for group desk",
            "alpha       ready",
        ],
    );
    assert!(!text.contains("no model is loaded"), "{text}");
}

#[test]
fn quiet_keeps_the_address_and_the_problems() {
    let env = Env::new();
    let mut up = env.up(&["--quiet"], env.log().into());
    env.ask("alpha", 2, PROMPT).bytes().unwrap();
    // Longer than the time to the next sample, which has a memory line without `--quiet`.
    std::thread::sleep(Duration::from_millis(2500));
    assert_eq!(env.ask("nope", 1, PROMPT).status(), 404);
    env.down();
    up.ends_well();
    let text = env.printed();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 2, "{text}");
    assert_eq!(
        lines[0],
        format!("loadmaster: serving 3 models on {}", env.base)
    );
    assert!(lines[1].ends_with("nope        request refused · not in models.lock"));
}

/// Nobody reads stderr, and `-vv` fills its pipe: requests are served as always, and the
/// server still stops.
#[test]
fn a_reader_that_never_reads_does_not_hold_up_serving() {
    let env = Env::new();
    let mut up = env.up(&["-vv"], Stdio::piped());
    env.ask("alpha", 1, PROMPT).bytes().unwrap();
    let http = client();
    for _ in 0..1500 {
        let r = http
            .post(format!("{}/v1/chat/completions", env.base))
            .body(r#"{"model":"a-model-that-is-not-there"}"#)
            .send()
            .unwrap();
        assert_eq!(r.status(), 404);
    }
    let body = env.ask("alpha", 5, PROMPT).bytes().unwrap();
    assert!(body.ends_with(b"data: [DONE]\n\n"));
    env.down();
    up.ends_well();
    // And the pipe was full: what is in it is not all that there was to say.
    let mut text = Vec::new();
    let mut pipe = up.0.stderr.take().unwrap();
    pipe.read_to_end(&mut text).unwrap();
    assert!(!String::from_utf8_lossy(&text).contains("loadmaster: stopped"));
}

/// The terminal is gone (its end is closed): serving goes on.
#[test]
fn a_closed_stderr_does_not_stop_the_server() {
    let env = Env::new();
    let mut up = env.up(&[], Stdio::piped());
    drop(up.0.stderr.take());
    for _ in 0..3 {
        let body = env.ask("alpha", 2, PROMPT).bytes().unwrap();
        assert!(body.ends_with(b"data: [DONE]\n\n"));
    }
    env.down();
    up.ends_well();
}

/// The screen after `bytes`: each line as the terminal shows it at the end, and every state
/// that the last line went through. Knows the codes that `up` uses and no others.
fn screen(bytes: &str) -> (Vec<String>, Vec<String>) {
    let (mut lines, mut line, mut live) = (Vec::new(), String::new(), Vec::new());
    let mut rest = bytes;
    while let Some(c) = rest.chars().next() {
        if let Some(r) = rest.strip_prefix("\r\x1b[2K") {
            live.push(std::mem::take(&mut line));
            rest = r;
        } else if let Some(r) = rest.strip_prefix("\r\n") {
            lines.push(std::mem::take(&mut line));
            rest = r;
        } else if let Some(r) = rest.strip_prefix("\x1b[") {
            let end = r.find('m').expect("only colour codes");
            assert!(
                r[..end].chars().all(|c| c.is_ascii_digit() || c == ';'),
                "an unknown code: {:?}",
                &r[..end]
            );
            rest = &r[end + 1..];
        } else {
            assert!(!c.is_control(), "{c:?} in {line:?}");
            line.push(c);
            rest = &rest[c.len_utf8()..];
        }
    }
    lines.push(line);
    (lines, live)
}

/// A new pseudo-terminal, `columns` wide: the end for the program, and what it wrote there.
fn terminal(columns: u16) -> (std::fs::File, std::thread::JoinHandle<String>) {
    use rustix::pty::{OpenptFlags, grantpt, openpt, ptsname, unlockpt};
    let pty = openpt(OpenptFlags::RDWR | OpenptFlags::NOCTTY).unwrap();
    grantpt(&pty).unwrap();
    unlockpt(&pty).unwrap();
    let name = ptsname(&pty, Vec::new()).unwrap().into_string().unwrap();
    let tty = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(name)
        .unwrap();
    let mut size = rustix::termios::tcgetwinsize(&tty).unwrap();
    (size.ws_col, size.ws_row) = (columns, 24);
    rustix::termios::tcsetwinsize(&tty, size).unwrap();
    let reader = std::thread::spawn(move || {
        let (mut file, mut all) = (std::fs::File::from(pty), Vec::new());
        let mut buf = [0; 4096];
        // Linux ends with an error when the last writer closes, macOS with 0.
        while let Ok(n @ 1..) = file.read(&mut buf) {
            all.extend_from_slice(&buf[..n]);
        }
        String::from_utf8(all).unwrap()
    });
    (tty, reader)
}

#[test]
fn a_terminal_gets_a_live_line_under_the_events() {
    let env = Env::new();
    let (tty, reader) = terminal(60);
    // `-v` too: log lines go above the live line like events.
    let mut up = env.up(&["-v"], tty.into());
    std::thread::sleep(Duration::from_millis(500));
    env.ask("alpha", 50, PROMPT).bytes().unwrap();
    std::thread::sleep(Duration::from_millis(3000));
    up.signal("-INT");
    up.ends_well();
    let (lines, live) = screen(&reader.join().unwrap());

    let shown = |want: &str| {
        assert!(
            live.iter().any(|l| l.starts_with(want)),
            "no `{want}` in {live:#?}"
        );
    };
    shown("idle · no model loaded · waiting for requests on http://1");
    shown("loading alpha · 0.");
    shown("alpha generating · ");
    // Measured: the fake runtime is a small process, not the planned 9 GiB. Its size depends on
    // the platform.
    let measured = |l: &String| {
        l.starts_with("ready · alpha 0.") && l.ends_with(" GiB · waiting for requests")
    };
    assert!(live.iter().any(measured), "no measured memory in {live:#?}");
    // Never wider than the terminal, and the terminal is clean at the end.
    assert!(live.iter().all(|l| l.chars().count() < 60), "{live:#?}");
    assert_eq!(lines.last().unwrap(), "", "{lines:#?}");
    // No event or log line has a piece of the live line in it.
    let text = lines.join("\n");
    in_order(
        &text,
        &[
            "alpha       loading for a request",
            "alpha       ready",
            "alpha       finished · 50 tokens",
            "loadmaster  stopping · Ctrl-C",
            "loadmaster: stopped",
        ],
    );
    assert!(text.contains(" DEBUG "), "{text}");
    for piece in ["waiting for requests on", "generating ·", "loading alpha ·"] {
        assert!(!text.contains(piece), "`{piece}` in:\n{text}");
    }
}
