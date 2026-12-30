//! How `up` stops (ADR 0031): quickly, with a word about what it waits for, a clean
//! terminal, and no runtime left behind.

use super::*;

/// A server on a pseudo-terminal with `alpha` loaded.
struct Run {
    env: Env,
    up: Up,
    reader: std::thread::JoinHandle<String>,
    /// The process group of alpha's runtime.
    runtime: String,
}

/// The processes in a group.
fn members(group: &str) -> String {
    let o = Command::new("pgrep").args(["-g", group]).output().unwrap();
    String::from_utf8(o.stdout).unwrap()
}

/// A runtime with a parent script. Neither ends on SIGTERM.
fn stubborn(flags: &str) -> String {
    format!("trap '' TERM\n{BIN} __fake-runtime {flags} \"$@\"")
}

impl Run {
    fn new(env: Env) -> Run {
        let (tty, reader) = terminal(150);
        let up = env.up(&[], tty.into());
        let r = client()
            .post(format!("{}/loadmaster/swap/alpha", env.base))
            .send()
            .unwrap();
        assert_eq!(r.status(), 200);
        let r = client().get(format!("{}/loadmaster/status", env.base));
        let status: serde_json::Value = r.send().unwrap().json().unwrap();
        let runtime = status[0]["pid"].to_string();
        assert!(!members(&runtime).is_empty(), "{status}");
        Run {
            env,
            up,
            reader,
            runtime,
        }
    }

    /// What Ctrl-C in the terminal does: SIGINT for every process in front.
    fn ctrl_c(&self) {
        let group = format!("-{}", self.up.0.id());
        let kill = Command::new("kill").args(["-INT", "--", &group]).status();
        assert!(kill.unwrap().success());
    }

    /// Send a request on another thread, and wait until its response runs.
    fn ask(&self, max_tokens: u32) -> std::thread::JoinHandle<Result<String, String>> {
        let (url, body) = (
            format!("{}/v1/chat/completions", self.env.base),
            serde_json::json!({ "model": "alpha", "stream": true, "max_tokens": max_tokens,
                "messages": [{ "role": "user", "content": PROMPT }] }),
        );
        let answer = std::thread::spawn(move || {
            let r = client().post(url).json(&body).send();
            r.and_then(|r| r.text()).map_err(|e| e.to_string())
        });
        std::thread::sleep(Duration::from_millis(600));
        answer
    }

    /// Wait for the end. Returns the lines on the screen and the states of the live line.
    fn ends(mut self) -> (String, Vec<String>) {
        self.up.ends_well();
        assert_eq!(members(&self.runtime), "", "a runtime is left");
        let (lines, live) = screen(&self.reader.join().unwrap());
        assert_eq!(lines.last().unwrap(), "", "the terminal is not clean");
        let text = lines.join("\n");
        assert!(text.ends_with("loadmaster: stopped\n"), "{text}");
        (text, live)
    }
}

fn between(from: Instant, min: f64, max: f64) {
    let took = from.elapsed().as_secs_f64();
    assert!((min..max).contains(&took), "took {took:.2} s");
}

#[test]
fn ctrl_c_while_idle_stops_at_once() {
    let run = Run::new(Env::new());
    let start = Instant::now();
    run.ctrl_c();
    let (text, _) = run.ends();
    between(start, 0.0, 3.0);
    in_order(
        &text,
        &[
            "loadmaster  stopping · Ctrl-C",
            "alpha       unloading · the server stops",
        ],
    );
    assert!(!text.contains("waits up to"), "{text}");
}

#[test]
fn ctrl_c_lets_a_response_finish_and_refuses_the_rest() {
    let run = Run::new(Env::new());
    // Two seconds of tokens.
    let answer = run.ask(100);
    let base = run.env.base.clone();
    let waiting = std::thread::spawn(move || {
        client()
            .post(format!("{base}/v1/chat/completions"))
            .json(&serde_json::json!({ "model": "beta", "messages": [] }))
            .send()
            .map(|r| (r.status().as_u16(), r.text().unwrap()))
    });
    std::thread::sleep(Duration::from_millis(300));
    let start = Instant::now();
    run.ctrl_c();
    let (status, body) = waiting.join().unwrap().unwrap();
    assert!(
        status == 503 && body.contains("shutting_down"),
        "{status} {body}"
    );
    between(start, 0.0, 0.8);
    // The server takes no new request.
    let new = client().get(format!("{}/health", run.env.base)).send();
    assert!(new.is_err(), "{new:?}");
    let answer = answer.join().unwrap().unwrap();
    assert!(answer.ends_with("data: [DONE]\n\n"), "{answer}");
    let (text, live) = run.ends();
    between(start, 0.5, 4.5);
    in_order(
        &text,
        &[
            "loadmaster  stopping · Ctrl-C · 1 waiting request refused · waits up to 5 s for 1 response · a second Ctrl-C stops at once",
            "alpha       finished · 100 tokens",
            "alpha       unloading · the server stops",
        ],
    );
    let waits = |l: &String| {
        l.starts_with("stopping · waits ") && l.contains(" more · Ctrl-C stops at once · alpha ")
    };
    assert!(live.iter().any(waits), "{live:#?}");
}

#[test]
fn a_response_that_hangs_is_cut_at_the_limit() {
    let run = Run::new(Env::with(&stubborn("--reply-delay 600")));
    let answer = run.ask(1);
    let start = Instant::now();
    run.ctrl_c();
    let answer = answer.join().unwrap().unwrap();
    assert!(answer.contains("shutting_down"), "{answer}");
    between(start, 4.9, 6.5);
    let (text, _) = run.ends();
    // The runtime ignores SIGTERM too: 5 s for the response, 3 s for the runtime.
    between(start, 7.8, 10.0);
    in_order(
        &text,
        &[
            "loadmaster  5 s are over · 1 response cut",
            "alpha       cut · the server stopped",
        ],
    );
}

#[test]
fn a_second_ctrl_c_stops_everything_at_once() {
    let run = Run::new(Env::with(&stubborn(PACED)));
    let answer = run.ask(5000);
    run.ctrl_c();
    std::thread::sleep(Duration::from_millis(500));
    let start = Instant::now();
    run.ctrl_c();
    // The client sees that its response is not whole.
    assert!(answer.join().unwrap().is_err());
    let (text, _) = run.ends();
    between(start, 0.0, 1.5);
    in_order(
        &text,
        &[
            "loadmaster  stopping · Ctrl-C · waits up to 5 s for 1 response",
            "loadmaster  stopping at once · Ctrl-C · 1 response cut",
            "alpha       cut · the server stopped",
        ],
    );
}

#[test]
fn sigterm_lets_a_response_finish() {
    let run = Run::new(Env::new());
    let answer = run.ask(80);
    let start = Instant::now();
    run.up.signal("-TERM");
    let answer = answer.join().unwrap().unwrap();
    assert!(answer.ends_with("data: [DONE]\n\n"), "{answer}");
    let (text, _) = run.ends();
    between(start, 0.3, 4.5);
    in_order(
        &text,
        &["stopping · SIGTERM · waits up to 5 s for 1 response · Ctrl-C stops at once"],
    );
}

#[test]
fn a_model_that_loads_does_not_hold_the_stop() {
    let run = Run::new(Env::with(&stubborn("--load-delay 1")));
    // `beta` takes the place of `alpha`, which ignores SIGTERM.
    let base = run.env.base.clone();
    let swap = std::thread::spawn(move || {
        let url = format!("{base}/loadmaster/swap/beta");
        client().post(url).send().unwrap().status().as_u16()
    });
    std::thread::sleep(Duration::from_millis(300));
    let start = Instant::now();
    run.ctrl_c();
    assert_eq!(swap.join().unwrap(), 503);
    run.ends();
    between(start, 2.0, 5.0);
}

#[test]
fn a_closed_terminal_stops_the_server_but_not_under_nohup() {
    let run = Run::new(Env::new());
    run.up.signal("-HUP");
    // Twice, as some terminals do: that is no second Ctrl-C.
    run.up.signal("-HUP");
    let (text, _) = run.ends();
    in_order(&text, &["loadmaster  stopping · the terminal closed"]);

    let env = Env::new();
    let mut nohup = Command::new("sh");
    nohup.args(["-c", "trap '' HUP; exec \"$0\" \"$@\"", BIN]);
    let mut up = env.start(nohup, &[], env.log().into());
    up.signal("-HUP");
    let body = env.ask("alpha", 2, PROMPT).bytes().unwrap();
    assert!(body.ends_with(b"data: [DONE]\n\n"));
    env.down();
    up.ends_well();
}

#[test]
fn down_says_what_the_server_waits_for() {
    let run = Run::new(Env::new());
    let answer = run.ask(80);
    let o = Command::new(BIN)
        .args(["down", "--lock", run.env.lock.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(o.status.success());
    assert_eq!(
        String::from_utf8(o.stdout).unwrap(),
        "stopping · waits up to 5 s for 1 response\n"
    );
    let answer = answer.join().unwrap().unwrap();
    assert!(answer.ends_with("data: [DONE]\n\n"), "{answer}");
    let (text, _) = run.ends();
    in_order(
        &text,
        &["stopping · lm down · waits up to 5 s for 1 response · Ctrl-C stops at once"],
    );
}
