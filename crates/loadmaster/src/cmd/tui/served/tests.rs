use loadmaster_serve::events::{Cause, StopReason};
use serde_json::json;

use super::super::tests::{app_in, last_said, press, screen, shows, small};
use super::*;

fn with_model(dir: &Path) -> (App, String) {
    let mut a = app_in("rtx 3090", dir.join("models.lock"));
    press(&mut a, KeyCode::Char('a'));
    press(&mut a, KeyCode::Char('3'));
    a.toast = None;
    let name = a.served_names()[0].clone();
    (a, name)
}

/// The model as the server reports it while it answers.
pub(in crate::cmd::tui) fn busy(name: &str) -> Value {
    const GIB: u64 = 1 << 30;
    json!({
        "name": name, "state": "ready", "pid": 1, "port": 41001,
        "resident_bytes": 6 * GIB, "restarts": 0,
        "traffic": {"live": true, "requests": 2, "tok_s": 41.5, "last_tok_s": 39.0,
                    "last_ttft_ms": 312.4},
        "queue": {"waiting": 3},
        "projects": [
            {"project": "shop", "requests": 12, "errors": 0, "gen_tokens": 3072},
            {"project": "blog", "requests": 3, "errors": 1, "gen_tokens": 410},
        ],
        "resources": {"sampled": true, "cpu_percent": 87.0, "gpu_percent": 64.0,
                      "memory_bytes": GIB, "gpu_memory_bytes": 5 * GIB},
        "memory": {
            "budget": {"bytes": 22 * GIB, "planned_bytes": 6 * GIB, "left_bytes": 16 * GIB},
            "pools": [{"gpu": 0, "name": "RTX 3090", "total_bytes": 24 * GIB,
                       "used_bytes": 7 * GIB, "other_bytes": 2 * GIB, "free_bytes": 17 * GIB,
                       "models": [{"name": name, "state": "ready", "bytes": 5 * GIB,
                                   "sampled": true, "planned_bytes": 6 * GIB}]}]
        }
    })
}

fn event(seq: u64, event: Event) -> Logged {
    Logged {
        seq,
        at_ms: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_millis() as u64,
        event,
    }
}

/// A running server that loaded the model and answered: fixed times, for the captures.
#[cfg(unix)]
pub(in crate::cmd::tui) fn answered(a: &mut App, name: &str) {
    a.served_status(Ok(vec![busy(name)]));
    a.served.reader = Some(9);
    let at = |seq, event| Logged {
        seq,
        at_ms: 1_798_000_000_000 + seq * 1000,
        event,
    };
    let share: Memory = serde_json::from_value(busy(name)["memory"].clone()).unwrap();
    let model = name.to_owned();
    for (i, e) in [
        Event::Loading {
            model: model.clone(),
            cause: Cause::Request,
            bytes: 6 << 30,
        },
        Event::Memory(share),
        Event::Ready {
            model: model.clone(),
            took: Duration::from_millis(3200),
        },
        Event::Finished {
            model,
            project: "shop".into(),
            end: loadmaster_serve::events::End::Complete(200),
            measured: loadmaster_serve::metrics::traffic::Finished {
                gen_tokens: Some(256),
                prompt_tokens: Some(1200),
                gen_tok_s: Some(41.2),
                ttft: Some(Duration::from_millis(312)),
            },
            took: Duration::from_millis(6800),
        },
    ]
    .into_iter()
    .enumerate()
    {
        a.served_event(9, at(i as u64 + 1, e));
    }
}

#[test]
fn without_a_lockfile_it_says_how_to_start() {
    let dir = tempfile::tempdir().unwrap();
    let mut a = app_in("rtx 3090", dir.path().join("models.lock"));
    press(&mut a, KeyCode::Char('3'));
    shows(&mut a, &["press a to add it", "press u to start"]);
    std::fs::write(dir.path().join("models.lock"), "version = ").unwrap();
    a.served_reload();
    shows(&mut a, &["cannot be read"]);
}

#[test]
fn a_stopped_server_says_which_key_starts_it() {
    let dir = tempfile::tempdir().unwrap();
    let (mut a, name) = with_model(dir.path());
    shows(&mut a, &["checking", "asking if a server runs", &name]);
    a.served_status(Err("refused".into()));
    shows(&mut a, &["○ stopped", "Press u", "start the server"]);
    // Actions say why they do nothing.
    press(&mut a, KeyCode::Enter);
    assert!(last_said(&a).contains("u starts it"));
    press(&mut a, KeyCode::Char('d'));
    assert!(last_said(&a).contains("does not run") && a.dialog.is_none());
    // `up` is refused under --pretend.
    press(&mut a, KeyCode::Char('u'));
    assert!(last_said(&a).contains("real hardware"));
}

#[test]
fn a_busy_model_shows_its_live_numbers() {
    let dir = tempfile::tempdir().unwrap();
    let (mut a, name) = with_model(dir.path());
    a.served_status(Ok(vec![busy(&name)]));
    shows(
        &mut a,
        &[
            "● serving",
            "● ready",
            "▶41.5",
            "312 ms",
            "87%",
            "64%",
            "generating · 42 tok/s · 2 requests",
            "Nothing happened yet",
        ],
    );
    // A wide screen has everything, a small one a panel at a time.
    let s = screen(&mut a);
    for want in ["41001", "of 22.0 GiB budget", "command"] {
        assert!(s.contains(want), "no `{want}` in\n{s}");
    }
    press(&mut a, KeyCode::Char('v'));
    let s = small(&mut a);
    assert!(
        s.contains("[memory]") && s.contains("░ free 17.0 GiB"),
        "{s}"
    );
    press(&mut a, KeyCode::Char('v'));
    let s = small(&mut a);
    assert!(s.contains("command") && s.contains("49/49"), "{s}");
}

#[test]
fn the_activity_has_the_words_of_up_and_scrolls() {
    let dir = tempfile::tempdir().unwrap();
    let (mut a, name) = with_model(dir.path());
    a.served_status(Ok(vec![busy(&name)]));
    a.served.reader = Some(9);
    let ready = |ms| Event::Ready {
        model: name.clone(),
        took: Duration::from_millis(ms),
    };
    a.served_event(
        9,
        event(
            1,
            Event::Loading {
                model: name.clone(),
                cause: Cause::Request,
                bytes: 6 << 30,
            },
        ),
    );
    a.served_event(9, event(2, ready(3200)));
    // An event from an old reader is dropped.
    a.served_event(8, event(3, ready(9000)));
    shows(
        &mut a,
        &["loading for a request · 6.0 GiB planned", "loaded in 3.2 s"],
    );
    assert!(!screen(&mut a).contains("9.0 s"));
    for i in 3..40 {
        a.served_event(9, event(i, ready(i * 1000)));
    }
    assert!(small(&mut a).contains("loaded in 39 s"));
    for _ in 0..3 {
        press(&mut a, KeyCode::PageUp);
    }
    let s = small(&mut a);
    assert!(s.contains("15 newer") && !s.contains("in 39 s"), "{s}");
    press(&mut a, KeyCode::End);
    assert!(small(&mut a).contains("loaded in 39 s"));
    // A new server starts the list again.
    a.served_event(9, event(1, ready(100)));
    assert_eq!(a.served.events.len(), 1);
}

#[test]
fn stopping_asks_and_shows_how_long_it_waits() {
    let dir = tempfile::tempdir().unwrap();
    let (mut a, name) = with_model(dir.path());
    a.served_status(Ok(vec![busy(&name)]));
    press(&mut a, KeyCode::Char('d'));
    shows(
        &mut a,
        &[
            "stop the server?",
            "2 answers run",
            "3 requests in the queue",
        ],
    );
    press(&mut a, KeyCode::Char('n'));
    a.served.reader = Some(9);
    let stopping = Event::Stopping {
        why: StopReason::Down,
        in_flight: 2,
        refused: 3,
        grace: Duration::from_secs(30),
    };
    a.served_event(9, event(5, stopping));
    // It does not answer any more, and it still runs.
    a.served_status(Err("refused".into()));
    shows(&mut a, &["◐ stopping", "s more · ", "d stops at once"]);
    press(&mut a, KeyCode::Char('d'));
    shows(&mut a, &["stop at once?"]);
    press(&mut a, KeyCode::Esc);
    a.served_events_end(9, None);
    shows(&mut a, &["○ stopped"]);
    assert_eq!(last_said(&a), "the server stopped");
}

#[test]
fn unloading_a_model_that_answers_asks_first() {
    let dir = tempfile::tempdir().unwrap();
    let (mut a, name) = with_model(dir.path());
    a.served_status(Ok(vec![busy(&name)]));
    press(&mut a, KeyCode::Char('o'));
    shows(&mut a, &["answering 2 requests"]);
}

#[test]
fn the_curl_line_is_what_a_shell_runs_as_it_is() {
    let dir = tempfile::tempdir().unwrap();
    let (mut a, name) = with_model(dir.path());
    let line = |path, input| {
        format!(
            "curl http://127.0.0.1:8080/v1/{path} -H 'Content-Type: application/json' \
             -d '{{\"model\":\"{name}\",{input}}}'"
        )
    };
    let chat = line(
        "chat/completions",
        r#""messages":[{"role":"user","content":"Hello"}]"#,
    );
    assert_eq!(a.served_curl().unwrap(), chat);
    // A server that listens everywhere is asked on this machine.
    a.served.lock.as_mut().unwrap().proxy.listen = "0.0.0.0:8080".into();
    assert_eq!(a.served_curl().unwrap(), chat);
}

#[test]
fn an_entry_is_removed_with_a_second_x_only() {
    let dir = tempfile::tempdir().unwrap();
    let lock = dir.path().join("models.lock");
    let (mut a, _) = with_model(dir.path());
    press(&mut a, KeyCode::Char('x'));
    press(&mut a, KeyCode::Up);
    press(&mut a, KeyCode::Char('x'));
    assert_eq!(Lockfile::load(&lock).unwrap().models.len(), 1);
    press(&mut a, KeyCode::Char('x'));
    assert_eq!(Lockfile::load(&lock).unwrap().models.len(), 0);
}

#[cfg(unix)]
mod server {
    use super::super::super::tests::{at_home, real_app, wait, wait_for};
    use super::*;

    /// A lockfile with one model on the fake runtime, which also gets `flags`, on a free port.
    fn ready_to_start(home: &Path, flags: [&str; 2]) -> (App, String) {
        let mut a = real_app(home);
        press(&mut a, KeyCode::Right);
        for _ in 0..2 {
            press(&mut a, KeyCode::Char('a'));
            press(&mut a, KeyCode::Down);
        }
        let path = home.join("models.lock");
        let mut lock = Lockfile::load(&path).unwrap();
        let free = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        lock.proxy.listen = free.local_addr().unwrap().to_string();
        lock.models[0].runtime_bin = a.runtime_bin.clone();
        lock.models[0].flags.extend(flags.map(str::to_owned));
        let name = lock.models[0].name.clone();
        lock.groups.push(loadmaster_lock::Group {
            name: "desk".into(),
            models: lock.models.iter().map(|m| m.name.clone()).collect(),
        });
        lock.save(&path, true).unwrap();
        press(&mut a, KeyCode::Char('3'));
        (a, name)
    }

    #[test]
    fn start_load_ask_unload_and_stop() {
        at_home(
            "served::tests::server::start_load_ask_unload_and_stop",
            |_| Vec::new(),
            |home| {
                // The answer waits for this file, so the request runs until a status poll
                // has shown it.
                let gate = home.join("answer-now");
                let (mut a, name) = ready_to_start(home, ["--reply-when", gate.to_str().unwrap()]);
                press(&mut a, KeyCode::Char('u'));
                shows(&mut a, &["group desk", "on its first request"]);
                press(&mut a, KeyCode::Enter);
                shows(&mut a, &["starting"]);
                wait(&mut a, "server", |a| a.served.is_up());
                assert!(a.served_stays().is_some());

                press(&mut a, KeyCode::Enter);
                wait_for(&mut a, "loading for a swap command");
                wait_for(&mut a, "● ready");
                let url = a.served_stays().unwrap();
                let model = name.clone();
                let ask = std::thread::spawn(move || {
                    let body = json!({"model": model, "messages":
                        [{"role": "user", "content": "a zebracorn"}]});
                    let c = reqwest::blocking::Client::new();
                    let r = c.post(format!("{url}/v1/chat/completions")).json(&body);
                    r.send().unwrap().status().as_u16()
                });
                wait_for(&mut a, "working · 1 request");
                std::fs::write(&gate, "").unwrap();
                assert_eq!(ask.join().unwrap(), 200);
                wait(&mut a, "answer", |a| {
                    let finished = |l: &Logged| matches!(l.event, Event::Finished { .. });
                    a.served.events.iter().any(finished)
                });
                assert!(!screen(&mut a).contains("zebracorn"));

                wait(&mut a, "new numbers", |a| a.served.requests(&name) == 0);
                press(&mut a, KeyCode::Char('o'));
                wait(&mut a, "unload", |a| a.served_loaded().is_empty());
                press(&mut a, KeyCode::Char('d'));
                press(&mut a, KeyCode::Char('y'));
                wait_for(&mut a, "○ stopped");
                wait(&mut a, "exit", |a| a.served.child.is_none());
                assert!(a.served_stays().is_none());
            },
        );
    }

    #[test]
    fn a_group_loads_together_and_a_second_stop_is_at_once() {
        at_home(
            "served::tests::server::a_group_loads_together_and_a_second_stop_is_at_once",
            |_| Vec::new(),
            |home| {
                let (mut a, name) = ready_to_start(home, ["--reply-delay", "1"]);
                press(&mut a, KeyCode::Char('u'));
                press(&mut a, KeyCode::Down);
                press(&mut a, KeyCode::Enter);
                wait_for(&mut a, "loading for group desk");
                wait_for(&mut a, "● ready");
                let url = a.served_stays().unwrap();
                let asked = name.clone();
                std::thread::spawn(move || {
                    // Slower than the test: only a cut ends it.
                    let body = json!({"model": name, "stream": true, "max_tokens": 5000,
                        "messages": [{"role": "user", "content": "x"}]});
                    let c = reqwest::blocking::Client::new();
                    let r = c.post(format!("{url}/v1/chat/completions")).json(&body);
                    let _ = r.send().map(|r| r.text());
                });
                wait(&mut a, "answer", |a| a.served.requests(&asked) == 1);
                press(&mut a, KeyCode::Char('d'));
                shows(&mut a, &["1 answer runs now"]);
                press(&mut a, KeyCode::Char('y'));
                wait_for(&mut a, "◐ stopping");
                press(&mut a, KeyCode::Char('d'));
                press(&mut a, KeyCode::Char('y'));
                wait(&mut a, "exit", |a| a.served.child.is_none());
                wait_for(&mut a, "○ stopped");
            },
        );
    }

    #[test]
    fn a_server_that_does_not_start_shows_why() {
        at_home(
            "served::tests::server::a_server_that_does_not_start_shows_why",
            |_| Vec::new(),
            |home| {
                let (mut a, _) = ready_to_start(home, ["--reply-delay", "1"]);
                let listen = a.served.lock.as_ref().unwrap().proxy.listen.clone();
                // Someone else has the port, and is no loadmaster.
                let _taken = std::net::TcpListener::bind(listen).unwrap();
                press(&mut a, KeyCode::Char('u'));
                press(&mut a, KeyCode::Enter);
                wait_for(&mut a, "the server did not start");
                shows(&mut a, &["is another `loadmaster up` running?"]);
            },
        );
    }
}
