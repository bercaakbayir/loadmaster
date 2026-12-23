//! The words of `up`: the start block, one line per event, and the live status line. Pure
//! functions of what they are given (ADR 0030).

use std::fmt::Write;
use std::time::Duration;

use loadmaster_plan::explain::{Style, gib1};
use loadmaster_serve::State;
use loadmaster_serve::events::{
    Activity, Blocker, Cause, End, Event, ModelActivity, StopReason, Unload, Wait,
};
use loadmaster_serve::supervisor::Error;

/// The name in a line that is about the server itself.
const SELF: &str = "loadmaster";
/// Longer model names push their line to the right instead of widening every line.
const MAX_NAME: usize = 32;

/// One model in the start block.
pub struct StartModel {
    pub name: String,
    /// The context one request gets.
    pub ctx: u32,
    pub slots: Option<u32>,
    pub bytes: u64,
    pub embedding: bool,
}

/// What the start block says.
pub struct Start {
    /// The address in the lockfile.
    pub listen: String,
    pub models: Vec<StartModel>,
    pub budget: u64,
    pub gpu: String,
    pub logs: String,
    /// Models that load at once, without a request.
    pub preload: Vec<String>,
    /// Why they do: `group desk`, `keep_warm`, `--verify`.
    pub preload_why: String,
    /// ` --lock FILE` for the commands, when it is not the default file.
    pub lock_arg: String,
}

/// The address a client on this machine uses: a server that listens on every interface
/// (`0.0.0.0`) is reached on the loopback one.
fn client_address(listen: &str) -> String {
    match listen.rsplit_once(':') {
        Some(("0.0.0.0", port)) => format!("127.0.0.1:{port}"),
        Some(("[::]", port)) => format!("[::1]:{port}"),
        _ => listen.to_owned(),
    }
}

pub fn url(listen: &str) -> String {
    format!("http://{}", client_address(listen))
}

pub fn plural(n: usize, one: &str) -> String {
    if n == 1 {
        format!("1 {one}")
    } else {
        format!("{n} {one}s")
    }
}

/// `0.42 s`, `3.2 s`, `42 s`, `2 min 05 s`.
fn seconds(d: Duration) -> String {
    let s = d.as_secs_f64();
    match s {
        _ if d.subsec_nanos() == 0 && s < 60.0 => format!("{s} s"),
        _ if s < 0.995 => format!("{s:.2} s"),
        _ if s < 9.95 => format!("{s:.1} s"),
        _ if s < 59.5 => format!("{s:.0} s"),
        _ => {
            let s = s.round() as u64;
            format!("{} min {:02} s", s / 60, s % 60)
        }
    }
}

/// Text from outside (a client's model name): no control characters, and not long.
fn harmless(s: &str) -> String {
    let mut out: String = s
        .chars()
        .take(60)
        .map(|c| if c.is_control() { '?' } else { c })
        .collect();
    if s.chars().count() > 60 {
        out.push('…');
    }
    out
}

/// The first line of the output, also with `--quiet`.
pub fn start_line(s: &Start) -> String {
    format!(
        "loadmaster: serving {} on http://{}\n",
        plural(s.models.len(), "model"),
        s.listen
    )
}

/// One line that a shell runs as it is: a request to the first model that can chat.
fn try_it(s: &Start) -> Option<String> {
    let chat = s.models.iter().find(|m| !m.embedding);
    let m = chat.or(s.models.first())?;
    let name = serde_json::Value::from(m.name.as_str());
    let (path, input) = if m.embedding {
        ("embeddings", r#""input":"Hello""#)
    } else {
        (
            "chat/completions",
            r#""messages":[{"role":"user","content":"Hello"}]"#,
        )
    };
    let body = format!("{{\"model\":{name},{input}}}");
    Some(format!(
        "curl {}/v1/{path} -H 'Content-Type: application/json' -d '{}'",
        url(&s.listen),
        body.replace('\'', r"'\''")
    ))
}

/// What `up` prints when it starts to serve.
pub fn start_block(s: &Start, style: Style) -> String {
    let mut o = style.bold(start_line(s).trim_end());
    o.push_str("\n\n");
    let width = name_width(s.models.iter().map(|m| m.name.as_str()));
    for m in &s.models {
        write!(
            o,
            "  {:<width$}  ctx {:<6}  {} planned",
            m.name,
            m.ctx,
            gib1(m.bytes)
        )
        .unwrap();
        if let Some(n) = m.slots.filter(|n| *n > 1) {
            write!(o, " · {n} slots").unwrap();
        }
        o.push('\n');
    }
    o.push('\n');
    let mut fact = |label: &str, value: &str| {
        writeln!(o, "  {} {value}", style.dim(&format!("{label:<7}"))).unwrap();
    };
    fact("memory", &format!("{} budget on {}", gib1(s.budget), s.gpu));
    fact("logs", &s.logs);
    if s.preload.is_empty() {
        fact(
            "now",
            "no model is loaded yet; a model loads on its first request",
        );
    } else {
        fact(
            "now",
            &format!("loading {} ({})", s.preload.join(", "), s.preload_why),
        );
        if s.preload.len() < s.models.len() {
            fact("", "the other models load on their first request");
        }
    }
    let lock = &s.lock_arg;
    fact("more", &format!("lm status{lock} · lm history"));
    fact("stop", &format!("Ctrl-C, or lm down{lock}"));
    if let Some(line) = try_it(s) {
        writeln!(o, "\nTry it:\n{line}").unwrap();
    }
    o.push('\n');
    o
}

/// The column width for these model names.
pub fn name_width<'a>(names: impl Iterator<Item = &'a str>) -> usize {
    names
        .map(|n| n.chars().count())
        .max()
        .unwrap_or(0)
        .clamp(SELF.len(), MAX_NAME)
}

/// Does `--quiet` still show this event?
pub fn is_problem(e: &Event) -> bool {
    match e {
        Event::Restarting { .. }
        | Event::Failed { .. }
        | Event::Refused { .. }
        | Event::TooLong { .. }
        | Event::UnknownModel { .. } => true,
        Event::Finished { end, .. } => match end {
            End::Complete(status) => *status >= 400,
            End::Broken => true,
            End::ClientLeft => false,
        },
        _ => false,
    }
}

fn who_waits(cause: &Cause) -> &'static str {
    match cause {
        Cause::Request => "request",
        Cause::Swap => "swap",
        Cause::Group(_) | Cause::KeepWarm | Cause::Verify => "load",
    }
}

fn blockers(model: &str, out: &[Blocker]) -> String {
    let each: Vec<String> = out
        .iter()
        .map(|b| match (b.in_flight, b.state) {
            _ if b.model == model => "its last process is still stopping".to_owned(),
            (0, State::Loading) => format!("{} is loading, then must unload", b.model),
            (0, _) => format!("{} must unload first", b.model),
            (n, _) => format!(
                "{} must finish {} and unload first",
                b.model,
                plural(n as usize, "request")
            ),
        })
        .collect();
    if each.is_empty() {
        "memory must become free".to_owned()
    } else {
        each.join(", ")
    }
}

/// The model an event is about, and what happened. Without the time of day.
fn event_words(e: &Event, st: Style, path: &dyn Fn(&str) -> String) -> (String, String) {
    let (who, text) = match e {
        Event::Loading {
            model,
            cause,
            bytes,
        } => {
            let why = match cause {
                Cause::Request => "for a request".to_owned(),
                Cause::Group(g) => format!("for group {g}"),
                Cause::KeepWarm => "to keep it warm".to_owned(),
                Cause::Swap => "for a swap command".to_owned(),
                Cause::Verify => "for --verify".to_owned(),
            };
            (model, format!("loading {why} · {} planned", gib1(*bytes)))
        }
        Event::Ready { model, took } => (
            model,
            format!("{} · loaded in {}", st.green("ready"), seconds(*took)),
        ),
        Event::Waiting {
            model,
            cause,
            wait,
            ahead,
        } => {
            let why = match wait {
                Wait::Loading => "the model is loading".to_owned(),
                Wait::Slots(Some(n)) if *n > 1 => format!("all {n} slots are in use"),
                Wait::Slots(_) => "the model is busy".to_owned(),
                Wait::Room(out) => blockers(model, out),
            };
            let ahead = match ahead {
                0 => String::new(),
                n => format!(" · {n} ahead"),
            };
            (model, format!("{} waits · {why}{ahead}", who_waits(cause)))
        }
        Event::Finished {
            model,
            end,
            measured,
            took,
        } => {
            let mut facts = vec![match end {
                End::Complete(s) if *s >= 400 => {
                    format!(
                        "{} · the runtime answered HTTP {s}",
                        st.red("request failed")
                    )
                }
                End::Complete(_) => "finished".to_owned(),
                End::ClientLeft => "cut · the client left".to_owned(),
                End::Broken => format!("{} · the runtime broke off", st.red("request failed")),
            }];
            if let Some(n) = measured.gen_tokens {
                facts.push(plural(n as usize, "token"));
            }
            if let Some(x) = measured.gen_tok_s {
                facts.push(format!("{x:.1} tok/s"));
            }
            if let Some(t) = measured.ttft {
                facts.push(format!("first token {}", seconds(t)));
            }
            facts.push(format!("{} total", seconds(*took)));
            (model, facts.join(" · "))
        }
        Event::Refused {
            model,
            cause,
            error,
        } => {
            let who = who_waits(cause);
            let text = match error {
                Error::Timeout { limit, why, .. } => format!(
                    "{} after {} in the queue · {}",
                    st.yellow(&format!("{who} gave up")),
                    seconds(*limit),
                    why.replace('`', "")
                ),
                Error::CannotFit {
                    need, available, ..
                } => format!(
                    "{} · it needs {}, this machine can free {}",
                    st.red(&format!("{who} refused")),
                    gib1(*need),
                    gib1(*available)
                ),
                Error::Failed { reason, .. } => format!(
                    "{} · the model failed: {reason}",
                    st.red(&format!("{who} refused"))
                ),
                e => format!("{} · {e}", st.red(&format!("{who} refused"))),
            };
            (model, text)
        }
        Event::UnknownModel { requested } => {
            return (
                harmless(requested),
                format!("{} · not in models.lock", st.yellow("request refused")),
            );
        }
        Event::TooLong {
            model,
            prompt_tokens,
            ctx,
        } => (
            model,
            format!(
                "{} · the prompt is about {prompt_tokens} tokens, the context is {ctx}",
                st.yellow("request refused")
            ),
        ),
        Event::Rerouted { model, to } => (
            model,
            format!("prompt too long · request sent to {to}, which has a larger context"),
        ),
        Event::Unloading { model, why } => {
            let why = match why {
                Unload::Evicted(other) => format!("evicted to make room for {other}"),
                Unload::Idle(d) => format!("unused for {}", seconds(*d)),
                Unload::Asked => "an unload command".to_owned(),
                Unload::Shutdown => "the server stops".to_owned(),
            };
            (model, format!("unloading · {why}"))
        }
        Event::Restarting {
            model,
            reason,
            attempt,
            max,
            delay,
            log,
        } => (
            model,
            format!(
                "{} · {reason} · restart {attempt} of {max} in {} · log {}",
                st.yellow("crashed"),
                seconds(*delay),
                path(log)
            ),
        ),
        Event::Failed { model, reason, log } => (
            model,
            format!("{} · {reason} · log {}", st.red("failed"), path(log)),
        ),
        Event::Stopping { why, in_flight } => {
            let why = match why {
                StopReason::Interrupt => "Ctrl-C",
                StopReason::Terminate => "SIGTERM",
                StopReason::Down => "lm down",
            };
            let wait = match in_flight {
                0 => String::new(),
                n => format!(" · {} must finish first", plural(*n as usize, "request")),
            };
            return (SELF.to_owned(), format!("stopping · {why}{wait}"));
        }
    };
    (who.clone(), text)
}

/// One line for an event: the time of day, the model, what happened.
pub fn event_line(
    hms: &str,
    e: &Event,
    width: usize,
    style: Style,
    path: &dyn Fn(&str) -> String,
) -> String {
    let (who, text) = event_words(e, style, path);
    line(hms, &who, &text, width, style)
}

pub fn line(hms: &str, who: &str, text: &str, width: usize, style: Style) -> String {
    format!("{}  {who:<width$}  {text}\n", style.dim(hms))
}

/// What one model does now, if anything.
fn busy(m: &ModelActivity) -> Option<String> {
    let waiting = || match m.waiting {
        0 => String::new(),
        n => format!(" · {} waiting", plural(n, "request")),
    };
    match m.state {
        State::Loading => Some(format!(
            "loading {} · {}{}",
            m.name,
            seconds_live(m.loading_for.unwrap_or_default()),
            waiting()
        )),
        State::Stopping => Some(format!("unloading {}{}", m.name, waiting())),
        State::Ready if m.requests > 0 => {
            let doing = match m.tok_s {
                Some(x) => format!("generating · {x:.0} tok/s"),
                // Reading the prompt, or a response that is not streamed: no live speed.
                None => "working".to_owned(),
            };
            Some(format!(
                "{} {doing} · {}{}",
                m.name,
                plural(m.requests, "request"),
                match m.waiting {
                    0 => String::new(),
                    n => format!(" · {n} waiting"),
                }
            ))
        }
        _ if m.waiting > 0 => Some(format!("{}{}", m.name, waiting())),
        _ => None,
    }
}

/// Elapsed time that counts up: always one decimal below a minute, so it does not jump.
fn seconds_live(d: Duration) -> String {
    if d.as_secs() < 60 {
        format!("{:.1} s", d.as_secs_f64())
    } else {
        seconds(d)
    }
}

/// The live status line: what the server does at this moment.
pub fn live_line(a: &Activity, url: &str) -> String {
    let busy: Vec<String> = a.models.iter().filter_map(busy).collect();
    if a.stopping {
        return match busy.is_empty() {
            true => "stopping".to_owned(),
            false => format!("stopping · {}", busy.join(" | ")),
        };
    }
    if !busy.is_empty() {
        return busy.join(" | ");
    }
    let loaded: Vec<u64> = a
        .models
        .iter()
        .filter(|m| m.state == State::Ready)
        .map(|m| m.bytes)
        .collect();
    let mut o = if loaded.is_empty() {
        "idle · no model loaded".to_owned()
    } else {
        format!(
            "ready · {} loaded, {}",
            plural(loaded.len(), "model"),
            gib1(loaded.iter().sum())
        )
    };
    let failed: Vec<&str> = a
        .models
        .iter()
        .filter(|m| m.state == State::Failed)
        .map(|m| m.name.as_str())
        .collect();
    if !failed.is_empty() {
        write!(o, " · {} failed", failed.join(", ")).unwrap();
    }
    write!(o, " · waiting for requests on {url}").unwrap();
    o
}

/// `s` in at most `width` columns; a cut line ends with `…`.
pub fn cut(s: &str, width: usize) -> String {
    if s.chars().count() <= width {
        return s.to_owned();
    }
    let mut o: String = s.chars().take(width.saturating_sub(1)).collect();
    if width > 0 {
        o.push('…');
    }
    o
}

#[cfg(test)]
mod tests {
    use loadmaster_serve::metrics::traffic::Finished;

    use super::*;

    const GIB: u64 = 1 << 30;

    fn start() -> Start {
        let model = |name: &str, embedding| StartModel {
            name: name.into(),
            ctx: 8192,
            slots: Some(1),
            bytes: GIB * 3 / 2,
            embedding,
        };
        Start {
            listen: "0.0.0.0:8080".into(),
            models: vec![model("bge", true), model("llama3.2:1b", false)],
            budget: 14 * GIB + GIB / 2,
            gpu: "Apple M5 Pro".into(),
            logs: "~/.loadmaster/logs".into(),
            preload: Vec::new(),
            preload_why: String::new(),
            lock_arg: String::new(),
        }
    }

    #[test]
    fn the_start_block_says_what_runs_and_how_to_try_it() {
        insta::assert_snapshot!(start_block(&start(), Style::PLAIN), @r#"
        loadmaster: serving 2 models on http://0.0.0.0:8080

          bge          ctx 8192    1.5 GiB planned
          llama3.2:1b  ctx 8192    1.5 GiB planned

          memory  14.5 GiB budget on Apple M5 Pro
          logs    ~/.loadmaster/logs
          now     no model is loaded yet; a model loads on its first request
          more    lm status · lm history
          stop    Ctrl-C, or lm down

        Try it:
        curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"llama3.2:1b","messages":[{"role":"user","content":"Hello"}]}'
        "#);
        let mut s = start();
        s.preload = vec!["bge".into()];
        s.preload_why = "keep_warm".into();
        s.lock_arg = " --lock a.lock".into();
        s.models[1].slots = Some(4);
        let text = start_block(&s, Style::PLAIN);
        for want in [
            "now     loading bge (keep_warm)\n          the other models load on their first request",
            "lm status --lock a.lock",
            "planned · 4 slots",
        ] {
            assert!(text.contains(want), "no `{want}` in:\n{text}");
        }
        assert!(!text.contains("no model is loaded"));
        // Only embedding models: a request that such a model answers.
        s.models.truncate(1);
        let line = try_it(&s).unwrap();
        assert!(line.contains("/v1/embeddings") && line.contains(r#""input":"Hello""#));
    }

    fn model(name: &str, state: State) -> ModelActivity {
        ModelActivity {
            name: name.into(),
            state,
            loading_for: None,
            waiting: 0,
            requests: 0,
            tok_s: None,
            bytes: GIB,
        }
    }

    fn live(models: &[ModelActivity]) -> String {
        let a = Activity {
            stopping: false,
            models: models.to_vec(),
        };
        live_line(&a, "http://127.0.0.1:8080")
    }

    #[test]
    fn the_live_line_says_what_the_server_does() {
        let (a, b) = (model("a", State::Stopped), model("b", State::Stopped));
        assert_eq!(
            live(&[a.clone(), b.clone()]),
            "idle · no model loaded · waiting for requests on http://127.0.0.1:8080"
        );
        let mut loading = model("a", State::Loading);
        loading.loading_for = Some(Duration::from_millis(3210));
        assert_eq!(live(&[loading.clone(), b.clone()]), "loading a · 3.2 s");
        loading.waiting = 1;
        assert_eq!(
            live(&[loading.clone(), b.clone()]),
            "loading a · 3.2 s · 1 request waiting"
        );
        let mut generating = model("b", State::Ready);
        generating.requests = 1;
        assert_eq!(
            live(&[a.clone(), generating.clone()]),
            "b working · 1 request"
        );
        generating.tok_s = Some(61.8);
        assert_eq!(
            live(&[a.clone(), generating.clone()]),
            "b generating · 62 tok/s · 1 request"
        );
        generating.waiting = 2;
        assert_eq!(
            live(&[loading, generating]),
            "loading a · 3.2 s · 1 request waiting | b generating · 62 tok/s · 1 request · 2 waiting"
        );
        assert_eq!(
            live(&[model("a", State::Ready), model("b", State::Ready)]),
            "ready · 2 models loaded, 2.0 GiB · waiting for requests on http://127.0.0.1:8080"
        );
        assert_eq!(
            live(&[model("a", State::Ready), model("b", State::Failed)]),
            "ready · 1 model loaded, 1.0 GiB · b failed · waiting for requests on http://127.0.0.1:8080"
        );
        // A swap: the outgoing model stops, and a request waits for the other one.
        let mut wanted = b;
        wanted.waiting = 1;
        assert_eq!(
            live(&[model("a", State::Stopping), wanted]),
            "unloading a | b · 1 request waiting"
        );
        let stopping = Activity {
            stopping: true,
            models: vec![model("a", State::Stopping)],
        };
        assert_eq!(live_line(&stopping, ""), "stopping · unloading a");
    }

    #[test]
    fn a_long_line_is_cut_to_the_width() {
        assert_eq!(cut("idle · no", 9), "idle · no");
        assert_eq!(cut("idle · no model", 9), "idle · n…");
        assert_eq!(cut("idle", 0), "");
    }

    fn words(e: Event) -> String {
        event_line("14:03:22", &e, 5, Style::PLAIN, &str::to_owned)
    }

    #[test]
    fn each_event_is_one_line() {
        let m = || "alpha".to_owned();
        let finished = |end| Event::Finished {
            model: m(),
            end,
            measured: Finished {
                gen_tokens: Some(128),
                prompt_tokens: Some(9),
                gen_tok_s: Some(62.14),
                ttft: Some(Duration::from_millis(210)),
            },
            took: Duration::from_millis(2270),
        };
        let waiting = |wait, ahead| Event::Waiting {
            model: m(),
            cause: Cause::Request,
            wait,
            ahead,
        };
        let refused = |error| Event::Refused {
            model: m(),
            cause: Cause::Request,
            error,
        };
        let beta = |in_flight, state| Blocker {
            model: "beta".into(),
            in_flight,
            state,
        };
        let all = [
            Event::Loading {
                model: m(),
                cause: Cause::Request,
                bytes: GIB,
            },
            Event::Loading {
                model: m(),
                cause: Cause::Group("desk".into()),
                bytes: GIB,
            },
            Event::Ready {
                model: m(),
                took: Duration::from_millis(1400),
            },
            waiting(Wait::Loading, 0),
            waiting(Wait::Slots(Some(1)), 3),
            waiting(Wait::Room(vec![beta(2, State::Ready)]), 0),
            waiting(Wait::Room(vec![beta(0, State::Stopping)]), 0),
            finished(End::Complete(200)),
            finished(End::Complete(500)),
            finished(End::ClientLeft),
            refused(Error::Timeout {
                name: m(),
                limit: Duration::from_secs(30),
                why: "it is still loading".into(),
                loading: true,
            }),
            refused(Error::CannotFit {
                name: m(),
                need: 3 * GIB,
                available: 2 * GIB,
            }),
            Event::UnknownModel {
                requested: "\x1b[2Jgpt".into(),
            },
            Event::TooLong {
                model: m(),
                prompt_tokens: 9000,
                ctx: 4096,
            },
            Event::Rerouted {
                model: m(),
                to: "long".into(),
            },
            Event::Unloading {
                model: m(),
                why: Unload::Evicted("beta".into()),
            },
            Event::Unloading {
                model: m(),
                why: Unload::Idle(Duration::from_secs(300)),
            },
            Event::Restarting {
                model: m(),
                reason: "exited unexpectedly (signal: 9)".into(),
                attempt: 1,
                max: 3,
                delay: Duration::from_secs(1),
                log: "logs/alpha.log".into(),
            },
            Event::Failed {
                model: m(),
                reason: "gave up after 3 restarts".into(),
                log: "logs/alpha.log".into(),
            },
            Event::Stopping {
                why: StopReason::Interrupt,
                in_flight: 1,
            },
        ];
        let text: String = all.into_iter().map(words).collect();
        insta::assert_snapshot!(text, @r"
        14:03:22  alpha  loading for a request · 1.0 GiB planned
        14:03:22  alpha  loading for group desk · 1.0 GiB planned
        14:03:22  alpha  ready · loaded in 1.4 s
        14:03:22  alpha  request waits · the model is loading
        14:03:22  alpha  request waits · the model is busy · 3 ahead
        14:03:22  alpha  request waits · beta must finish 2 requests and unload first
        14:03:22  alpha  request waits · beta must unload first
        14:03:22  alpha  finished · 128 tokens · 62.1 tok/s · first token 0.21 s · 2.3 s total
        14:03:22  alpha  request failed · the runtime answered HTTP 500 · 128 tokens · 62.1 tok/s · first token 0.21 s · 2.3 s total
        14:03:22  alpha  cut · the client left · 128 tokens · 62.1 tok/s · first token 0.21 s · 2.3 s total
        14:03:22  alpha  request gave up after 30 s in the queue · it is still loading
        14:03:22  alpha  request refused · it needs 3.0 GiB, this machine can free 2.0 GiB
        14:03:22  ?[2Jgpt  request refused · not in models.lock
        14:03:22  alpha  request refused · the prompt is about 9000 tokens, the context is 4096
        14:03:22  alpha  prompt too long · request sent to long, which has a larger context
        14:03:22  alpha  unloading · evicted to make room for beta
        14:03:22  alpha  unloading · unused for 5 min 00 s
        14:03:22  alpha  crashed · exited unexpectedly (signal: 9) · restart 1 of 3 in 1 s · log logs/alpha.log
        14:03:22  alpha  failed · gave up after 3 restarts · log logs/alpha.log
        14:03:22  loadmaster  stopping · Ctrl-C · 1 request must finish first
        ");
    }
}
