//! The words of `up`: the start block, one line per event, and the live status line. Pure
//! functions of what they are given (ADR 0030).

use std::fmt::Write;
use std::time::Duration;

use loadmaster_plan::explain::{Style, gib1};
use loadmaster_plan::gib;
use loadmaster_serve::State;
use loadmaster_serve::events::{
    Activity, Blocker, Cause, Cut, End, Event, ModelActivity, StopReason, Unload, Wait,
};
use loadmaster_serve::memory::{Budget, Memory};
use loadmaster_serve::supervisor::Error;
use loadmaster_state::clients::UNKNOWN;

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
    Some(curl(&url(&s.listen), &m.name, m.embedding, ""))
}

/// One `curl` line for a first request to `model`. `header` is a whole extra header, or
/// empty.
pub fn curl(base: &str, model: &str, embedding: bool, header: &str) -> String {
    let name = serde_json::Value::from(model);
    let (path, input) = if embedding {
        ("embeddings", r#""input":"Hello""#)
    } else {
        (
            "chat/completions",
            r#""messages":[{"role":"user","content":"Hello"}]"#,
        )
    };
    let body = format!("{{\"model\":{name},{input}}}");
    let header = match header {
        "" => String::new(),
        h => format!("-H '{h}' "),
    };
    format!(
        "curl {base}/v1/{path} {header}-H 'Content-Type: application/json' -d '{}'",
        body.replace('\'', r"'\''")
    )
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
    let grace = seconds(loadmaster_serve::RESPONSE_GRACE);
    fact(
        "stop",
        &format!("Ctrl-C, or lm down{lock}; running responses get {grace} to finish"),
    );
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
        Event::Finished { end, .. } => end.failed(),
        // A terminal that does not come back after Ctrl-C must say why.
        Event::Stopping { in_flight, .. } => *in_flight > 0,
        Event::Cutting { .. } => true,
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
            project,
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
                End::ServerStopped => format!("{} · the server stopped", st.yellow("cut")),
                End::Broken => format!("{} · the runtime broke off", st.red("request failed")),
            }];
            if !project.is_empty() && project != UNKNOWN {
                facts.push(format!("from {project}"));
            }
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
        Event::Memory(m) => return ("memory".to_owned(), memory_words(m)),
        Event::Stopping {
            why,
            in_flight,
            refused,
            grace,
        } => {
            let mut text = format!("stopping · {}", stop_reason(*why));
            if *refused > 0 {
                let requests = plural(*refused, "waiting request");
                write!(text, " · {requests} refused").unwrap();
            }
            if *in_flight > 0 {
                let again = match why {
                    StopReason::Interrupt => "a second Ctrl-C",
                    _ => "Ctrl-C",
                };
                write!(
                    text,
                    " · waits up to {} for {} · {again} stops at once",
                    seconds(*grace),
                    plural(*in_flight as usize, "response"),
                )
                .unwrap();
            }
            return (SELF.to_owned(), text);
        }
        Event::Cutting { why, in_flight } => {
            let mut text = match why {
                Cut::Limit(d) => format!("{} are over", seconds(*d)),
                Cut::AtOnce(why) => format!("stopping at once · {}", stop_reason(*why)),
            };
            if *in_flight > 0 {
                let cut = plural(*in_flight as usize, "response");
                write!(text, " · {}", st.yellow(&format!("{cut} cut"))).unwrap();
            }
            return (SELF.to_owned(), text);
        }
    };
    (who.clone(), text)
}

fn stop_reason(why: StopReason) -> &'static str {
    match why {
        StopReason::Interrupt => "Ctrl-C",
        StopReason::Terminate => "SIGTERM",
        StopReason::Down => "lm down",
        StopReason::Hangup => "the terminal closed",
        StopReason::Quit => "Ctrl-\\",
    }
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

/// The measured memory of each model that holds some, and of all of them together. `None`
/// when nothing is loaded or a size is not known: a partial sum would be a guess.
fn measured(a: &Activity) -> Option<(String, u64)> {
    let holding = a
        .models
        .iter()
        .filter(|m| matches!(m.state, State::Ready | State::Loading | State::Stopping));
    let sizes: Vec<(&str, u64)> = holding
        .map(|m| Some((m.name.as_str(), m.measured?)))
        .collect::<Option<_>>()?;
    let each: Vec<String> = sizes
        .iter()
        .map(|(name, bytes)| format!("{name} {}", gib1(*bytes)))
        .collect();
    let total = sizes.iter().map(|(_, bytes)| bytes).sum();
    (!each.is_empty()).then(|| (each.join(", "), total))
}

/// What the live line says about a server that stops while responses run.
pub const STOP_AT_ONCE: &str = "Ctrl-C stops at once";

/// The live status line, in at most `width` columns: what the server does at this moment,
/// with the memory of each model if there is room for it, else of all models together.
pub fn live_line(a: &Activity, url: &str, width: usize) -> String {
    let options = live_options(a, url);
    let fits = options.iter().find(|o| o.chars().count() <= width);
    match fits.or(options.last()) {
        Some(line) => cut(line, width),
        None => String::new(),
    }
}

/// The live line in the forms it can take, the most detailed one first.
fn live_options(a: &Activity, url: &str) -> Vec<String> {
    let busy: Vec<String> = a.models.iter().filter_map(busy).collect();
    if a.stopping {
        let mut out = Vec::new();
        let mut line = "stopping".to_owned();
        if let Some(left) = a.grace_left {
            write!(line, " · waits {} more", seconds_live(left)).unwrap();
            out.push(format!("{line} · {STOP_AT_ONCE}"));
        }
        if !busy.is_empty() {
            let busy = busy.join(" | ");
            if let Some(first) = out.first_mut() {
                write!(first, " · {busy}").unwrap();
            }
            write!(line, " · {busy}").unwrap();
        }
        out.push(line);
        return out;
    }
    let measured = measured(a);
    if !busy.is_empty() {
        let busy = busy.join(" | ");
        let mut out = Vec::new();
        if let Some((each, total)) = measured {
            out.push(format!("{busy} · memory {each}"));
            out.push(format!("{busy} · memory {}", gib1(total)));
        }
        out.push(busy);
        return out;
    }
    let failed: Vec<&str> = a
        .models
        .iter()
        .filter(|m| m.state == State::Failed)
        .map(|m| m.name.as_str())
        .collect();
    let mut end = String::new();
    if !failed.is_empty() {
        write!(end, " · {} failed", failed.join(", ")).unwrap();
    }
    end.push_str(" · waiting for requests");
    let place = format!(" on {url}");
    let loaded: Vec<u64> = a
        .models
        .iter()
        .filter(|m| m.state == State::Ready)
        .map(|m| m.bytes)
        .collect();
    if loaded.is_empty() {
        return vec![format!("idle · no model loaded{end}{place}")];
    }
    let n = plural(loaded.len(), "model");
    match measured {
        Some((each, total)) => vec![
            format!("ready · {n} loaded · {each}{end}{place}"),
            // 80 columns: the sizes are worth more than the address, which is further up.
            format!("ready · {each}{end}"),
            format!("ready · {n} loaded, {}{end}{place}", gib1(total)),
        ],
        // The sampler has no number yet, or the platform gives none.
        None => vec![format!(
            "ready · {n} loaded, {} planned{end}{place}",
            gib1(loaded.iter().sum())
        )],
    }
}

/// The split of memory in one line: the models as measured, the budget as planned.
fn memory_words(m: &Memory) -> String {
    let mut parts: Vec<String> = m
        .models()
        .iter()
        .map(|s| {
            let size = m.of(&s.name).map_or("unknown".to_owned(), gib);
            let loading = match s.state {
                State::Loading => " (loading)",
                _ => "",
            };
            format!("{} {size}{loading}", s.name)
        })
        .collect();
    if parts.is_empty() {
        parts.push("no model loaded".to_owned());
    }
    format!("{} · {}", parts.join(" · "), budget_words(&m.budget))
}

/// `budget 14.50 GiB, 12.59 GiB left by plan`.
pub fn budget_words(b: &Budget) -> String {
    format!(
        "budget {}, {} left by plan",
        gib(b.bytes),
        gib(b.left_bytes)
    )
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
    use loadmaster_serve::memory::{Pool, Share};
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
          stop    Ctrl-C, or lm down; running responses get 5 s to finish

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
            measured: None,
        }
    }

    fn live(models: &[ModelActivity]) -> String {
        let a = Activity {
            stopping: false,
            grace_left: None,
            models: models.to_vec(),
        };
        live_line(&a, "http://127.0.0.1:8080", 200)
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
            "ready · 2 models loaded, 2.0 GiB planned · waiting for requests on http://127.0.0.1:8080"
        );
        assert_eq!(
            live(&[model("a", State::Ready), model("b", State::Failed)]),
            "ready · 1 model loaded, 1.0 GiB planned · b failed · waiting for requests on http://127.0.0.1:8080"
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
            grace_left: None,
            models: vec![model("a", State::Stopping)],
        };
        assert_eq!(live_line(&stopping, "", 200), "stopping · unloading a");
        let mut answers = model("b", State::Ready);
        answers.requests = 1;
        let waits = Activity {
            stopping: true,
            grace_left: Some(Duration::from_millis(3200)),
            models: vec![answers],
        };
        assert_eq!(
            live_line(&waits, "", 200),
            "stopping · waits 3.2 s more · Ctrl-C stops at once · b working · 1 request"
        );
        assert_eq!(
            live_line(&waits, "", 60),
            "stopping · waits 3.2 s more · b working · 1 request"
        );
    }

    #[test]
    fn the_live_line_shows_memory_per_model_where_it_fits() {
        let (mut a, mut b) = (model("a", State::Ready), model("b", State::Ready));
        a.measured = Some(GIB * 3 / 2);
        let with = |models: &[ModelActivity], width| {
            let a = Activity {
                stopping: false,
                grace_left: None,
                models: models.to_vec(),
            };
            live_line(&a, "http://x", width)
        };
        // One size is not known: the plan, and it says so.
        assert_eq!(
            with(&[a.clone(), b.clone()], 200),
            "ready · 2 models loaded, 2.0 GiB planned · waiting for requests on http://x"
        );
        b.measured = Some(GIB / 2);
        let both = [a.clone(), b.clone()];
        let long =
            "ready · 2 models loaded · a 1.5 GiB, b 0.5 GiB · waiting for requests on http://x";
        assert_eq!(with(&both, long.chars().count()), long);
        let middle = "ready · a 1.5 GiB, b 0.5 GiB · waiting for requests";
        assert_eq!(with(&both, long.chars().count() - 1), middle);
        assert_eq!(
            with(&both, middle.chars().count() - 1),
            "ready · 2 models loaded, 2.0 GiB · waiting for re…"
        );
        assert_eq!(with(&both, 20), "ready · 2 models lo…");
        b.requests = 1;
        let busy = [a, b];
        assert_eq!(
            with(&busy, 200),
            "b working · 1 request · memory a 1.5 GiB, b 0.5 GiB"
        );
        assert_eq!(with(&busy, 40), "b working · 1 request · memory 2.0 GiB");
        assert_eq!(with(&busy, 25), "b working · 1 request");
    }

    #[test]
    fn the_memory_event_has_measured_models_and_the_planned_budget() {
        let mut m = Memory {
            budget: Budget {
                bytes: 10 * GIB,
                planned_bytes: 3 * GIB,
                left_bytes: 7 * GIB,
            },
            pools: Vec::new(),
        };
        assert_eq!(
            words(Event::Memory(m.clone())),
            "14:03:22  memory  no model loaded · budget 10.00 GiB, 7.00 GiB left by plan\n"
        );
        let share = |name: &str, state, bytes| Share {
            name: name.into(),
            state,
            bytes,
            sampled: true,
            planned_bytes: GIB,
        };
        m.pools.push(Pool {
            gpu: None,
            name: "system".into(),
            total_bytes: 24 * GIB,
            used_bytes: 12 * GIB,
            other_bytes: None,
            free_bytes: None,
            models: vec![
                share("a", State::Ready, Some(GIB * 3 / 2)),
                share("b", State::Loading, Some(GIB / 4)),
                share("c", State::Ready, None),
            ],
        });
        let e = Event::Memory(m);
        assert!(!is_problem(&e), "--quiet hides it");
        assert_eq!(
            words(e),
            "14:03:22  memory  a 1.50 GiB · b 0.25 GiB (loading) · c unknown · budget 10.00 GiB, 7.00 GiB left by plan\n"
        );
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
            project: "shop".into(),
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
        let stopping = |why, in_flight, refused| Event::Stopping {
            why,
            in_flight,
            refused,
            grace: Duration::from_secs(5),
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
            finished(End::ServerStopped),
            stopping(StopReason::Interrupt, 0, 0),
            stopping(StopReason::Interrupt, 1, 0),
            stopping(StopReason::Down, 2, 3),
            Event::Cutting {
                why: Cut::Limit(Duration::from_secs(5)),
                in_flight: 1,
            },
            Event::Cutting {
                why: Cut::AtOnce(StopReason::Interrupt),
                in_flight: 0,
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
        14:03:22  alpha  finished · from shop · 128 tokens · 62.1 tok/s · first token 0.21 s · 2.3 s total
        14:03:22  alpha  request failed · the runtime answered HTTP 500 · from shop · 128 tokens · 62.1 tok/s · first token 0.21 s · 2.3 s total
        14:03:22  alpha  cut · the client left · from shop · 128 tokens · 62.1 tok/s · first token 0.21 s · 2.3 s total
        14:03:22  alpha  request gave up after 30 s in the queue · it is still loading
        14:03:22  alpha  request refused · it needs 3.0 GiB, this machine can free 2.0 GiB
        14:03:22  ?[2Jgpt  request refused · not in models.lock
        14:03:22  alpha  request refused · the prompt is about 9000 tokens, the context is 4096
        14:03:22  alpha  prompt too long · request sent to long, which has a larger context
        14:03:22  alpha  unloading · evicted to make room for beta
        14:03:22  alpha  unloading · unused for 5 min 00 s
        14:03:22  alpha  crashed · exited unexpectedly (signal: 9) · restart 1 of 3 in 1 s · log logs/alpha.log
        14:03:22  alpha  failed · gave up after 3 restarts · log logs/alpha.log
        14:03:22  alpha  cut · the server stopped · from shop · 128 tokens · 62.1 tok/s · first token 0.21 s · 2.3 s total
        14:03:22  loadmaster  stopping · Ctrl-C
        14:03:22  loadmaster  stopping · Ctrl-C · waits up to 5 s for 1 response · a second Ctrl-C stops at once
        14:03:22  loadmaster  stopping · lm down · 3 waiting requests refused · waits up to 5 s for 2 responses · Ctrl-C stops at once
        14:03:22  loadmaster  5 s are over · 1 response cut
        14:03:22  loadmaster  stopping at once · Ctrl-C
        ");
    }
}
