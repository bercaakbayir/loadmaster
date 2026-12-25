//! Stage 4: wraps the response stream on its way back to the client.
//!
//! It keeps the lease for as long as the body streams, so the model is not evicted
//! mid-stream. It also measures the response for the traffic metrics (ADR 0019): the time
//! to the first token, the live generation speed while a stream runs, and the token counts
//! at the end.
//!
//! The rule of this stage: every chunk goes on to the client unchanged, with the same
//! bytes and the same boundaries. Look, do not touch. The [`Reader`] works on a copy of
//! the bytes, keeps numbers only, and never keeps a prompt or generated text.

use std::sync::Arc;
use std::task::Poll;
use std::time::Instant;

use axum::body::Bytes;
use futures_util::Stream;
use serde_json::Value;

use super::{App, Request};
use crate::events::{End, Event};
use crate::metrics::traffic::Finished;
use crate::supervisor::Supervisor;

/// A streamed response is read line by line. A line longer than this is not an SSE event
/// worth parsing (an image in a data URL, say), and the reader gives up on the response.
const MAX_LINE: usize = 1 << 20;
/// A response that is not streamed is parsed once, at its end, if it is at most this long.
const MAX_BODY: usize = 8 << 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// Nothing seen yet.
    Unknown,
    /// Server-sent events: a streamed completion.
    Sse,
    /// One JSON object: a completion that is not streamed.
    Json,
    /// Something else, or too large: not measured.
    Other,
}

/// What a response said about its own tokens.
#[derive(Debug, Default, Clone, PartialEq)]
struct Counts {
    prompt_tokens: Option<u64>,
    gen_tokens: Option<u64>,
    /// llama.cpp's own timer (`timings.predicted_per_second`).
    gen_tok_s: Option<f64>,
}

/// Reads a copy of the response as it passes, for its numbers.
struct Reader {
    kind: Kind,
    /// SSE: the line that is not complete yet. JSON: the body so far.
    buf: Vec<u8>,
    /// Streamed chunks that carried generated text.
    chunks: u64,
    /// SSE: the end marker `[DONE]` passed.
    done: bool,
    counts: Counts,
}

/// Does this streamed event carry generated text? OpenAI chat (`delta`), OpenAI
/// completions (`text`) and llama.cpp's `/completion` (`content`).
fn generates(event: &Value) -> bool {
    let text = |v: &Value| v.as_str().is_some_and(|s| !s.is_empty());
    let choice = &event["choices"][0];
    let delta = &choice["delta"];
    text(&delta["content"])
        || text(&delta["reasoning_content"])
        || text(&delta["reasoning"])
        || delta["tool_calls"]
            .as_array()
            .is_some_and(|a| !a.is_empty())
        || text(&choice["text"])
        || text(&event["content"])
}

impl Reader {
    fn new() -> Self {
        Reader {
            kind: Kind::Unknown,
            buf: Vec::new(),
            chunks: 0,
            done: false,
            counts: Counts::default(),
        }
    }

    /// Token counts and timers, from `usage` (OpenAI), `timings` (llama.cpp) or
    /// `tokens_predicted` (llama.cpp's `/completion`).
    fn take(&mut self, v: &Value) {
        let n = |v: &Value| v.as_f64().filter(|x| *x >= 0.0).map(|x| x as u64);
        let c = &mut self.counts;
        let (usage, timings) = (&v["usage"], &v["timings"]);
        if let Some(x) = n(&timings["predicted_n"])
            .or(n(&usage["completion_tokens"]))
            .or(n(&v["tokens_predicted"]))
        {
            c.gen_tokens = Some(x);
        }
        if let Some(x) = n(&timings["prompt_n"])
            .or(n(&usage["prompt_tokens"]))
            .or(n(&v["tokens_evaluated"]))
        {
            c.prompt_tokens = Some(x);
        }
        if let Some(x) = timings["predicted_per_second"]
            .as_f64()
            .filter(|x| *x > 0.0)
        {
            c.gen_tok_s = Some(x);
        }
    }

    /// Look at the next bytes of the body. Gives how many streamed chunks with generated
    /// text they completed.
    fn feed(&mut self, bytes: &[u8]) -> u64 {
        if self.kind == Kind::Unknown {
            self.kind = match bytes.iter().find(|b| !b.is_ascii_whitespace()) {
                None => return 0,
                Some(b'{') => Kind::Json,
                // `data:`, `event:`, `id:`, `retry:` or a `:` comment.
                Some(b'd' | b'e' | b'i' | b'r' | b':') => Kind::Sse,
                Some(_) => Kind::Other,
            };
        }
        match self.kind {
            Kind::Json => {
                if self.buf.len() + bytes.len() > MAX_BODY {
                    self.give_up();
                } else {
                    self.buf.extend_from_slice(bytes);
                }
                0
            }
            Kind::Sse => {
                let mut seen = 0;
                self.buf.extend_from_slice(bytes);
                while let Some(end) = self.buf.iter().position(|b| *b == b'\n') {
                    let line: Vec<u8> = self.buf.drain(..=end).collect();
                    let Some(data) = line.strip_prefix(b"data:") else {
                        continue;
                    };
                    self.done |= data.trim_ascii() == b"[DONE]";
                    let Ok(event) = serde_json::from_slice::<Value>(data) else {
                        continue;
                    };
                    self.take(&event);
                    if generates(&event) {
                        seen += 1;
                    }
                }
                if self.buf.len() > MAX_LINE {
                    self.give_up();
                }
                self.chunks += seen;
                seen
            }
            Kind::Unknown | Kind::Other => 0,
        }
    }

    fn give_up(&mut self) {
        self.kind = Kind::Other;
        self.buf = Vec::new();
    }

    /// The body ended: a response that was not streamed is parsed now.
    fn end(&mut self) {
        if self.kind == Kind::Json
            && let Ok(v) = serde_json::from_slice::<Value>(&self.buf)
        {
            self.take(&v);
        }
        self.buf = Vec::new();
    }
}

/// One request at a backend, from the moment it is sent until its response ends. Dropping
/// it reports what was measured, so a request that fails or a client that leaves is
/// counted too.
pub(super) struct Watch {
    sup: Arc<Supervisor>,
    model: String,
    project: String,
    id: u64,
    sent: Instant,
    first: Option<Instant>,
    last: Option<Instant>,
    /// The HTTP status of the backend's answer, once it answered.
    status: Option<u16>,
    /// How the body ended; `None` while it streams.
    end: Option<BodyEnd>,
    reader: Reader,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BodyEnd {
    Whole,
    Broken,
    /// The server stopped first.
    Cut,
}

/// Call this just before the request goes to the backend: the time to the first token
/// counts from here, after any wait for a load.
pub(super) fn start(app: &App, req: &Request) -> Watch {
    Watch {
        id: app.sup.metrics.traffic.begin(&req.model),
        sup: Arc::clone(&app.sup),
        model: req.model.clone(),
        project: req.project.clone(),
        sent: Instant::now(),
        first: None,
        last: None,
        status: None,
        end: None,
        reader: Reader::new(),
    }
}

impl Watch {
    /// The server stops and does not wait for the rest.
    pub(super) fn cut(&mut self) {
        self.end = Some(BodyEnd::Cut);
    }

    /// The backend answered with this HTTP status; its body comes next.
    pub(super) fn answered(&mut self, status: u16) {
        self.status = Some(status);
    }

    fn how_it_ended(&self) -> End {
        match (self.status, self.end) {
            (_, Some(BodyEnd::Cut)) => End::ServerStopped,
            (Some(status), Some(BodyEnd::Whole)) => End::Complete(status),
            // Some clients close the connection at the end marker.
            (Some(status), None) if self.reader.done => End::Complete(status),
            (Some(_), None) => End::ClientLeft,
            (None, _) | (_, Some(BodyEnd::Broken)) => End::Broken,
        }
    }

    fn see(&mut self, bytes: &[u8]) {
        let seen = self.reader.feed(bytes);
        if seen > 0 {
            let now = Instant::now();
            self.first.get_or_insert(now);
            self.last = Some(now);
            self.sup
                .metrics
                .traffic
                .generated(&self.model, self.id, seen, now);
        }
    }

    fn finished(&mut self) -> Finished {
        self.reader.end();
        let counts = self.reader.counts.clone();
        match self.reader.kind {
            Kind::Sse => {
                let gen_tokens = counts
                    .gen_tokens
                    .or((self.reader.chunks > 0).then_some(self.reader.chunks));
                // Without the backend's timer: the tokens after the first one, over the
                // time after the first one.
                let timed = || {
                    let span = self.last?.duration_since(self.first?).as_secs_f64();
                    let n = gen_tokens?;
                    (n > 1 && span > 0.0).then(|| (n - 1) as f64 / span)
                };
                Finished {
                    gen_tokens,
                    prompt_tokens: counts.prompt_tokens,
                    gen_tok_s: counts.gen_tok_s.or_else(timed),
                    ttft: self.first.map(|t| t.duration_since(self.sent)),
                }
            }
            _ => {
                // Not streamed: without the backend's timer, the tokens over the whole
                // request. That holds the prompt processing too, so it reads low.
                let whole = || {
                    let span = self.sent.elapsed().as_secs_f64();
                    counts
                        .gen_tokens
                        .filter(|n| *n > 0 && span > 0.0)
                        .map(|n| n as f64 / span)
                };
                Finished {
                    gen_tokens: counts.gen_tokens,
                    prompt_tokens: counts.prompt_tokens,
                    gen_tok_s: counts.gen_tok_s.or_else(whole),
                    ttft: None,
                }
            }
        }
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        let fin = self.finished();
        self.sup.metrics.traffic.finish(&self.model, self.id, &fin);
        let end = self.how_it_ended();
        self.sup
            .metrics
            .clients
            .finish(&self.model, &self.project, &fin, end.failed());
        self.sup.emit(|| Event::Finished {
            model: self.model.clone(),
            project: self.project.clone(),
            end,
            measured: fin,
            took: self.sent.elapsed(),
        });
    }
}

/// What a response holds while it streams. The fields drop in this order: the end of the
/// response is reported before the lease lets another model take its place.
struct Held<L> {
    watch: Watch,
    _lease: L,
}

impl<L> Held<L> {
    fn see<E>(&mut self, next: &Poll<Option<Result<Bytes, E>>>) {
        match next {
            Poll::Ready(Some(Ok(bytes))) => self.watch.see(bytes),
            Poll::Ready(Some(Err(_))) => self.watch.end = Some(BodyEnd::Broken),
            Poll::Ready(None) => {
                self.watch.end.get_or_insert(BodyEnd::Whole);
            }
            Poll::Pending => {}
        }
    }
}

/// `stream`, with `lease` held until the stream is dropped, and `watch` reading each chunk
/// as it passes. When `cut` is over, the stream ends with an error, so that the client sees
/// that its response is not whole. `lease` is generic so that a test can pass its own guard.
pub(super) fn wrap<S, E, L>(
    watch: Watch,
    lease: L,
    stream: S,
    cut: impl Future<Output = ()> + Send + 'static,
) -> impl Stream<Item = Result<Bytes, axum::BoxError>> + Send + 'static
where
    S: Stream<Item = Result<Bytes, E>> + Send + 'static,
    E: Into<axum::BoxError>,
    L: Send + 'static,
{
    let mut held = Held {
        watch,
        _lease: lease,
    };
    let mut stream = Box::pin(stream);
    let mut cut = Box::pin(cut);
    futures_util::stream::poll_fn(move |cx| {
        if held.watch.end.is_some() {
            return Poll::Ready(None);
        }
        if cut.as_mut().poll(cx).is_ready() {
            held.watch.cut();
            return Poll::Ready(Some(Err("the server stopped".into())));
        }
        let next = stream.as_mut().poll_next(cx);
        held.see(&next);
        next.map(|n| n.map(|r| r.map_err(Into::into)))
    })
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use futures_util::StreamExt;

    use super::*;
    use crate::metrics::traffic::Snapshot;
    use crate::process::LaunchSpec;
    use crate::supervisor::ModelSpec;
    use crate::{Options, Routes};

    struct Guard(Arc<AtomicBool>);

    impl Drop for Guard {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    fn app() -> App {
        let opts = Options {
            budget: 0,
            load_timeout: Duration::ZERO,
            idle_unload: Duration::ZERO,
            max_restarts: 0,
            backoff: Duration::ZERO,
            stop_grace: Duration::ZERO,
        };
        let alpha = ModelSpec {
            name: "alpha".into(),
            launch: LaunchSpec {
                argv: Vec::new(),
                env: Vec::new(),
                log: "alpha.log".into(),
                ready_path: "/health".into(),
            },
            bytes: 0,
            keep_warm: false,
            idle_unload: None,
        };
        App {
            sup: Supervisor::new(opts, vec![alpha]),
            routes: Arc::new(Routes {
                by_name: HashMap::new(),
                listed: Vec::new(),
            }),
            http: reqwest::Client::new(),
            shutdown: Arc::new(tokio::sync::Notify::new()),
        }
    }

    fn request() -> Request {
        Request {
            model: "alpha".into(),
            json: serde_json::json!({ "model": "alpha" }),
            project: "shop".into(),
        }
    }

    fn traffic(app: &App) -> Snapshot {
        app.sup
            .metrics
            .traffic
            .snapshot("alpha", Instant::now())
            .unwrap()
    }

    /// What the client receives for a backend body sent as `chunks`, whether the lease
    /// was still held when the last chunk arrived, and the traffic numbers afterwards.
    fn forwarded(chunks: &[&[u8]]) -> (Vec<Bytes>, bool, Snapshot) {
        let app = app();
        let released = Arc::new(AtomicBool::new(false));
        let backend: Vec<Result<Bytes, std::io::Error>> = chunks
            .iter()
            .map(|c| Ok(Bytes::copy_from_slice(c)))
            .collect();
        let stream = wrap(
            start(&app, &request()),
            Guard(Arc::clone(&released)),
            futures_util::stream::iter(backend),
            std::future::pending(),
        );
        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let (out, held) = rt.block_on(async {
            let mut stream = std::pin::pin!(stream);
            let mut out = Vec::new();
            let mut held = true;
            while let Some(chunk) = stream.next().await {
                held &= !released.load(Ordering::SeqCst);
                // While the body streams, the request is in flight.
                assert_eq!(traffic(&app).requests, 1);
                out.push(chunk.unwrap());
            }
            (out, held)
        });
        (out, held, traffic(&app))
    }

    #[test]
    fn a_streamed_response_passes_through_chunk_for_chunk() {
        // SSE events, one split across two chunks, an empty chunk and bytes that are not
        // UTF-8: the client gets the same chunks.
        let backend: [&[u8]; 6] = [
            b"data: {\"choices\":[{\"delta\":{\"content\":\"he\"}}]}\n\n",
            b"data: {\"choices\":[{\"delta\":{\"con",
            b"tent\":\"llo\"}}]}\n\n",
            b"",
            b"\xff\xfe\x00\r\n",
            b"data: [DONE]\n\n",
        ];
        let (client, held, traffic) = forwarded(&backend);
        assert_eq!(client, backend);
        assert!(held, "the lease is held until the stream ends");
        // Two chunks carried text, one of them split across two reads.
        assert_eq!(traffic.gen_tokens_total, 2);
        assert_eq!((traffic.requests, traffic.requests_total), (0, 1));
        assert!(traffic.last_ttft_ms.is_some());
    }

    #[test]
    fn a_streamed_response_gives_exact_counts_when_the_backend_sends_them() {
        // llama-server: `timings` in the last chunk. The role chunk generates nothing.
        let backend: [&[u8]; 5] = [
            b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n",
            b"data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"reasoning_content\":\"b\"}}]}\n\n",
            b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0}]}}]}\n\n",
            b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"timings\":{\"prompt_n\":24,\"predicted_n\":128,\"predicted_per_second\":41.2}}\n\n",
            b"data: [DONE]\n\n",
        ];
        let (client, _, traffic) = forwarded(&backend);
        assert_eq!(client, backend);
        assert_eq!(traffic.gen_tokens_total, 128);
        assert_eq!(traffic.prompt_tokens_total, 24);
        assert_eq!(traffic.last_tok_s, Some(41.2));
        assert!(!traffic.live);

        // OpenAI: a `usage` chunk with no choices.
        let (_, _, traffic) = forwarded(&[
            b"data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n",
            b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":9}}\n\n",
        ]);
        assert_eq!(
            (traffic.gen_tokens_total, traffic.prompt_tokens_total),
            (9, 7)
        );
    }

    #[test]
    fn a_whole_response_passes_through_unchanged() {
        let body: &[u8] = br#"{"id":"chatcmpl-1","object":"chat.completion","choices":[{"message":{"role":"assistant","content":"hi"}}],"usage":{"prompt_tokens":3,"completion_tokens":1}}"#;
        let (client, held, traffic) = forwarded(&[body]);
        assert_eq!(client, [body]);
        assert!(held);
        // Not streamed: the counts come from `usage`, and there is no first-token time.
        assert_eq!(
            (traffic.gen_tokens_total, traffic.prompt_tokens_total),
            (1, 3)
        );
        assert!(traffic.last_tok_s.is_some());
        assert_eq!(traffic.last_ttft_ms, None);

        // The same body in two reads, with llama.cpp's timer.
        let (_, _, traffic) = forwarded(&[
            br#"{"choices":[{"message":{"content":"hi"}}],"timings":{"prompt_n":5,"#,
            br#""predicted_n":16,"predicted_per_second":50.0}}"#,
        ]);
        assert_eq!(traffic.gen_tokens_total, 16);
        assert_eq!(traffic.last_tok_s, Some(50.0));
    }

    #[test]
    fn a_response_that_is_not_a_completion_is_counted_and_not_measured() {
        for body in [
            &b"<html>bad gateway</html>"[..],
            br#"{"error":{"message":"no"}}"#,
            b"",
        ] {
            let (client, _, traffic) = forwarded(&[body]);
            assert_eq!(client, [body]);
            assert_eq!((traffic.requests_total, traffic.gen_tokens_total), (1, 0));
            assert_eq!(traffic.last_tok_s, None);
        }
    }

    #[test]
    fn the_reader_keeps_no_text() {
        let mut r = Reader::new();
        r.feed(b"data: {\"choices\":[{\"delta\":{\"content\":\"secret words\"}}]}\n\ndata: {\"cho");
        // Only the incomplete line waits in the buffer, and it is dropped at the end.
        assert_eq!(r.buf, b"data: {\"cho");
        r.end();
        assert!(r.buf.is_empty());
        assert_eq!(r.chunks, 1);
    }

    #[test]
    fn the_lease_is_released_when_the_stream_is_dropped() {
        let app = app();
        let released = Arc::new(AtomicBool::new(false));
        let stream = wrap(
            start(&app, &request()),
            Guard(Arc::clone(&released)),
            futures_util::stream::iter([Ok::<_, std::io::Error>(Bytes::from_static(b"x"))]),
            std::future::pending(),
        );
        assert!(!released.load(Ordering::SeqCst));
        assert_eq!(traffic(&app).requests, 1);
        drop(stream);
        assert!(released.load(Ordering::SeqCst));
        // A client that leaves ends the request for the traffic numbers too.
        let t = traffic(&app);
        assert_eq!((t.requests, t.requests_total), (0, 1));
    }

    #[test]
    fn a_request_that_never_gets_a_response_is_not_left_in_flight() {
        let app = app();
        let watch = start(&app, &request());
        assert_eq!(traffic(&app).requests, 1);
        drop(watch);
        assert_eq!(traffic(&app).requests, 0);
    }
}
