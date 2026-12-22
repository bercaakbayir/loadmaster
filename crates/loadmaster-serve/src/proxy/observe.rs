//! Stage 3: wraps the response stream on its way back to the client.
//!
//! Today: keep the lease for as long as the body streams, so the model is not evicted
//! mid-stream. A feature that measures the response (tokens per second, time to the first
//! token) looks at the chunks here.
//!
//! The rule of this stage: every chunk goes on to the client unchanged, with the same
//! bytes and the same boundaries. Look, do not touch.

use axum::body::Bytes;
use futures_util::{Stream, StreamExt};

use super::{App, Request};

/// `stream`, with `lease` held until the stream is dropped. `lease` is generic so that a
/// test can pass its own guard.
pub(super) fn wrap<S, E, L>(
    _app: &App,
    _req: &Request,
    lease: L,
    stream: S,
) -> impl Stream<Item = Result<Bytes, E>> + Send + 'static
where
    S: Stream<Item = Result<Bytes, E>> + Send + 'static,
    L: Send + 'static,
{
    stream.map(move |chunk| {
        let _held = &lease;
        chunk
    })
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use super::*;
    use crate::{Options, Routes, Supervisor};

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
        App {
            sup: Supervisor::new(opts, Vec::new()),
            routes: Arc::new(Routes {
                by_name: HashMap::new(),
                listed: Vec::new(),
            }),
            http: reqwest::Client::new(),
            shutdown: Arc::new(tokio::sync::Notify::new()),
        }
    }

    /// What the client receives for a backend body sent as `chunks`, and whether the lease
    /// was still held when the last chunk arrived.
    fn forwarded(chunks: &[&[u8]]) -> (Vec<Bytes>, bool) {
        let req = Request {
            model: "alpha".into(),
            json: serde_json::json!({ "model": "alpha" }),
        };
        let released = Arc::new(AtomicBool::new(false));
        let backend: Vec<Result<Bytes, std::io::Error>> = chunks
            .iter()
            .map(|c| Ok(Bytes::copy_from_slice(c)))
            .collect();
        let stream = wrap(
            &app(),
            &req,
            Guard(Arc::clone(&released)),
            futures_util::stream::iter(backend),
        );
        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        rt.block_on(async {
            let mut stream = std::pin::pin!(stream);
            let mut out = Vec::new();
            let mut held = true;
            while let Some(chunk) = stream.next().await {
                held &= !released.load(Ordering::SeqCst);
                out.push(chunk.unwrap());
            }
            (out, held)
        })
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
        let (client, held) = forwarded(&backend);
        assert_eq!(client, backend);
        assert!(held, "the lease is held until the stream ends");
    }

    #[test]
    fn a_whole_response_passes_through_unchanged() {
        let body: &[u8] = br#"{"id":"chatcmpl-1","object":"chat.completion","choices":[{"message":{"role":"assistant","content":"hi"}}],"usage":{"prompt_tokens":3,"completion_tokens":1}}"#;
        let (client, held) = forwarded(&[body]);
        assert_eq!(client, [body]);
        assert!(held);
    }

    #[test]
    fn the_lease_is_released_when_the_stream_is_dropped() {
        let released = Arc::new(AtomicBool::new(false));
        let req = Request {
            model: "alpha".into(),
            json: serde_json::Value::Null,
        };
        let stream = wrap(
            &app(),
            &req,
            Guard(Arc::clone(&released)),
            futures_util::stream::iter([Ok::<_, std::io::Error>(Bytes::from_static(b"x"))]),
        );
        assert!(!released.load(Ordering::SeqCst));
        drop(stream);
        assert!(released.load(Ordering::SeqCst));
    }
}
