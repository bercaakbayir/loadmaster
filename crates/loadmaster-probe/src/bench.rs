//! Speed measurement for `loadmaster bench` (ADR 0018): send a fixed prompt set to an
//! OpenAI-compatible endpoint as streamed chat completions and time each one.
//!
//! Nothing here keeps the text a model wrote. A [`Sample`] holds counts and times only.

use std::time::Instant;

use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::client::Client;

/// The checked-in prompt set.
const PROMPTS: &str = include_str!("../bench/prompts.toml");

#[derive(Debug, Clone, Deserialize)]
pub struct Prompt {
    /// The name results are stored under. The text is never stored.
    pub id: String,
    pub max_tokens: u32,
    pub system: Option<String>,
    pub user: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PromptSet {
    /// Raised with every change to the prompts.
    pub version: u32,
    #[serde(rename = "prompt")]
    pub prompts: Vec<Prompt>,
    /// BLAKE3 of the file, so a result names the exact prompts it measured.
    #[serde(skip)]
    pub digest: String,
}

/// The prompt set built into this binary.
pub fn builtin() -> PromptSet {
    let mut set: PromptSet = toml::from_str(PROMPTS).expect("bench/prompts.toml is valid");
    set.digest = blake3::hash(PROMPTS.as_bytes()).to_hex().to_string();
    set
}

/// Where a speed came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    /// The backend's own timers (llama.cpp's `timings`): exact, with no network time.
    Backend,
    /// Token counts from `usage`, divided by time measured at the client.
    WallClock,
    /// No token counts at all: one streamed chunk counted as one token.
    Chunks,
}

impl Source {
    pub fn as_str(self) -> &'static str {
        match self {
            Source::Backend => "backend",
            Source::WallClock => "wall_clock",
            Source::Chunks => "chunks",
        }
    }
}

/// One timed request.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Sample {
    /// From sending the request to the first chunk with generated text.
    pub ttft_ms: f64,
    pub prompt_tokens: Option<u64>,
    pub gen_tokens: Option<u64>,
    pub prompt_tok_s: Option<f64>,
    pub gen_tok_s: Option<f64>,
    pub source: Source,
}

/// The median of several [`Sample`]s of one prompt.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PromptResult {
    pub prompt: String,
    /// Timed runs that this is the median of.
    pub runs: usize,
    pub ttft_ms: f64,
    pub prompt_tokens: Option<u64>,
    pub gen_tokens: Option<u64>,
    pub prompt_tok_s: Option<f64>,
    pub gen_tok_s: Option<f64>,
    pub source: Source,
}

fn body(model: &str, p: &Prompt) -> Value {
    let mut messages = Vec::new();
    if let Some(s) = &p.system {
        messages.push(json!({ "role": "system", "content": s }));
    }
    messages.push(json!({ "role": "user", "content": p.user }));
    json!({
        "model": model,
        "messages": messages,
        "max_tokens": p.max_tokens,
        "temperature": 0,
        "seed": 42,
        "stream": true,
        "stream_options": { "include_usage": true },
        // llama.cpp: process the whole prompt every time, so prompt speed is measured.
        "cache_prompt": false,
    })
}

/// A delta that carries generated text: content, reasoning or a tool call.
fn generates(delta: &Value) -> bool {
    let text = |k: &str| delta[k].as_str().is_some_and(|s| !s.is_empty());
    text("content")
        || text("reasoning_content")
        || text("reasoning")
        || delta["tool_calls"]
            .as_array()
            .is_some_and(|a| !a.is_empty())
}

/// Send one prompt and time the stream.
pub async fn measure(c: &Client, model: &str, p: &Prompt) -> Result<Sample, String> {
    let start = Instant::now();
    let resp = c
        .request("/v1/chat/completions", &body(model, p))
        .send()
        .await
        .map_err(|e| format!("request failed: {e}"))?;
    let status = resp.status();
    if !status.is_success() {
        let text = resp.text().await.unwrap_or_default();
        return Err(format!("HTTP {}: {}", status.as_u16(), text.trim()));
    }
    let (mut first, mut last) = (None, None);
    let mut chunks = 0u64;
    let (mut usage, mut timings) = (Value::Null, Value::Null);
    let mut pending = Vec::new();
    let mut stream = resp.bytes_stream();
    while let Some(part) = stream.next().await {
        let part = part.map_err(|e| format!("the stream was cut: {e}"))?;
        let now = Instant::now();
        pending.extend_from_slice(&part);
        while let Some(end) = pending.iter().position(|b| *b == b'\n') {
            let line: Vec<u8> = pending.drain(..=end).collect();
            let line = String::from_utf8_lossy(&line);
            let Some(data) = line.trim().strip_prefix("data:").map(str::trim) else {
                continue;
            };
            let Ok(chunk) = serde_json::from_str::<Value>(data) else {
                continue;
            };
            if let Some(e) = chunk.get("error") {
                return Err(format!("the backend sent an error: {e}"));
            }
            if !chunk["usage"].is_null() {
                usage = chunk["usage"].clone();
            }
            if !chunk["timings"].is_null() {
                timings = chunk["timings"].clone();
            }
            if generates(&chunk["choices"][0]["delta"]) {
                chunks += 1;
                first.get_or_insert(now);
                last = Some(now);
            }
        }
    }
    let (Some(first), Some(last)) = (first, last) else {
        return Err("the model generated nothing".into());
    };
    let ttft_s = first.duration_since(start).as_secs_f64();
    let gen_s = last.duration_since(first).as_secs_f64();
    // Tokens after the first one, over the time after the first one.
    let rate = |n: u64| (n > 1 && gen_s > 0.0).then(|| (n - 1) as f64 / gen_s);
    let n = |v: &Value| v.as_f64().map(|x| x as u64);
    let sample = |prompt_tokens, gen_tokens, prompt_tok_s, gen_tok_s, source| Sample {
        ttft_ms: ttft_s * 1000.0,
        prompt_tokens,
        gen_tokens,
        prompt_tok_s,
        gen_tok_s,
        source,
    };
    Ok(
        if let (Some(pp), Some(tg)) = (
            timings["prompt_per_second"].as_f64(),
            timings["predicted_per_second"].as_f64(),
        ) {
            sample(
                n(&timings["prompt_n"]),
                n(&timings["predicted_n"]),
                Some(pp),
                Some(tg),
                Source::Backend,
            )
        } else if let Some(generated) = usage["completion_tokens"].as_u64() {
            let prompt = usage["prompt_tokens"].as_u64();
            sample(
                prompt,
                Some(generated),
                // The time to the first token is mostly prompt processing; it also holds
                // the network and one generated token, so this reads a little low.
                prompt.filter(|_| ttft_s > 0.0).map(|p| p as f64 / ttft_s),
                rate(generated),
                Source::WallClock,
            )
        } else {
            sample(None, None, None, rate(chunks), Source::Chunks)
        },
    )
}

pub(crate) fn median(mut v: Vec<f64>) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(f64::total_cmp);
    let mid = v.len() / 2;
    Some(if v.len() % 2 == 1 {
        v[mid]
    } else {
        (v[mid - 1] + v[mid]) / 2.0
    })
}

/// The median of each number over `samples` (which is not empty). Times and speeds are
/// rounded to one decimal, as `status` and `history` give them: a wall clock measures no
/// finer, and `37.398208000000004` in `--json` says otherwise.
pub fn summarize(prompt: &str, samples: &[Sample]) -> PromptResult {
    let of = |f: fn(&Sample) -> Option<f64>| {
        median(samples.iter().filter_map(f).collect()).map(|x| (x * 10.0).round() / 10.0)
    };
    PromptResult {
        prompt: prompt.to_owned(),
        runs: samples.len(),
        ttft_ms: of(|s| Some(s.ttft_ms)).unwrap_or(0.0),
        prompt_tokens: of(|s| s.prompt_tokens.map(|n| n as f64)).map(|n| n.round() as u64),
        gen_tokens: of(|s| s.gen_tokens.map(|n| n as f64)).map(|n| n.round() as u64),
        prompt_tok_s: of(|s| s.prompt_tok_s),
        gen_tok_s: of(|s| s.gen_tok_s),
        source: samples[0].source,
    }
}

/// Run the whole set: one warm-up request that is not counted (the first request after a
/// load pays for one-time setup), then each prompt `repeat` times.
pub async fn run(
    c: &Client,
    model: &str,
    set: &PromptSet,
    repeat: usize,
) -> Result<Vec<PromptResult>, String> {
    let first = set.prompts.first().ok_or("the prompt set is empty")?;
    measure(c, model, first)
        .await
        .map_err(|e| format!("warm-up: {e}"))?;
    let mut out = Vec::new();
    for p in &set.prompts {
        let mut samples = Vec::new();
        for _ in 0..repeat.max(1) {
            samples.push(
                measure(c, model, p)
                    .await
                    .map_err(|e| format!("prompt `{}`: {e}", p.id))?,
            );
        }
        out.push(summarize(&p.id, &samples));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::fake::{Config, Impersonate};

    async fn fake(cfg: Config) -> Client {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(crate::fake::serve(listener, cfg));
        Client::new(&url, Duration::from_secs(10), None)
    }

    #[test]
    fn the_prompt_set_is_valid() {
        let set = builtin();
        assert_eq!(set.version, 1);
        assert_eq!(set.digest.len(), 64);
        let ids: Vec<&str> = set.prompts.iter().map(|p| p.id.as_str()).collect();
        assert_eq!(ids, ["short", "long"]);
        // `long` is long enough for a stable prompt speed.
        assert!(set.prompts[1].user.split_whitespace().count() > 700);
        assert!(set.prompts.iter().all(|p| p.max_tokens == 128));
    }

    #[tokio::test]
    async fn backend_timings_win_when_the_backend_sends_them() {
        let c = fake(Config {
            speed: (1830.0, 41.2),
            ..Config::default()
        })
        .await;
        let set = builtin();
        let r = run(&c, "fake-model", &set, 3).await.unwrap();
        assert_eq!(r.len(), 2);
        for (x, p) in r.iter().zip(&set.prompts) {
            assert_eq!(x.prompt, p.id);
            assert_eq!(x.runs, 3);
            assert_eq!(x.source, Source::Backend);
            assert_eq!(x.gen_tok_s, Some(41.2));
            assert_eq!(x.prompt_tok_s, Some(1830.0));
            assert_eq!(x.gen_tokens, Some(128));
            assert!(x.ttft_ms > 0.0);
        }
        // The fake counts one token per word.
        assert!(r[1].prompt_tokens.unwrap() > 700);
    }

    #[tokio::test]
    async fn without_timings_the_usage_counts_are_timed_at_the_client() {
        let c = fake(Config {
            impersonate: Impersonate::Vllm,
            ..Config::default()
        })
        .await;
        let s = measure(&c, "fake-model", &builtin().prompts[0])
            .await
            .unwrap();
        assert_eq!(s.source, Source::WallClock);
        assert_eq!(s.gen_tokens, Some(128));
        assert!(s.prompt_tok_s.unwrap() > 0.0);
    }

    #[tokio::test]
    async fn an_error_from_the_backend_is_an_error() {
        let c = Client::new("http://127.0.0.1:1", Duration::from_secs(2), None);
        let e = measure(&c, "m", &builtin().prompts[0]).await.unwrap_err();
        assert!(e.contains("request failed"), "{e}");
    }

    #[test]
    fn the_median_of_each_number() {
        let s = |ttft_ms, tg| Sample {
            ttft_ms,
            prompt_tokens: Some(10),
            gen_tokens: Some(128),
            prompt_tok_s: None,
            gen_tok_s: Some(tg),
            source: Source::WallClock,
        };
        let r = summarize("short", &[s(30.0, 40.0), s(10.0, 90.0), s(20.0, 50.0)]);
        assert_eq!(
            (r.ttft_ms, r.gen_tok_s, r.prompt_tok_s),
            (20.0, Some(50.0), None)
        );
        assert_eq!(median(vec![1.0, 2.0, 3.0, 10.0]), Some(2.5));
        let r = summarize("short", &[s(37.398208000000004, 41.23456)]);
        assert_eq!((r.ttft_ms, r.gen_tok_s), (37.4, Some(41.2)));
    }
}
