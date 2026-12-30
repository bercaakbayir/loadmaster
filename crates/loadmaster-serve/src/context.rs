//! Context fit at request time (ADR 0028), as pure functions.
//!
//! Before a request is forwarded, the server estimates how many tokens its prompt has and
//! compares that with the context its model is loaded with. A prompt that is too long goes
//! to a larger-context entry of the same model, or is refused with the numbers. Nothing here
//! looks at a clock, a process or the load state of a model: the same request and the same
//! lockfile give the same answer.

use std::fmt;

use serde_json::Value;

/// Bytes of UTF-8 text per token, for the estimate. OpenAI's rule of thumb for English
/// text: "1 token ~= 4 chars" (help.openai.com, "What are tokens and how to count them?").
/// Code and most other languages have more tokens per byte, so the estimate is on the low
/// side for them: a prompt is refused only when it is long by this generous measure.
pub const BYTES_PER_TOKEN: u64 = 4;

/// What the server does with a prompt that is longer than its model's context.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Mode {
    /// Send it to a larger-context entry of the same model, else refuse it.
    #[default]
    Route,
    /// Refuse it.
    Reject,
    /// Do not look at prompt sizes at all.
    Off,
}

/// What the check needs to know about one `models.lock` entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    pub name: String,
    /// Entries with the same family are the same weights on the same runtime: a request
    /// may move between them.
    pub family: String,
    /// The context one request gets (one slot's context).
    pub ctx: u32,
    /// The largest context the planner fits on this machine for this model, if it fits.
    pub max_ctx: Option<u32>,
}

/// The entries, in lockfile order, and the rule.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Table {
    pub mode: Mode,
    pub entries: Vec<Entry>,
}

/// The size of a request's prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Estimate {
    /// Bytes of prompt text found in the body.
    pub bytes: u64,
    /// Tokens the client sent as numbers (they are counted exactly).
    pub exact_tokens: u64,
    /// The estimate: `ceil(bytes / BYTES_PER_TOKEN) + exact_tokens`.
    pub tokens: u64,
}

/// A prompt that fits no entry it may go to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TooLong {
    pub model: String,
    pub prompt: Estimate,
    /// The context of the entry the request named.
    pub ctx: u32,
    pub max_ctx: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    /// Forward it as it is.
    Fits,
    /// Forward it to this entry: the same model with a context that holds the prompt.
    Route {
        to: String,
    },
    TooLong(TooLong),
}

/// Bytes of text in a message `content`: a string, or parts of which the `text` ones count.
/// Images and audio are not counted (the projector's token count is not known here).
fn content_bytes(content: &Value) -> u64 {
    match content {
        Value::String(s) => s.len() as u64,
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .map(|s| s.len() as u64)
            .sum(),
        _ => 0,
    }
}

/// `(bytes, exact tokens)` of a `prompt` or `input` value: text, tokens, or a batch of
/// either. Each item of a batch is its own sequence, so the longest one counts.
fn sequence_size(v: &Value) -> (u64, u64) {
    match v {
        Value::String(s) => (s.len() as u64, 0),
        Value::Array(items) if !items.is_empty() && items.iter().all(Value::is_number) => {
            (0, items.len() as u64)
        }
        Value::Array(items) => items
            .iter()
            .map(sequence_size)
            .max_by_key(|&(bytes, tokens)| bytes.div_ceil(BYTES_PER_TOKEN) + tokens)
            .unwrap_or((0, 0)),
        _ => (0, 0),
    }
}

/// Estimate the prompt of an OpenAI-style request body: chat `messages` (text content, tool
/// calls) and `tools`, a completion `prompt`, or an embedding `input`. A body with none of
/// them has an empty prompt.
pub fn estimate(body: &Value) -> Estimate {
    let mut bytes = 0u64;
    let mut exact_tokens = 0u64;
    for m in body
        .get("messages")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        bytes += m.get("content").map_or(0, content_bytes);
        for call in m
            .get("tool_calls")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let f = &call["function"];
            bytes += f["name"].as_str().map_or(0, str::len) as u64;
            bytes += f["arguments"].as_str().map_or(0, str::len) as u64;
        }
    }
    // Chat templates write the tool definitions into the prompt as JSON.
    for key in ["tools", "functions"] {
        if let Some(tools) = body.get(key).filter(|t| t.is_array()) {
            bytes += tools.to_string().len() as u64;
        }
    }
    for key in ["prompt", "input"] {
        if let Some(v) = body.get(key) {
            let (b, t) = sequence_size(v);
            bytes += b;
            exact_tokens += t;
        }
    }
    Estimate {
        bytes,
        exact_tokens,
        tokens: bytes.div_ceil(BYTES_PER_TOKEN) + exact_tokens,
    }
}

impl Table {
    /// What to do with `body`, a request for the entry `model`.
    ///
    /// The rule: a prompt whose estimate is at most the entry's context is forwarded. A
    /// longer one goes to the entry of the same family with the smallest context that holds
    /// it (the first in lockfile order, if two have that context). When there is none, or
    /// the mode is [`Mode::Reject`], the request is refused.
    pub fn decide(&self, model: &str, body: &Value) -> Verdict {
        if self.mode == Mode::Off {
            return Verdict::Fits;
        }
        let Some(entry) = self.entries.iter().find(|e| e.name == model) else {
            return Verdict::Fits;
        };
        let prompt = estimate(body);
        if prompt.tokens <= u64::from(entry.ctx) {
            return Verdict::Fits;
        }
        let larger = self
            .entries
            .iter()
            .filter(|e| e.family == entry.family && u64::from(e.ctx) >= prompt.tokens)
            // `min_by_key` keeps the first of equal contexts: lockfile order.
            .min_by_key(|e| e.ctx);
        match larger {
            Some(to) if self.mode == Mode::Route => Verdict::Route {
                to: to.name.clone(),
            },
            _ => Verdict::TooLong(TooLong {
                model: entry.name.clone(),
                prompt,
                ctx: entry.ctx,
                max_ctx: entry.max_ctx,
            }),
        }
    }
}

impl fmt::Display for Estimate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (self.bytes, self.exact_tokens) {
            (0, n) => write!(f, "{n} tokens"),
            (bytes, 0) => write!(
                f,
                "about {} tokens (estimated from {bytes} bytes of text at {BYTES_PER_TOKEN} bytes per token)",
                self.tokens
            ),
            (bytes, n) => write!(
                f,
                "about {} tokens ({n} sent as tokens, the rest estimated from {bytes} bytes of text at {BYTES_PER_TOKEN} bytes per token)",
                self.tokens
            ),
        }
    }
}

impl fmt::Display for TooLong {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let TooLong {
            model,
            prompt,
            ctx,
            max_ctx,
        } = self;
        write!(
            f,
            "the prompt is {prompt}, but `{model}` is loaded with a context of {ctx} tokens. "
        )?;
        match *max_ctx {
            None => write!(
                f,
                "The planner finds no larger context that fits this machine for this model: shorten the prompt"
            ),
            Some(max) if max <= *ctx => write!(
                f,
                "{ctx} is already the largest context that fits this machine for this model: shorten the prompt"
            ),
            Some(max) if u64::from(max) < prompt.tokens => write!(
                f,
                "The largest context that fits this machine for this model is {max} tokens, which is also too small: shorten the prompt"
            ),
            Some(max) => write!(
                f,
                "The largest context that fits this machine for this model is {max} tokens: shorten the prompt, or raise the context with `loadmaster plan {model} --update --ctx N`"
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn entry(name: &str, family: &str, ctx: u32, max_ctx: Option<u32>) -> Entry {
        Entry {
            name: name.into(),
            family: family.into(),
            ctx,
            max_ctx,
        }
    }

    fn table(mode: Mode) -> Table {
        Table {
            mode,
            entries: vec![
                entry("chat", "qwen", 1000, Some(8000)),
                entry("chat-xl", "qwen", 4000, Some(8000)),
                entry("chat-long", "qwen", 2000, Some(8000)),
                entry("chat-long-2", "qwen", 2000, Some(8000)),
                entry("other", "llama", 100_000, Some(100_000)),
            ],
        }
    }

    /// A chat request whose prompt is estimated at exactly `tokens` tokens.
    fn chat(tokens: usize) -> Value {
        json!({ "model": "chat", "messages": [
            { "role": "system", "content": "x".repeat(tokens) },
            { "role": "user", "content": "y".repeat(tokens * 3) },
        ]})
    }

    #[test]
    fn a_prompt_under_or_at_the_limit_fits_and_one_token_over_does_not() {
        let t = table(Mode::Reject);
        assert_eq!(estimate(&chat(999)).tokens, 999);
        assert_eq!(t.decide("chat", &chat(999)), Verdict::Fits);
        assert_eq!(t.decide("chat", &chat(1000)), Verdict::Fits);
        let Verdict::TooLong(e) = t.decide("chat", &chat(1001)) else {
            panic!("1001 tokens fit a context of 1000");
        };
        assert_eq!((e.prompt.tokens, e.prompt.bytes, e.ctx), (1001, 4004, 1000));
        assert_eq!(
            e.to_string(),
            "the prompt is about 1001 tokens (estimated from 4004 bytes of text at 4 bytes per token), but `chat` is loaded with a context of 1000 tokens. The largest context that fits this machine for this model is 8000 tokens: shorten the prompt, or raise the context with `loadmaster plan chat --update --ctx N`"
        );
        // Rounding is up: one byte over is one token over.
        let mut one_byte_over = chat(1000);
        one_byte_over["messages"][0]["content"] = json!("x".repeat(1001));
        assert!(matches!(
            t.decide("chat", &one_byte_over),
            Verdict::TooLong(_)
        ));
    }

    #[test]
    fn a_long_prompt_goes_to_the_smallest_larger_entry_of_the_same_model() {
        let t = table(Mode::Route);
        assert_eq!(t.decide("chat", &chat(1000)), Verdict::Fits);
        // Two entries hold 1500 tokens with the same context: the first in lockfile order.
        assert_eq!(
            t.decide("chat", &chat(1500)),
            Verdict::Route {
                to: "chat-long".into()
            }
        );
        assert_eq!(
            t.decide("chat", &chat(2001)),
            Verdict::Route {
                to: "chat-xl".into()
            }
        );
        // Never to another model, however large its context.
        let Verdict::TooLong(e) = t.decide("chat", &chat(4001)) else {
            panic!("routed to another model");
        };
        assert_eq!(e.model, "chat");
        // The same request, the same answer.
        assert_eq!(t.decide("chat", &chat(1500)), t.decide("chat", &chat(1500)));
    }

    #[test]
    fn the_error_says_when_no_larger_context_would_help() {
        let too_long = |ctx, max_ctx| {
            TooLong {
                model: "m".into(),
                prompt: estimate(&json!({ "prompt": "x".repeat(40_000) })),
                ctx,
                max_ctx,
            }
            .to_string()
        };
        assert!(too_long(4096, Some(8192)).ends_with(
            "The largest context that fits this machine for this model is 8192 tokens, which is also too small: shorten the prompt"
        ));
        assert!(too_long(8192, Some(8192)).ends_with(
            "8192 is already the largest context that fits this machine for this model: shorten the prompt"
        ));
        assert!(too_long(4096, None).ends_with(
            "The planner finds no larger context that fits this machine for this model: shorten the prompt"
        ));
    }

    #[test]
    fn off_and_unknown_models_are_never_checked() {
        assert_eq!(
            table(Mode::Off).decide("chat", &chat(50_000)),
            Verdict::Fits
        );
        assert_eq!(
            table(Mode::Route).decide("nope", &chat(50_000)),
            Verdict::Fits
        );
        assert_eq!(
            Table::default().decide("chat", &chat(50_000)),
            Verdict::Fits
        );
    }

    #[test]
    fn the_estimate_counts_the_text_the_model_reads() {
        let size = |body: Value| {
            let e = estimate(&body);
            (e.bytes, e.exact_tokens, e.tokens)
        };
        assert_eq!(size(json!({ "model": "m" })), (0, 0, 0));
        // Text parts count; images do not. Bytes, not characters.
        assert_eq!(
            size(json!({ "messages": [{ "role": "user", "content": [
                { "type": "text", "text": "héllo" },
                { "type": "image_url", "image_url": { "url": "data:image/png;base64,AAAA" } },
            ]}]})),
            (6, 0, 2)
        );
        // Tool definitions and earlier tool calls are part of the prompt.
        let tools = json!([{ "type": "function", "function": { "name": "f" } }]);
        assert_eq!(
            size(
                json!({ "messages": [{ "role": "assistant", "content": null, "tool_calls": [
                { "function": { "name": "f", "arguments": "{\"a\":1}" } }
            ]}], "tools": tools })
            ),
            (
                8 + tools.to_string().len() as u64,
                0,
                (8 + tools.to_string().len() as u64).div_ceil(4)
            )
        );
        // Completions and embeddings: text, tokens, or a batch where the longest counts.
        assert_eq!(size(json!({ "prompt": "12345678" })), (8, 0, 2));
        assert_eq!(size(json!({ "prompt": [1, 2, 3] })), (0, 3, 3));
        assert_eq!(
            size(json!({ "input": ["ab", "123456789", "abc"] })),
            (9, 0, 3)
        );
        assert_eq!(
            size(json!({ "input": [[1, 2], [1, 2, 3, 4, 5]] })),
            (0, 5, 5)
        );
        assert_eq!(
            estimate(&json!({ "prompt": [1, 2, 3] })).to_string(),
            "3 tokens"
        );
    }
}
