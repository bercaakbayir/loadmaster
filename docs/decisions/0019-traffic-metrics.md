# 0019 — Traffic metrics: live tok/s and time to first token per model

Status: accepted · 2026-12-22

## Context

`loadmaster up` counted requests, loads and evictions per model. It did not know how fast
a model generates or how long a client waits for the first token. The user could not see
which model is working now, or compare a model's real speed with the planner's estimate.

The proxy already passes every response through one stage, `proxy/observe.rs`, whose rule
is that the client gets the backend's bytes unchanged.

## Decision

The observe stage reads a copy of each response as it passes and feeds a traffic metric
source. Nothing in the forwarded stream changes: not the bytes, not the chunk boundaries,
and the proxy adds no field to the request to get better numbers.

- **What is read.** The first bytes decide the kind of response:
  - *Server-sent events* (a streamed completion). The reader splits lines and parses each
    `data:` line as JSON. An event that carries generated text counts as one token:
    `choices[0].delta` with `content`, `reasoning_content`, `reasoning` or `tool_calls`
    (OpenAI chat), `choices[0].text` (OpenAI completions) or `content` (llama.cpp
    `/completion`). The role-only first chunk does not count.
  - *One JSON object* (a completion that is not streamed). It is buffered, up to 8 MiB,
    and parsed once at the end.
  - Anything else is counted as a request and not measured.

  From both kinds the reader takes the exact counts when the backend gives them:
  `timings.predicted_n`, `timings.prompt_n` and `timings.predicted_per_second`
  (llama.cpp), `usage.completion_tokens` and `usage.prompt_tokens` (OpenAI), or
  `tokens_predicted` and `tokens_evaluated` (llama.cpp `/completion`).
- **No text is kept.** The reader holds the line that is not complete yet (or the body of
  a response that is not streamed) only until it is parsed, then keeps numbers. A line
  over 1 MiB or a body over 8 MiB is not parsed at all.
- **Time to first token.** From the moment the proxy sends the request to the backend to
  the first event with generated text. A wait for a model to load is before that moment,
  so it is not in the number; load time has its own metric. Streamed responses only: a
  response that is not streamed has no first-token time.
- **Live speed.** While a stream runs, each request keeps marks of `(time, tokens so
  far)`, at most one per 250 ms, for the last 5 seconds. Its live speed is the tokens since
  the oldest mark over the time since that mark, read at the moment someone asks. So the
  number follows a change in speed, and a stream that stalls slows down and does not keep
  its old speed. One streamed chunk counts as one token here; that is what llama.cpp and
  vLLM send, and the exact count replaces it when the response ends.
- **Per model.** A model's live tok/s is the sum over its requests that generate now, with
  the number of requests in flight next to it. A request that waits for its first token,
  or is not streamed, counts as in flight and adds no live speed. A model with none
  generating is not live: it shows the speed of its last finished request and its
  average, and says so.
- **Finished requests.** The speed of a finished request is, in order: the backend's own
  timer; for a stream, the tokens after the first over the time after the first; for a
  response that is not streamed, the tokens over the whole request (this holds the prompt
  processing too, so it reads low). The average tok/s of a model is its timed tokens over
  its seconds of generation, so long requests weigh more than short ones.
- **Where the numbers show.**
  - `/loadmaster/status`: each model's `traffic` object: `live`, `requests`, `tok_s`
    (`null` when not live), `last_tok_s`, `avg_tok_s`, `last_ttft_ms`, `avg_ttft_ms`,
    `requests_total`, `gen_tokens_total`, `prompt_tokens_total`. `status --json` prints
    it as it is.
  - `loadmaster status`: a `TRAFFIC` table after the model table, one row per model that
    had traffic and a `total` row. `TOK/S` is `83.1 live` or `41.0 last`. The total is the
    sum of the live speeds. With no traffic since `up` started, the table is not printed.
  - `/metrics`, per model: `loadmaster_model_requests_in_flight`,
    `loadmaster_model_generation_tokens_per_second` (live, else 0),
    `loadmaster_model_last_generation_tokens_per_second`,
    `loadmaster_model_generated_tokens_total`, `loadmaster_model_prompt_tokens_total`,
    `loadmaster_model_generation_seconds_sum` and `_count` (count is tokens, so count over
    sum is the mean tok/s), `loadmaster_model_time_to_first_token_seconds_sum` and
    `_count`, and `loadmaster_model_last_time_to_first_token_seconds`.
- **Tests.** The fake runtime has `--pace`: a text answer is `max_tokens` tokens long,
  one token per streamed chunk, at its `--speed`. The end-to-end test streams through
  `loadmaster up`, reads the live number from `status` during the stream, and checks that
  the client got every chunk.

## Consequences

- The numbers live in memory and start at zero with each `up`. Keeping them over time is
  the history's job (ADR 0021).
- The reader parses each streamed event once more than the client does. That costs
  microseconds per token against milliseconds of generation.
- A backend that streams several tokens in one chunk reads low while the stream runs. The
  final numbers are exact when the backend sends `usage` or `timings`. The proxy does not
  ask for `usage` on the client's behalf, because that would change the response.
- The planner's estimate is not shown beside the live number yet; `bench` shows the
  measured speed next to the estimate (ADR 0018).
