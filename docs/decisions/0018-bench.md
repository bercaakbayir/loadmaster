# 0018 — Bench: measured speed at two or more context sizes

Status: accepted · 2026-12-22

## Context

`plan` prints an estimated generation speed from memory bandwidth (ADR 0009). `report`
times one request, for a validation case to share (ADR 0010). No command measured speed for
the user's own use, and no other feature could read a measured number. Release 0.4.0 needs
measured numbers: the user wants to know how fast a model really is on this machine, and
later features (history, status) compare what they see with a baseline.

## Decision

`loadmaster bench <model>` starts the model with `llama-server` once per context size,
sends a fixed prompt set, and prints four numbers per prompt next to the `plan` estimate.

- **What it runs.** For each context size, `bench` makes the plan (the same call as
  `plan --ctx N`) and starts the plan's own command on a free local port. So the measured
  placement, KV type and flags are the ones `plan` prints. A plan that does not fit is not
  run. On unified memory, a plan under the free-RAM margin (ADR 0007) is not run without
  `--unsafe-unified`. All sizes are planned before the first load. `--pretend` is refused:
  a measurement is of real hardware.
- **Context sizes.** Two or more. The default is 4096 and the context that `plan` picks.
  When `plan` picks 4096 or less, the pair is half of it and it. `--ctx 4096,16384,32768`
  gives other sizes. One size is an error: a different context changes the KV cache, and
  with it the placement and the load time, and the point of the command is to show that.
- **The prompt set.** `crates/loadmaster-probe/bench/prompts.toml`, built into the binary.
  Version 1 has two prompts, each with `max_tokens = 128`:
  - `short`: one question of about 25 tokens. Its time to first token is the latency of a
    chat turn.
  - `long`: a briefing of about 900 tokens to summarize. It gives the backend enough
    prompt tokens for a stable prompt speed.

  Both ask for more text than 128 tokens, so the model does not stop early and each run
  generates the same number of tokens. The text was written for loadmaster; it has no
  licence of its own. A change to a prompt raises `version`. Each stored result records
  the version and the BLAKE3 digest of the file, so results from different prompt sets are
  not compared by mistake.
- **The requests.** `POST /v1/chat/completions` with `stream: true`, `temperature: 0`,
  `seed: 42`, `stream_options.include_usage: true` and `cache_prompt: false` (llama.cpp:
  process the whole prompt each time). The chat endpoint is used, not llama.cpp's
  `/completion`, because it is what clients use: the chat template is part of the cost.
  One warm-up request runs first and is not counted. Then each prompt runs `--repeat`
  times (default 3), and each printed number is the median.
- **The four numbers.**
  - *Load time*: from the start of the runtime process to its first healthy `/health`,
    polled every 50 ms. One per context size.
  - *Time to first token*: from sending the request to the first streamed chunk that
    carries generated text (content, reasoning or a tool call). The role-only first chunk
    does not count. It is measured at the client, so it includes prompt processing.
  - *Prompt tok/s* and *generation tok/s*, from the best source the backend gives:
    1. `backend`: llama-server's `timings` object in the last chunk
       (`prompt_per_second`, `predicted_per_second`). These are the backend's own timers,
       with no HTTP time in them.
    2. `wall_clock`: token counts from `usage`, timed at the client. Generation is
       `(completion_tokens - 1) / (last chunk - first chunk)`. Prompt speed is
       `prompt_tokens / time to first token`, which reads a little low because that time
       also holds one generated token.
    3. `chunks`: no counts at all, so one chunk counts as one token; no prompt speed.

  Each result names its source. `bench` starts llama-server, so today the source is
  `backend`; the other two are for runtimes that send no `timings`.
- **Next to the estimate.** Each row shows the plan's estimate at its first context fill
  (4k, or the planned context when shorter), and `below`, `within` or `above`. The prompts
  fill at most about 1k tokens of the context, so that fill is the closest one. `bench`
  does not fill the context; the estimate at a full context is not checked by it.
- **Storage.** The `bench` group of the state database (ADR 0017): `bench_runs` (one per
  command: when, model name, quant, model file, GPU, runtime and build, prompt set version
  and digest, repeat) and `bench_results` (one per context size and prompt: load time,
  planned GPU bytes, the estimate, and the measured numbers with their source). A prompt
  is stored by its id. No prompt text and no model output is stored: the measuring code
  keeps counts and times only. `loadmaster_state::bench::latest(path)` gives the newest
  run of a model file, and `runs(limit)` gives all runs. `--no-store` skips the write.
- **`--json`.** The same numbers as the table: `bench` (the format version, 1), `model`,
  `gpu`, `runtime`, `prompt_set`, `repeat`, and `contexts[]` with `ctx`, `load_seconds`,
  `plan` (`gpu_bytes`, `n_gpu_layers`, `kv`, `tok_s`) and `results[]`. Progress lines go
  to stderr, so stdout is the JSON alone.
- **Tests.** The fake runtime now puts `timings` in its chat completions at its `--speed`
  values, as llama-server does, and sends the `usage` chunk when asked. The tests start it
  in place of `llama-server`, with a hardware snapshot from a file. No GPU and no model.

## Consequences

- `bench` loads the model once per context size, so it needs the memory to be free. It
  plans against the memory that is free now, like `plan`.
- GGUF and llama.cpp only, like `report`. vLLM and exl3 models are not benched yet; the
  measuring code already handles a backend without `timings`.
- Three runs give a median, not a distribution. Runs differ by a few percent on a quiet
  machine and more on a busy one. `--repeat` raises the count.
- `report` and `bench` now share one function that starts a runtime and waits for it.
