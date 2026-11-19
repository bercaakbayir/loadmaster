# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- `loadmaster tui`: one screen to manage local models (ADR 0017). Hardware meters on top;
  **Models** is a table of every scanned model with its fit, size, context, GPU memory and
  estimated speed, and a panel that draws the footprint against the budget with the launch
  command; change the context (`←→`), runtime (`r`) and GPUs (`g`) and everything re-plans.
  `a` adds a model to `models.lock`, `c` copies its command, Enter prints it and quits.
  **Served** shows `models.lock` with the supervisor's live state; start `up`, load a model,
  read its log, stop the server. **Hub** runs the `suggest` search in the background.
  **Layers** maps every layer to a GPU or the CPU; `+`/`−` and `[`/`]` move layers and MoE
  experts by hand, and memory, speed and the launch command are re-planned at that split.
  Served shows each running model's split, its live CPU and memory use, and the buffers
  llama-server logged per device.
- `loadmaster-plan`: `PlanRequest::placement` evaluates a given `-ngl`/`--n-cpu-moe`
  instead of searching for one.
- `report --from-log` reads `offloaded N/M layers to GPU`.

## [0.3.0] - 2026-11-06

### Added (planning without the hardware)
- Audio input: projectors with an audio encoder (Ultravox, Voxtral, Qwen2-Audio,
  Qwen2.5-Omni, Gemma 4) are sized per 30 s clip with llama.cpp's own rules, with an `audio
  compute` term (estimate, unvalidated). Files with both encoders count both. Qwen2.5-Omni's
  vision encoder is now recognised. `suggest --kind audio` finds speech-input models;
  `--kind vision` also matches models with both. Whisper-style speech-to-text is not planned
  (ADR 0015, `docs/multimodal.md`). JSON: the projector's per-encoder fields move under
  `mmproj.vision` / `mmproj.audio`, and its `--explain` label is `projector`.
- `--pretend <hw>` on `plan`, `scan`, `gpu`, `init`, `add`: plan for a card from a built-in
  catalog (`rtx 4090`, `a6000`), a Mac with its RAM (`m4 pro 48gb`), or a raw size (`24GB`,
  `48GB-unified`), with optional host RAM (`rtx 3090+128GB`). `gpu --pretend list` prints the
  catalog; `up` refuses it.
- Memory bandwidth in the hardware snapshot: from the catalog (20 NVIDIA cards and 15 Apple
  chips, each figure cited in ADR 0009), else NVML's bus width and memory clock; `--pretend
  24GB@936` sets it for raw sizes. `gpu` and `gpu --pretend list` show it.
- Catalog additions: Apple M5, M5 Pro, M5 Max and M5 Ultra; AMD Radeon cards and the Ryzen
  AI Max+ 395, whose GPU share of unified memory follows AMD Variable Graphics Memory (3/4 of
  RAM by default) rather than Metal's rule. AMD speed uses the CUDA fit until there are
  ROCm/Vulkan points. Bandwidths cited in ADR 0009.
- Speed estimates: `plan` prints generation tok/s as a band at 4k and at the planned
  context, `--explain` has a SPEED section, alternatives and the `hf://` quant table show
  tok/s. Memory-bound model fitted to 48 published llama.cpp results, all of which a test
  keeps inside the band (`validation/speed.toml`, ADR 0009). llama.cpp plans only.
- `loadmaster report <model>`: runs the planned llama-server command once (after asking),
  records every buffer it allocated per device, the load result, and generation and prompt
  speed from one timed request, next to the prediction; writes a TOML report with no paths,
  hosts or user names, and prints a prefilled GitHub issue link. Nothing is uploaded.
  `--from-log NAME` reports from a `loadmaster up` log instead. On unified memory it runs
  only plans that fit within the RAM margin and stops the run if free RAM falls below it;
  `--try-anyway` checks a "does not fit" prediction on a dedicated GPU.
- Vision models: tokens per image for 20 projector types mirroring llama.cpp's
  `clip_n_output_tokens` (dynamic-resolution types at their default maximum), a `vision
  compute` term for the encoder's buffer (estimate, unvalidated), `plan --no-mmproj-offload`
  and a "projector on CPU" alternative (ADR 0011).
- Embedding models: detected from the architecture or a stated `pooling_type` (GGUF) and
  sentence-transformers files (HF); `scan` lists them with a KIND column instead of skipping
  them; encoders are planned with no KV cache and one batch per input; commands use
  `--embeddings --pooling` (llama.cpp) and `--runner pooling` (vLLM); `probe --embeddings`
  and `up --verify` check `/v1/embeddings` (ADR 0011).
- Multi-GPU planning: `plan` splits layers across every NVIDIA GPU by default (as llama.cpp
  does), checking each GPU against its own budget, and emits `--split-mode layer
  --tensor-split` with an explicit `--device` list; `--gpu 0,1` / `--gpu 1` choose, and a
  single GPU on a multi-GPU machine is pinned. vLLM plans pick a tensor-parallel size that
  divides the attention heads. `--pretend "2x rtx 3090"` / `"rtx 4090 + rtx 3060"`. `up`
  pools several GPUs with a warning (ADR 0012).
- Validation intake: an issue form for reports, `cargo xtask intake` turns one into a case
  (and optionally a speed point), CONTRIBUTING.md "Report a run". `scripts/collect-case.sh`
  is replaced by `loadmaster report` (ADR 0010).
- `__fake-runtime` replays llama-server logs (`--log-fixture`), fails loads (`--oom-after`)
  and serves `/completion` with timings (`--speed`), so all of the above is tested without
  a model.
- `plan hf://org/repo/file.gguf` plans a Hub model from its header alone (a few MB, never
  the weights): split GGUFs and a sibling mmproj included, headers cached under
  `~/.loadmaster/hf`, `--offline` for cache only, `HF_TOKEN` for gated repos, `HF_ENDPOINT`
  for mirrors. The command uses `--hf-repo/--hf-file` so llama-server fetches the same file.
- `plan hf://org/repo` compares every GGUF quant in a repo: one header planned exactly, the
  rest scaled to their file sizes (within a few hundred bytes of the exact plan on Llama
  3.2 1B), with the largest quant that fits entirely on the GPU suggested. `--json` too.
- `plan hf://org/repo --runtime vllm` plans a safetensors repo from `config.json`, the
  shard index and each shard's header (AWQ/GPTQ/FP8 included); the command is
  `vllm serve org/repo`.

### Added (probe, verify, eval)
- `loadmaster probe <url> --model <name>`: ten declarative YAML fixtures (template, tool
  single/parallel/nested/round-trip, strict/union/enum-pattern schemas, streamed tool calls,
  reasoning leaks), three agreeing runs each, classified failures, runtime detection for
  llama.cpp, Ollama, vLLM, LM Studio, SGLang and TabbyAPI, raw captures, `--json`, exit
  0/1/2 for pass/partial/fail. Adding a fixture is adding a file.
- `loadmaster up --verify` writes `[model.verify]`; `status` marks verdicts stale when the
  runtime version changes.
- `loadmaster probe eval` (JSONL prompts, deterministic sampling, SQLite) and
  `probe compare` (two-proportion z-test, `n.s.` below p = 0.05).
- `cargo xtask results select | run | render` for RESULTS.md: models chosen from the HF API
  by recorded rules (`results/matrix.toml`); no results yet (needs a 24 GB GPU).
- Docs: lockfile reference, fixture authoring and failure classes, known issues (empty until
  confirmed upstream), launch drafts. Windows target and CI job (untested by hand).

### Changed
- CLI errors exit 3, so 0-2 always mean a result.
- Unified memory: plans keep 15% of available RAM unused when they can (smaller default
  context, q8_0 KV instead of f16), and warn `tight on RAM` when they cannot (ADR 0007).
- `scan` marks fits that need a q4_0 KV cache or break the RAM margin with `*`; `--json`
  has them as `caveats`.
- Plans for BERT-style embedding encoders say `no KV` and no longer mention an output head.
- README: an example for every feature; new pages `docs/speed.md`, `docs/multi-gpu.md` and
  `docs/vision-embeddings.md` (now `docs/multimodal.md`).
- Readable output (ADR 0013): `plan` leads with a verdict (`✓ Fits on 2× RTX 3090`,
  `✗ Doesn't fit: …`) and lists one fact per line; warnings are one line each, with the
  detail in `--explain`; the command wraps on a terminal and stays on one line when piped;
  up to three alternatives that fit, labelled `ctx 40960` / `Q5_K_M`, `~` for estimated
  sizes. JSON: alternative labels changed accordingly and gain `estimated`; warnings read
  `short: detail`.
- `plan --command` prints only the launch command; `--color auto|always|never` everywhere,
  `NO_COLOR` honoured.
- `hf://` quant table: TOK/S column, `~gpu` for estimated rows, `← best fit`; the GPU-bytes
  column moved to `--json`.
- `scan` shows eight columns; `--wide` adds ARCH, CTX, MMPROJ, TEMPLATE and lists skipped
  directories.
- `report` prints a predicted-vs-observed summary instead of the whole file; `--show` prints
  the file too (ADR 0010 amended).
- `loadmaster suggest [QUERY]`: models on the Hugging Face Hub that run on this machine, best
  fit first, searched live (ADR 0014, docs/suggest.md). Known publishers by default
  (`--any-publisher` for all), one repo per base model, size checks before any header is
  downloaded, `--kind`, `--runtime vllm`, `--sort`, `--offline`, `--json`.
- `plan hf://org/repo` no longer lists `imatrix` and `MTP/mtp-*` files as quants, and reads
  `fp16` in file names.

### Fixed
- Hybrid-attention models (Qwen3.5, Qwen3.5-MoE, Qwen3-Next; archs `qwen35`, `qwen35moe`,
  `qwen3next`) are known architectures. KV is counted only on their full-attention layers
  (every `full_attention_interval`th), not on every layer, which overstated it about 4x. The
  Gated DeltaNet layers' fixed f32 state is a new `recurrent state` term, counted once per
  sequence (ADR 0016). JSON: new term keys `recurrent` and `recurrent_cpu`, and
  hybrid models' layers carry `recurrent_bytes`. `report` records llama.cpp's `RS buffer`
  as `rs` instead of adding it to `kv`, and predicts it as `gpu_recurrent_mib`. A measured
  Qwen3.5-0.8B run on an M5 Pro at ctx 32768 matched both the KV and RS buffers exactly
  (`validation/observed.toml`).
- Diffusion GGUFs (FLUX, SD3, Wan, ...), diffusers repos (`model_index.json`) and T5/BART
  encoder-decoder configs fail with `not supported` instead of the misleading "missing
  metadata key ... old or unsupported converter". `scan` lists them on an `unsupported:`
  line, not `error:`.
- `plan hf://org/repo` prints the planned quant's warnings (such as an unknown
  architecture) once below the table's legend; `--json` carries them as `warnings`.
- The `hf://` quant table's and `suggest`'s best fit skips quants that fit but would run
  under 5 tok/s at 4k context (judged on the fast end of the band), so a 70B on a 192 GB Mac
  picks Q4_K_L instead of f16 (`docs/suggest.md`).
- `probe`: when llama-server's tool-call parser rejects the model's output (HTTP 500, or an
  SSE error event mid-stream) the verdict is the new `runtime_parse_error`, not `no_call` or
  `stream_truncated`.
- `docs/fixtures.md` no longer lists the `status_class: 4` condition key as a failure class;
  a test keeps the table in step with the built-in fixtures.

### Added
- Cargo workspace with `loadmaster-{model,hw,plan,store,lock,serve,probe}` crates and the
  `loadmaster` binary (CLI surface for `scan`, `gpu`, `plan`; not yet functional).
- `cargo xtask check-deps` enforcing crate boundaries.
- CI (fmt, clippy, tests, MSRV 1.85, cargo-deny). ADRs 0001 (naming) and 0002 (dependencies).
- GGUF v2/v3 header reader (metadata, tensor table, split files, truncation detection) and a
  deterministic writer for synthetic fixtures.
- `ModelInfo` from real model files: per-layer bytes and KV dimensions, routed-expert bytes,
  tied output heads, sliding-window layers, MLA, quant name, chat-template hash, sibling
  `mmproj` detection.
- Architecture table (llama, qwen2/3, qwen3moe, gemma2/3, gpt-oss, deepseek2, and others).
- `cargo xtask gen-fixtures [--check]`: six header-only model fixtures plus a Gemma 3 mmproj.
- `loadmaster-hw`: `HwProvider` trait, `FakeHw` presets, NVIDIA via NVML (loaded at runtime,
  `cuda` feature on by default), Apple Silicon unified memory with the Metal working-set
  default (estimated until Metal is queried directly), host RAM from sysctl/vm_stat or
  `/proc/meminfo`.
- `loadmaster-plan`: footprint terms (weights, KV with SWA and MLA, compute buffer, mmproj,
  headroom) with per-term explanations; f16 → q8_0 → q4_0 KV selection; MoE expert offload
  and layer offload search; `CannotFit` with the closest miss and two fixes; default-context
  search; `llama-server` command emitter; `--explain` renderer (ADR 0004).
- `loadmaster gpu [--json]` and `loadmaster plan <model.gguf> [--gpu] [--ctx] [--explain] [--json]`
  for llama.cpp. Exit codes: 0 fits, 1 cannot fit, 2 error. A unified-memory warning when RAM
  free right now is below what the plan needs.

### Fixed
- `-ngl` placement: llama.cpp offloads the output head first, then the last `ngl - 1`
  layers. Partial-offload plans were one layer off.

- Unified memory (Apple Silicon): a plan fits only if GPU and host sides together fit in
  RAM free now. Previously loadmaster said "fits" for a configuration that reset an 8 GB M2
  (ADR 0005).
- Compute buffer: replaced the spec formula (3-5x too high) with one fitted to 28 observed
  runs; never below observed, at most 1.33x above (ADR 0005). Host-side compute buffer is
  now counted.

### Added
- `validation/observed.toml`: buffer sizes llama.cpp reported for 28 runs (Llama 3.2 1B,
  Qwen3 0.6B) on an M2, plus one recorded incident, replayed by ignored tests. Weights and KV
  match within 0.3 MiB.
- Hugging Face model directories (`config.json` + safetensors, single or sharded): exact
  tensor bytes from safetensors headers, `text_config` nesting for multimodal configs,
  vision towers as the projector term, SWA from `layer_types`/`sliding_window_pattern`,
  AWQ/GPTQ/FP8/EXL3 detection, chat template from `tokenizer_config.json` or
  `chat_template.jinja`. `ModelInfo::open` takes a `.gguf` file or a model directory.
- Three HF fixture directories (Llama-3.1-8B BF16 sharded, Qwen3-8B AWQ, Gemma 3 12B
  multimodal) generated by `cargo xtask gen-fixtures`.
- `--runtime vllm`: solves `--gpu-memory-utilization` from free memory and the largest
  `--max-model-len` whose KV blocks fit what weights, activations and the vision tower leave;
  falls back to fp8 KV; emits `vllm serve`. NVIDIA and HF model directories only.
- `--runtime exl3`: the full-GPU search with tabbyAPI's 2048-token chunks; emits a tabbyAPI
  `config.yml` model section. EXL3 quants on NVIDIA only.
- Alternatives table under every plan (and in `--json`): next context up, one GGUF quant
  step up and down (size estimated from bits per weight), and the no-offload context when
  the plan offloads, each with GPU bytes, the change from the plan, and a slowdown band.
- `loadmaster-store` and `loadmaster scan [--path DIR] [--json]`: read-only index of the HF
  hub cache (refs and snapshots, blobs counted once, GGUFs in subfolders), Ollama (schema 1
  and 2 manifests, projector layers), LM Studio and loose directories, sorted by size, with
  arch, quant, training context, projector, template hash and fit at 8k/32k/128k. Broken
  symlinks, missing blobs and non-generative models are reported, not fatal.
- `loadmaster plan <name>` resolves names from the stores (`llama3.2:1b`, `org/repo`,
  `hf://org/repo/file.gguf`, or a unique file stem).
- `lm` alias: a second binary in the `loadmaster` crate, so every install path has both.
- Release config for cargo-dist (`dist-workspace.toml`): macOS arm64/x86_64 and Linux
  x86_64/aarch64 glibc builds (glibc because NVML is dlopen()ed; ADR 0006), shell and
  Homebrew installers.
- Validation: `validation/cases.toml` (13 real cases from an M2 8 GB, 13/13 agree),
  `cargo xtask validate [--markdown]`, `cargo xtask fetch-headers` (GGUF headers by HTTP range
  request, no weights), `scripts/collect-case.sh` to record new cases safely, and
  `docs/validation.md`.

### Changed
- macOS available memory is `kern.memorystatus_level` x RAM (the kernel's own figure),
  not vm_stat's free + inactive, which refused runs that work (ADR 0005, amended).
- `loadmaster-lock`: `models.lock` schema (spec §5 plus `load_timeout_s`, `mmproj`, `env`,
  per-model `idle_unload_s`), unknown keys rejected, every problem reported at once,
  canonical writer that round-trips byte for byte (proptest), versioning, diff, entries from
  plans with machine-specific arguments stripped.
- llama-swap importer: macros (global, per-model, `${env.X}`, `${MODEL_ID}`), multi-line
  `cmd` with comments, `llama-server` and `vllm serve`, aliases, `ttl`, `globalTTL`, `env`;
  containers and unknown servers skipped with a reason, unsupported settings reported.
- `loadmaster-serve` and `loadmaster up | down | swap <name> | status`: lazy loading with a
  pure footprint-based eviction scheduler (LRU, `keep_warm` last, models in use never;
  property-tested), runtime processes with logs, `/health` readiness, crash restarts with
  backoff (3, then `failed` with the log path), SIGTERM shutdown, idle unload, an
  OpenAI-compatible proxy on one port (routing by name and alias, unbuffered streaming,
  503 + `Retry-After` while loading), `/v1/models`, `/metrics`, admin endpoints.
- `loadmaster init`, `add`, `plan --update <name>` and `import llama-swap`.
- On unified memory the supervisor's budget is also capped by free RAM.
- Packaging: Dockerfile (CUDA/CPU on llama.cpp's server images), systemd unit, AUR
  PKGBUILD. Not yet built or tested; see `packaging/README.md`.
- A fake OpenAI-compatible runtime (`loadmaster __fake-runtime`) that can misbehave in each
  way the probe classifies; the end-to-end supervisor test runs on it.
