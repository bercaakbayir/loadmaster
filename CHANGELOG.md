# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.5.0] - 2026-12-24

loadmaster now covers the whole life of a local model on one path: **find** it by a score,
**get** it when the disk has room, **test** it, **serve** it to your projects, **watch** who uses
it, and **clean** up what nobody uses. The TUI has the same path in four screens. Everything
below is tested end to end against fake backends (a fake Hub, a fake runtime), on the command
line and in a scripted terminal. It is not validated under real load on an NVIDIA GPU yet.

### Changes that affect scripts and clients
- `suggest` sorts by the new score, not by placement and size. `pull --list` and `pull --yes`
  recommend the largest quant within 2 points of the best score, so the recommended quant can
  differ from 0.4.0.
- `suggest --json` and `pull --list --json` have new fields for the score, the disk and the active
  parameters. No field was removed.
- `pull` refuses a download that is larger than the free disk space, with exit code 3. `--force`
  starts it anyway. On Windows, loadmaster cannot read the free space and does not check it.
- After `bench` or `test`, `plan`, `scan`, `suggest` and `pull` show the measured speed of that model, and
  correct the estimates of the others. `--json` then has `speed_source`. With no measurement the
  output has the same bytes as before. `--no-calibration` turns the correction off.
- `status` has a new section `PROJECT` at the end, and each model in `status --json` has `projects`.
  `/metrics` has four new counters, `loadmaster_project_*_total`.
- The state database gets new tables for tests and projects when 0.5.0 opens it. The rows of 0.4.0
  stay.
- The TUI has four screens in place of six, and new keys. An old key says where its work is now.

### Added (find and get)
- A score from 0 to 100 in `suggest`, `pull --list` and the TUI, with its four parts: fit, speed,
  context and capability. `--for speed` or `--for capability` changes the weights, and `--explain`
  shows every input (ADR 0035, `docs/suggest.md`).
- `suggest --instead-of MODEL`: lighter or faster models than the one you run, and stronger ones
  that need the same memory.
- Mixture-of-experts models show their active parameters next to the total, and the fit
  `experts on CPU` when expert weights stay in RAM. `suggest` gives a second row when that placement
  allows a better quant.
- `suggest --kind all`, `--size`, `--fit gpu|offload`, `--moe`, `--min-tok-s` and `--quants`: every type in one
  list, and filters. `--candidates` goes up to 500 (`docs/suggest.md`).
- `suggest` reads only the part of a GGUF header that a plan needs: often less than 1 MB, not 5 to 15 MB.
- The free disk space and what fits on it, in `suggest`, `pull --list` and the TUI.
  `suggest --fits-disk` hides the models that are too large.
- Speeds measured on this machine in place of estimates, and estimates corrected with what was
  measured. `gpu` shows the correction (ADR 0036, `docs/speed.md`).

### Added (test and compare)
- `loadmaster test <model>`: starts a model once and tests its load, speed, tool calls and structured
  output. It prints a verdict for each part and keeps the result. `--only`, `--last`, `--json`; exit 0
  pass, 1 partial, 2 fail (ADR 0040, `docs/test.md`).
- `loadmaster compare <model> <model> [more]`: two to six models side by side at one context, with the
  better value marked. A value that was not measured says `not tested`. `--json` has axes from 0 to
  100 for a chart (ADR 0041, `docs/compare.md`).

### Added (serve and watch)
- Requests per project. A client names its project with the header `X-Loadmaster-Project` or an
  API key `lm-<project>`. Loadmaster never stores an API key, and a key without `lm-` is ignored (ADR 0037).
- `loadmaster connect [--project NAME]`: the base URL, the model names, and ready lines for the
  environment, curl and Python (ADR 0039).
- `loadmaster history --by project` and `--project NAME`: which project uses which model, and how
  often. `--unused DAYS` lists the local models with no request. The model table has requests per day.

### Added (clean)
- `loadmaster disk`: the space that local models take, per volume, store and model, with the last use
  of each. Shared files count once (ADR 0038, `docs/lifecycle.md`).
- `loadmaster rm MODEL...` or `--unused DAYS`: removes models from their stores after a list of each file
  and a question. A file that another model needs stays. A loaded model is refused, and one in
  `models.lock` needs `--force`. `--dry-run`, `--revision`, `--json`.

### Changed (one screen)
- `loadmaster tui` has four screens in the order of the work: Find, Library, Serve and History. One line on
  top, one line of keys below, and no text is cut without a mark (ADR 0042, `docs/tui.md`).
  - **Find** lists the models that fit this machine when it opens, with no search and no key: 40 or more
    of all types, and more at the end of the list. The first ones show after a few seconds. `s` ranks
    them for balanced use, speed or capability. The list stays for the session, and results from the
    cache show at once with their age.
  - **Find** has types and filters. `v` shows chat, vision, audio or embedding models. `f` filters by size,
    fit, disk, quants, mixture of experts, speed, publisher and the order of the Hub. `0` clears them.
  - **Find** shows the score with its parts, the active parameters and the disk fit. `i` in Library
    shows lighter and stronger alternatives to a model.
  - **Library** shows the last use, the space on disk and the last test of each model. `t` tests a model, `D`
    removes it after a question with each file, and `f` lists the unused ones.
  - **Compare**: mark two to four models and press `C` for the table of `compare` and a spider
    chart. A model with no value on an axis has a gap there, never a 0.
  - **Serve** and **History** show which project uses which model.
  - One memory bar with a scale, and charts in History.

### Changed
- Models with the `gemma4` architecture are planned, from GGUF and safetensors: shared KV layers take
  no KV memory (ADR 0016).
- Per-layer embedding tables count as RAM and not as GPU memory, as llama.cpp loads them. They
  no longer count as parameters.
- The speed estimates for M5 Pro, Max and Ultra are higher, and those for mixture-of-experts models
  are lower, both fitted to published results (ADR 0036).

### Fixed
- `tui`: SIGTERM, SIGHUP or a closed terminal end it within a second. It gives the terminal back and
  leaves no `bench` or `test` runtime behind.

## [0.4.0] - 2026-12-22

loadmaster grows from "does this model fit and how do I launch it" into the layer that
manages local models day to day: it gets the files, serves several models under load, and
measures what they really use. Everything below is tested end to end against fake backends
(a fake Hub, a fake Ollama registry, a fake runtime). `up`, its output and its stop also ran
with llama-server on Apple Silicon. None of it is validated under real load on a GPU yet.

### Changes that affect scripts and clients
- `status`: the text output has new sections after the model table (`GROUP`, `TRAFFIC`,
  `MEMORY`, `RESOURCES`, `QUEUE`). A script that reads the text to the end must stop at the first
  blank line, or use `--json`. In `status --json` and `/loadmaster/status` each model gains
  `traffic`, `memory`, `resources`, `queue`, `group` and `slots`; no field was removed or renamed.
- The proxy holds a request that needs a load, a free slot or a swap in a queue, for up to
  `proxy.queue_timeout_s` (default: `load_timeout_s`). Then it answers 503 with what the
  request waited for and a `Retry-After` header. A client with a short timeout of its own
  now sees that timeout where it saw a fast 503 before.
- The proxy answers 400 `context_length_exceeded` for a prompt that is longer than the
  model's context, where the runtime truncated or refused it before. The estimate is 4
  bytes per token. `context_fit = "off"` under `[proxy]` in `models.lock` turns the check
  off.
- `scan` lists every Ollama tag, also when two tags share one model file. `scan --json` can
  have more entries than before: the second tag has `same_file_as` and `size_bytes` 0, so a
  sum of the sizes stays right.
- `plan` accepts more than one model. `plan A B`, an error before, now plans the set; its
  `--json` is `{"result": "fits" | "cannot_fit", "set": {...}}`, and the exit code is 1 when
  the set does not fit.
- `/metrics` has new families (traffic, resources, queue). The families of 0.3.0 are
  byte-identical for the same events.
- `models.lock` has new optional keys: `queue_timeout_s` and `context_fit` under `[proxy]`,
  `parallel` per model, and `[[group]]`. A 0.3.0 lockfile loads unchanged.
- `up` gives a running response at most 5 seconds after SIGTERM or `down`, then cuts it. Before,
  it waited without a limit. Requests in the queue get a 503 `shutting_down`.
- `up` prints more on stderr: a start block, then lines for events. The first line still starts
  with `loadmaster: serving N models on http://...`, but the budget and the log directory moved
  to lines of their own. A script that reads stderr can use `up --quiet`.
- `POST /loadmaster/shutdown` also answers `in_flight` and `grace_s`, and `down` prints how many
  responses the server waits for.
- `bench --json` gives times and speeds with one decimal.
- New files: the state database `~/.loadmaster/state.db` (`$LOADMASTER_STATE_DB` or
  `--state-db` moves it) and bench logs in `~/.loadmaster/bench/`.

### Added (measure)
- `loadmaster bench <model>`: starts the planned llama-server command once per context size
  (two or more), sends a fixed, checked-in prompt set, and prints load time, time to first
  token, prompt tok/s and generation tok/s next to the `plan` estimate. `--json`, `--repeat`,
  `--no-store`. Results go to the state database by prompt id (ADR 0018, `docs/bench.md`).
- Live traffic per model: requests in flight, live generation tok/s (over the last 5
  seconds), last and average speed, time to first token and token totals, read from a copy
  of each response as the proxy forwards it. In `status` (`TRAFFIC`), `status --json`,
  `/loadmaster/status` and ten new `/metrics` families (ADR 0019).
- Measured resources per loaded model: memory and CPU of the runtime's process tree
  (`/proc` on Linux, `ps` on macOS), GPU memory and GPU use from NVML, next to the planned
  footprint, with a total and the machine split into the models and other processes. In
  `status` (`MEMORY`, `RESOURCES`), the status JSON and `/metrics`. A number that the platform cannot
  give is `unknown` (`null` in JSON), never a guess (ADR 0020). Windows has no per-process
  numbers: `up` and `status` say so.
- `status`: a `MEMORY` section with a bar of the machine, or of each NVIDIA GPU, divided into
  the loaded models, other processes and free memory, and a row per part. It names the budget
  and what is left of it by plan. `up` prints the split after a load and an unload, and the
  live line has the memory of each model. The status JSON has the same numbers in `memory`,
  and the GPU memory of a model per GPU in `resources.gpu_memory` (ADR 0020).
- `loadmaster history [MODEL] [--since] [--until] [--json] [--samples]`: usage (time loaded,
  loads, evictions, requests, tokens) and a resource fingerprint (peak and mean memory, CPU
  and GPU, load time, speed, and the measured peak against the plan) per model and in
  total. `up` records it every 10 seconds; it survives a restart. Samples are kept 24
  hours, hourly totals and events 90 days (ADR 0021, `docs/history.md`).
- A state database for measured numbers, in the new `loadmaster-state` crate: one SQLite
  file in WAL mode with numbered migrations. It holds names, counts, sizes and times, and
  no prompt text or model output (ADR 0017).

### Added (get and keep model files)
- `loadmaster pull hf://org/repo`: lists every GGUF quant with size, fit on this machine,
  estimated tok/s, the recommended one and the ones on disk, then asks which to download.
  `--list` only lists; `--quant`, a file name or `--yes` download with no question;
  `--all-repos` covers every GGUF repo of the base model. Files go into the Hugging Face
  hub cache in its own layout, with resume, a sha256 check, every part of a split model and
  the projector (ADR 0022, `docs/pull.md`).
- `loadmaster pull ollama://name[:tag]`: the same from the Ollama registry, into Ollama's
  own store, with no daemon. A name with no tag lists the tags. A model that stock
  llama-server cannot load is reported, and confirmed, before the download (ADR 0023).
- `loadmaster plan ollama://name:tag`: plans from the registry with no download, and notes
  what Ollama's template and parameter layers do that llama-server does not.
- `loadmaster gc`: finds model files with the same sha256 in more than one store (HF cache,
  Ollama, LM Studio, `--path` directories) and the bytes each extra copy wastes. `--link`
  replaces extra copies with hard links, `--delete` removes them; both ask first. `--keep`,
  `--json` (ADR 0024, `docs/lifecycle.md`).
- `loadmaster outdated [names]`: compares each `hf://` and `ollama://` model in
  `models.lock` with its source by sha256, with no download, and shows a short diff when the
  chat template changed with the file. Exit 0 unchanged, 1 changed, 3 when a check failed.
  `--json` (ADR 0025, `docs/lockfile.md`).

### Added (serve under load)
- A request queue in the supervisor: every request takes its turn in arrival order, a swap
  starts only when the outgoing model has no request in flight, and a request past
  `proxy.queue_timeout_s` gets a 503 that says what it waited for. Queue depth and wait
  times are in `status` (`QUEUE`), the status JSON and `/metrics` (ADR 0026).
- `plan --parallel N|auto`: N llama-server slots, each with the full context; `auto` takes
  the most that fit with the same context, KV type and placement. The KV cache counts once
  per slot, `models.lock` records `parallel`, and `up` starts the runtime with it (ADR 0027).
- Context fit at request time: a prompt over the model's context goes to a larger-context
  entry of the same model, or gets a 400 that names the prompt size, the loaded context and
  the largest context that fits this machine. `proxy.context_fit` is `route` (default),
  `reject` or `off` (ADR 0028).
- `plan A B ...`: one combined budget for models that stay in memory together, with the
  context, KV type, layers and GPU of each, on one GPU, several, or unified memory. A set
  that does not fit gets alternatives: a shorter context, a smaller quant, or `--offload`.
  `--group NAME` writes the set to `models.lock` (ADR 0029, `docs/co-residency.md`).
- `up --group NAME`: loads every model of the group and keeps them loaded together. They do
  not evict each other or unload when idle; a request for another model still works, and
  the group returns after it. `status` shows the group and which members are ready.
- `up` says what it is doing. At the start: the address, each model with its context and
  planned memory, and a `curl` line to try. Then one line per event: a load and its reason,
  ready, a request that waits and for what, a finished response with its speed, an eviction,
  a crash, a refused request. On a terminal a live line under them shows the current state.
  Output that nobody reads never holds up a request. `--quiet` keeps the address, warnings
  and errors (ADR 0030).
- `up` says how it stops: how many responses it waits for, how much time they have left, and
  that a second Ctrl-C stops at once (ADR 0031, `docs/stop.md`).

### Added (one screen)
- `loadmaster tui`: one screen to manage local models (ADR 0033, `docs/tui.md`). Hardware
  meters on top, six screens below, and every number from the code behind the command of the
  same name. Downloads, `bench`, hashing and checks run in the background with their progress,
  can be stopped, and quitting asks first.
  - **Models**: every scanned model planned at the context (`←→`), runtime (`r`) and GPUs (`g`)
    of your choice, with its footprint against the budget. Add it to `models.lock`, copy or
    print its command, measure it with `bench` next to the estimate, or mark several, plan
    them together and save them as a group.
  - **Served**: the server, live. Each model's state, tok/s, time to first token, requests in
    flight and waiting, CPU, GPU and memory against the plan; the memory bar; and the events
    in the words of `up`. Start it (with a group), load, unload, stop, or stop at once.
  - **Hub**: the `suggest` search, the quants of a repo or of an `ollama://` name with their
    fit, and the download, after a question that shows the size and the free disk space.
  - **Layers**: every layer on a GPU or the CPU; `+`/`−` and `[`/`]` move layers and MoE experts,
    and memory, speed and the command follow.
  - **History**: use and fingerprint per model and in total. **Upkeep**: models that changed
    upstream, and duplicate files to link or delete, only the ones you choose.
- `GET /loadmaster/events`: what the server does, one JSON object per event, with `?after=N` and
  `?follow=true`. It never has prompt or response text (ADR 0034).
- `loadmaster-plan`: `PlanRequest::placement` evaluates a given `-ngl`/`--n-cpu-moe`
  instead of searching for one.
- `report --from-log` reads `offloaded N/M layers to GPU`.

### Changed
- The minimum Rust version is 1.89, which `rusqlite` already needed. The CI job for it now
  really builds with that version.
- `proxy.rs` and `metrics.rs` in `loadmaster-serve` are now `proxy/` (precheck, admit,
  observe) and `metrics/` (one source per kind of number). The `status` text is built from
  one file per section.
- `report` and `bench` share the function that starts a runtime.
- A backend that crashes counts as unloaded until its restart is ready.
- README: a section per new capability with a real command and its output. A test checks
  every command and flag that the docs name against the help text.
- Packaging: the PKGBUILD is at 0.4.0, the Docker image ships `lm`, and the systemd unit
  and the Dockerfile document where the state database is kept.

### Fixed
- `up`: Ctrl-C while a response ran could take 30 seconds and more, and a second Ctrl-C did
  nothing. Now a running response gets 5 seconds and can really finish, because the runtime no
  longer gets the terminal's Ctrl-C. Then it is cut. All runtimes stop at the same time, with
  SIGKILL after 3 seconds, and a second Ctrl-C kills them at once (ADR 0031).
- `up`: a closed terminal (SIGHUP) stops the runtimes too, and a runtime started by a wrapper
  script is stopped with its children.
- `up`: Ctrl-C no longer restarts a runtime that ended because of the same Ctrl-C.
- On Windows, `gc` counts two hard links to one file as one file, as on Linux and macOS
  (ADR 0032).
- `-v` log lines have no colour codes when stderr is not a terminal.
- `scan`: two Ollama tags on one model file were listed as one model, so the second tag did
  not resolve by name in `plan`, `add` and `outdated`.
- `Cargo.lock`: `serde_json` 1.0.157 (RUSTSEC-2026-0649, -0650, -0659) and `url` 2.5.9
  (RUSTSEC-2026-0592), `rustix` 1.1.6 (RUSTSEC-2026-0486), and `serde` 1.0.230 and
  `pin-project-lite` 0.2.19 in place of yanked versions. This matters for the release
  binaries; `cargo install` resolves its own.

### Known limits
- The memory budget of several models loaded together is not validated: the headroom
  covers the driver and one CUDA context, but each model is a process with its own
  (`plan` prints this warning; ADR 0029).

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
