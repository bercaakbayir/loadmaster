# Design decisions

One file per decision: the context, what was chosen, and why. New formulas, dependencies or
CLI surface come with a new one ([CONTRIBUTING.md](../../CONTRIBUTING.md)).

Older ADRs and the CHANGELOG mention "the spec" (or "spec §7", "task 1.11"). That was the
private build specification loadmaster started from; it is not published. Each ADR says what
the spec asked for where it matters, and the ADR, not the spec, is the decision.

| ADR | Decision |
|---|---|
| [0001](0001-name-and-surface.md) | Name, binary and CLI surface |
| [0002](0002-dependencies.md) | Dependency choices |
| [0003](0003-gguf-buffered-reads.md) | Read GGUF headers with buffered I/O, not memmap2 |
| [0004](0004-footprint-rules.md) | Footprint and placement rules for llama.cpp |
| [0005](0005-compute-buffer-and-unified-memory.md) | Fitted compute buffer; unified memory counts against free RAM |
| [0006](0006-release-targets.md) | Release targets: glibc on Linux, `lm` as a second binary |
| [0007](0007-unified-ram-safety-margin.md) | A 15% free-RAM safety margin on unified memory |
| [0008](0008-remote-headers-and-pretend-gpus.md) | Plan from Hub headers, and for pretend hardware |
| [0009](0009-speed-estimates.md) | Speed estimates from memory bandwidth |
| [0010](0010-validation-reports.md) | Validation reports from users |
| [0011](0011-vision-and-embeddings.md) | Vision projectors and embedding models |
| [0012](0012-multi-gpu.md) | Planning across several GPUs |
| [0013](0013-output-style.md) | Human-readable output |
| [0014](0014-suggest-live-search.md) | `suggest`: a live Hub search, not a catalog |
| [0015](0015-audio-encoders.md) | Audio encoders in projector files |
| [0016](0016-hybrid-attention.md) | Hybrid-attention models: KV on attention layers, fixed recurrent state |

## Reserved for 0.4.0

These numbers are taken by the 0.4.0 work. Each ADR is written by the task that builds the
feature, and its row gets a link then. A new decision outside this list starts at 0030.

| ADR | Reserved for |
|---|---|
| [0017](0017-state-database.md) | State database (written) |
| [0018](0018-bench.md) | Bench (written) |
| [0019](0019-traffic-metrics.md) | Traffic metrics (written) |
| [0020](0020-resource-sampling.md) | Resource sampling (written) |
| [0021](0021-history.md) | History (written) |
| [0022](0022-pull-hugging-face.md) | Pull from Hugging Face (written) |
| [0023](0023-ollama-registry.md) | Ollama registry (written) |
| [0024](0024-gc.md) | gc (written) |
| [0025](0025-outdated.md) | Outdated (written) |
| [0026](0026-request-queue.md) | Request queue (written) |
| [0027](0027-parallel-slots.md) | Parallel slots (written) |
| [0028](0028-context-fit.md) | Context fit at request time (written) |
| [0029](0029-co-residency.md) | Co-residency planning (written) |

## After 0.4.0's list

| ADR | Decision |
|---|---|
| [0030](0030-up-console.md) | `up` says what it is doing: events and a live status line |
| [0031](0031-stop.md) | `up` stops quickly and says what it waits for |
| [0032](0032-windows-file-identity.md) | `gc` recognises hard links on Windows |
| [0033](0033-tui.md) | `loadmaster tui`: manage local models in one screen |
| [0034](0034-events-endpoint.md) | `/loadmaster/events`: what the server does, for a client |

## Reserved for 0.5.0

These numbers are taken by the 0.5.0 work. Each ADR is written by the task that builds the
feature, and its row gets a link then. A new decision outside this list starts at 0043.

| ADR | Reserved for |
|---|---|
| 0035 | Model score |
| 0036 | Speed from measurements and calibration |
| [0037](0037-project-labels.md) | Requests per project (written) |
| [0038](0038-disk-and-removal.md) | Disk report and removal (written) |
| [0039](0039-connect.md) | `connect`: connection details for a project (written) |
| [0040](0040-test.md) | `test`: one command to test a model (written) |
| [0041](0041-compare.md) | `compare`: models side by side (written) |
| [0042](0042-tui-layout.md) | TUI: four screens |
