# 0036 — Speed from measurements and calibration

Status: accepted · 2026-12-24 · extends ADR 0009

## Context

ADR 0009 estimates generation speed from memory bandwidth, with ranges fitted to published
results. On an M5 Pro the estimate for `llama3.2:1b` was too low: the machine generates 173 to
177 tok/s. `loadmaster bench` (ADR 0018) already stores measured speeds, but no other command
used them.

## Decision

A speed has one of three sources, and each output says which:

| Source | When | Mark |
|---|---|---|
| measured | this file was measured on this machine | `41*` in tables, `measured on this machine` in `plan` |
| calibrated | other models were measured on this machine | `~95-150` and a line that names the factor |
| estimated | nothing was measured | `~95-150`, as before |

`--json` has `speed_source` (`measured` or `calibrated`). An estimate has no such field, so
output without measurements has the same bytes as before.

### The planner reads no database

`PlanRequest` has two new inputs, `measured` and `calibration`. The CLI reads the state database
(`crates/loadmaster/src/cmd/measured.rs`) and passes numbers in. `loadmaster-plan` stays a pure
function (ADR 0002), and a test proves that the same inputs give the same bytes.

### Which measurement belongs to a plan

- The GPU label must be the same. `--pretend` hardware and several GPUs never match.
- The file is matched by its path, and by the sha256 that the Ollama and Hugging Face stores
  put in the blob name. This finds the same file in `suggest` and `pull --list`. A file
  without a hash in its name is not used when it changed after the measurement.
- For a plan with every layer on the GPU: the row with the largest context up to the planned
  one, else the smallest, and only rows that also ran on the GPU alone. With layers on the CPU
  the split depends on the context, so only a row at that same context counts.
- The slowest and the fastest prompt of the run are the two ends of the shown number.

### Calibration

For each row that ran on the GPU alone, the ratio is measured speed over the middle of the raw
estimate, at the prompt tokens plus half of the generated tokens. The factor is the median per
model, then the median over the models. A model that was measured often does not weigh more.

- Ratios outside 0.5 to 2 are left out. They show that something else was wrong, such as
  another program on the GPU.
- Each end of the band has its own factor. When models disagree, the band becomes wider, so
  every measurement stays inside its own corrected band.
- Plans with weights on the CPU are not corrected. Their speed depends on RAM that `bench` did
  not measure alone.
- `loadmaster gpu` shows the factor and the number of runs. `--no-calibration` turns it off on
  `plan`, `suggest`, `pull` and `gpu`. Measured speeds stay.

### The M5 fit

The catalog bandwidth of the M5 Pro (307 GB/s) agrees with Apple's specification. The error was
in the fixed cost per layer: ADR 0009 fitted it to M1 to M4 chips (130 to 190 us). The published
results for M5 Pro, Max and Ultra (llama-bench tg128, LLaMA 7B,
<https://github.com/ggml-org/llama.cpp/discussions/4167>, read 2026-12-24) need less. The best
fit is an efficiency of 0.88 to 1.0 and 65 us. These chips now have their own range:

| Chip | `e` | `c` (us/layer) |
|---|---|---|
| Metal, M1 to M4 and the base M5 | 0.84-0.97 | 130-190 |
| Metal, M5 Pro, Max and Ultra | 0.88-1.00 | 50-90 |

The base M5 fits the older range. The points are in `validation/speed.toml`. The `llama3.2:1b`
case is in `validation/observed.toml`: the estimate is 147 to 181 tok/s. `cargo xtask validate`
now fails when a measured speed is outside its band.

### Mixture-of-experts models

ADR 0009 fitted dense models only. For gpt-oss 20B (llama-bench tg128,
<https://github.com/ggml-org/llama.cpp/discussions/15396>) and Gemma 4 26B A4B
(<https://insiderllm.com/guides/wicked-fast-gemma-4-26b-a4b-vs-qwen-3-6-27b-rtx-3090/>), the
estimates were too high on every device but the RTX 4090. The bytes per token are right. The
time per layer is not: routing and many small multiplications cost more. The cost per layer of
these models is now 1.2 to 1.5 times the dense cost. The published results on RTX 3090, RTX
4090, M1 Pro, M1 Max, M4 Max, M2 Ultra and M3 Ultra are inside their bands. No published
result covers a mixture-of-experts model on an M5 chip, so the factor there is an assumption.

## Limits

- One factor corrects all models. It does not separate efficiency from the cost per layer.
- `bench` measures one GPU and one request at a time.
- The TUI and `models.lock` keep the raw estimate.
