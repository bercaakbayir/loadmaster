# 0020 — Resource sampling: what each loaded model uses now

Status: accepted · 2026-12-22

## Context

`loadmaster up` knew the planned footprint of each model (`resident_bytes`) and nothing
about what its process really uses. The user could not see whether a model takes more
memory than planned, which model keeps the CPU busy, or how much of the machine other
programs use.

The supervisor knows the pid of each backend. `loadmaster-hw` already talks to NVML and
reads host memory.

## Decision

A sampler reads each loaded model's process tree every 2 seconds and puts the numbers in
the `resources` metric source.

- **Attribution by pid.** A model's numbers are those of its backend process and every
  process below it (a wrapper script, worker processes), found through the parent pid of
  each process on the machine.
- **Where each number comes from.** `loadmaster_hw::sample::SystemSampler`:

  | Number | Linux | macOS | Windows |
  |---|---|---|---|
  | System memory (resident) | `/proc/<pid>/stat` | `ps -axo pid=,ppid=,rss=,time=` | unknown |
  | CPU time | `/proc/<pid>/stat` (`utime + stime`) | the same `ps` (`time`) | unknown |
  | GPU memory per process | NVML compute processes | unknown | NVML; unknown under WDDM |
  | GPU use per process | NVML process utilization | unknown | NVML |
  | GPU memory and use, whole GPU | NVML | unknown | NVML |
  | Host memory total and in use | as `loadmaster gpu` | as `loadmaster gpu` | as `loadmaster gpu` |

  No new dependency: `/proc`, `ps` and the NVML wrapper that is already in the workspace
  (ADR 0002). A crate that reads process tables on every platform was not added, because
  two small readers cover the platforms loadmaster releases for with a GPU.
- **Unknown is unknown.** A number the platform does not give is `None` in the code,
  `null` in the status JSON, no sample line in `/metrics`, and the word `unknown` in
  `loadmaster status`. It is never estimated and never 0. So on Apple Silicon the GPU
  columns say `unknown`: macOS does not give GPU memory or GPU use for one process without
  elevated rights. A total with an unknown part is unknown too, because a partial sum
  would be a guess. A process that NVML does not list uses no GPU, and that is a known 0.
- **CPU percent.** The CPU time of the tree since the last sample of the same pid, over
  the time between the two samples, in percent of one CPU: 400 is four busy CPUs. The
  first sample of a process has no CPU percent. A restart gives a new pid and starts again.
- **Memory is resident memory.** It is the sum over the tree, so pages that two processes
  of one tree share count twice. A backend is one process in practice. On Apple Silicon the
  resident memory of a llama.cpp process includes the model's Metal buffers only as far as
  the kernel counts them as resident for that process; it can read lower than the planned
  footprint, which is the memory the model needs.
- **Cost.** The reading runs on a blocking thread, not on the threads that proxy requests,
  and not at all while no model has a process. On Linux one reading is a pass over
  `/proc` and starts no process (not timed during this work). On macOS it starts `ps`, `sysctl` and `vm_stat` and takes about 50 ms of one CPU
  core (measured on a 15-core Mac), which is 2.5% of one core at the 2 second interval. It
  takes nothing from the GPU. It costs no measurable generation speed (see "Measured cost").
- **Where the numbers show.**
  - `/loadmaster/status`: each model's `resources` object. `{"sampled": false}` for a
    model with no process. Else `sampled: true`, `memory_bytes`, `gpu_memory_bytes`,
    `cpu_percent`, `gpu_percent`, `processes`, and `machine` (`memory_total_bytes`,
    `memory_used_bytes`, `cpus`, `gpus[]` with `index`, `name`, `total_bytes`,
    `used_bytes`, `percent`). The status answer is a list of models, so the machine's
    numbers repeat in each sampled model; the shape of the answer did not change.
    `status --json` prints it as it is. The planned footprint is `resident_bytes`, as
    before.
  - `loadmaster status`: a `MEMORY` section (see below), then a `RESOURCES` table with CPU
    and GPU use: one row per loaded model, a `total` row, the CPUs of the machine and the use
    of each GPU.
  - `/metrics`: `loadmaster_model_memory_bytes`, `loadmaster_model_gpu_memory_bytes`,
    `loadmaster_model_cpu_percent`, `loadmaster_model_gpu_percent` per model, and
    `loadmaster_host_memory_total_bytes`, `loadmaster_host_memory_used_bytes`,
    `loadmaster_host_cpus`, `loadmaster_gpu_memory_total_bytes`,
    `loadmaster_gpu_memory_used_bytes`, `loadmaster_gpu_percent` for the machine.
    `loadmaster_model_resident_bytes` stays the planned footprint.
- **Tests.** `Sampler` is a trait. `FakeSampler` gives fixed readings, and the sampler
  task and both outputs are tested with it and with fixed JSON: no GPU. The parsers of
  `ps` and `/proc/<pid>/stat` have their own tests. One end-to-end test runs
  `loadmaster up` with a fake runtime and reads the memory of that real process.

**How memory is shared out** (added 2026-12-23). `crates/loadmaster-serve/src/memory.rs`
turns the newest sample into pools: one per GPU with memory of its own, then the machine's
memory. On Apple Silicon there is only the machine's. Each model in the status JSON has the
result as `memory`:

- `pools[]`: `gpu` (the index, or null), `name`, `total_bytes`, `used_bytes`, `other_bytes`,
  `free_bytes` and `models[]` (`name`, `state`, `bytes`, `sampled`, `planned_bytes`).
- `budget`: `bytes`, `planned_bytes`, `left_bytes`.

The rules:

- **Measured and planned stay apart.** Sizes in a pool are measured. The budget is fixed when
  `up` starts, and what is left is the budget less the planned footprints of the models that
  hold memory. The queue decides with these numbers, so they are shown, and the text says "by
  plan". The budget left can be larger than the free memory when other programs grew since.
- `other` is the used memory less the models. `free` is what the system says it can still
  give, so it includes caches that the system can drop.
- **An unknown size is not drawn.** When the memory of one model is unknown there is no bar.
  The text names the model, and `other` is unknown too.
- **Mapped files.** The system can count a mapped model file as memory of the model and also
  as available. When the models together hold more than the used memory, `other` and `free`
  cannot be told apart, and the bar has one part for both. A smaller overlap cannot be seen:
  then `other` reads too low.
- **NVIDIA.** `gpu_memory` in `resources` has the memory of a model per GPU. A GPU that does
  not list its processes is unknown now; it counted as 0 before.
- **Text.** The bar has at most 80 columns and gives each part at least one cell. Sizes and
  percentages are rounded together, so the rows add up to the total. Each part has its own
  character, so the bar reads without colour.
- **`up`** prints the split with the first sample after a load or an unload, up to 2 seconds
  later. It starts no reading of its own, so the cost of sampling is the same as before.

## Measured cost

Measured on 2026-12-24 with the code of commit 5aaa6d8: Apple M5 Pro, AC power (battery at 27 to
50%, charging), llama-server with `llama3.2:1b`, one streamed response of 1400 tokens per run
through `up`. "Off" is the same code with a sampling interval of one day. Each run had a new
server, and the order changed from round to round. Other programs used the CPU at the same
time, and that lowers the speed by about 0.5 tok/s per percent of CPU in use. So each run
recorded the CPU use of the machine, and a run above a limit was repeated.

| Runs | Sampler | n | Mean tok/s | Standard deviation | Range |
|---|---|---|---|---|---|
| CPU use up to 25% | on (2 s) | 12 | 170.3 | 4.1 | 164.3 to 176.9 |
| | off | 12 | 173.2 | 3.8 | 165.0 to 177.2 |
| CPU use up to 12% | on (2 s) | 5 | 173.2 | 2.4 | 169.2 to 175.4 |
| | off | 4 | 173.5 | 1.9 | 172.1 to 176.2 |
| | about 8 times as often | 5 | 174.0 | 0.8 | 173.0 to 175.0 |

- The differences between "on" and "off" are within the spread of the runs.
- In the first set "on" reads 2.9 tok/s lower (standard error of the pairs 1.2), but those runs
  also met more CPU use from other programs. That is why the second set was measured.
- A linear fit over all 91 runs, repeated ones included, takes the CPU use into account. Its
  difference from "off" is -0.8 tok/s (standard error 0.6, 0.4% of the speed) for 2 seconds, and
  +0.5 (0.6) for 8 times as often. A real cost would grow with the number of samples.
- The second set was planned for 10 rounds and stopped after 4 full ones, because the
  machine stayed busy.

Not measured on Linux or with an NVIDIA GPU.

## Consequences

- The numbers are at most 2 seconds old, and they are the newest sample only. Keeping
  them over time is the history's job (ADR 0021).
- The NVML reader was compiled but not run during this work: there was no NVIDIA GPU on
  the machine. It needs a check on real hardware.
- A backend in a container with its own pid namespace cannot be followed by pid from the
  host; its numbers would be unknown.
- AMD GPUs have no reader. Their GPU numbers are unknown.
