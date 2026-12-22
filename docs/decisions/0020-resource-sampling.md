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
  takes nothing from the GPU.
- **Where the numbers show.**
  - `/loadmaster/status`: each model's `resources` object. `{"sampled": false}` for a
    model with no process. Else `sampled: true`, `memory_bytes`, `gpu_memory_bytes`,
    `cpu_percent`, `gpu_percent`, `processes`, and `machine` (`memory_total_bytes`,
    `memory_used_bytes`, `cpus`, `gpus[]` with `index`, `name`, `total_bytes`,
    `used_bytes`, `percent`). The status answer is a list of models, so the machine's
    numbers repeat in each sampled model; the shape of the answer did not change.
    `status --json` prints it as it is. The planned footprint is `resident_bytes`, as
    before.
  - `loadmaster status`: a `RESOURCES` table after the traffic table. One row per loaded
    model with measured memory, GPU memory, the planned footprint, CPU and GPU; a `total`
    row; a `machine` line with memory in use against capacity, split into the models and
    other processes; and one line per GPU with the same split.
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

## Consequences

- The numbers are at most 2 seconds old, and they are the newest sample only. Keeping
  them over time is the history's job (ADR 0021).
- The NVML reader was compiled but not run during this work: there was no NVIDIA GPU on
  the machine. It needs a check on real hardware.
- A backend in a container with its own pid namespace cannot be followed by pid from the
  host; its numbers would be unknown.
- AMD GPUs have no reader. Their GPU numbers are unknown.
