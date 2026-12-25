# Bench: measured speed

`plan` estimates how fast a model generates ([speed estimates](speed.md)). `bench` measures
it. It starts the model with `llama-server` at two or more context sizes, sends a fixed
prompt set, and prints the measured numbers next to the estimate:

```console
$ lm bench Qwen3-8B-Q4_K_M.gguf --ctx 4096,32768        # on a machine with a GPU
ctx 4096: loading Qwen3 8B
ctx 4096: loaded in 1.2 s, measuring 2 prompts x 3
ctx 32768: loading Qwen3 8B
ctx 32768: loaded in 2.5 s, measuring 2 prompts x 3
loadmaster bench · Qwen3 8B Q4_K_M · RTX 4090 24 GB · llama.cpp b6700 · prompt set 1 · median of 3
    ctx  prompt  tokens in/out   load  first token  prompt tok/s  gen tok/s  plan estimate
   4096  short          24/128  1.2 s        35 ms          1830        120   95-150 tok/s  within
   4096  long          912/128  1.2 s       512 ms          1830        118   95-150 tok/s  within
  32768  short          24/128  2.5 s        35 ms          1830        117   95-150 tok/s  within
  32768  long          912/128  2.5 s       512 ms          1830        115   95-150 tok/s  within
  ctx 4096: plan 6.0 GiB on the GPU, 37 layers, KV f16
  ctx 32768: plan 9.4 GiB on the GPU, 37 layers, KV f16
  the estimate is for generation; below, within or above says where gen tok/s is
stored in /home/you/.loadmaster/state.db
```

The numbers above are an example of the layout, not a measurement.

## What the columns mean

| Column | Meaning |
|---|---|
| `ctx` | The context size the model was loaded with (`-c`) |
| `prompt` | The prompt of the set: `short` (about 25 tokens) or `long` (about 900 tokens) |
| `tokens in/out` | Prompt tokens and generated tokens, as the backend counted them |
| `load` | From the start of the runtime to ready, at this context size |
| `first token` | From sending the request to the first generated text |
| `prompt tok/s` | How fast the backend processed the prompt |
| `gen tok/s` | How fast the backend generated |
| `plan estimate` | The estimate `plan` gives for this context size, and where `gen tok/s` is against it |

Each number is the median of `--repeat` timed requests (default 3). One warm-up request runs
first and is not counted.

## Options

| Option | Effect |
|---|---|
| `--ctx N,N[,N…]` | The context sizes. Default: 4096 and the context `plan` picks |
| `--repeat N` | Timed requests per prompt (default 3) |
| `--runtime-bin PATH` | The `llama-server` to run |
| `--json` | The same numbers in the stable machine format; progress goes to stderr |
| `--no-store` | Do not write the results to the state database |
| `--state-db FILE` | Use another state database |
| `--timeout SECS` | How long to wait for a load (default 600) |
| `--unsafe-unified` | On Apple Silicon, also run plans under the free-RAM safety margin |

## What it runs and what it keeps

- `bench` runs the command that `plan --ctx N` prints, once per context size, on a free
  local port. It stops the model after each size. A plan that does not fit is not run.
- The prompt set is fixed and checked in
  ([`crates/loadmaster-probe/bench/prompts.toml`](../crates/loadmaster-probe/bench/prompts.toml)),
  so two runs measure the same work.
- The results go to the state database (`~/.loadmaster/state.db`), where other commands read
  them: `plan`, `scan`, `suggest` and `pull --list` show the measured speed for this file
  ([speed.md](speed.md)). The database holds numbers and names only. It holds no prompt text and no model
  output.
- The runtime's log of each load is in `~/.loadmaster/bench/`.

`bench` needs a GGUF model on disk and a real GPU or Apple Silicon machine: `--pretend` is
for planning. The method is in [ADR 0018](decisions/0018-bench.md).
