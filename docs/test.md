# Test: everything loadmaster can test about a model

`lm test` starts a model once and answers four questions: does it load as planned, how fast
is it, does it call tools, and does it keep to a JSON schema. Each answer is `pass`,
`partial` or `fail`, with its numbers:

```console
$ lm test Qwen3-8B-Q4_K_M.gguf --ctx 32768        # on a machine with a GPU
load: starting Qwen3 8B at ctx 32768
speed: testing
tools: testing
output: testing
loadmaster test · Qwen3 8B Q4_K_M · RTX 4090 24 GB · llama.cpp b6700 · ctx 32768 · 2026-12-24 16:00 UTC
  load    pass     ready in 2.5 s, 9.1 GiB on the GPU, plan 9.3 GiB (-2%)
  speed   pass     118 tok/s (plan 95-150), prompt 1830 tok/s, first token 35 ms
  tools   pass     7 of 7 checks
  output  partial  2 of 3 checks
                   schema.enum_pattern: enum_ignored
verdict: partial (look at: output)
stored in /home/you/.loadmaster/state.db
```

The numbers above are an example of the layout, not a measurement.

## The parts

| Part | What it tests | `pass` | `partial` | `fail` |
|---|---|---|---|---|
| `load` | Load time, and the real GPU buffers against the plan | The buffers are at most 5% over the plan | They are more than 5% over it, or the runtime did not report them | The model did not load |
| `speed` | The prompts of [`bench`](bench.md) at one context size, three times each | Not below the plan's estimate, or no estimate | Below the estimate | A request failed |
| `tools` | The tool, streaming, reasoning and chat template [fixtures](fixtures.md) of `probe` | Every check passed | The core checks passed, another failed | A core check failed |
| `output` | The schema fixtures of `probe` | As for `tools` | As for `tools` | As for `tools` |

The verdict of the test is the worst verdict of its parts. An embedding model has two parts:
`load`, and `speed` in texts per second.

| Exit code | Meaning |
|---|---|
| 0 | Every part passed |
| 1 | The worst part is `partial` |
| 2 | A part failed. A model that does not load fails |
| 3 | The test could not run: no such model, the plan does not fit, no `llama-server`, Ctrl-C |

## Show a result again

```console
$ lm test Qwen3-8B-Q4_K_M.gguf --last
```

`--last` prints the newest stored result with its date, and gives the same exit code. It
does not start the model.

## Options

| Option | Effect |
|---|---|
| `--only PART,PART` | Run only these parts: `load`, `speed`, `tools`, `output`. When the model does not load, `load` is reported also if you did not ask for it |
| `--last` | Show the newest stored result |
| `--ctx N` | The context size. Default: the context `plan` picks |
| `--json` | The stable machine format, with all four parts; one that did not run is `not_run`. Progress goes to stderr |
| `--no-store` | Do not write the result to the state database |
| `--state-db FILE` | Use another state database |
| `--runtime-bin PATH` | The `llama-server` to run |
| `--timeout SECS` | How long to wait for the load (default 600) |
| `--unsafe-unified` | On Apple Silicon, also run plans under the free-RAM safety margin |

## What it keeps

- The result goes to the state database (`~/.loadmaster/state.db`): verdicts, numbers, and
  the name of the failure class of each check. It holds no prompt text and no model output.
- The speed is also stored as a `bench` result, so every command that reads a measured speed
  finds it.
- The runtime's log is in `~/.loadmaster/test/`. The requests and answers of the checks are
  in `~/.loadmaster/probe/`, as for `probe`; the test prints the directory when a check fails.
- The model is stopped at the end, also after Ctrl-C and after a failed part. After Ctrl-C
  nothing is stored.

`test` needs a GGUF model on disk and a real GPU or Apple Silicon machine. The rules are in
[ADR 0040](decisions/0040-test.md).
