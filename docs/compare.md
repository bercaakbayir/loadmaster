# Compare: models side by side

`lm compare` puts two to six models in one table, so that you can see which one is lighter,
which one is faster, and what each one can do. It starts no model:

```console
$ lm compare Qwen3-8B-Q4_K_M.gguf Llama-3.1-8B-Q4_K_M.gguf --ctx 32768
loadmaster compare · RTX 4090 · ctx 32768
                   Qwen3 8B           Meta Llama 3.1 8B Instruct
parameters         8.2 B              8.0 B
active per token   8.2 B              8.0 B
quant              Q4_K_M (5.2 bits)  Q4_K_M (5.2 bits)
trained context    40960              131072
file size          4.9 GiB            4.8 GiB ✓
memory             10.5 GiB           9.9 GiB ✓
  on the GPU       10.1 GiB           9.6 GiB
fit                GPU                GPU
speed              118 tok/s          ~109-150 tok/s (estimate)
first token        35 ms              not tested
load time          2.5 s              not tested
tool calls         partial 6/7        not tested
structured output  pass 3/3           not tested
requests, 30 days  -                  -
✓ = the better value
speed has no mark, because not every model has a measured one; the chart axis uses the estimates
to measure what is not tested:
  lm test Llama-3.1-8B-Q4_K_M.gguf
```

The measured numbers above are an example of the layout, not a measurement.

A model is a `.gguf` file, a name from `scan`, or an `hf://org/repo/file.gguf` or
`ollama://name:tag` reference. A reference that is not downloaded shows its facts and its
planned numbers.

## Where the numbers come from

- **Facts** (parameters, quant, file size) are from the model's header. `active per token` is
  lower than `parameters` for a mixture-of-experts model, which uses some of its experts for
  each token.
- **Planned numbers** (memory, fit) are from [`plan`](../README.md), with every model at the same context,
  so that memory compares. The default is the largest context that all of them take.
  `memory` is GPU and system memory together.
- **Measured numbers** are from [`lm test`](test.md) and [`lm bench`](bench.md) on this
  machine's GPU. A number that was not measured is `not tested`, and the last lines are the
  commands that measure it. The speed row shows the plan's estimate until then, and says so.
- **Requests** are from [`lm history`](history.md), for the models that `models.lock` serves.

## Options

| Option | Effect |
|---|---|
| `--ctx N` | The common context size |
| `--json` | The rows, and the axes for a chart |
| `--lock FILE` | The lockfile to find the names of the served models in (default `models.lock`) |
| `--offline` | Read references from the cache only |
| `--state-db FILE` | Use another state database |
| `--pretend "rtx 3090"` | Plan for other hardware. Measured numbers are then not shown |

## With a chart

In [`loadmaster tui`](tui.md#compare-models), mark two to four models in the Library with `Space` and
press `C`. It shows this table and a spider chart, which says at a glance which model is lighter,
faster or more capable:

```text
╭ compare · 2 models ────────────────────────── at ctx 40k ╮╭ chart ───────────────────────────────╮
│              A Qwen3 8B        B Gemma 3 12B It          ││                speed                 │
│ parameters   8.2 B             11.8 B                    ││                 ⢀A⠦⣀                 │
│ active       8.2 B             11.8 B                    ││ tool calls   ⡀⡠⠔⠁ ⠁ ⠉⠒⢄⡀     memory  │
│ quant        Q4_K_M            Q4_K_M                    ││          ⡀ ⢀⠔⠊   B⠁    ⠈⠑⠢⣀          │
│ trained ctx  40960             131072                    ││        ⠂ ⡠⠒⠁      ⠓⠢  ⣀    ⠉⠒⢄⡀      │
│ file size    4.9 GiB ✓         7.7 GiB                   ││    ⠄ ⠁⢀⠔⠉         ⠁    ⠉⠁ ⠠⢄⣀ ⠈⠑⠢A   │
│ memory       11.7 GiB ✓        12.8 GiB                  ││  ⡁⠂A⣀⠔⠉           ⠁            ⠒B⡄⢹  │
│  on the GPU  11.3 GiB          12.2 GiB                  ││  ⡀  ⠱⡀⠄           ⠁          ⠠ ⠈⠸ ⢸  │
│ fit          GPU               GPU                       ││  ⡀   ⠘⡄ ⠁ ⠄       ⠁      ⠠ ⠈   ⢀  ⢸  │
│ tok/s        112               ~73-101                   ││  ⡀    ⠘⢄    ⠂ ⡀   ⠁  ⢀ ⠐       ⠞  ⢸  │
│ first token  48 ms             not tested                ││  ⡀     ⠈⢆       ⠂ ⠁⠐          ⢀   ⢸  │
│ load time    3.2 s             not tested                ││  ⡀      ⠈⢆      ⠄ ⡁⠠         ⢀⠇   ⢸  │
│ tool calls   part 5/6          not tested                ││  ⡀       BA⡀⠄ ⠁   ⡀  ⠈ ⠠          ⢸  │
│ structured   pass 3/3          not tested                ││  ⡀      ⡀ ⠱⠈⠉⠒⠒⠤⢄A⡀      ⠐ B⢠⠃    ⢸  │
│ requests 30d -                 -                         ││  ⡀  ⡀ ⠂    ⠁      ⠉⠉⠒⠒⠢⠤⢄⣀⣀⡠⠊⠐ ⢀  ⢸  │
│                                                          ││  ⡀⠄         ⠰⡀    ⡀        ⠉⠉⠑⠒⠢⠤A⣸  │
│ ✓ is the better value · ~ is an estimate                 ││   ⠁ ⠄        ⠑    ⡀    ⢀⠤⠂    ⢀ ⠐    │
│ speed has no mark, because not every model has a         ││       ⠁ ⡀     ⠠⡀  ⡀    ⠁    ⠠        │
│   measured one; the chart axis uses the estimates        ││ capability⠂ ⡀  ⠙  ⡀ ⢀⠔  ⠠ file size  │
│ not tested: B · Esc goes back, and t tests the selected  ││               ⠄  B⡀⠐⠁ ⠈              │
│   model                                                  ││               context                │
│                                                          ││                                      │
│                                                          ││ A ───── Qwen3 8B                     │
│                                                          ││ B ── ── Gemma 3 12B It · not tested: │
│                                                          ││         tool calls                   │
╰──────────────────────────────────────────────────────────╯╰ further out is better ───────────────╯
```

## The axes of `--json`

`axes` has a value from 0 to 100 per model for `size`, `memory`, `speed`, `first_token`,
`load_time`, `tools`, `output`, `context` and `capability`. More is always better:

| Axis | Value |
|---|---|
| `speed`, `context` | 100 * value / the highest value. `context` is the trained context |
| `size`, `memory`, `first_token`, `load_time` | 100 * the lowest value / value |
| `tools`, `output` | The percent of the checks that passed |
| `capability` | The capability part of the [score](suggest.md): an estimate from the size and the quant, not a benchmark |

On the axes of the first two lines 100 is the best of the compared models, and 50 is half as fast or twice as heavy. A
value that was not measured is `null`. When only some models have a measured speed, the
`speed` axis uses the estimates of all of them. The rules are in
[ADR 0041](decisions/0041-compare.md).
