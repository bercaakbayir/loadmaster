# 0041 — `compare`: models side by side

Status: accepted · 2026-12-24

## Context

A user who must choose between models needs the same numbers for each one. The numbers
exist, in different places: facts in the header, memory and an estimated speed in the plan,
measured numbers in the state database. `plan` picks a different context for each model, so
its memory numbers do not compare.

## Decision

`loadmaster compare <a> <b> [more]` prints two to six models in one table. It starts no model.

- **One context.** All models are planned at the same context: `--ctx`, or the smallest of
  the contexts that `plan` picks for each of them. That is the largest one that all models
  take. A model that does not fit at all does not count for it. The GPUs are the ones of
  `plan`.
- **References.** A model is a file, a name from `scan`, or an `hf://` or `ollama://`
  reference. One that is not on disk is read from its header, as in `plan`, and has facts
  and planned numbers only. A repo with more than one model file is an error that lists them.

### Rows

| Row | Source | Better |
|---|---|---|
| `params`, `active_params` | Header. Active: the total without the experts that a token does not use, as `n_expert * 3 * n_ff_exp * n_embd` per layer | - |
| `quant` | Header; bits per weight are weight bytes * 8 / parameters | - |
| `trained_ctx` | Header | - |
| `size` | Weight bytes, with the projector | less |
| `memory` | Plan: GPU and system memory together, with the headroom | less |
| `gpu_memory` | Plan: the GPU part of it | - |
| `fit` | Plan: all on the GPU, then GPU and CPU, then no | more |
| `speed` | Measured generation speed (`long` prompt); else the plan's estimate, marked | more |
| `first_token` | Measured (`short` prompt) | less |
| `load_time` | Measured | less |
| `tools`, `output` | The verdict of the newest `test` that ran the part; then the share of checks | more |
| `requests` | History of the last 30 days, for the names in `models.lock` that serve the file | - |

Memory is the sum of both sides, because a model that is half on the CPU uses less GPU
memory and is not lighter.

- **Measured numbers** come from the newest `bench` run and `test` record of the model file,
  and only from the GPU that the plan is for. With `--pretend` there are none. When a run has
  more than one context size, the one nearest to the common context counts, and a note gives
  the context when it differs.
- **No guess.** A number that was not measured is `not tested` in the table and `null` in
  `--json`. The output ends with the `lm test` command that fills it, after `lm pull` when the
  model is not on disk. The speed estimate is the only stand-in, and it says `(estimate)`.
- **The mark.** The best value of a row has a `✓`, and so has each value equal to it. There is
  no mark when all are equal, or when fewer than two models have a value. A measured speed
  and an estimate do not compare, so then the row has no mark. Nor do texts per second (an
  embedding model) and tokens per second.

### The axes for a chart

`--json` has `axes`: `size`, `memory`, `speed`, `first_token`, `load_time`, `tools`,
`output`, `context` and `capability`, each with one value per model from 0 to 100. More is always better.

- More is better in the row: `100 * value / best`.
- Less is better in the row: `100 * best / value`. So the lightest model has 100, and one
  that takes twice the memory has 50.
- `tools` and `output`: the percent of the checks that passed, not scaled by the others.
- `speed`: the measured numbers when every model has one, else the middle of the estimate
  for every model.
- `context`: the trained context, more is better. `capability`: that part of the score (ADR 0035),
  which is on this scale already. Both are facts, so each model has a value. Their rows have no mark:
  a longer context than the user needs is not better.
- No value: `null`.

The compare view of the TUI draws `speed`, `memory`, `size`, `context`, `capability` and `tools` as a
spider chart for two to four models. No value is a gap, and the legend says `not tested`.

A scale from the worst (0) to the best (100) was rejected. With two models it always gives 0
and 100, also when they differ by 1%.

- **`--json`** has `compare` (the format version, 1), `gpu`, `ctx`, `models[]`, `rows[]`
  (`row`, `unit`, `better`, `values[]` with `text`, `value`, `source` and `best`), `axes[]`,
  `notes[]` and `commands[]`.

## Consequences

- An axis value depends on the compared models, so values of two comparisons do not compare.
- `requests` needs the lockfile (`--lock`). A model that it does not serve has `-`.
- There is no single winner. A total needs weights, and those are the user's.
