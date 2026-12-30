# 0029 — Co-residency: one budget for a set of models

Status: accepted; the combined sum is not validated by a measurement · 2026-12-22

## Context

The planner answers "does this model fit" for one model. A user who runs a chat model
beside an embedding model had to add up plans by hand, and to guess which context or KV
type lets both stay. The server decides what to unload when a request comes in, but
nothing planned a set ahead of time.

## Decision

`plan A B ...` plans two or more GGUF models for llama.cpp to stay in memory together.
The search is `crates/loadmaster-plan/src/set.rs`. It calls the one-model planner for each
model, so ADR 0004, 0005, 0007, 0011, 0012, 0016 and 0027 hold for each member.

**The formula.** For each GPU `g`:

```
bytes(g) = headroom + Σ over models on g of (footprint(m, g) − headroom + rounding)
bytes(g) ≤ usable(g)
```

- `footprint(m, g)` is what the one-model planner gives for the model's share on that GPU:
  weights, KV cache, recurrent state, compute buffer, projector and headroom.
- `headroom` counts once per GPU, not once per model. This is the rule the server and
  `models.lock` already use ("shared reserve, counted once across models").
- `rounding` is 0.01 GiB per model. `models.lock` stores footprints rounded up to 0.01 GiB,
  and the server adds up the rounded numbers. With this reserve, a set that fits the plan
  also fits the server's budget.

Host RAM: the host need of every model must fit the available host RAM together. On
unified memory that need includes the GPU side of each model without headroom, plus
rounding, and the set should leave the 15% margin of ADR 0007. The margin is taken once,
from the RAM that is available before any model of the set.

**The search**, in this order:

1. Every layer of every model is on the GPU, and every KV cache is f16.
2. While the set does not fit, the largest f16 KV cache changes to q8_0. q4_0 is never
   chosen for a set, because it lowers quality.
3. On unified memory, a result that leaves the RAM margin is preferred. One that does not
   gets the `tight on RAM` warning.

**Context.** `--ctx N` is the context of every model, each limited to its own training
context (an embedding model often has 512). Without `--ctx`, the search takes the largest
training context in the set, then powers of two down to 4096, and stops at the first
context at which the set fits.

**Several GPUs.** The largest model is placed first. A model goes whole on the GPU with the
most free memory. If the set does not fit that way, the search packs instead: each model
goes on the fullest GPU that still holds it. Only a model that no GPU holds is split over
several GPUs, as in ADR 0012. Each command pins its GPUs with `--device`. This is a
greedy placement: it can miss a placement that exists for a set of many models.

**When the set does not fit**, the exit code is 1 and the output lists changes that make it
fit. Each is checked with the same search:

- a shorter context, the largest power of two that fits, down to 512;
- a smaller quant of one model: for each model, the largest quant that is enough on its
  own. If no single model is enough, all models step down together.
  Sizes are scaled from bits per weight and marked as estimates;
- fewer GPU layers (or experts) for one model, the largest for which that works.
  `--offload` takes this as the plan.

**The lockfile.** `--group NAME` writes the plan. Each member becomes a `[[model]]` entry,
or updates the derived fields of the entry it came from, and a `[[group]]` table names
them:

```toml
[[group]]
name = "desk"
models = ["qwen3-8b", "bge-small"]
```

The settings live in the entries, not in the group, so a model has one set of settings
whether it runs in the group or alone. To keep other settings for solo use, add a second
entry of the same model under another name. A group needs two or more different entries. A
lockfile with no group keeps its bytes.

**In the server.** `lm up --group NAME` makes one group active:

- The group must exist, and its footprints must fit the budget of the machine. If not,
  `up` ends with an error before it starts a model.
- `up` loads every member, with the settings of its entry. A `keep_warm` model outside the
  group loads at start only if it fits beside the group.
- A member is never evicted to make room for another member, and is not idle-unloaded.
- A request for a model outside the group follows the normal eviction rules (ADR 0026).
  Members go last, like `keep_warm` models, and only as many as needed.
- The group then returns. A missing member loads again when no request waits, and either it
  fits beside what is loaded or every model outside the group was unused for 10 s. The
  10 s is a choice, not a measurement: it lets a short exchange with the outside model go
  on without two loads per message. A request for a missing member does not wait for it.
- A member that you stopped with `POST /loadmaster/unload/<name>`, or that failed, stays
  out until a request names it.

**Determinism.** The result depends only on the model headers, the hardware snapshot and the
flags. Ties are decided by the order of the arguments, then by GPU index.

## Not validated

No measurement backs the sum of several llama-server processes. Each process has its own
CUDA context. The one headroom of 800 MiB covers the driver and one context, so a set of
many models on an NVIDIA GPU can need more than the plan says. Such a plan carries the
warning `several models together: not validated yet`. To validate, start a
planned set and compare the used VRAM with the total from `--explain`.

## Consequences

- vLLM and exl3 are refused for a set: vLLM takes a share of the whole GPU per process, and
  the solver for that share plans one model.
- `--parallel N` applies to every model of the set. `--parallel auto` is refused, because
  the models would compete for the same spare memory.
- `plan --update` of one member can make a group too large. The server checks a group when
  it starts it.
