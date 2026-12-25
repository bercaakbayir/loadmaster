# 0027 — Parallel slots: one KV cache of the planned context per slot

Status: accepted, not validated by a measurement · 2026-12-22

## Context

The planner emits `-np 1` for llama-server: one slot, so one request at a time. A machine
with spare memory can serve several requests at once, but each slot costs memory, and the
planner did not say how much. The request queue (ADR 0026) sends a backend as many
requests as it has slots, so the slot count is also the server's parallelism.

In llama.cpp the context given with `-c` is shared out over the slots. A user who adds
`-np 4` to a planned command gets a quarter of the planned context per slot, with no
message.

## What llama.cpp does

Read from the source at commit `20ec61bb` (2026-12-22):

- `llama_context` constructor, `src/llama-context.cpp`. `n_ctx` is padded to a multiple of
  256. When the KV cache is not unified, each sequence gets
  `n_ctx_seq = pad256(n_ctx / n_seq_max)`, and `n_ctx` is set to `n_ctx_seq x n_seq_max`.
- `llama_kv_cache` constructor, `src/llama-kv-cache.cpp`. `n_stream` is `n_seq_max` when
  the cache is not unified, else 1. The K and V tensors of a layer have
  `kv_size x n_stream` rows (`ggml_new_tensor_3d(ctx, type_k, n_embd_k_gqa, kv_size,
  n_stream)`).
- `common/arg.cpp`. The server's default slot count is `-1` (auto), and the unified cache
  is "enabled if number of slots is auto". An explicit `-np N` leaves the cache not
  unified.
- `src/llama-memory-recurrent.cpp` (ADR 0016). Recurrent state is one row per sequence.

So with `-c C -np N` and a cache that is not unified, each slot holds `pad256(C / N)`
tokens, and each attention layer allocates `N x pad256(C / N)` cells.

## Decision

**The plan's context is the context of one slot.** A plan for `N` slots of `ctx` tokens
emits `-c (ctx x N) -np N`, so every slot holds `ctx` tokens. `ctx x N` divides by `N`, so
llama.cpp's own rounding gives `pad256(ctx)` per slot, the number the footprint already
uses for one slot.

**The formula.** With `n_seq` slots:

- KV cache: `n_seq x cells(ctx) x bytes per cell`, per attention layer. `cells(ctx)` is the
  one-slot value of ADR 0004: `pad256(ctx)`, or for a sliding-window layer
  `min(pad256(ctx), pad256(window + n_ubatch))`.
- Recurrent state (ADR 0016): `n_seq x` the state of one sequence, as before.
- Compute buffers (ADR 0005), GPU and host: the one-slot formulas with `ctx` replaced by
  `n_seq x pad256(ctx)`. The masks and the K/V views of the graph span the cells of every
  stream in the worst case. This is an upper bound.
- Weights, projector and headroom do not change.

With one slot every term is the same as before this decision.

**The flag.** `plan --parallel N` plans for exactly `N` slots: the fit search, the default
context and the alternatives all count `N` caches. `plan --parallel auto` first plans for
one slot, then adds slots while the same context, KV type and layer placement still fit
(and, on unified memory, leave the RAM margin of ADR 0007). It stops at 8 slots
(`MAX_AUTO_SLOTS`). The limit is our own choice, not a llama.cpp constant: a local server
seldom has more clients at once. `auto` never trades context,
KV precision or GPU layers for slots. With the default context, which is already the
largest that fits, `auto` gives one slot: give `--ctx` with it.

Without `--parallel` the output is byte-identical to before: `-np 1`, no slots line, no
`slots` key in `--json`. `--parallel` with vLLM or exl3 is an error; those runtimes batch
requests on their own.

**What the plan shows.** The summary has a `slots` line. `--explain` shows the slot count
and why, the bytes one slot holds, the bytes of all slots, and how much more the plan
needs than the same plan with one slot (compute buffers included). The KV cache and
compute buffer terms name the slot count. `--json` has a `slots` object with the same
numbers.

**The lockfile.** An entry planned with slots has `parallel = N`. Its `ctx` is the context
of one slot, and its flags do not contain `-np`. `loadmaster up` starts the backend with
`-c (ctx x parallel) -np parallel`, and the queue sends it `parallel` requests at once.
`add --parallel` and `plan --update --parallel` write the key; `plan --update` without the
flag keeps an entry's slots. An entry without the key is started as before: `ctx` is the
whole `-c`, and a `-np` among its flags is passed on unchanged. This matters for imported
llama-swap configs, where `-c` was the total for all slots.

## Validation

Not validated. No case in `validation/observed.toml` runs with more than one slot, and the
link from `n_ctx_seq` to the cache's `kv_size` was read from the two constructors above,
not measured. A plan with more than one slot carries the warning `parallel slots: not
validated yet`. To validate it, run a planned command with `-np 2` or more and send
`loadmaster report`: the KV buffer sizes llama.cpp prints will confirm the KV term, and
the compute buffer sizes will show how far the upper bound is from the real number.

## Consequences

- A user can ask for a slot count and see its cost before a load, and `auto` uses spare
  memory for slots.
- The KV formula for a sliding-window layer changed for more than one sequence: it was
  `pad256(window x n_seq + n_ubatch)` (ADR 0004), and is now `n_seq x pad256(window +
  n_ubatch)`. No plan used more than one sequence before, so no output changed.
- If llama.cpp makes the unified cache the default for an explicit `-np`, the plan
  over-counts: a unified cache of `ctx x N` cells is the same size, so the plan stays
  safe, but slots would then share the cells and one slot could hold more than `ctx`.
