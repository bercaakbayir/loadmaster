# 0026 — Request queue: one arrival order, a wait limit, and swaps that wait

Status: accepted · 2026-12-22

## Context

`loadmaster up` serves several models on one port and loads a model when a request needs
it. Before this decision the server had three gaps:

- **No order.** Each request watched its model on its own. When a model became ready,
  every waiting request went to the backend at once.
- **No answer for a busy machine.** A request for model B, when B did not fit beside a
  model A that was serving, got `insufficient_memory` at once. A client with two models
  that do not fit together saw errors as soon as it used both.
- **No rule for parallel requests.** The planner emits `-np 1` for llama-server, so that
  backend serves one request at a time. The proxy still sent it every request, and the
  backend queued them where loadmaster could not see or limit the wait.

## Decision

Every request to a model goes through one queue in the supervisor. The queue is a pure
state machine (`crates/loadmaster-serve/src/queue.rs`): it looks at the models and returns
actions (grant, launch, stop), and the supervisor carries them out. It runs again after
each event: a new request, a request that left, a finished response, a model that changed
state.

**The rules**

1. The queue looks at requests in arrival order. A request that cannot go yet does not
   block requests for other models.
2. A ready model takes a request when it has a free parallel slot.
3. A stopped model is launched when it fits beside the models that hold memory.
4. When it does not fit, the eviction order of `evict::schedule` picks the models that must
   go: least recently used first, `keep_warm` last. They are stopped only when none of them
   is busy. A model is busy when it has a request in flight, when it is loading, or when it
   still has requests to serve under rule 5. So a swap never starts while an outgoing model
   has requests in flight, and no response is cut in the middle.
5. A model that must go gets a barrier at the newest request in the queue at that moment.
   It finishes the requests that already waited, and takes no newer ones. Newer requests
   for it wait behind the swap.

Rule 5 is the choice between two simpler rules that both fail. With strict arrival order
across models, requests that alternate between two models swap on every request, and a
load takes many seconds. With "serve the loaded model while it has requests", a steady
stream for model A keeps model B out for ever. The barrier serves a burst in batches: for
twenty requests that arrive together for two models, the server swaps two or three times.
The wait of the request that needs the swap is bounded by the requests that were in the
queue when it was first looked at.

When the request that needs the swap leaves the queue, its barrier is lifted.

**Parallel slots.** A model may have a slot count: the number of requests the proxy sends
to its backend at once. More requests wait in the queue. `up` reads it from the frozen
flags of a llama.cpp entry (`-np N` or `--parallel N`); the planner emits `-np 1` today,
and ADR 0027 lets it pick a larger number. vLLM and exl3 backends batch on their own, so
they have no limit. A model with no `-np` flag has no limit.

**The wait limit.** A request waits at most `proxy.queue_timeout_s` seconds. The key is
optional; without it the limit is `proxy.load_timeout_s`, which was the wait limit for a
load before this decision, so an existing `models.lock` behaves as before. A file without
the key is written without it: the bytes of an existing lockfile do not change.

A request past the limit gets HTTP 503 with a `Retry-After: 5` header and an error that
says what it waited for:

```
`b` waited 30s in the queue, the limit: it does not fit beside `a` (2 requests in
flight), which must finish first, and 3 requests are ahead of it; retry in 5s
```

The error `code` is `model_loading` when the model itself was still starting (as before),
and `queue_timeout` when the request waited for a slot or for a swap. A load that started
goes on after its request gave up, so the retry finds the model further along. The retry
hint is 5 seconds, the value the server already sent for a slow load. It is a fixed
number, not an estimate: the server does not know how long a generation will take.

A model that does not fit the machine even alone is refused at once with
`insufficient_memory`, as before.

**Leaving the queue.** A request whose client disconnects gives up its place. A slot that
was granted at the same moment is returned.

**Admin calls.** `swap <name>` and the preload of `keep_warm` models take their turn in
the queue like a request, so they also wait for models that are serving. `unload <name>`
and shutdown stop a model at once, also when it is serving: the user asked for exactly
that. At shutdown, waiting requests are refused with `shutting_down`.

**Idle unload** skips a model that has requests in the queue.

**What is visible.** `/metrics` has, per model: `loadmaster_queue_depth`,
`loadmaster_queue_oldest_wait_seconds`, `loadmaster_queue_wait_seconds_sum` and `_count`,
and `loadmaster_queue_timeouts_total`. Each model in `/loadmaster/status` has a `queue`
object (`waiting`, `oldest_wait_ms`, `served`, `wait_ms_mean`, `wait_ms_max`, `timeouts`)
and a `slots` number. `loadmaster status` prints a `QUEUE` table from them.

## Consequences

- Two models that do not fit together can be used by many clients at once. Requests wait
  and take turns; they do not fail.
- A request for a llama-server model with `-np 1` now waits in loadmaster's queue, not in
  the backend's. The throughput is the same. The wait is visible and has a limit.
- A request that waited for a slot or a swap gets the new code `queue_timeout`. A client
  that matched on `insufficient_memory` for a busy machine no longer sees that code.
- The eviction order has one small change: models with the same last use are ordered by
  their place in `models.lock`, not by name.
- The queue has no size limit. Each waiting request holds a connection and a few hundred
  bytes, and the wait limit removes it. A depth limit can be added when a user needs one.
- Memory is not reserved for a request that waits for a swap. A small model that fits now
  can load first, and the larger model then waits for it too. The wait limit bounds this.

## Tests

- `queue.rs` unit tests cover each rule, and a property test runs random traffic for
  models that do not all fit: every request is served in arrival order per model, no busy
  model is stopped, and memory stays in the budget.
- `crates/loadmaster/tests/queue.rs` runs `loadmaster up` with two fake runtimes that do
  not fit together: twenty concurrent requests all finish (streams end with `[DONE]`), and
  a request past the limit gets the 503 above while the busy model finishes its answer.
