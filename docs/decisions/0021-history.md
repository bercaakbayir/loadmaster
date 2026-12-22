# 0021 — History: usage and resource fingerprints over time

Status: accepted · 2026-12-22

## Context

`loadmaster up` measures traffic (ADR 0019) and resources (ADR 0020), but keeps the numbers
in memory. They are lost when it stops. The user could not look back: when did a model run,
how much did it serve, what does it usually cost the machine, and was the plan right?

The state database (ADR 0017) is the place for measured numbers.

## Decision

`loadmaster up` records into the `history` tables of the state database, and
`loadmaster history` reads them, also when `up` does not run.

- **The recorder.** Every 10 seconds, and twice when the server stops (before and after it
  unloads the models), `loadmaster-serve` writes one batch in one transaction. It reads the
  metric sources only: the newest resource sample of each loaded model, the traffic since
  the last batch, and the load, unload and eviction events. One thread owns the database,
  so a slow disk does not slow a request. If the database cannot be opened, `up` prints a
  warning and serves without history.
- **Schema.**

  | Table | One row per | Holds |
  |---|---|---|
  | `history_samples` | model and moment | memory, GPU memory, CPU %, GPU %, planned bytes, live tok/s |
  | `history_hours` | model and hour (UTC) | time loaded, requests, tokens in and out, seconds of generation, time to first token; and for each resource number its sum, maximum and count |
  | `history_events` | load, unload or eviction | time, load time, planned bytes |

  A sum with a count gives an exact mean over any range, and maximums combine, so hours add
  up to days and weeks without the raw samples. An unknown number is `NULL` in a sample and
  adds nothing to the sum or the count. The rows of the model `''` in `history_hours` hold
  the resources of all loaded models together, sampled at one moment, because the peaks of
  single models do not add up to the peak of the machine.
- **Retention.** The hour row is updated in the same transaction as the sample, so the
  roll-up is always complete and a raw sample can be deleted at any time.
  - Raw samples: 24 hours.
  - Hour rows and events: 90 days.

  Old rows are deleted when `up` starts and once an hour. With 10-second samples, a model
  that is loaded all the time has at most 8640 raw samples and 2160 hour rows.
- **No text.** The tables have no column for a prompt or a response. The only text is a
  model's name and the kind of an event. The recorder gets counts, sizes and times from
  the metric sources and never sees a request or a response. A test checks the columns, and
  another looks for the words of a prompt and an answer in the database file.
- **Time loaded** comes from the events: from ready to unloaded. A backend that crashes
  counts as unloaded from that moment, and its restart as a new load.
- **The fingerprint** is the typical profile of a model on this machine in the range:
  - memory and GPU memory: the peak, and the mean of the samples as the steady value;
  - CPU and GPU use: the peak and the mean;
  - load time: the mean of the loads; tok/s: tokens over seconds of generation; time to
    first token: the mean;
  - measured against planned: the peak in percent of the planned footprint. The peak is GPU
    memory where the platform gives it, else system memory, because on unified memory the
    model is in RAM. `--json` names which one it used (`peak_basis`).

  The means include the time a model is loaded and idle.
- **The command.** `loadmaster history [MODEL] [--since WHEN] [--until WHEN] [--json]`.
  `WHEN` is a time ago (`90m`, `24h`, `7d`, `4w`) or a UTC date with an optional time. The
  default is the last 7 days. Without a model it shows every model and the total. With one
  it adds its use by hour (ranges up to 2 days) or by day, and its events. `--json` has the
  same numbers with a format version (`history: 1`); `--samples` adds the raw samples.
  All times are UTC, and a range covers whole hours.

## Consequences

- If `up` is killed (`kill -9`, a power cut), the last 10 seconds are lost, and the unloads
  of that moment are not recorded.
- Requests are counted when their response ends, in the hour in which the batch is written.
- A history follows a model's name in `models.lock`, not its config. After a change of
  quant, context or flags, the old and the new config share one fingerprint. Use `--since`
  with the time of the change to separate them. `planned_bytes` is the largest plan in the
  range.
- Two `up` processes with the same model names write into the same rows. Give one of them
  another file with `$LOADMASTER_STATE_DB`.
- `loadmaster-serve` now depends on `loadmaster-state`, as ADR 0017 allows. No new external
  dependency.
