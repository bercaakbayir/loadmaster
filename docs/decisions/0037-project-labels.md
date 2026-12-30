# 0037 — Requests per project: a label from the client, never a key

Status: accepted · 2026-12-24

## Context

The history (ADR 0021) knows which model served a request, but not who sent it. A user with
several projects on one server cannot say which project uses which model.

## Decision

Each request to a model gets a **project label**. It is a label for counting and not an
identity: loadmaster checks nothing, and a client can send any label.

**Where the label comes from.** The first of these that gives one counts:

1. The header `X-Loadmaster-Project: shop`.
2. An API key of the form `lm-<project>`, in `Authorization: Bearer` or `x-api-key`. Each
   OpenAI client can set a key, also one that cannot set a header.
3. The product name in `User-Agent`: `curl` for `curl/8.7.1`, `openai` for
   `OpenAI/Python 1.40.0`.
4. `unknown`.

**An API key is not stored.** A key without the prefix `lm-` may be a secret of another
service. No part of it goes to the database, the metrics, the events or a log. A key with
the prefix counts only when its rest is a clean label already. It is never cut or repaired.
The proxy sends the headers on to the runtime unchanged, as before. A test searches the
database file for the bytes of a key, of a prompt and of an answer.

**A clean label** is lower case, has at most 64 characters, and only letters, digits, `-`,
`_` and `.` (ASCII). In the header and in `User-Agent`, each other character becomes `-`.

**At most 200 labels per day (UTC).** After that, a new label counts as `other`. A label
that the day already has keeps its name. `unknown` and `other` do not use a place. The
proxy applies the limit, so the events and the metrics agree with it. The database applies
it again when it writes, because a restart empties the memory of the proxy. The totals in
`/metrics` hold 200 labels for the whole run, so that they do not grow each day.

**What is stored.** The table `client_hours` has one row per hour, model and project:
requests, errors, prompt tokens, generated tokens, seconds of generation, and the time of
the last write. The recorder of ADR 0021 writes it each 10 seconds. Its rows are deleted
after 90 days, by the same rule as the hour rows of the history.

**What is a request here.** A request that the server gave to a runtime, or refused while it
waited for the model. A refused request is an error, and so is an answer with an HTTP status
of 400 or more, and one that broke off or that the stop of the server cut. A client that
leaves is not an error. `history_hours` does not count refused requests, so the sum over the
projects can be higher than the number of the model. A request that names no known model, or
whose prompt is too long, is not counted.

**Where it shows.** `status` has a section `PROJECT`. `status --json` has `projects` in each
model. `/metrics` has four counters `loadmaster_project_*_total` with `model` and `project`.
The `finished` event has `project`, and the line that `up` prints says `from shop`.

## Consequences

- `lm-studio` is a common key for LM Studio. Such a client shows as the project `studio`.
- Two projects with the same tool and no label show as one, for example `python-requests`.
- A user who puts a secret into the header `X-Loadmaster-Project`, or a secret that starts
  with `lm-` into the key, stores it as a label. The prefix says that it is not a secret.
