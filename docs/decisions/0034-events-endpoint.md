# 0034 — `/loadmaster/events`: what the server does, for a client

Status: accepted · 2026-12-24

## Context

`loadmaster tui` starts `up` as its own process and must show the same activity as `up` prints
(ADR 0030). `up` writes that text to a file. Reading text lines back from a file is fragile:
the format is for people, the file is replaced by the next run, and a server that somebody
started in another terminal has no such file.

## Decision

The supervisor keeps its newest 500 events in memory and serves them:

- `GET /loadmaster/events` answers with one JSON object per line and event, oldest first. Each
  has `seq` (counts from 1 when the server starts), `at_ms` (Unix time) and `event`, the type.
- `?after=N` leaves out the events up to number N.
- `?follow=true` keeps the answer open and sends each new event. It ends when the server has
  stopped its models, so a client also sees the stop, when no new connection is accepted. An
  open answer does not make the stop longer.

The events are the typed ones of ADR 0030. The client makes the words, with the same function
as `up`, so both show the same line. An event that a client does not know is skipped.

**No prompt or response text.** The events have no field for it: only names, counts, sizes,
times and error reasons. The one text that a client of the proxy chooses is a model name that
is not in the lockfile. It is cut to 61 characters. A test sends a marked prompt and looks for
it in the answer.

The endpoint is read-only and as reachable as `/loadmaster/status`. The shape of an event may
change between versions; scripts should use `/loadmaster/status` and `/metrics`.

## Consequences

- Recording an event is a push under a short lock. It never waits for a reader.
- A reader that is slower than 500 events misses some, and sees a gap in `seq`.
