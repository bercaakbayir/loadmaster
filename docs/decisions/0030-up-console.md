# 0030 — `up` says what it is doing

Status: accepted · 2026-12-23

## Context

`loadmaster up` printed one line and then nothing. A user could not tell an idle server from
one that was loading a model, holding requests in the queue or swapping models. The facts
were there, as log lines that only `-v` shows.

## Decision

**Typed events.** `loadmaster-serve` has an `Event` enum (`events.rs`): loading and its
reason, ready, a request that waits and for what, finished, refused, sent to another entry,
unloading and its reason, a crash, a failure, stopping. The caller sets one sink. The crate
formats nothing for a terminal, and no event holds prompt or response text. The speeds are
the numbers that the traffic metrics already count (ADR 0019).

**What `up` prints**, all on stderr:

1. A start block: address, each model with its context and planned memory, what happens now
   (nothing is loaded, or what is loading), the next commands, and one `curl` line to copy.
2. One line per event: local time, model name, what happened.
   After a load or an unload there is also a line with the measured memory of each model and
   the budget left by plan (ADR 0020).
3. On a terminal, one live line under the events with the current state. A load shows the
   time it has taken. No runtime reports its progress, so there is no percentage. The line has
   the measured memory of each model when the terminal is wide enough, else the total.

**When.** The live line needs a terminal on stderr, `TERM` set and not `dumb`, and this
process in the foreground: `up &` shares its terminal with a shell prompt. Everywhere else
there are only plain lines. Colour follows `--color` and `NO_COLOR` (ADR 0013), also for the
`-v` log lines, which had colour codes in files before. The cursor is never hidden, so no
exit can leave it hidden.

**`up --quiet`** keeps the address, warnings and errors.

**Output never holds up serving.** One thread owns stderr. Events and log lines go to it over
a queue of 1024 lines with a send that never waits. When a terminal is stopped or slow, lines
are dropped, and the console says how many. A closed terminal is ignored. At the end `up`
waits at most one second for its last lines to be written.

**Dependencies.** `Cargo.lock` gets no new crate:

- The terminal width and the foreground check need two system calls. `rustix` has them
  without `unsafe` code, and it was in `Cargo.lock` already. It is now a direct dependency
  of the binary, on Unix. On Windows the live line is cut at 80 columns.
- The standard library has no local time. SQLite, which is in the binary for the state
  database, formats it (`strftime(..., 'localtime')`) on every platform.

## Consequences

- The text is for people and may change; scripts read `status --json` or `/metrics`.
- Under systemd and Docker the journal gets a line or more per request. `--quiet` stops that.
- Crash and preload problems are events now, so their log lines moved from `warn` to `info`.
- After Ctrl-C, a runtime that ends is no longer restarted as if it had crashed. How `up`
  stops is ADR 0031.

## Tests

`crates/loadmaster/tests/console/main.rs` runs `up` with fake runtimes: to a file, with `--quiet`,
with a stderr that nobody reads or that is closed, and on a pseudo-terminal. The live line
and the event lines are pure functions with unit tests in `cmd/console/text.rs`.
