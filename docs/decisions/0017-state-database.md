# 0017 — State database: one SQLite file for measured numbers

Status: accepted · 2026-12-22

## Context

Release 0.4.0 adds features that measure things: `bench` (real speed and memory), samples
from the running server (traffic, resource use) and `history`. Each needs to keep numbers
on the machine between runs. Without one shared place, each feature would invent its own
file and its own format.

Two things limit the choice:

- `models.lock` is committed and must be deterministic: the same inputs give the same
  bytes. A measurement is different on each machine and on each run.
- Several processes run at once. `loadmaster up` writes samples while `loadmaster bench`
  writes a result and `loadmaster history` reads.

SQLite is already in the stack: `rusqlite` with the bundled library (ADR 0002), used by
`loadmaster probe eval` for `eval.db`.

## Decision

- **A crate.** `loadmaster-state` owns the database. It depends on no other workspace
  crate. Only `loadmaster` (the CLI: bench, history) and `loadmaster-serve` (the server:
  samples) may depend on it; `cargo xtask check-deps` enforces this. The planner, the
  lockfile and the probe never see measured numbers through it. No new dependency: it uses
  `rusqlite` and `thiserror`.
- **Location.** One file. `loadmaster_state::locate` picks it, in this order:
  1. the `--state-db FILE` flag;
  2. `$LOADMASTER_STATE_DB`;
  3. `state.db` in loadmaster's state directory: `$LOADMASTER_HOME`, else `~/.loadmaster`
     (`%USERPROFILE%\.loadmaster` on Windows).

  The state directory is the one loadmaster already uses for logs, probe captures,
  `eval.db` and Hub headers, so all of loadmaster's local state stays in one directory and
  `LOADMASTER_HOME` moves all of it. The XDG and macOS conventions
  (`$XDG_STATE_HOME`, `~/Library/Application Support`) were not used: they would put this
  file in a different place from the rest, and they need a new dependency or
  per-platform code. The crate reads no environment variable itself; the caller passes
  the lookup in, as `loadmaster-store` does.
- **Migration rule.** Tables are in groups, one module file per group (`bench.rs`,
  `samples.rs`, `history.rs`). Each group has its own list of SQL migrations, numbered
  from 1. The table `schema_migrations (table_group, version, applied_at)` records what
  ran.
  - A released migration is never edited, removed or reordered. A schema change is a new
    migration at the end of the group's list.
  - On open, the migrations that the file does not have run in order, in one
    `BEGIN IMMEDIATE` transaction. If one fails, all of them roll back and the open fails.
  - If the file has a higher version than the binary knows, the open fails with an error
    that says a newer loadmaster wrote the file. An older binary does not guess at a
    schema it does not know.
  - Groups do not share version numbers. Two features can each add a migration at the
    same time, in different files, with no conflict.
- **Several processes.** The file is in WAL mode with `synchronous = NORMAL`, and each
  connection has a 5 second busy timeout. Readers do not block the writer; writers take
  turns. A crash of loadmaster cannot corrupt the file. After a power cut, the last
  transactions can be lost, which is acceptable for measurements.
- **Measurements stay out of `models.lock`.** The lockfile holds what was planned and
  verified: flags, footprints, probe verdicts. It is committed and compared across
  machines. A tok/s number or a memory sample would change the file on every run, make
  every diff noisy, and be wrong on any other machine. So measured numbers go to the state
  database, and a command that shows them reads them from there.
- **Tests.** Every test opens a file in a temporary directory. `Db::open` takes a path and
  `locate` takes the environment as an argument, so no test reads the real environment or
  touches `~/.loadmaster`.

## Consequences

- WAL needs shared memory, so the file must be on a local disk, not a network share. Two
  more files sit beside it while it is open: `state.db-wal` and `state.db-shm`.
- The file is local state, not a backup format. Deleting it loses the measurements and
  nothing else; loadmaster creates it again.
- `eval.db` stays as it is. Moving the eval tables into the state database would be a
  separate decision.
- A new table group needs one module file and one line in the crate's `GROUPS` list.
