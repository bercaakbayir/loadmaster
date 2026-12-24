# 0032 — `gc` recognises hard links on Windows

Status: accepted · 2026-12-23

## Context

`gc` counts two hard links to one file as one file (ADR 0024). On Unix it compares device and
inode. On Windows it compared only the path, because the standard library gives no stable access
to the file index. So `gc` after `gc --link` listed the same files again. `pull` makes hard
links in the Hugging Face cache on Windows, so a pulled model could be listed next to its blob.

## Decision

On Windows, `gc` uses the `same-file` crate: two paths are one file when the volume serial
number and the file index are equal.

- **`same-file`, and not `windows-sys`.** The system call needs `unsafe` code, which this
  workspace forbids. `same-file` wraps it. It was in `Cargo.lock` already, through `walkdir`, so
  the lockfile gets no new crate. `loadmaster-store` depends on it only on platforms
  that are not Unix.
- **Files stay open while they are compared.** Windows promises a stable file index only for an
  open file. `gc` closes them before it hashes.
- A file that cannot be opened is identified by its path, as before.
- Unix does not change.

## Consequences

ReFS has 128-bit file ids, and the 64-bit index is not sure to be unique there. In that rare case
`gc` misses a duplicate. It never deletes or links a file because of it.

## Tests

Unit tests in `gc.rs`, because the Windows CI job runs only unit tests: hard links are one file,
a copy is still a duplicate, nothing is wasted after `gc --link`, and a snapshot is no duplicate
of its blob.
