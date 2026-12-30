# 0025 — `outdated`: compare lockfile models with their upstream by hash

Status: accepted · 2026-12-22

## Context

`models.lock` freezes what was planned and probed. The file behind an entry can change
upstream without a new name: GGUF repos upload a quant again to fix a chat template or a
tokenizer. A probe verdict in the lockfile then describes a file that new downloads no
longer get, and nothing tells the user.

## Decision

**CLI surface.** One new command, `loadmaster outdated [NAME...]`, with `--lock` and
`--json`. It is read-only. Exit code 0 when nothing changed, 1 when something changed, 3
when a model could not be checked. So a CI job can fail on 1 and tell it from a broken
check.

**A changed file is a changed sha256, read without a download.**

- Upstream: the commit a branch points to now (`/api/models/{repo}/revision/{rev}`, asked
  fresh), then the file list of that commit, which carries the LFS sha256 of each file
  (ADR 0022). For `ollama://`, the digest of the model layer in the registry's manifest
  (ADR 0023).
- Locked: the entry's `sha256`. When it has none (a split GGUF, a safetensors repo, an
  entry made with `--no-hash`), the hash of the file on disk from its blob name, which the
  Hugging Face cache and the Ollama store both derive from the content.
- A split GGUF is compared part by part, a safetensors repo shard by shard.

A new commit that does not touch the model's files is not a change.

**The chat template is compared only when the file changed**, because the same bytes have
the same template. The new template comes from the remote header (a range request); the
old one from the header of the file on disk. When the file is not on disk, the entry is
reported as `file changed` with that reason. The diff is line based, at most 12 lines; a
template that is one long line is cut to the part that differs.

**Statuses.** `unchanged`, `file_changed`, `template_changed`, `gone` (file, tag or repo
removed), `not_checkable` (no remote source, or no hash on one side), `error` (the check
failed). One failed check does not stop the others: the report is printed, then the
command exits 3.

**The lockfile format does not change.** The template that was locked is not stored in
`models.lock`; it is read from the local file. Storing its hash would let `outdated` work
with no local file, but the lockfile writer is being changed by other work in 0.4.0, and
the local file is there in the common case.

**Dependencies.** None added.

## Consequences

- `outdated` needs the network: one model-info request and one cached file list per Hub
  model, plus one header for each changed model.
- A file path source cannot be checked, and says so.
- A changed template is found only together with a changed file, which is the only way it
  can change.
- `outdated` does not update anything. The user decides: `pull`, `plan --update`, then
  `up --verify`.
