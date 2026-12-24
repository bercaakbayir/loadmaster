# 0038 — Disk report and removal: what counts, and what may be deleted

Status: accepted · 2026-12-24

## Context

Model files fill a disk, and they are in four kinds of store with different layouts. One file
can have many names: two Ollama tags on one blob, two revisions in the Hugging Face cache on
one blob, two hard links after `gc --link`. `scan` shows the size of each model, but not what
the stores hold in total, and not the files that belong to no model.

## Decision: the disk report

`loadmaster disk` prints three tables and a fourth for the rest. It is read-only.

- **Per volume**: the bytes of all files in the report, the free bytes and the total bytes. A
  volume is a mounted disk, told apart by its device number. Windows shows the drive without
  the free and total bytes.
- **Per store**: the bytes, and the number of models that `scan` can read.
- **Per model**: the bytes, the last request through loadmaster, and the `models.lock` entries
  that use it.
- **Other files**: what belongs to no model that loadmaster can run.

**The counting rules.**

1. The size of a file is its length.
2. A file is what the operating system says is one file (device and inode; ADR 0032 for
   Windows). It counts once, however many models, revisions, symlinks or hard links lead to
   it.
3. A file that several models use counts for the first of them in the order of the report.
   Each of them names the others. In `--json`, `bytes` is what counts here, `size_bytes` is
   the size of all files of the model, and `shared_bytes` is the part that others use too.
   So the `bytes` of all rows add up to the total.
4. A model is all its files: each part of a split GGUF and its projector; the configs and
   tokenizers of a safetensors model; for an Ollama tag its manifest and each blob that the
   manifest names.
5. In the Hugging Face cache (model repos only), Ollama and LM Studio, each file counts. In a
   `--path` directory only models, weights and unfinished downloads count, because the rest is
   not about models.
6. The files of no usable model have a kind. `unsupported`: a kind of model that loadmaster
   does not plan. `unreadable`: a model file that is broken. `partial`: a download that did
   not finish. `unlisted`: no model that `scan` lists uses it, for example an old revision or
   an Ollama blob without a manifest. The text output adds up `unlisted` files of a repo
   under 1 MiB in one line.

**Last use.** The history gets a table `history_last_used` with one row per model, which is
never deleted. The hour rows go after 90 days, and a model that was used 100 days ago must not
show as never used. The history knows a model by its name in `models.lock`. For a model that is
not in the lockfile now, the name that `loadmaster add` would give it counts.

**Lock state.** A model is locked when an entry of the `models.lock` in use (`--lock`) leads to
it, by the same lookup that `up` uses, or by a path to the same file.
