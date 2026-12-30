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

## Decision: removal

`loadmaster rm` makes a plan, shows it, asks, and then deletes the files of that plan and
nothing else.

**What a removal takes.**

1. A name goes. The bytes behind it go only when no other name in the store leads to them.
2. Ollama: the manifest of the tag, and each blob that no other manifest names. If one other
   manifest cannot be read, nothing goes, because that model can need one of the blobs.
   Blobs that no manifest names are not touched.
3. Hugging Face cache: the model goes from every revision, or `scan` would list it again from
   another one. `--revision` limits it to one. A blob goes when no snapshot link that stays
   leads to it. A snapshot that has only configs and texts left goes too, with its refs; a repo
   with no other snapshot goes whole.
4. LM Studio and loose directories: the files of the model. The projector goes when no other
   model is in its directory. In a safetensors directory only the files of the model go.
5. A hard link frees nothing while another link exists, and the plan says so.
6. Directories go only when they are empty. No code deletes a directory with its contents.
7. A file outside the store (through a linked directory) is refused. So is a file that a link
   in another store points to.

**What is refused.** The check looks at every model that the plan takes, so a revision that
goes along is checked too.

- A loaded model, always. The server at the `listen` address of the lockfile says what is
  loaded; each state other than `stopped` and `failed` counts. `--force` does not help,
  because a deleted file under a running server fails later, at a time nobody expects.
- A model in `models.lock`, unless `--force` is given. The message names the entry. `rm` does not
  edit the lockfile: it is a committed file, and other machines use it.
- With named models one refusal stops the whole run. With `--unused` a refused model is skipped
  and the exit code is 1.

**Confirmation.** Without a terminal and without `--yes`, nothing is deleted. After an answer on
the terminal the plan is made again, and a difference stops the run.

**Order.** Names go before the bytes behind them. A run that stops half way can leave a blob
that nothing names, which `disk` shows as `unlisted`, but never a name without its file. A
file that changed since the plan stays.

**`--unused`** uses the query of `history --unused`, so both always agree. With no history, it
refuses. With a history shorter than the asked days, it warns and continues: the list is on the
screen, and the user decides.

## Rejected

- **A trash directory.** It frees no space, and space is the reason to run `rm`.
- **Calling `ollama rm` or `hf cache delete`.** Neither tool has to be installed, and neither can
  say before the removal which bytes go.
- **Removing the lockfile entry too.** See above.
