# Keeping model files in order: `disk`, `rm`, `gc` and `outdated`

These commands look after the model files you already have. `disk` shows what they take. `rm`
removes models. `gc` finds the same file on disk more than once. `outdated` tells you when a model in `models.lock` changed upstream
([lockfile.md](lockfile.md#outdated)). To get a model, see [pull.md](pull.md).

## `loadmaster disk`

`disk` shows how much space the local models take, and how much is free. It changes nothing.

```console
$ lm disk
VOLUME    MODELS       FREE      TOTAL
/       12.3 GiB  251.1 GiB  926.3 GiB

STORE       SIZE  MODELS
hf       5.6 GiB       1
ollama   6.7 GiB       3
total   12.3 GiB       4

MODEL                                        STORE     SIZE    LAST USE  IN LOCK AS
gemma3:12b                                  ollama  5.4 GiB  2026-12-23       gemma
unsloth/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf      hf  4.7 GiB       never           -
llama3.2:1b                                 ollama  1.2 GiB  2026-11-02           -
gemma3:latest                               ollama  0.0 MiB       never           -
gemma3:12b shares 5.4 GiB of its 5.4 GiB with gemma3:latest; counted once
gemma3:latest shares 5.4 GiB of its 5.4 GiB with gemma3:12b; counted once
LAST USE is the last request through loadmaster; other use is not seen

OTHER FILES            STORE     KIND  FILES       SIZE
unsloth/Qwen3-8B-GGUF     hf  partial      1  900.0 MiB
```

(The layout is real; the numbers are an example.)

- A file that several models or hard links share counts once. The first model of the list has
  its bytes, and a line below the table names each model that shares it.
- `OTHER FILES` are in the stores and in no model that loadmaster can run: `unsupported` kinds
  of model, `unreadable` files, `partial` downloads, and `unlisted` files (an old revision, an
  Ollama blob without a tag).
- `--path ~/models` adds a loose directory. `--json` has the same data with exact bytes.

The counting rules are in [ADR 0038](decisions/0038-disk-and-removal.md).

## `loadmaster rm`

`rm` removes models from the Hugging Face cache, Ollama, LM Studio and `--path` directories.

WARNING: There is no undo. To get a model back, you must download it again. `--yes` skips the
question, so look at the list with `--dry-run` first.

1. Run `lm rm gemma3:12b --dry-run`. Read which files go, which stay and how many bytes that
   frees. This deletes nothing.
2. Run `lm rm gemma3:12b`.
3. Answer `y` to the question.

```console
$ lm rm gemma3:12b
gemma3:12b
  remove     0.0 MiB  ~/.ollama/models/manifests/registry.ollama.ai/library/gemma3/12b
  remove     0.0 MiB  ~/.ollama/models/blobs/sha256-3116…
  keep       5.4 GiB  ~/.ollama/models/blobs/sha256-aeda…  (used by gemma3:latest)
1 model, 2 files: frees 0.0 MiB
Remove 1 model and free 0.0 MiB? There is no undo. [y/N]:
```

(The layout is real; the numbers are an example.)

| You want | Run |
|---|---|
| See what goes, delete nothing | `lm rm MODEL --dry-run` |
| Several models | `lm rm MODEL MODEL` |
| Each model with no request in 30 days | `lm rm --unused 30` |
| Only an old revision in the Hugging Face cache | `lm rm MODEL --revision REV` (a commit, or a ref such as `main`) |
| A model that is in `models.lock` | add `--force`, then delete its entry from `models.lock` |
| Loose directories included | add `--path ~/models` |
| No question | add `--yes` |
| Scripts | `--json` |

### What stays

- A file that another Ollama tag, another revision or another hard link uses stays. The list
  says who uses it.
- The projector (`mmproj`) of a vision model goes with the last model of its directory.
- Your own files in a `--path` directory stay.
- When the last model of a Hugging Face repo goes, the whole repo goes, with its unfinished
  downloads.

### What is refused

- A model that is loaded in the running server. `rm` asks the server at the `listen` address of
  `models.lock`. Stop it with `loadmaster down`. `--force` does not change this. A server that
  another tool runs is not seen.
- A model in `models.lock`, unless you pass `--force`. Run `rm` where your `models.lock` is, or
  name the file with `--lock`: with no lockfile, no model counts as locked.
- An Ollama tag, when the manifest of another tag cannot be read.

If you name several models and one is refused, none is removed.

### `--unused`

`lm rm --unused 30` takes the models that `lm history --unused 30` lists
([history.md](history.md)). It skips a model that is loaded or in `models.lock`, and says so.

WARNING: Loadmaster sees only the requests that go through `loadmaster up`. A model that you use
with Ollama or LM Studio directly is in this list too. If the history is shorter than the days
you ask for, `rm` prints a warning and continues; with no history it stops.

### Exit codes

`0`: the models are gone, or it was a dry run. `1`: some files could not be deleted, or
`--unused` skipped a model. `3`: an error, a refusal, or no confirmation; nothing was deleted.

The rules are in [ADR 0038](decisions/0038-disk-and-removal.md).

## `loadmaster gc`

Model files are large, and several tools keep their own copy. LM Studio downloads a GGUF
that is already in the Hugging Face cache. A file is copied to a loose directory for a
test. `gc` finds these.

```console
$ lm gc --path ~/models
unsloth/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf  ·  4.7 GiB each  ·  3 copies  ·  9.4 GiB wasted
  keep   hf        ~/.cache/huggingface/hub/models--unsloth--Qwen3-8B-GGUF/snapshots/1f2e…/Qwen3-8B-Q4_K_M.gguf
  extra  lmstudio  ~/.lmstudio/models/unsloth/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf
  extra  loose     ~/models/copy-of-qwen.gguf
  sha256 5d0c…

1 duplicate file(s), 9.4 GiB wasted
nothing was changed. `loadmaster gc --link` keeps every store working and stores the bytes once; `--delete` removes the extra copies
```

(The layout is real; the numbers are an example.)

With no flag, `gc` reads and reports. It changes nothing.

| You want | Run |
|---|---|
| The duplicates and the bytes they waste | `lm gc` |
| Loose directories included | `lm gc --path ~/models` |
| The space back, every store still working | `lm gc --link` |
| The extra copies removed | `lm gc --delete` |
| No question | add `--yes` |
| Another store's copy kept | `--keep ollama` (`hf`, `ollama`, `lmstudio`, `loose`) |
| Scripts | `--json` |

### What counts as a duplicate

- `gc` looks at the model files that `loadmaster scan` finds: GGUF files, every part of a
  split model, and projectors. The stores are the Hugging Face cache, Ollama, LM Studio and
  the `--path` directories.
- Two files are duplicates when their bytes are the same (the same sha256), whatever their
  names are.
- `gc` compares sizes first. It hashes a file only when another file has the same size. It
  takes the hash from the file name where the store names a file by its hash (Hugging Face
  LFS blobs, Ollama blobs).
- Two hard links to one file are one file. They waste nothing and are not listed.
- Safetensors model directories are not compared.

### Getting the space back

WARNING: `--delete` removes files. The store that had an extra copy no longer has the
model: Ollama downloads it again on the next `ollama pull`, and `loadmaster scan` no longer
lists it there. Prefer `--link`.

1. Run `lm gc` and read the list. The line marked `keep` stays.
2. Run `lm gc --link`. Each extra copy becomes a hard link to the kept file. Every store
   still has its model, and the bytes are on disk once.
3. Answer `y` to the question, or pass `--yes`.

`--link` needs the copies on one filesystem. For a copy on another disk, `gc` says so and
leaves it; `--delete` is the only way to free that space.

`gc` changes nothing without a confirmation. `--link` and `--delete` ask on the terminal.
With no terminal and no `--yes` (a script, a pipe), the command fails and nothing changes.

A hard link is safe because the stores never change a model file in place: they write a new
file and rename it. If you delete one of the linked names later, the other names keep the
file.

### Exit codes

`0`: the list was printed, or every extra copy was handled. `1`: `--link` or `--delete` ran
but left some files as they were (the reasons are printed). `3`: an error, or no
confirmation.

### `--json`

```json
{
  "duplicates": [
    {
      "sha256": "…", "size_bytes": 5027783488, "wasted_bytes": 10055566976,
      "copies": [
        {"path": "…", "real": "…", "store": "hf", "model": "unsloth/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf", "keep": true},
        {"path": "…", "real": "…", "store": "lmstudio", "model": "…", "keep": false}
      ]
    }
  ],
  "wasted_bytes": 10055566976,
  "unreadable": [],
  "action": "none"
}
```

With `--link` or `--delete`, `action` is `link` or `delete`, and the output also has
`freed_bytes` and `files` (one entry per extra copy: `path`, `freed_bytes`, and `error`
when it was left alone).

The decisions behind this are in [ADR 0024](decisions/0024-gc.md).
