# Keeping model files in order: `gc` and `outdated`

Two commands look after the model files you already have. `gc` finds the same file on disk
more than once. `outdated` tells you when a model in `models.lock` changed upstream
([lockfile.md](lockfile.md#outdated)). To get a model, see [pull.md](pull.md).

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
