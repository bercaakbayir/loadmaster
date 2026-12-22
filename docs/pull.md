# Getting models: `loadmaster pull`

`pull` shows the quants a model exists in, says which of them fit this machine, and
downloads the one you pick.

```console
$ lm pull hf://unsloth/Qwen3-8B-GGUF --pretend "rtx 4090"
Qwen3 8B  ·  3 quants  ·  RTX 4090 (pretend), 23.5 GiB usable

#  FILE                       SIZE  FIT                                TOK/S
1  Qwen3-8B-Q4_K_M.gguf    4.7 GiB  ✓ gpu                             ~65-81
2  Qwen3-8B-Q8_0.gguf      8.1 GiB  ✓ ~gpu                            ~53-64  ← recommended
3  Qwen3-8B-BF16.gguf     30.4 GiB  ✗ ~needs 9.2 GiB more GPU memory       -

~ = planned from the Q4_K_M header, scaled to that file's size
Download which quant? [1-3, Enter = 2 (recommended), q = quit]:
```

(The layout is real; the numbers are an example.)

## Common uses

| You want | Run |
|---|---|
| See the quants and pick one | `lm pull hf://org/repo` |
| Only the list, no download | `lm pull hf://org/repo --list` |
| One quant, no question | `lm pull hf://org/repo --quant Q4_K_M` or `lm pull hf://org/repo/file.gguf` |
| The recommended quant, no question | `lm pull hf://org/repo --yes` |
| Quants from every GGUF repo of the same base model | `lm pull hf://org/repo --list --all-repos` |
| A branch, tag or commit | `lm pull hf://org/repo@rev` |
| A GPU you don't have | `--pretend "2x rtx 3090"` |
| A fixed context length for the fit | `--ctx 32768` |
| Scripts | `--json` (with `--list`, `--quant` or `--yes`) |

## The list

- **Every quant stays in the list.** A quant that does not fit shows `✗` and what is
  missing (`needs 9.2 GiB more GPU memory`, `needs 3.0 GiB more RAM`).
- **FIT** is `gpu` (every layer on the GPU) or `offload` (some layers in RAM), as in `plan`.
- **`~`** marks an estimate. `pull` reads one header per repo (Q4_K_M, else the median
  quant) and scales it to the size of each other file. This is the same table that
  `lm plan hf://org/repo` prints.
- **TOK/S** is the speed estimate of `plan` at the planned context ([speed.md](speed.md)).
- **`← recommended`** is the quant `plan` calls the best fit: the largest that runs entirely
  on the GPU at a usable speed.
- **`on disk`** marks a quant that is already in the Hugging Face hub cache.
- **`--all-repos`** adds the other GGUF repos that quantize the same base model (the 12
  most downloaded). Each repo costs one file list and one header. A repo that cannot be
  read is named under the table with the reason.

`--list` reads headers only (a few MB per repo). It writes nothing but loadmaster's header
cache.

## The download

1. `pull` resolves the branch to a commit, so every file comes from the same revision.
2. `pull` reads the header of the chosen quant and checks the fit. A model that does not
   fit gives a warning first, then the download starts. Stop it with Ctrl-C.
3. `pull` downloads every part of a split model (`-00001-of-00003.gguf`), and the vision or
   audio projector (`mmproj-*.gguf`) that `plan` pairs with the model.
4. `pull` checks the size and the sha256 of each file against the Hub's listing. A file
   with a wrong hash is deleted and the command fails.

**Where the files go.** Into the Hugging Face hub cache (`$HF_HUB_CACHE`, else
`$HF_HOME/hub`, else `~/.cache/huggingface/hub`), in the layout `huggingface_hub` uses:
`models--org--repo/blobs/<sha256>`, a symlink in `snapshots/<commit>/`, and
`refs/<branch>`. So `lm scan`, `lm plan org/repo/file.gguf`, `hf download` and
`llama-server -hf org/repo` all find the file, and none of them downloads it again.

**Resume.** A stream that breaks is picked up again up to four times. If the command still
stops, the partial file stays as `blobs/<sha256>.incomplete`. Run the same command again
and it asks the Hub only for the missing bytes. `hf download` resumes the same file.

**Gated and private repos.** Accept the licence on huggingface.co, then set `HF_TOKEN` (or
run `hf auth login`). Without a token, `pull` says that `HF_TOKEN` is not set.

## `--json`

`--list --json` prints the list:

```json
{
  "repo": "unsloth/Qwen3-8B-GGUF",
  "hardware": "RTX 4090 (pretend), 23.5 GiB usable",
  "quants": [
    {
      "repo": "unsloth/Qwen3-8B-GGUF", "revision": "<commit>",
      "file": "Qwen3-8B-Q4_K_M.gguf", "quant": "Q4_K_M", "size_bytes": 5027783488,
      "fit": "gpu", "exact": true, "tok_s_x10": [650, 810],
      "recommended": false, "on_disk": true
    }
  ],
  "skipped": []
}
```

A quant that does not fit has `"fit": "no"` and a `"reason"`.

A finished pull prints the result:

```json
{
  "result": "pulled", "source": "hf",
  "repo": "unsloth/Qwen3-8B-GGUF", "revision": "<commit>",
  "name": "unsloth/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf",
  "path": "~/.cache/huggingface/hub/models--unsloth--Qwen3-8B-GGUF/snapshots/<commit>/Qwen3-8B-Q4_K_M.gguf",
  "fit": "gpu", "size_bytes": 5027783488,
  "files": [
    {"file": "Qwen3-8B-Q4_K_M.gguf", "size_bytes": 5027783488, "sha256": "…",
     "status": "downloaded", "path": "…"}
  ]
}
```

`status` is `downloaded`, `resumed` or `already_on_disk`. `fit` is `gpu`, `offload`, `no`,
or `unknown` when no GPU was found to check against. Progress and warnings go to stderr.

## Exit codes

`0`: the list was printed, or the pull finished. `3`: anything else (no such repo or quant,
no token for a gated repo, a wrong hash, a download that stopped, no answer to the
question).

## Limits

- `pull` downloads GGUF quants. For vLLM and exl3 the quant is a whole repo or branch: use
  `hf download org/repo`, then `lm plan org/repo --runtime vllm`.
- `pull` does not check free disk space before it starts. A full disk stops the download
  with the system's error, and the partial file stays for a resume.
- Two `pull` commands for the same file at the same time are not guarded against each
  other.

The decisions behind this are in [ADR 0022](decisions/0022-pull-hugging-face.md).
