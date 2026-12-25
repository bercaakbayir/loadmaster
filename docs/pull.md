# Getting models: `loadmaster pull`

`pull` shows the quants a model exists in, says which of them fit this machine, and
downloads the one you pick.

```console
$ lm pull hf://unsloth/Qwen3-8B-GGUF --pretend "rtx 4090"
Qwen3 8B  ·  3 quants  ·  RTX 4090 (pretend), 23.5 GiB usable
disk: 120.0 GiB free in ~/.cache/huggingface/hub

#  SCORE  FILE                       SIZE  FIT                                 TOK/S  FIT/SPEED/CTX/CAP
1     66  Qwen3-8B-Q4_K_M.gguf    4.7 GiB  ✓ gpu                              ~66-83      100/100/86/41
2     67  Qwen3-8B-Q8_0.gguf      8.1 GiB  ✓ ~gpu                             ~53-65      100/100/86/42  ← recommended
3      -  Qwen3-8B-BF16.gguf     30.4 GiB  ✗ ~needs 9.2 GiB more GPU memory        -                  -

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
- **FIT** says `experts on CPU` for a mixture-of-experts model that keeps expert weights in RAM.
  The title shows its total and active parameters ([suggest.md](suggest.md)).
- **`✗ disk: needs 8.1 GiB, 3.0 GiB free`** marks a quant that is larger than the free space of
  the disk it goes to. The line under the title shows that space. The projector counts, and the
  bytes that are on the disk already do not. Such a quant is never the recommended one.
- **TOK/S** is the speed estimate of `plan` at the planned context. A star marks a speed that
  `lm bench` measured on this machine ([speed.md](speed.md)).
- **SCORE** is from 0 to 100, and the last column shows its parts: fit, speed, context and
  capability. For row 2: 15% x 100 + 20% x 100 + 10% x 86 + 55% x 42 = 66.7, so 67.
  `--for speed` and `--for capability` change the weights, and `--explain` shows every input.
  A quant that does not fit has no score. A narrow terminal shows the score without its parts.
  What each part means: [suggest.md](suggest.md#the-score).
- **`← recommended`** is the largest quant whose score is within 2 points of the best. The
  estimates cannot tell quants that close apart. A quant that needs CPU offload, or that is
  under 5 tok/s, is recommended only when no other quant fits. With `--for balanced` it is the
  quant that `plan` calls the best fit.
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
3. `pull` checks the free disk space. When the missing bytes do not fit, it stops before the
   download and says how much to free. `--force` starts the download anyway. On Windows,
   loadmaster cannot read the free space, so it does not check it.
4. `pull` downloads every part of a split model (`-00001-of-00003.gguf`), and the vision or
   audio projector (`mmproj-*.gguf`) that `plan` pairs with the model.
5. `pull` checks the size and the sha256 of each file against the Hub's listing. A file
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
  "for": "balanced",
  "quants": [
    {
      "repo": "unsloth/Qwen3-8B-GGUF", "revision": "<commit>",
      "file": "Qwen3-8B-Q4_K_M.gguf", "quant": "Q4_K_M", "size_bytes": 5027783488,
      "fit": "gpu", "exact": true, "tok_s_x10": [650, 810],
      "recommended": false, "on_disk": true,
      "disk_need_bytes": 0, "disk_free_bytes": 128849018880, "fits_disk": true,
      "score": 66,
      "score_parts": {"fit": 100, "speed": 100, "context": 86, "capability": 41},
      "score_inputs": {"params": 8190735360, "bits_x100": 489, "...": "..."}
    }
  ],
  "skipped": []
}
```

A quant that does not fit has `"fit": "no"`, a `"reason"`, and `null` for the three score fields.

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

## Ollama models

`pull` also downloads from the Ollama registry. The Ollama daemon does not have to run.

| You want | Run |
|---|---|
| See the tags of a model and pick one | `lm pull ollama://llama3.2` |
| Only the list | `lm pull ollama://llama3.2 --list` |
| One tag, no question | `lm pull ollama://llama3.2:3b` or `lm pull ollama://llama3.2 --quant 3b` |
| A user's model | `lm pull ollama://user/model:tag` |
| The fit, no download | `lm plan ollama://llama3.2:3b` |

A name with no tag lists the tags. It does not mean `latest`, as it does in Ollama: write
`ollama://llama3.2:latest` for that.

```console
$ lm pull ollama://llama3.2 --list --pretend "rtx 4090"
llama3.2  ·  63 tags, 60 models  ·  RTX 4090 (pretend), 23.5 GiB usable

 #  TAG                                  SIZE  FIT        TOK/S
41  3b-text-q4_K_M                    1.9 GiB  ✓ gpu     ~48-56
42  3b, latest, 3b-instruct-q4_K_M    1.9 GiB  ✓ gpu     ~48-56
60  3b-instruct-fp16                  6.0 GiB  ✓ ~gpu    ~39-45  ← recommended
```

(Captured 2026-12-22, cut to three rows.)

- **Tags on the same model file are one row.** `3b` and `3b-instruct-q4_K_M` above are one
  download.
- **`~`** marks an estimate, as above. `pull` reads one header per group of tags that differ
  only in the quant.
- **`← recommended`** is chosen by score, as above. A `text` or
  `base` tag (it completes text, it does not chat) and a model that only Ollama runs are
  never recommended.
- A tag with no GGUF file (a cloud model, or Ollama's own format) is named under the table.
- A model with many tags takes some seconds the first time: about 20 for the 63 tags above.
  The list is then cached for a day.

**Where the files go.** Into Ollama's store: `$OLLAMA_MODELS`, else `~/.ollama/models`. The
layout is Ollama's own: `blobs/sha256-<hex>` per layer, and the manifest, which is written
last. So `lm scan`, `lm plan llama3.2:3b` and `ollama run llama3.2:3b` all find the model. On
Linux, an Ollama that runs as a system service keeps its store elsewhere (usually
`/usr/share/ollama/.ollama/models`). Set `OLLAMA_MODELS` to that directory and make sure that
you can write to it.

**Resume and checks** work as above. Each layer is checked against the sha256 in its digest.
A layer that is already in the store is not downloaded again.

**Models that stock `llama-server` cannot load.** Ollama runs some models that llama.cpp
does not. `pull` says so before the download and asks if you want to go on. With `--yes` it
goes on; with `--json`, or with no answer, it stops. A model that has no GGUF file at all is
refused: get it with `ollama pull`.

**Notes.** `pull` and `plan` print what Ollama does and `llama-server` does not: its own
prompt template and its default parameters.

`--json` has the same shape as above, with `"source": "ollama"`. A list row also has `tags`.
A pull result also has `llama_server_loads` and `notes`, and its `files` have `digest` and
`media_type`.

The registry is not a documented public API ([ADR 0023](decisions/0023-ollama-registry.md)).
The tag list is read from the tags page on ollama.com. If that page changes, `--list` fails
with a clear error, and a pull of a named tag still works.

## Exit codes

`0`: the list was printed, or the pull finished. `3`: anything else (no such repo or quant,
no token for a gated repo, a wrong hash, a download that stopped, no answer to the
question, or a "no").

## Limits

- `pull` downloads GGUF quants. For vLLM and exl3 the quant is a whole repo or branch: use
  `hf download org/repo`, then `lm plan org/repo --runtime vllm`.
- Two `pull` commands for the same file at the same time are not guarded against each
  other.

The decisions behind this are in [ADR 0022](decisions/0022-pull-hugging-face.md).
