# models.lock reference

`models.lock` is TOML, written by `loadmaster init`, `add`, `plan --update`, `import` and
`up --verify`, and meant to be committed. Unknown keys are errors. Files loadmaster writes
round-trip byte for byte; hand edits are fine and are re-validated on every load.

Plan-derived fields are **frozen**: `ctx`, `footprint_gb` and `flags` change only with
`loadmaster plan --update <name>`, which prints a diff.

```toml
version = 1                              # schema version; newer files are refused

[host]                                   # where the entries were planned (informational)
gpu = "NVIDIA GeForce RTX 4090"          # a different GPU at `up` is a warning
vram_gb = 24.0
headroom_gb = 0.78                       # shared reserve, counted once across models

[proxy]
listen = "127.0.0.1:8080"                # one OpenAI-compatible port for every model
idle_unload_s = 600                      # unload after this long without requests; 0 = never
load_timeout_s = 300                     # a request waits this long for a load, then 503
queue_timeout_s = 600                    # optional: the longest a request waits in the queue (default: load_timeout_s)
context_fit = "route"                    # optional: a prompt over the context goes to a larger entry of the same model ("route", default), is refused ("reject"), or is not checked ("off")

[[model]]
name = "qwen3-coder"                     # what clients send as `model`
source = "hf://unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf"
sha256 = "..."                           # optional; from the store when it names files by hash
runtime = "llama.cpp"                    # llama.cpp | vllm | exl3
runtime_bin = "llama-server"             # on PATH, or absolute
ctx = 65536                              # frozen; with `parallel`, the context of each slot
parallel = 2                             # optional, llama.cpp: slots; `up` starts with -c ctx x parallel -np parallel
footprint_gb = 21.4                      # frozen; GPU GiB including headroom
flags = ["-ngl", "49", "--n-cpu-moe", "12", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--jinja"]  # without `parallel`: also "-np", "1"
mmproj = "..."                           # optional vision projector (llama.cpp --mmproj)
env = ["CUDA_VISIBLE_DEVICES=0"]         # optional KEY=VALUE for the runtime process
keep_warm = true                         # preloaded, never idle-unloaded, evicted last
aliases = ["gpt-4o", "coder"]            # other names routed to this model
idle_unload_s = 0                        # optional per-model override of proxy.idle_unload_s

[model.verify]                           # written by `loadmaster up --verify`
probe_version = "0.3.0"
verdict = "partial"                      # pass | partial | fail
failures = ["parallel_serialised"]
runtime_version = "llama.cpp b6700"      # `status` marks the verdict stale if this changes
checked_at = "2026-12-01T10:00:00Z"

[[group]]                                # optional: models that stay in memory together (docs/co-residency.md)
name = "desk"
models = ["qwen3-coder", "embed"]        # names of [[model]] entries, two or more
```

## Sources

| Form | Meaning |
|---|---|
| `hf://org/repo/file.gguf` | a GGUF in the Hugging Face cache |
| `hf://org/repo` | a safetensors model directory in the HF cache (vLLM, exl3) |

A lockfile entry needs the weights on disk: `loadmaster plan hf://...` plans from Hub headers
without downloading, but `add` and `init` only take models already in the cache
(`huggingface-cli download org/repo` first).
| `ollama://name:tag` | a model in the Ollama store |
| `/path/to/model.gguf` or a directory | a file or directory on disk |

## What `up` runs

`flags` never contain the model, context, host or port; `up` adds them:

- llama.cpp: `runtime_bin -m <model> [--mmproj <mmproj>] -c <ctx> <flags> --host 127.0.0.1 --port <port>`
- vLLM: `runtime_bin serve <model> --max-model-len <ctx> --served-model-name <name> <flags> --host 127.0.0.1 --port <port>`
- exl3: `runtime_bin <flags> --model-dir <dir> --model-name <name> --max-seq-len <ctx> --host 127.0.0.1 --port <port>`
  (set `runtime_bin` to your tabbyAPI start command)

Each model may use `footprint_gb - headroom_gb`; the sum of resident models stays within the
GPU's usable memory minus one `headroom_gb` (on Apple Silicon, also within free RAM). When a
request needs a model that does not fit, the least recently used idle model is unloaded
first, `keep_warm` models last, and models serving a request never.

## Outdated

Community GGUF repos often upload a quant again, for example to fix its chat template. The
file name stays the same, so nothing on your machine shows the change. `loadmaster outdated`
compares each model in `models.lock` with its source:

```console
$ lm outdated
MODEL        STATUS            SOURCE
qwen3-coder  unchanged         hf://unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf
gemma        template changed  hf://unsloth/gemma-3-12b-it-GGUF/gemma-3-12b-it-Q4_K_M.gguf
    file: sha256 2b969ef8b53d… is now 0a71d9545c24… (commit c0ffee00)
    chat template:
      - {{ m.content }}<|im_end|>
      + {{ m.content | trim }}<|im_end|>
mine         not checkable     /models/mine.gguf
    no remote source: a file path has no upstream to compare with

1 of 3 model(s) changed upstream. To take a new file: `loadmaster pull <source>`, then `loadmaster plan --update <name>`
```

(The layout is real; the names and hashes are an example.)

| Status | Meaning |
|---|---|
| `unchanged` | The file upstream has the sha256 that is locked |
| `file changed` | The bytes changed. The chat template is the same, or could not be compared (the reason is printed) |
| `template changed` | The bytes changed and the chat template with them. A short diff follows |
| `gone upstream` | The file, the tag or the repo is no longer there |
| `not checkable` | Nothing to compare: a file path, or no hash on one side |
| `check failed` | The check did not run (network, a gated repo with no token) |

How it compares:

- **The locked hash** is the entry's `sha256`. When the entry has none, it is the hash of
  the file on disk, taken from the name of its blob in the Hugging Face cache or the Ollama
  store.
- **The upstream hash** comes from the Hub's file list at the commit the branch points to
  now, or from the Ollama registry's manifest. No model file is downloaded.
- **The chat template** is read only when the file changed: from the header of the new
  file (a range request of a few MB), and compared with the header of the file on disk.
- A split GGUF is compared part by part. A safetensors repo (`hf://org/repo`) is compared
  shard by shard.
- For `ollama://` models the file and the GGUF's chat template are compared, not Ollama's
  own template layer.

`loadmaster outdated qwen3-coder gemma` checks only those models. `--lock` names another
lockfile. `--json` prints the report: per model `name`, `source`, `status`, `reason`,
`locked_sha256`, `upstream_sha256`, `revision` and `template_diff`.

**Exit codes, for CI:** `0` nothing changed, `1` something changed, `3` a model could not be
checked or the lockfile could not be read.

`outdated` changes nothing. To take a new file, run `loadmaster pull <source>`
([pull.md](pull.md)), then `loadmaster plan --update <name>`, then `loadmaster up --verify`
to probe the new template. The decisions are in
[ADR 0025](decisions/0025-outdated.md).
