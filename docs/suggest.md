# Finding models: `loadmaster suggest`

`suggest` answers "what can I run here?" from the Hugging Face Hub, live:

```console
$ lm suggest --pretend "rtx 4090" --ctx 32768
Models for RTX 4090 (pretend), 23.5 GiB usable  ·  llama.cpp  ·  ctx 32768  ·  trending GGUF on Hugging Face
disk: 251.4 GiB free in ~/.cache/huggingface/hub

MODEL                                           SCORE              PARAMS  QUANT          SIZE  FIT     CTX     TOK/S  FIT/SPEED/CTX/CAP
unsloth/Qwen4-35B-A3B-GGUF                         73  35.9B, 3.9B active  UD-Q4_K_S  31.8 GiB  ~gpu  32768   ~92-169       85/100/80/59
unsloth/gemma-4-26B-A4B-it-GGUF                    72  25.2B, 3.8B active  UD-Q5_K_S  17.6 GiB  ~gpu  32768  ~100-161       93/100/80/55
openbmb/MiniCPM5-15B-A2.5B-GGUF                    70  15.0B, 2.8B active  Q8_0       14.9 GiB  ~gpu  32768  ~118-200      100/100/80/49
bartowski/TheDrummer_Amuse-Glummer-30B-v1-GGUF     69               27.9B  Q4_K_M     16.1 GiB  gpu   32768    ~43-53        92/82/80/56
unsloth/Qwen3.8-27B-GGUF                           68               27.3B  UD-Q5_K_S  17.5 GiB  ~gpu  32768    ~35-44        90/78/80/56
google/gemma-4-12B-it-qat-q4_0-gguf                68               11.9B  q4_0        6.5 GiB  gpu   32768   ~74-103      100/100/80/46

searched 120 repos · 1 too large · 2 duplicates · 94 by other publishers (--any-publisher) · 1 unreadable · 7 gated (set HF_TOKEN)
exact plan: loadmaster plan hf://unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf
```

(Captured 2026-12-24, with `--limit 6`; the Hub's list changes daily.)

## Common uses

| You want | Run |
|---|---|
| The best models for this machine | `lm suggest` |
| A family or size | `lm suggest qwen`, `lm suggest 3b`, `lm suggest "gemma 12b"` |
| Fast models, or the strongest | `lm suggest --for speed`, `lm suggest --for capability` |
| Something lighter or stronger than a model you run | `lm suggest --instead-of llama3.2:1b` |
| Why a model has its score | `lm suggest --explain` |
| Vision, speech-input or embedding models | `lm suggest --kind vision`, `--kind audio`, `--kind embed` |
| Every type in one list | `lm suggest --kind all` (adds a KIND column) |
| Only one class of size | `lm suggest --size 4b`, `--size 4-12b`, `--size 12-30b`, `--size 30b+` |
| Only what is all on the GPU, or what needs offload | `lm suggest --fit gpu`, `--fit offload` |
| Only mixture-of-experts models | `lm suggest --moe` |
| Only models of 20 tok/s or more | `lm suggest --min-tok-s 20` |
| Each quant of each model | `lm suggest --quants` (`--limit` counts models, not rows) |
| vLLM instead of llama.cpp | `lm suggest --runtime vllm` |
| Only what fits on the disk | `lm suggest --fits-disk` |
| A GPU you don't have | `lm suggest --pretend "2x rtx 3090"` |
| The classics rather than this week's | `lm suggest --sort downloads` |
| More rows, or what doesn't fit | `--limit 20`, `--all` |
| Fine-tunes by anyone | `--any-publisher` |
| No network | `--offline` (reuses the last results) |
| Scripts | `--json` |

## The score

`SCORE` is one number from 0 to 100 that you can check. It is the weighted mean of four parts,
which the last column shows in this order:

| Part | 0 | 100 | From |
|---|---|---|---|
| FIT | does not fit | all on the GPU, with 15% of the memory free | the plan |
| SPEED | 5 tok/s | 80 tok/s | the speed estimate at 4k context |
| CTX | 2,048 tokens | 65,536 tokens | the context of the plan |
| CAP (capability) | 0.25B parameters | 1,024B parameters | the parameter count and the precision of the quant |

Speed, context and capability count in doublings: from 10 to 20 tok/s is worth as much as from 20
to 40. With CPU offload, FIT is at most 50.

**CAP is an estimate.** It knows how large a model is and how much its quant loses. It does not
know how good the answers are, and two models of one size get the same marks. Test a model
before you depend on it.

`--for` chooses the weights:

| | FIT | SPEED | CTX | CAP |
|---|---|---|---|---|
| `balanced` (default) | 15 | 20 | 10 | 55 |
| `speed` | 15 | 60 | 5 | 20 |
| `capability` | 10 | 5 | 5 | 80 |

`--explain` prints every input. For `Qwen3.8-27B` above:

- FIT 90, SPEED 78, CTX 80 and CAP 56 give 15% x 90 + 20% x 78 + 10% x 80 + 55% x 56 = 67.9.
- The score is 68.

A model with no speed estimate (vLLM, embedding models, a GPU with unknown bandwidth) shows `-`
for SPEED, and the other parts share that weight. A model that does not fit has no score. In
`--json`, each row has `score`, `score_parts` and `score_inputs`; all three are `null` when it
does not fit.

The formula and the source of each constant are in [ADR 0035](decisions/0035-score.md).

## A lighter or stronger model

`--instead-of <model>` compares the candidates with one model. The model is a name from
`lm scan`, a `.gguf` file, or an `hf://` reference. For an `hf://org/repo` with no file,
loadmaster uses the recommended quant.

```console
$ lm suggest --instead-of hf://unsloth/Qwen3.8-27B-GGUF --pretend "rtx 4090"
Instead of hf://unsloth/Qwen3.8-27B-GGUF  ·  RTX 4090 (pretend), 23.5 GiB usable  ·  ctx 32768
Qwen3.8-27B UD-Q5_K_S: 27.3B parameters, 22.3 GiB of memory, ~35-44 tok/s, capability 56

Lighter or faster: less memory or more tok/s, at most one class (8 points) less capable
MODEL                                        PARAMS  QUANT         MEMORY   DIFF     TOK/S  DIFF  CAP  DIFF  FIT
unsloth/gemma-4-26B-A4B-it-GGUF  25.2B, 3.8B active  UD-Q5_K_S   21.8 GiB   -0.5  ~100-161   +91   55    -1  ~gpu
openbmb/MiniCPM5-15B-A2.5B-GGUF  15.0B, 2.8B active  Q8_0        16.7 GiB   -5.6  ~118-200  +119   49    -7  ~gpu

Stronger: more capable in the same memory
no stronger model among these repos; a search term or --candidates 100 looks further
```

(The output is shortened.) Each DIFF column is the candidate minus the given model.

- **Lighter or faster**: the model needs at least 5% less memory, or its estimated speed is at
  least 10% higher. Its capability is at most 8 points lower, about one size class. A model that
  is only faster can need more memory: look at the MEMORY difference.
- **Stronger**: the capability is at least 3 points higher, and the memory is at most 5% more.
- All models are planned at the same context: `--ctx`, or the context that the given model gets,
  up to 32,768 tokens.
- Other quants of the given model are not in the list. `lm plan` compares those.

Capability is an estimate from the parameter count and the quant. It is not a test of answers.
Before you change models, pull the new one, run `lm test` on it, and run `lm compare` on the two.
`--json` has the given model as `instead_of`, the groups as `lighter` and `stronger`, and a
`difference` for each row.

## How it works

1. **Search.** The Hub's model listing (GGUF repos for llama.cpp, safetensors for vLLM), sorted
   by trending (default), downloads or newest. It gives up to 300 repos in one request. When
   the first page has too few candidates, `suggest` reads more pages. `--kind all` reads one
   listing for each type at the same time, so that no type hides another.
2. **Pick candidates.** By default only known publishers: quantizers (ggml-org, unsloth,
   bartowski, lmstudio-community) and model makers (Qwen, google, meta-llama, mistralai,
   nvidia, ...; the list is `MAKERS` in `crates/loadmaster/src/cmd/suggest/candidates.rs`, a
   one-line PR to extend). Trending GGUF is otherwise dominated by community fine-tunes. One
   repo per base model; gated repos only with `HF_TOKEN`. The first 40 (`--candidates`, up to
   500) are kept.
3. **Rule out by size.** Each repo's file list (one small request) gives every quant's size;
   if the smallest is bigger than the GPUs plus free RAM (on a Mac: the RAM free now), the
   repo is skipped without downloading anything else.
4. **Plan exactly.** The rest are planned from their headers, every quant of a GGUF repo
   like `lm plan hf://org/repo`, and one quant kept: the largest whose score is within 2
   points of the best score of that repo. The estimates cannot tell quants that close apart,
   so the more precise one wins. Quants that run entirely on the GPU and reach 5 tok/s at 4k
   context (the fast end of the speed band) go first, then all that run entirely on the GPU,
   then those that need offload. `~gpu` means that quant's size was scaled from another
   quant's header.

   The speed floor keeps a quant that fits but crawls from winning: Llama 3.3 70B on
   `192GB-unified@256` fits even at f16, but at under 2 tok/s, so Q4_K_L (about 5 tok/s)
   is kept instead. It is judged at 4k context because a long KV cache slows every quant
   alike, while the weights decide which one crawls. With no bandwidth known (a raw size
   without `@`, or a GPU missing from the catalog) there is no speed, and the largest that
   fits is kept as before. `lm plan hf://org/repo` says when the floor skipped larger quants.
5. **Filter and rank.** `--size`, `--fit`, `--moe`, `--min-tok-s` and `--fits-disk` hide
   models after the plan. They do not read more repos: use `--candidates` for that. The line
   below the table says how many models they hide. Then the best score comes first.

**Size** is the number of parameters. For a mixture of experts it is all of them, not the active
ones. The classes use whole billions, so a 4B model with 4.6 billion parameters is in `4b`.
**Speed** is the middle of the estimate, or the measured speed when there is one. A model
with no known speed is hidden by `--min-tok-s`.

## Cost

- **Network:** a GGUF header is often 5-15 MB, and nearly all of it is the vocabulary, which a
  plan does not need. So `suggest` reads the parts before and after the vocabulary, often less than
  1 MB. When it does not know the layout of a header, it reads the whole header. The first list of
  Find reads 80 repos: that was 58 MB, and 23 to 52 seconds on a connection of about 2.5 MB/s
  (2026-12-25). vLLM runs read every shard's header and take longer.
- **Cache:** searches are cached for an hour, file lists for a day, headers for good
  (`~/.loadmaster/hf`; delete it to reclaim the space), so repeat runs take seconds.
- **Rate limits:** anonymous users get 500 Hub API requests per 5 minutes; a run uses about
  50, and the first list of Find about 90. On HTTP 429 `suggest` stops and says so; `HF_TOKEN` raises the limit.

## Free disk space

A line under the title shows the free space of the disk that holds the Hugging Face cache. For
each repo, `suggest` picks the best quant that fits on that disk. A model with no such quant is
marked `✗ disk: needs 8.4 GiB, 3.0 GiB free` and comes after the others. `--fits-disk` hides
these models. `--json` has `disk_need_bytes`, `disk_free_bytes` and `fits_disk` for each row.

## Mixture-of-experts models

These models use only a few of their experts for each token, so they are faster than their size
says. The PARAMS column shows both numbers, total and active:

```console
MODEL                    SCORE              PARAMS  QUANT       SIZE  FIT              CTX     TOK/S  FIT/SPEED/CTX/CAP
openai/gpt-oss-20b-GGUF     58  20.9B, 4.2B active  Q4_K_M  11.3 GiB  experts on CPU  8192   ~77-111       35/100/40/52
openai/gpt-oss-20b-GGUF     54  20.9B, 4.2B active  Q2_K     5.6 GiB  ~gpu            8192  ~120-189      100/100/40/27
```

- The active parameters come from the header (`expert_used_count` of `expert_count`), not from
  the name. `--json` has them as `params_active`.
- The speed part of the score comes from the active parameters, and the capability part from all
  of them.
- **experts on CPU** means that every layer runs on the GPU and expert weights stay in RAM
  (llama.cpp `--n-cpu-moe`). This costs less speed than moving whole layers. When the GPU holds
  only a poor quant of the model, the better quant with its experts on the CPU has its own row.
  `--json` has the number of layers as `n_cpu_moe`.

## Limits

- **PARAMS with `--runtime vllm` is the Hub's count.** For packed formats (NVFP4, some AWQ) it
  counts packed values, so a 35B model can show as 18B. The score, and PARAMS for GGUF, count the
  parameters in the header.
- **Types with no plan.** loadmaster plans text, vision, speech-input and embedding models. Models
  that make speech, music, images, video or 3D are not in the list, because loadmaster has no
  plan for them. The search skips these types of the Hub before it reads a header.
- **Rerankers** have no type of their own. They show under `--kind embed`.
- **Unreadable repos** are counted, not shown: image generation and speech-to-text models
  in GGUF (Whisper, Parakeet), and files using ggml types loadmaster does not know yet (some
  new NVIDIA formats).
- **`--kind audio`** searches the Hub's `audio-text-to-text`, `any-to-any` and
  `automatic-speech-recognition` lists, and keeps models whose projector has an audio
  encoder. Models with vision and audio (Gemma 4, Qwen2.5-Omni) match `--kind vision` too.
  llama.cpp only.
- **Small machines:** trending candidates are often too large; when few fit, `suggest` says
  so. A search term (`lm suggest 1b`) or `--candidates 200` looks further.
- exl3 is not searched yet.

Design: [ADR 0014](decisions/0014-suggest-live-search.md), and
[ADR 0035](decisions/0035-score.md) for the score.
