<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/loadmaster-wordmark-dark.png">
    <img src="docs/assets/loadmaster-wordmark.png" alt="loadmaster" width="276">
  </picture>
</h1>

[![CI](https://github.com/bercaakbayir/loadmaster/actions/workflows/ci.yml/badge.svg)](https://github.com/bercaakbayir/loadmaster/actions/workflows/ci.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](#license)

**Will this model fit on this machine at this context length, what is the exact command to run
it, and does it actually emit tool calls?** loadmaster answers all three for local LLMs, from the
real model file, with every number shown.

```console
$ loadmaster plan hf://unsloth/Qwen3-30B-A3B-GGUF/Qwen3-30B-A3B-Q4_K_M.gguf --pretend "rtx 3060" --ctx 32768
Qwen3-30B-A3B  ·  Q4_K_M  ·  48 layers · MoE  ·  ctx 32768

✓ Fits on RTX 3060 12GB (pretend) with CPU offload
  memory     11.5 of 11.5 GiB
  CPU RAM    8.5 of 24.0 GiB available
  layers     all 48 on GPU, experts of the first 24 on CPU
  KV cache   q8_0
  speed      ~36-60 tok/s at 32k context (estimate)

Run:
  llama-server --hf-repo unsloth/Qwen3-30B-A3B-GGUF --hf-file Qwen3-30B-A3B-Q4_K_M.gguf \
    -c 32768 -ngl 49 --n-cpu-moe 24 -fa on -ctk q8_0 -ctv q8_0 -np 1 --jinja

Other options:
  ctx 40960   11.3 GiB  experts of 26 layers on CPU, q8_0 KV  ~33-55 tok/s
  Q5_K_M     ~11.4 GiB  experts of 28 layers on CPU, q8_0 KV  ~30-52 tok/s
  Q3_K_M     ~11.3 GiB  experts of 18 layers on CPU, q8_0 KV  ~45-73 tok/s
  ~ = size estimated; plan that file to confirm
```

`--explain` prints every term of the budget (weights, KV cache, compute buffer, vision
projector, headroom) with its inputs, and every configuration that was tried. When the GPU's
memory bandwidth is known, plans also estimate generation speed, as a band fitted to
published llama.cpp benchmarks (ADR 0009). On a terminal the output is coloured and the
command wrapped; piped, it is plain with the command on one line, and `--command` prints only
that line. `--json` is the stable format for scripts.

### Try it without the GPU or the download

`hf://` models are planned from their headers (a few MB), never the weights, and `--pretend`
stands in for hardware you don't have:

```console
$ loadmaster plan hf://unsloth/Qwen3-30B-A3B-GGUF --pretend "rtx 4090" --ctx 32768
Qwen3-30B-A3B  ·  26 quants  ·  RTX 4090 (pretend), 23.5 GiB usable

QUANT            SIZE  FIT                   CTX  KV       TOK/S
Q3_K_M       13.7 GiB  ~gpu                32768  f16    ~98-151
Q4_K_M       17.3 GiB  gpu                 32768  f16    ~94-142
Q5_K_M       20.2 GiB  ~gpu                32768  q8_0  ~106-171
UD-Q5_K_XL   20.2 GiB  ~gpu                32768  q8_0  ~106-171  ← best fit
Q6_K         23.4 GiB  ~offload            32768  q8_0   ~73-127
Q8_0         30.3 GiB  ~offload            32768  q8_0    ~40-76
...
BF16         56.9 GiB  ✗ ~30.5 GiB short       -  -            -

~ = planned from the Q4_K_M header, scaled to that file's size
exact plan for the best fit: loadmaster plan hf://unsloth/Qwen3-30B-A3B-GGUF/Qwen3-30B-A3B-UD-Q5_K_XL.gguf
```

Name a file (`hf://org/repo/file.gguf`) for the exact plan; the command then uses
`--hf-repo/--hf-file`, so llama-server downloads that same file. Safetensors repos work with
`--runtime vllm`. `--pretend` takes a card (`rtx 3090`, `a6000`, `rx 7900 xtx`), a Mac or an
AMD APU with its RAM (`m5 pro 48gb`, `ryzen ai max 128gb`) or a size (`24GB`, `48GB-unified`); `loadmaster gpu --pretend list` shows the
catalog; `--pretend "2x rtx 3090"` plans a split across two cards. Gated repos need
`HF_TOKEN`; headers are cached under `~/.loadmaster/hf`.

## Examples

The outputs below are real runs on `--pretend` hardware with `hf://` headers, trimmed. You
can paste any of them without a GPU or a download. The `probe` and `report` outputs come from
loadmaster's fake runtime, so their numbers are illustrative.

**Not sure what to run?** `suggest` searches the Hugging Face Hub for models that run here,
best score first ([docs/suggest.md](docs/suggest.md)):

```console
$ lm suggest --pretend "rtx 4090" --ctx 32768
Models for RTX 4090 (pretend), 23.5 GiB usable  ·  llama.cpp  ·  ctx 32768  ·  trending GGUF on Hugging Face
disk: 251.4 GiB free in ~/.cache/huggingface/hub

MODEL                                           SCORE              PARAMS  QUANT          SIZE  FIT     CTX     TOK/S  FIT/SPEED/CTX/CAP
unsloth/Qwen4-35B-A3B-GGUF                         73  35.9B, 3.9B active  UD-Q4_K_S  31.8 GiB  ~gpu  32768   ~92-169       85/100/80/59
unsloth/gemma-4-26B-A4B-it-GGUF                    72  25.2B, 3.8B active  UD-Q5_K_S  17.6 GiB  ~gpu  32768  ~100-161       93/100/80/55
openbmb/MiniCPM5-15B-A2.5B-GGUF                    70  15.0B, 2.8B active  Q8_0       14.9 GiB  ~gpu  32768  ~118-200      100/100/80/49
...
exact plan: loadmaster plan hf://unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf
```

Image generation (FLUX, SD3, Wan), speech-to-text and encoder-decoder models are not planned,
and loadmaster says so instead of guessing ([docs/known-issues.md](docs/known-issues.md)):

```console
$ lm plan hf://city96/FLUX.2-dev-gguf --pretend "rtx 4090"
error: hf://city96/FLUX.2-dev-gguf/flux2-dev-Q4_K_M.gguf: image generation model (flux): not supported, see docs/known-issues.md
```

`lm suggest qwen`, `--kind vision|audio|embed|all`, `--size 4-12b`, `--moe`, `--runtime vllm` and `--sort downloads` narrow it.

**Find what you already have.** `scan` reads the HF cache, Ollama and LM Studio:

```console
$ lm scan
NAME                    SOURCE    KIND         SIZE  QUANT       8k       32k      128k
llama3.2:1b             ollama    chat      1.2 GiB  Q8_0        gpu      gpu      gpu*
BAAI/bge-small-en-v1.5  hf        embed     0.1 GiB  F32         -        -        -

on Apple M2: gpu = fits on GPU · offload = needs CPU
* = only with q4_0 KV or under the 15% free-RAM margin; `loadmaster plan <name> --ctx <n>` says which
! 1 directory skipped (--wide lists it)
```

**Speed.** When the GPU's bandwidth is known, plans and alternatives show tokens per second
([docs/speed.md](docs/speed.md)):

```console
$ lm plan hf://bartowski/Llama-3.2-1B-Instruct-GGUF/Llama-3.2-1B-Instruct-Q4_K_M.gguf --pretend "rtx 4090" --ctx 32768
Llama 3.2 1B Instruct  ·  Q4_K_M  ·  16 layers  ·  ctx 32768

✓ Fits on RTX 4090 (pretend)
  memory     2.7 of 23.5 GiB
  layers     all 16 on GPU
  KV cache   f16
  speed      ~269-400 tok/s at 32k context (estimate)
```

**Several GPUs.** Layers are split across the cards; vLLM plans pick a tensor-parallel size
([docs/multi-gpu.md](docs/multi-gpu.md)):

```console
$ lm plan hf://bartowski/Llama-3.3-70B-Instruct-GGUF/Llama-3.3-70B-Instruct-Q4_K_M.gguf --pretend "2x rtx 3090" --ctx 32768
Llama 3.3 70B Instruct  ·  Q4_K_M  ·  80 layers  ·  ctx 32768

✓ Fits on 2× RTX 3090 (pretend)
  memory     46.5 of 47.0 GiB   GPU0 23.4/23.5 · GPU1 23.1/23.5
  layers     all 80 on GPU
  KV cache   q8_0
  speed      ~16-19 tok/s at 32k context (estimate)

! split across GPUs: not validated yet

Run:
  llama-server --hf-repo bartowski/Llama-3.3-70B-Instruct-GGUF \
    --hf-file Llama-3.3-70B-Instruct-Q4_K_M.gguf -c 32768 -ngl 81 --device CUDA0,CUDA1 \
    --split-mode layer --tensor-split 41,40 -fa on -ctk q8_0 -ctv q8_0 -np 1 --jinja
```

**Vision models.** The projector (`mmproj`) is found next to the model and counted, image
tokens and encoder included ([docs/multimodal.md](docs/multimodal.md)):

```console
$ lm plan hf://ggml-org/gemma-3-4b-it-GGUF/gemma-3-4b-it-Q4_K_M.gguf --pretend "rtx 3060" --ctx 16384
Gemma 3 4b It  ·  Q4_K_M  ·  34 layers  ·  ctx 16384

✓ Fits on RTX 3060 12GB (pretend)
  memory     4.8 of 11.5 GiB
  layers     all 34 on GPU
  KV cache   f16
  projector  1.1 GiB on GPU, one image
  speed      ~81-105 tok/s at 16k context (estimate)

Run:
  llama-server --hf-repo ggml-org/gemma-3-4b-it-GGUF --hf-file gemma-3-4b-it-Q4_K_M.gguf \
    --mmproj-url https://huggingface.co/ggml-org/gemma-3-4b-it-GGUF/resolve/main/mmproj-model-f16.gguf \
    -c 16384 -ngl 35 -fa on -np 1 --jinja
```

**Embedding models** get the embedding flags, and BERT-style encoders no KV cache:

```console
$ lm plan hf://CompendiumLabs/bge-small-en-v1.5-gguf/bge-small-en-v1.5-q8_0.gguf --pretend "rtx 3060"
bge-small-en-v1.5  ·  Q8_0  ·  12 layers  ·  ctx 512

✓ Fits on RTX 3060 12GB (pretend)
  memory     0.8 of 11.5 GiB
  layers     all 12 on GPU
  embeddings cls pooling

Run:
  llama-server --hf-repo CompendiumLabs/bge-small-en-v1.5-gguf \
    --hf-file bge-small-en-v1.5-q8_0.gguf -c 512 -ngl 13 -fa on -np 1 --embeddings \
    --pooling cls -ub 512 -b 512
```

**Serve several models on one port**, unloading idle ones when a request needs room:

```console
$ lm init llama3.2:1b qwen3:8b       # plan each model, write models.lock
$ lm up --verify                     # serve on 127.0.0.1:8080, probe each model as it starts
$ lm status                          # what is loaded, its footprint, its probe verdict
```

`lm up` says what it is doing: one line per event, and on a terminal a live line at the bottom
(`--quiet` keeps only the address, warnings and errors):

```console
$ lm up
loadmaster: serving 2 models on http://127.0.0.1:8080

  qwen2.5:0.5b  ctx 4096    0.5 GiB planned
  llama3.2:1b   ctx 4096    1.4 GiB planned

  memory  11.3 GiB budget on Apple M5 Pro
  logs    ~/.loadmaster/logs
  now     no model is loaded yet; a model loads on its first request
  more    lm status · lm history
  stop    Ctrl-C, or lm down; running responses get 5 s to finish

Try it:
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"qwen2.5:0.5b","messages":[{"role":"user","content":"Hello"}]}'

17:54:30  qwen2.5:0.5b  loading for a request · 0.5 GiB planned
17:54:30  qwen2.5:0.5b  request waits · the model is loading
17:54:31  qwen2.5:0.5b  ready · loaded in 0.62 s
17:54:31  qwen2.5:0.5b  finished · 60 tokens · 299.0 tok/s · 0.22 s total
17:54:33  memory        qwen2.5:0.5b 0.55 GiB · budget 11.28 GiB, 10.81 GiB left by plan
17:54:36  llama3.2:1b   loading for a request · 1.4 GiB planned
17:54:36  llama3.2:1b   request waits · the model is loading
17:54:37  llama3.2:1b   ready · loaded in 0.82 s
17:54:37  llama3.2:1b   finished · 60 tokens · 172.6 tok/s · 0.36 s total
17:54:39  memory        qwen2.5:0.5b 0.48 GiB · llama3.2:1b 1.45 GiB · budget 11.28 GiB, 9.37 GiB left by plan
ready · qwen2.5:0.5b 0.5 GiB, llama3.2:1b 1.4 GiB · waiting for requests
```

Ctrl-C (or `lm down`) refuses new requests and gives running responses 5 seconds to finish. A
second Ctrl-C stops everything at once. No runtime is left behind
([details](docs/stop.md)).

**Check that tool calls work** on any OpenAI-compatible endpoint (`--embeddings` for an
embedding model):

```console
$ lm probe http://127.0.0.1:8080 --model qwen3-8b
loadmaster probe 0.5.0 · http://127.0.0.1:8080 · model qwen3-8b · llama.cpp b6700-abc1234
  tool.single*             FAIL  call_in_content
  tool.parallel            FAIL  parallel_in_content
  schema.strict*           pass
  ...
verdict: fail (failures: call_in_content, no_call, parallel_in_content); * = core fixture
```

**Tell us how the prediction did.** `report` runs the planned command once, stops after one
short request, and writes what llama.cpp really used next to the prediction:

```console
$ lm report Qwen3-8B-Q4_K_M.gguf --ctx 32768           # on a machine with a GPU
plan: fits on RTX 4090, 10.1 GiB predicted
will run: llama-server -m Qwen3-8B-Q4_K_M.gguf -c 32768 -ngl 37 -fa on -np 1 --jinja -lv 4
(stops after one 128-token request; the log is kept for you)
continue? [y/N] y
✓ Prediction held: fits on RTX 4090
                    predicted      observed
  GPU buffers         9.3 GiB       9.1 GiB
  speed         103-144 tok/s   118.6 tok/s
  load time                 -         0.5 s

wrote loadmaster-report-qwen3-8b-q4-k-m-on-nvidia-geforce-rtx-4090-at-ctx-32768-predicted-fits-observed-fits.toml (no paths, hosts or users; --show prints it)
review and submit it here (loadmaster sends nothing):
  https://github.com/bercaakbayir/loadmaster/issues/new?template=validation.yml&...
```

## The path: find, get, test, serve, watch, clean

New in 0.5.0: one path for the life of a local model. Each step is one command:

| Step | Command | It answers |
|---|---|---|
| Find | `lm suggest` | Which model is the best one for this machine? |
| Get | `lm pull hf://org/repo` | Which quant, and does the disk have room? |
| Test | `lm test MODEL`, `lm compare A B` | Does it load as planned, how fast is it, does it call tools? |
| Serve | `lm up`, `lm connect --project shop` | How does my project reach it? |
| Watch | `lm status`, `lm history --by project` | Who uses which model, and how often? |
| Clean | `lm disk`, `lm rm --unused 30` | What takes the space, and what can go? |

`lm tui` has the same path in four screens: Find, Library, Serve and History
([docs/tui.md](docs/tui.md)). Mark two to four models in its Library and press `C` to compare them in
a table and a chart:

```text
╭ compare · 2 models ────────────────────────── at ctx 40k ╮╭ chart ───────────────────────────────╮
│              A Qwen3 8B        B Gemma 3 12B It          ││                speed                 │
│ parameters   8.2 B             11.8 B                    ││                 ⢀A⠦⣀                 │
│ active       8.2 B             11.8 B                    ││ tool calls   ⡀⡠⠔⠁ ⠁ ⠉⠒⢄⡀     memory  │
│ quant        Q4_K_M            Q4_K_M                    ││          ⡀ ⢀⠔⠊   B⠁    ⠈⠑⠢⣀          │
│ trained ctx  40960             131072                    ││        ⠂ ⡠⠒⠁      ⠓⠢  ⣀    ⠉⠒⢄⡀      │
│ file size    4.9 GiB ✓         7.7 GiB                   ││    ⠄ ⠁⢀⠔⠉         ⠁    ⠉⠁ ⠠⢄⣀ ⠈⠑⠢A   │
│ memory       11.7 GiB ✓        12.8 GiB                  ││  ⡁⠂A⣀⠔⠉           ⠁            ⠒B⡄⢹  │
│  on the GPU  11.3 GiB          12.2 GiB                  ││  ⡀  ⠱⡀⠄           ⠁          ⠠ ⠈⠸ ⢸  │
│ fit          GPU               GPU                       ││  ⡀   ⠘⡄ ⠁ ⠄       ⠁      ⠠ ⠈   ⢀  ⢸  │
│ tok/s        112               ~73-101                   ││  ⡀    ⠘⢄    ⠂ ⡀   ⠁  ⢀ ⠐       ⠞  ⢸  │
│ first token  48 ms             not tested                ││  ⡀     ⠈⢆       ⠂ ⠁⠐          ⢀   ⢸  │
│ load time    3.2 s             not tested                ││  ⡀      ⠈⢆      ⠄ ⡁⠠         ⢀⠇   ⢸  │
│ tool calls   part 5/6          not tested                ││  ⡀       BA⡀⠄ ⠁   ⡀  ⠈ ⠠          ⢸  │
│ structured   pass 3/3          not tested                ││  ⡀      ⡀ ⠱⠈⠉⠒⠒⠤⢄A⡀      ⠐ B⢠⠃    ⢸  │
│ requests 30d -                 -                         ││  ⡀  ⡀ ⠂    ⠁      ⠉⠉⠒⠒⠢⠤⢄⣀⣀⡠⠊⠐ ⢀  ⢸  │
│                                                          ││  ⡀⠄         ⠰⡀    ⡀        ⠉⠉⠑⠒⠢⠤A⣸  │
│ ✓ is the better value · ~ is an estimate                 ││   ⠁ ⠄        ⠑    ⡀    ⢀⠤⠂    ⢀ ⠐    │
│ speed has no mark, because not every model has a         ││       ⠁ ⡀     ⠠⡀  ⡀    ⠁    ⠠        │
│   measured one; the chart axis uses the estimates        ││ capability⠂ ⡀  ⠙  ⡀ ⢀⠔  ⠠ file size  │
│ not tested: B · Esc goes back, and t tests the selected  ││               ⠄  B⡀⠐⠁ ⠈              │
│   model                                                  ││               context                │
│                                                          ││                                      │
│                                                          ││ A ───── Qwen3 8B                     │
│                                                          ││ B ── ── Gemma 3 12B It · not tested: │
│                                                          ││         tool calls                   │
╰──────────────────────────────────────────────────────────╯╰ further out is better ───────────────╯
```

The layouts below are real. The numbers are examples, not measurements.

**Test a model once, for everything.** `test` starts the model, gives each part a verdict and keeps
the result ([docs/test.md](docs/test.md)):

```console
$ lm test Qwen3-8B-Q4_K_M.gguf --ctx 32768        # on a machine with a GPU
load: starting Qwen3 8B at ctx 32768
speed: testing
tools: testing
output: testing
loadmaster test · Qwen3 8B Q4_K_M · RTX 4090 24 GB · llama.cpp b6700 · ctx 32768 · 2026-12-24 16:00 UTC
  load    pass     ready in 2.5 s, 9.1 GiB on the GPU, plan 9.3 GiB (-2%)
  speed   pass     118 tok/s (plan 95-150), prompt 1830 tok/s, first token 35 ms
  tools   pass     7 of 7 checks
  output  partial  2 of 3 checks
                   schema.enum_pattern: enum_ignored
verdict: partial (look at: output)
stored in /home/you/.loadmaster/state.db
```

**Compare models side by side.** `compare` starts no model. It uses what `test`, `bench` and `up`
measured, and says what is not tested ([docs/compare.md](docs/compare.md)):

```console
$ lm compare Qwen3-8B-Q4_K_M.gguf Llama-3.1-8B-Q4_K_M.gguf --ctx 32768
loadmaster compare · RTX 4090 · ctx 32768
                   Qwen3 8B           Meta Llama 3.1 8B Instruct
parameters         8.2 B              8.0 B
active per token   8.2 B              8.0 B
quant              Q4_K_M (5.2 bits)  Q4_K_M (5.2 bits)
trained context    40960              131072
file size          4.9 GiB            4.8 GiB ✓
memory             10.5 GiB           9.9 GiB ✓
  on the GPU       10.1 GiB           9.6 GiB
fit                GPU                GPU
speed              118 tok/s          ~109-150 tok/s (estimate)
first token        35 ms              not tested
load time          2.5 s              not tested
tool calls         partial 6/7        not tested
structured output  pass 3/3           not tested
requests, 30 days  -                  -
✓ = the better value
speed has no mark, because not every model has a measured one; the chart axis uses the estimates
to measure what is not tested:
  lm test Llama-3.1-8B-Q4_K_M.gguf
```

**Connect a project.** `connect` prints what a client needs. The key is no password: it names the
project, so that loadmaster can count its requests. Loadmaster never stores an API key:

```console
$ lm connect --project shop
base URL  http://127.0.0.1:8080/v1

MODEL     KIND  STATE
qwen3-8b  chat  ready

Environment variables

export OPENAI_BASE_URL=http://127.0.0.1:8080/v1
export OPENAI_API_KEY=lm-shop
...
```

**See which project uses which model** ([docs/history.md](docs/history.md)):

```console
$ lm history --by project
loadmaster history · 2026-12-17 10:00 to 2026-12-24 10:00 UTC

PROJECT  MODEL  REQUESTS  PER DAY  ERRORS  TOKENS IN  TOKENS OUT         LAST USED
blog     gemma         2      0.3       0        900         450  2026-12-23 09:12
shop     gemma       210     30.0       1     120000       51000  2026-12-24 09:58
shop     qwen          5      0.7       0       2100        1300  2026-12-23 17:40
```

**See what the models take on the disk, and remove what nobody uses.** `rm` shows each file first and
asks. A file that another model needs stays ([docs/lifecycle.md](docs/lifecycle.md)):

```console
$ lm disk
VOLUME    MODELS       FREE      TOTAL
/       12.3 GiB  251.1 GiB  926.3 GiB
...
$ lm rm gemma3:12b
gemma3:12b
  remove     0.0 MiB  ~/.ollama/models/manifests/registry.ollama.ai/library/gemma3/12b
  remove     0.0 MiB  ~/.ollama/models/blobs/sha256-3116…
  keep       5.4 GiB  ~/.ollama/models/blobs/sha256-aeda…  (used by gemma3:latest)
1 model, 2 files: frees 0.0 MiB
Remove 1 model and free 0.0 MiB? There is no undo. [y/N]:
```

## Managing models day to day

From 0.4.0: get model files, keep several models loaded together, serve them under load,
and measure what they really do. The `pull` and `plan` outputs below are real runs against
the Hub and the Ollama registry with `--pretend` hardware, trimmed. The others come from
loadmaster's fake runtime on a fake RTX 4090, as the tests run it: the layout is real, the
speeds are the fake's, and its processes hold no weights, so their measured memory is small.

**Get a model.** `pull` lists every quant of a repo with its fit on this machine, then
downloads the one you pick into the Hugging Face cache ([docs/pull.md](docs/pull.md)):

```console
$ lm pull hf://unsloth/Qwen3-8B-GGUF --list --pretend "rtx 3060"
Qwen3-8B  ·  25 quants  ·  RTX 3060 12GB (pretend), 11.5 GiB usable

 #  FILE                           SIZE  FIT           TOK/S
...
15  Qwen3-8B-Q4_K_M.gguf        4.7 GiB  ✓ gpu        ~28-32
...
23  Qwen3-8B-Q8_0.gguf          8.1 GiB  ✓ ~gpu       ~29-32
24  Qwen3-8B-UD-Q8_K_XL.gguf   10.1 GiB  ✓ ~gpu       ~27-30  ← recommended
25  Qwen3-8B-BF16.gguf         15.3 GiB  ✓ ~offload  ~7.0-13

~ = planned from the Q4_K_M header, scaled to that file's size
```

Without `--list` it asks which quant to download. `--quant Q4_K_M` or `--yes` (the
recommended one) skip the question. Downloads resume and are checked against the Hub's sha256.

**Ollama models, without the daemon.** The same command reads the Ollama registry and writes
Ollama's own store, so `ollama run` finds the model too:

```console
$ lm pull ollama://qwen3 --list --pretend "rtx 3060"
qwen3  ·  58 tags, 41 models  ·  RTX 3060 12GB (pretend), 11.5 GiB usable

 #  TAG                                                                  SIZE  FIT                             TOK/S
...
13  8b, latest, 8b-q4_K_M                                             4.9 GiB  ✓ gpu                          ~28-32
17  8b-q8_0                                                           8.2 GiB  ✓ ~gpu                         ~28-32
18  14b, 14b-q4_K_M                                                   8.6 GiB  ✓ gpu                          ~29-33  ← recommended
20  8b-fp16                                                          15.3 GiB  ✓ ~offload                    ~6.9-12
...
```

**Keep several models loaded together.** Give `plan` two or more models and it works out one
budget for the set ([docs/co-residency.md](docs/co-residency.md)):

```console
$ lm plan hf://unsloth/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf hf://ggml-org/gemma-3-4b-it-GGUF/gemma-3-4b-it-Q4_K_M.gguf --pretend "rtx 3060" --ctx 16384
qwen3-8b-q4_k_m + gemma-3-4b-it-q4_k_m  ·  ctx 16384

✓ Fit together on RTX 3060 12GB (pretend)
  memory     10.5 of 11.5 GiB

  MODEL                 QUANT        CTX  KV        MEMORY  ON       LAYERS
  qwen3-8b-q4_k_m       Q4_K_M     16384  q8_0    5.70 GiB  GPU0     all 36 on GPU
  gemma-3-4b-it-q4_k_m  Q4_K_M     16384  f16     4.03 GiB  GPU0     all 34 on GPU

! several models together: not validated yet
```

On your own hardware, `--group desk` writes the set to `models.lock`, and `lm up --group desk`
loads all of it and keeps it loaded.

**Serve under load, and see it live.** Requests for a busy model wait in one queue, in
arrival order. `status` shows what each model does now: live tok/s, measured memory next to
the planned footprint, and the queue:

```console
$ lm status
NAME                         STATE         PID   PORT   RESIDENT RESTARTS  VERIFY
qwen3-8b-q4_k_m              ready       62167  54702   6.99 GiB        0  -
gemma-3-12b-it-q4_k_m        ready       62166  54703   8.63 GiB        0  -

GROUP desk is active, 2 of 2 ready: qwen3-8b-q4_k_m, gemma-3-12b-it-q4_k_m

TRAFFIC                      REQUESTS        TOK/S  AVG TOK/S  FIRST TOKEN  TOKENS OUT
qwen3-8b-q4_k_m                     1    37.5 live       41.2        36 ms         320
gemma-3-12b-it-q4_k_m               1    38.0 live       41.2        36 ms         240
total                               2    75.5 live                                 560

RESOURCES                         CPU      GPU
qwen3-8b-q4_k_m                    0%  unknown
gemma-3-12b-it-q4_k_m              0%  unknown
total                              1%  unknown
machine                      15 CPUs, 100% is one of them
gpu 0                        Apple M5 Pro: use unknown

QUEUE                        WAITING   OLDEST IN FLIGHT SLOTS MEAN WAIT MAX WAIT TIMEOUTS
qwen3-8b-q4_k_m                    1    9.00s         1     1     3.64s    8.86s        0
gemma-3-12b-it-q4_k_m              1    9.00s         1     1     2.86s    6.79s        0
```

Before `RESOURCES`, a `MEMORY` section shows how memory is shared out. Here with two small
Ollama models:

```console
MEMORY  24.00 GiB measured · budget 11.28 GiB, 9.37 GiB left by plan
  [#=====:::::::::::::::::::::::::::::::::::::::::::...........................]
  # qwen2.5:0.5b     0.48 GiB    2%   planned 0.47 GiB
  = llama3.2:1b      1.44 GiB    6%   planned 1.44 GiB
  : other           13.68 GiB   57%
  . free             8.40 GiB   35%
```

The sizes are measured. The budget and what is left of it come from the planned footprints,
which decide whether another model still fits. With NVIDIA GPUs there is one bar per GPU, then
one for system memory.

`unknown` is a number the platform does not give for one process; it is never a guess. The
same numbers are in `status --json` and on `/metrics`. `plan --parallel N` gives a model more
slots, and `queue_timeout_s` in `models.lock` sets the longest wait
([docs/lockfile.md](docs/lockfile.md)).

**A prompt that is too long gets an answer that says so.** With several entries of one model,
the request goes to the entry with a context that holds it. With one entry, the client gets
a 400 with the sizes, before the runtime truncates the prompt without a word:

```console
$ curl -s http://127.0.0.1:8080/v1/chat/completions -d @long-prompt.json
{"error":{"code":"context_length_exceeded","message":"the prompt is about 37500 tokens (estimated from 150000 bytes of text at 4 bytes per token), but `qwen3-8b-q4_k_m` is loaded with a context of 16384 tokens. The largest context that fits this machine for this model is 40960 tokens: shorten the prompt, or raise the context with `loadmaster plan qwen3-8b-q4_k_m --update --ctx N`","type":"loadmaster_error"}}
```

**Measure the real speed.** `bench` loads the model at two or more context sizes, sends a
fixed prompt set, and prints the measured numbers next to the `plan` estimate
([docs/bench.md](docs/bench.md)):

```console
$ lm bench unsloth/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf --ctx 4096,16384
loadmaster bench · Qwen3 8B Q4_K_M · RTX 4090 · llama.cpp b6700-abc1234 · prompt set 1 · median of 3
    ctx  prompt  tokens in/out   load  first token  prompt tok/s  gen tok/s  plan estimate
   4096  short          22/128  0.1 s        41 ms          1830       41.2  103-144 tok/s  below
   4096  long          846/128  0.1 s       491 ms          1830       41.2  103-144 tok/s  below
  16384  short          22/128  0.1 s        41 ms          1830       41.2  103-144 tok/s  below
  16384  long          846/128  0.1 s       492 ms          1830       41.2  103-144 tok/s  below
  ctx 4096: plan 6.0 GiB on the GPU, 37 layers, KV f16
  ctx 16384: plan 7.8 GiB on the GPU, 37 layers, KV f16
  the estimate is for generation; below, within or above says where gen tok/s is
stored in /home/you/.loadmaster/state.db
```

**See what each model did and what it cost.** `up` records usage and resources in a local
database; `history` shows them, whether `up` runs or not ([docs/history.md](docs/history.md)):

```console
$ lm history --since 1h
loadmaster history · 2026-12-22 19:45 to 2026-12-22 20:45 UTC

USAGE                  LOADED  LOADS  EVICTED  REQUESTS  PER DAY  TOKENS IN  TOKENS OUT         LAST USED
gemma-3-12b-it-q4_k_m      4m      2        0         8      8.0        104         960  2026-12-22 20:41
qwen3-8b-q4_k_m            4m      2        0         8      8.0        104        1280  2026-12-22 20:44
total                      9m      4        0        16     16.0        208        2240  2026-12-22 20:44

FINGERPRINT                       MEMORY  GPU MEM   PLANNED  OF PLAN      CPU      GPU   LOAD  TOK/S  FIRST TOKEN
gemma-3-12b-it-q4_k_m  0.0 GiB / 0.0 GiB  unknown   8.6 GiB       0%  0% / 0%  unknown  0.3 s   41.2        36 ms
qwen3-8b-q4_k_m        0.0 GiB / 0.0 GiB  unknown   7.0 GiB       0%  0% / 0%  unknown  0.3 s   41.2        37 ms
total                  0.0 GiB / 0.0 GiB  unknown  15.6 GiB       0%  1% / 0%  unknown  0.3 s   41.2        37 ms
memory, CPU and GPU: peak / mean while loaded. OF PLAN: peak GPU memory (else memory) against the planned footprint
```

The database holds names, counts, sizes and times. It holds no prompt text and no model
output.

**Free the disk space of duplicate files.** `gc` finds the same model file in several stores
([docs/lifecycle.md](docs/lifecycle.md)). It changes nothing until you pass `--link` or
`--delete`. Hard links to one file count as one file, on Windows too:

```console
$ lm gc --path ~/models
unsloth/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf  ·  4.9 GiB each  ·  3 copies  ·  9.8 GiB wasted
  keep   hf        /home/you/.cache/huggingface/hub/models--unsloth--Qwen3-8B-GGUF/snapshots/1f2e3d4c5b6a79881f2e3d4c5b6a79881f2e3d4c/Qwen3-8B-Q4_K_M.gguf
  extra  lmstudio  /home/you/.lmstudio/models/unsloth/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf
  extra  loose     /home/you/models/copy-of-qwen.gguf
  sha256 fdb7a5f968123ac221f262fe1cc83cc472d5330ffeb9e7998e0ed5423e741de5

1 duplicate file(s), 9.8 GiB wasted
nothing was changed. `loadmaster gc --link` keeps every store working and stores the bytes once; `--delete` removes the extra copies
```

**Know when a model changed upstream.** A repo can upload a quant again under the same file
name, for example to fix its chat template. `outdated` compares each model in `models.lock`
with its source and exits 1 when one changed ([docs/lockfile.md](docs/lockfile.md#outdated)):

```console
$ lm outdated
MODEL                  STATUS            SOURCE
qwen3-8b-q4_k_m        template changed  hf://unsloth/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf
    file: sha256 fdb7a5f96812… is now 120307ba529e… (commit a6adef13)
    chat template:
      - {% for message in messages %}<|im_start|>{{ message.role }}
      - {{ message.content }}<|im_end|>
      + {%- if tools %}
      +     {{- '<|im_start|>system\n' }}
        … 91 more changed lines
...
2 of 2 model(s) changed upstream. To take a new file: `loadmaster pull <source>`, then `loadmaster plan --update <name>`
```

## Why "loadmaster"?

On a cargo aircraft the loadmaster decides whether the flight can happen at all: they weigh
every pallet against maximum takeoff weight, place the load so the centre of gravity stays in
limits, and sign off the preflight. Running a local LLM is the same job in different units.

- **Weight**: do the tensors, KV cache, compute buffers and vision projector fit in GPU memory
  at the context length you want?
- **Balance**: which layers stay on the GPU, whether MoE experts are offloaded, f16 or q8_0 KV
  cache, and which model gets unloaded when several share one card.
- **Preflight**: does a model that fits also fly: tool calls in `tool_calls` rather than plain
  text, JSON schemas honoured, streams intact?

loadmaster does these in that order, reads the real model file instead of a spec sheet, prints
every number it used, and writes the result to `models.lock` so the same aircraft is loaded the
same way tomorrow.

## Commands

| Command | Does |
|---|---|
| `loadmaster scan [--path DIR] [--wide] [--json]` | Index the HF cache, Ollama, LM Studio and loose dirs (read-only), with fit at 8k/32k/128k |
| `loadmaster tui [--path DIR] [--lock FILE] [--pretend HW]` | The whole path in one screen: find by score, download, test, compare in a chart, serve, history and clean-up ([docs/tui.md](docs/tui.md)) |
| `loadmaster gpu [--json] [--pretend HW\|list]` | GPUs and usable memory (NVML, Apple unified memory), or a pretend one (NVIDIA, AMD, Apple M1–M5) |
| `loadmaster plan <model> [--ctx N] [--parallel N\|auto] [--runtime llama.cpp\|vllm\|exl3] [--explain\|--json\|--command]` | Memory budget, the exact launch command, alternatives |
| `loadmaster plan <model> <model>... [--ctx N] [--offload] [--group NAME]` | Plan models to stay in memory together ([guide](docs/co-residency.md)); `--group` writes them to `models.lock` |
| `loadmaster plan hf://org/repo[/file.gguf] [--offline]` | The same from Hub headers only; a bare GGUF repo compares every quant |
| `loadmaster suggest [QUERY] [--kind all\|chat\|vision\|audio\|embed] [--for speed\|capability] [--runtime vllm]` | Hub models that run on this machine, best score first |
| `loadmaster pull hf://org/repo[/file.gguf] [--list] [--quant Q] [--yes] [--all-repos]` | The quants of a model with their fit on this machine, then a checked, resumable download into the HF cache ([docs/pull.md](docs/pull.md)) |
| `loadmaster pull ollama://name[:tag] [--list]` | The same from the Ollama registry, into Ollama's store; no daemon needed |
| `loadmaster init <names…\|--all>` / `add <model>` | Write `models.lock` with frozen flags and footprints |
| `loadmaster plan <name> --update` | Re-plan one lockfile entry and show the diff |
| `loadmaster up [--verify] [--group NAME] [--quiet]` / `down` / `swap <name>` | Serve every model on one OpenAI-compatible port, with one request queue, evicting by footprint; `--group` keeps a planned set loaded together, `--quiet` prints only problems |
| `loadmaster status [--json]` | What is loaded, live tok/s, measured memory, CPU and GPU next to the plan, and the queue |
| `loadmaster import llama-swap <config.yaml>` | Convert a llama-swap config into `models.lock` |
| `loadmaster probe <url> --model <name> [--embeddings] [--json]` | Tool-call and structured-output conformance (or embedding checks); exit 0 pass, 1 partial, 2 fail |
| `loadmaster report <model> [--ctx N]` | Run once, record real buffers and speed next to the prediction, get a prefilled issue to share |
| `loadmaster bench <model> [--ctx N,N] [--json]` | Measure load time, time to first token, prompt and generation tok/s at two or more context sizes, next to the `plan` estimate ([docs/bench.md](docs/bench.md)) |
| `loadmaster connect [--project NAME] [--json]` | What a project needs to use the served models: the base URL, the model names, and ready lines for the environment, curl and Python |
| `loadmaster test <model> [--only PART,PART] [--last] [--json]` | Start a model once and test its load, speed, tool calls and structured output; keep the result; exit 0 pass, 1 partial, 2 fail ([docs/test.md](docs/test.md)) |
| `loadmaster compare <model> <model> [more] [--ctx N] [--json]` | Two to six models side by side: size, memory at one context, speed, tool calls and structured output, with the better value marked ([docs/compare.md](docs/compare.md)) |
| `loadmaster history [name] [--since 24h] [--json]` | What each model served and used over time, with its resource fingerprint against the plan ([docs/history.md](docs/history.md)) |
| `loadmaster history --by project \| --unused DAYS` | Which project uses which model and how often, and which local models got no request ([docs/history.md](docs/history.md#three-questions)) |
| `loadmaster disk [--path DIR] [--json]` | The disk space that local models take, per volume, store and model ([docs/lifecycle.md](docs/lifecycle.md)) |
| `loadmaster rm MODEL... \| --unused DAYS [--dry-run] [--revision REV] [--force] [--yes] [--json]` | Remove models from their stores; files that another model uses stay ([docs/lifecycle.md](docs/lifecycle.md#loadmaster-rm)) |
| `loadmaster gc [--path DIR] [--link\|--delete] [--keep STORE] [--yes] [--json]` | Find model files that are on disk more than once, and free the space ([docs/lifecycle.md](docs/lifecycle.md)) |
| `loadmaster outdated [name…] [--json]` | Which models in `models.lock` changed upstream: the file, or its chat template; exit 1 when one did ([docs/lockfile.md](docs/lockfile.md#outdated)) |
| `loadmaster probe eval <prompts.jsonl> --model a --model b` / `probe compare <run> <run>` | Your prompts, deterministic sampling, SQLite results, significance-tested diffs |

`<model>` is a `.gguf` file, a Hugging Face model directory, a name from `scan`
(`llama3.2:1b`, `org/repo`), or `hf://org/repo[/file]`: from the local cache when it is there,
else from the Hub's headers. `--pretend HW` works on `plan`, `pull`, `suggest`, `scan`, `gpu`,
`init` and `add`. `up` and `bench` need the real machine.
`lm` is installed as a short alias. `--color auto|always|never` works everywhere (`NO_COLOR`
is honoured). Errors exit 3.

## How it works

- **Plan.** GGUF and safetensors headers give exact per-layer bytes and KV dimensions
  (GQA, sliding-window layers, MLA, and hybrid models such as Qwen3.5 and Qwen3-Next, where
  only the full-attention layers keep a KV cache and the rest a small fixed state). Files
  loadmaster can't plan (image or video generation, encoder-decoder models) are named as
  not supported rather than misread. The planner follows llama.cpp's own placement
  (`-ngl` offloads the output head, then the last layers; `--n-cpu-moe` keeps routed experts
  of the first layers on the CPU), prefers f16 KV, then q8_0, then q4_0 with a warning, then
  offloads experts before whole layers. On Apple Silicon a plan must fit in the RAM free
  right now and should leave 15% of it unused; one that cannot gets a `tight on RAM`
  warning. vLLM plans solve `--gpu-memory-utilization` and the
  largest `--max-model-len`; exl3 plans emit a tabbyAPI config. Same inputs, same bytes out.
- **Serve.** `up` starts runtimes on demand behind one proxy port, unloads the least recently
  used idle model when a request needs room (`keep_warm` models last, models mid-request
  never), restarts crashes with backoff, and exposes `/metrics`. Requests wait in one queue, in
  arrival order, for a load, a free slot or a swap; one that waits too long gets a 503 that
  says why and when to retry. A prompt longer than the model's context goes to a
  larger-context entry of the same model, or gets a 400 that names the sizes. On Apple Silicon the budget
  is also capped by free RAM.
- **Measure.** While `up` serves, it counts tokens and times per model from the responses
  it forwards, and samples each runtime's process tree every 2 seconds: memory, CPU, and
  GPU memory and use where the platform gives them per process. `status` and `/metrics` show
  the live numbers. Every 10 seconds a sample and the usage totals go to a local SQLite database
  (`~/.loadmaster/state.db`), which `history` reads. `bench` stores its results there too.
  The database holds no prompt text and no model output.
- **Files.** `pull` writes the Hugging Face cache and the Ollama store in their own layouts,
  so the other tools find the files. `gc` compares files by sha256 and replaces extra copies
  with hard links only when you ask. `outdated` compares hashes with the source and downloads
  no model file.
- **Probe.** Ten declarative fixtures (tool calls single, parallel, nested, round-trip;
  strict, union and enum/pattern schemas; streamed tool calls; reasoning leaks; the chat
  template) run three times each against any OpenAI-compatible endpoint; failures are
  classified (`call_in_content`, `schema_dropped_silent`, `stream_truncated`, …), and a
  runtime that rejects the model's output with its own parser error is reported as
  `runtime_parse_error`, not blamed on the model.
  `up --verify` records the verdict in `models.lock`; `status` flags it stale when the
  runtime version changes.

## Status

Pre-release. All commands are implemented and tested without a GPU (fixtures, a scriptable
fake OpenAI server, fake hardware). What is and is not validated against real runs:

| | Validated | Not yet |
|---|---|---|
| Weights and KV footprint | exact vs llama.cpp (29 runs on Apple M2 and M5 Pro, Metal, incl. a hybrid Qwen3.5) | NVIDIA/CUDA |
| Compute buffer | never under, at most 1.33x over (same runs) | CUDA; MoE models |
| Fit / OOM | [13/13 cases](docs/validation.md) on one M2 8 GB | the 30-case NVIDIA set; llmfit and `--fit` columns |
| vLLM, exl3 plans | unit-tested | real runs |
| Probe | every failure class reproduced on the fake runtime | [`RESULTS.md`](RESULTS.md) for 20 models (needs a 24 GB GPU) |
| AMD GPUs | `--pretend` catalog (Radeon, Ryzen AI Max) | detection on a real AMD machine (ROCm) |
| `up` output and stop, memory view | fake runtimes, and llama-server on an M5 Pro | NVIDIA memory per GPU; stopping on Windows |
| `bench`, live `status`, `history`, the request queue, co-residency groups | end to end against fake backends, in one test | a real GPU under real load; the summed headroom of several models (ADR 0029) |
| `suggest` scores, `test`, `compare`, projects, `disk`, `rm`, and the TUI with the same path | end to end against fake backends, on the command line and in a scripted terminal | a real GPU under load; whether the capability part agrees with answers of real models |
| `pull`, `gc`, `outdated` | fake Hub and fake Ollama registry; `--list` against the real ones | large real downloads on every platform |
| Docker, systemd, AUR, Windows | files written; Windows builds and runs its unit tests in CI (no per-process resource numbers there) | built and run |

Help close these with one command: `loadmaster report model.gguf --ctx 32768` runs the model
once, writes what it really used next to the prediction, and gives you a prefilled issue to
submit ([CONTRIBUTING.md](CONTRIBUTING.md)). Nothing is uploaded unless you submit it.

## Install

From v0.3.0, prebuilt for macOS (Apple Silicon and Intel), Linux (x86_64 and arm64, glibc)
and Windows; every install gets both `loadmaster` and `lm`:

```sh
# Homebrew (macOS, Linux)
brew install bercaakbayir/tap/loadmaster

# Shell installer (macOS, Linux)
curl --proto '=https' --tlsv1.2 -LsSf https://github.com/bercaakbayir/loadmaster/releases/latest/download/loadmaster-installer.sh | sh

# PowerShell (Windows)
powershell -ExecutionPolicy Bypass -c "irm https://github.com/bercaakbayir/loadmaster/releases/latest/download/loadmaster-installer.ps1 | iex"

# From source (Rust 1.89+)
cargo install loadmaster
```

Binaries are also on the [releases page](https://github.com/bercaakbayir/loadmaster/releases).
llama.cpp, vLLM or tabbyAPI are separate installs; loadmaster plans for them and runs them.

## Building

```sh
cargo build --release
cargo test --workspace                 # no GPU needed
cargo xtask check-deps                 # crate boundaries
cargo xtask gen-fixtures --check       # synthetic model fixtures are current
cargo xtask fetch-headers && cargo xtask validate
```

## Docs

[finding models](docs/suggest.md) ·
[one screen for everything: tui](docs/tui.md) ·
[getting models: pull](docs/pull.md) ·
[duplicate files and upstream changes: gc, outdated](docs/lifecycle.md) ·
[models that stay loaded together](docs/co-residency.md) ·
[how `lm up` stops](docs/stop.md) ·
[measured speed: bench](docs/bench.md) ·
[one test for everything: test](docs/test.md) ·
[models side by side: compare](docs/compare.md) ·
[usage history](docs/history.md) ·
[speed estimates](docs/speed.md) ·
[several GPUs](docs/multi-gpu.md) ·
[vision, audio and embedding models](docs/multimodal.md) ·
[models.lock reference](docs/lockfile.md) ·
[probe fixtures and failure classes](docs/fixtures.md) ·
[validation](docs/validation.md) ·
[known issues](docs/known-issues.md) ·
[design decisions](docs/decisions/) ·
[changelog](CHANGELOG.md)

## Contributing

The most useful contribution needs no code: run `loadmaster report` on your hardware and
submit the issue it prefills. For code, see [CONTRIBUTING.md](CONTRIBUTING.md). Bugs and
ideas go in [issues](https://github.com/bercaakbayir/loadmaster/issues); security problems go
through [SECURITY.md](SECURITY.md), not a public issue. Everyone taking part follows the
[code of conduct](CODE_OF_CONDUCT.md).

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT)
at your option.
