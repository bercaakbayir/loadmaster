# Draft: r/LocalLLaMA post

Post within 48 hours of the next major open-weights release, once RESULTS.md has
real numbers. Everything in [brackets] must come from RESULTS.md or docs/validation.md;
delete any claim that does not have a number behind it.

---

**Title:** I tested tool calling on [20] popular GGUFs across llama.cpp, vLLM and LM Studio.
[N] of [M] combinations put tool calls in the wrong place. Here's the tool and the table.

Two questions I kept answering by trial and error: will this model fit at this context, and
does it actually emit tool calls once it runs? loadmaster answers both from the real model
file. Since 0.4.0 it also does the daily work around them: it gets the model files, serves
several models under load, and measures what they really use.

- `loadmaster plan model.gguf --ctx 32768` reads the GGUF header and prints the exact
  llama-server command: `-ngl`, `--n-cpu-moe`, KV type, flash attention, mmproj, with every
  term of the memory budget behind it (`--explain`). Weights and KV match llama.cpp's own
  buffer sizes [to within 0.3 MiB on N runs]; validation: [13/13 → N/N] fit/OOM cases.
- `loadmaster pull hf://org/repo` lists every quant with its fit on your machine and marks
  the one to take, then downloads it into the normal Hugging Face cache (resumable, sha256
  checked). `ollama://name` does the same from the Ollama registry, without the daemon.
  `loadmaster gc` finds the same GGUF in the HF cache, Ollama and LM Studio and hard-links
  the copies; `loadmaster outdated` tells you when a repo uploaded a quant again with another
  chat template.
- `loadmaster up` serves several models from one port and unloads by memory footprint, not
  model count. Requests wait in one queue in arrival order instead of failing while a model
  loads, and a prompt longer than the loaded context gets a 400 that names the sizes instead
  of a silent truncation. `loadmaster plan A B --group desk` plans models that must stay
  loaded together as one budget. `loadmaster import llama-swap config.yaml` converts your
  config.
- `loadmaster status` shows live tok/s per model, its measured memory, CPU and GPU use next
  to the planned footprint, and the queue. `loadmaster history` keeps the same numbers over
  time in a local SQLite file (no prompt text, no output). `loadmaster bench model.gguf`
  measures load time, time to first token and tok/s at two context sizes, next to the `plan`
  estimate.
- `loadmaster probe http://localhost:8080 --model X` runs ten tool-call and structured-output
  checks and classifies failures (`call_in_content`, `schema_dropped_silent`,
  `stream_truncated`, …). Exit code 0/1/2, so it works as a CI step.

What the table shows: [two or three findings straight from RESULTS.md, e.g. "vLLM's json_schema
was silently ignored for X", "parallel calls serialised on Y"].

What it does not claim: the queue, the live numbers and the history are tested end to end
against fake backends, and [not yet / on N machines] under real load on a GPU. The memory
budget of several models loaded together is not validated yet, and `plan` says so in its
output.

Table: [link to RESULTS.md]. Repo: [link]. It's MIT/Apache, Rust, one binary
(`brew install bercaakbayir/tap/loadmaster`, a shell or PowerShell installer, or
`cargo install loadmaster`). I'd like more validation cases from other GPUs: `loadmaster
report model.gguf --ctx 32768` records one and uploads nothing.
