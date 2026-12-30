# Draft: Show HN

Same timing and rule as the r/LocalLLaMA draft: numbers only from RESULTS.md and
docs/validation.md.

---

**Title:** Show HN: loadmaster – will a local LLM fit, and does its tool calling actually work?

loadmaster is a CLI for people running models locally behind OpenAI-compatible endpoints.
It started as a fit calculator. With 0.4.0 it is the layer that manages the models day to
day: get the files, plan, serve under load, measure.

1. **Plan.** It reads the GGUF or safetensors header and computes the GPU footprint term by
   term (weights per layer, KV cache incl. sliding-window and MLA layers, compute buffer,
   vision projector, headroom), then emits the exact llama.cpp / vLLM / tabbyAPI launch
   command. It follows llama.cpp's real placement rules; on [N] measured runs weights and KV
   match llama.cpp's reported buffers [exactly].
2. **Get.** `pull` lists every quant of a Hub repo or an Ollama model with its fit on this
   machine, and downloads the one you pick into the store the other tools already use
   (resumable, sha256 checked). `gc` hard-links duplicate files across the HF cache, Ollama
   and LM Studio. `outdated` reports a quant that was uploaded again upstream, with the diff
   of its chat template.
3. **Serve.** A supervisor puts several models behind one port and evicts by footprint
   (LRU, pinned models last, never mid-request), with a committed `models.lock` so the setup
   is reproducible. Requests wait in one queue in arrival order. A prompt longer than the
   loaded context goes to a larger-context entry of the same model, or gets a 400 that names
   the sizes. A set of models can be planned as one budget and kept loaded together.
4. **Measure.** `status` shows live tok/s and each model's measured memory, CPU and GPU use
   next to the plan. `history` keeps usage and a resource fingerprint per model in a local
   SQLite file that holds no prompt text and no output. `bench` measures load time, time to
   first token and tok/s next to the estimate.
5. **Probe.** Declarative fixtures check tool calls, parallel calls, JSON-schema output and
   streaming against any endpoint and classify failures. [Headline finding from RESULTS.md.]

One thing I learned building it: on Apple Silicon, "fits in the Metal working set" is not
enough. A run that did exactly that took an 8 GB Mac down, because Metal buffers are wired
and free RAM was low. loadmaster now plans against the kernel's own available-memory figure
(ADR 0005).

What is not proven yet: the management layer is tested end to end against fake backends
(a fake Hub, a fake Ollama registry, a fake runtime), [not yet / on N machines] under real
load. The summed memory headroom of several models loaded together has no measurement
behind it, and the plan output says so.

[Repo link] · [RESULTS.md link]
