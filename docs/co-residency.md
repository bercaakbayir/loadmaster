# Plan models that stay in memory together

Give `loadmaster plan` two or more models. It answers whether they fit at the same time,
and with which settings for each.

```console
$ lm plan Qwen3-8B-Q4_K_M.gguf bge-small-en-v1.5-q8_0.gguf --ctx 16384
```

The output has one memory total and one row per model: quant, context, KV type, bytes, GPU
and layers. Then it has one launch command per model.

- `--ctx N` is the context of every model. A model with a shorter training context gets its
  own maximum. Without `--ctx`, you get the largest context at which the set fits.
- `--explain` prints every number: the terms of each model, then the budget of each GPU.
- `--json` prints the same as one object, with `"result": "fits"` or `"cannot_fit"`.
- `--parallel N` gives every model N slots.
- `--pretend "2x rtx 3090"` plans for hardware you do not have.

Models must be GGUF files; the plan is for llama.cpp. For a Hub model, name one file:
`hf://org/repo/file.gguf`.

## When they do not fit

The exit code is 1, and the output lists changes that make the set fit:

- a shorter context for all (`--ctx N`);
- a smaller quant of one model (the size is an estimate until you plan the real file);
- one model partly on the CPU (`--offload` plans it that way).

## Several GPUs and Apple Silicon

With several NVIDIA GPUs, each model goes whole on one GPU when one can hold it, and models
spread over the GPUs. Only a model that no single GPU holds is split. `--gpu 0,1` limits
the GPUs.

On Apple Silicon the GPU and the CPU share the RAM. The set must fit both the GPU limit and
the RAM that is free now.

## Keep the set in the server

`--group NAME` writes the settings to `models.lock`:

```console
$ lm plan qwen3:8b nomic-embed-text --ctx 16384 --group desk
$ lm up --group desk
```

This adds an entry per model, or updates the entry the model already has, and names them in
a `[[group]]`. `lm up --group desk` loads all of them and keeps them loaded together.

While the group is active:

- Its models never push each other out, and they do not unload when idle.
- A request for another model still works. If there is no room, one or more models of the
  group stop. They load again after the other model was unused for 10 seconds.
- `lm status` shows the group and which of its models are ready:
  `GROUP desk is active, 1 of 2 ready: qwen3-8b, nomic-embed-text (stopped)`.
- A model you stop with `POST /loadmaster/unload/<name>` stays out until a request names it.

`lm up` refuses a group that does not fit the machine. Plan it again there.

The rules and the formula are in [ADR 0029](decisions/0029-co-residency.md).
