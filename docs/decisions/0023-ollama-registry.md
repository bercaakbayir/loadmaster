# 0023 — Models from the Ollama registry, without the Ollama daemon

Status: accepted · 2026-12-22 · protocol checked by hand against the live registry on that
date (tests use a fake registry)

## Context

Many users name a model the Ollama way (`llama3.2:3b`). Loadmaster could plan such a model
only after `ollama pull` had downloaded it. `plan hf://...` showed that a fit verdict needs
only the header. The same works for the Ollama registry, and the client that reads a
header is also the base of `pull ollama://name:tag`.

## The risk

**The registry protocol is not a documented public API.** `registry.ollama.ai` speaks the
OCI distribution protocol as Ollama's own client uses it. Ollama can change media types,
add a login, or move to a new manifest shape without notice, and has added new model
layouts before. So:

- The client accepts one manifest shape and refuses everything else with an error that
  says the protocol may have changed. It never guesses.
- Every error from the registry is an error of the command (exit code 3). There is no
  fallback that could produce a wrong plan.
- A pull checks every blob against the sha256 in its digest, so a changed protocol cannot
  write a wrong file.
- No test talks to the real registry. When the protocol changes, users see the error
  first; the fix is in one file, `crates/loadmaster-store/src/remote_ollama.rs`.

## Decision

**The protocol as used.**

- A name is `model:tag` (library models, repository `library/model`) or `user/model:tag`
  (repository `user/model`). The tag defaults to `latest`. A name with a host is refused:
  only `registry.ollama.ai` is supported.
- Manifest: `GET /v2/<repository>/manifests/<tag>` with
  `Accept: application/vnd.docker.distribution.manifest.v2+json`. Accepted shape:
  `schemaVersion` 2, that `mediaType` when one is given, `layers[]` and an optional
  `config`, each with `mediaType`, `digest` (`sha256:` and 64 hex digits) and `size`. At
  most one model layer.
- Blob: `GET /v2/<repository>/blobs/<digest>`. The registry redirects to its storage; the
  `Range` header goes along.
- Layer media types read: `application/vnd.ollama.image.model` (the GGUF),
  `...image.projector` (the vision projector), `...image.template` (a Go template),
  `...image.params` (JSON). `...image.adapter` is reported. `...image.license`,
  `...image.system` and `...image.messages` are not needed for a plan. This is the layout
  `loadmaster scan` already reads on disk (`ollama.rs`).
- No login. A `401` or `403` says that private models are not supported.

**`plan ollama://name:tag`** fetches the manifest, then the GGUF header of the model layer
by growing range requests (the same reader as for the Hub), and plans it as a local file.
The projector layer's header gives the projector. Nothing else of the weights is read.
A model that is already in the local Ollama store is planned from disk, as before.

**The model's path in the plan** is the blob path in Ollama's store
(`$OLLAMA_MODELS/blobs/sha256-<hex>`). The file is not there yet, but that is where
`pull ollama://name:tag` puts it, so the printed launch command works after the pull.

**Cache.** Under `$LOADMASTER_HOME/ollama`: a tag's manifest for 24 hours (a tag can be
pushed again; a pull always asks fresh), headers and small layers by digest for good.
`--offline` uses the cache alone.

**Models that stock `llama-server` cannot load.** Ollama runs models that llama.cpp does
not. Two cases are told apart:

- *No GGUF to plan*: the manifest has no model layer (models stored as `...image.tensor`
  layers, Ollama's own format), or the model layer is not a GGUF file. This is an error.
- *A GGUF that only Ollama loads*: the vision or audio encoder is inside the model file
  (tensors named `v.*`, `mm.*` or `a.*`), the layout of Ollama's own engine. llama.cpp
  needs the encoder as a separate projector file. The plan is still printed, as a memory
  estimate, under a warning that says so. `pull` shows the same warning before the
  download.

The second check is a heuristic on tensor names. It can miss a model that fails for
another reason (a new architecture is caught earlier, as an unsupported model).

**Template and parameters.** Ollama renders prompts with the template layer; `llama-server`
uses the Jinja template in the GGUF. The two are different template languages, so the text
cannot be compared. They are compared by the special tokens each one writes (`<|im_start|>`,
`<start_of_turn>`, `[INST]`), with begin and end of text left out (Jinja says `bos_token`).
A note is printed when Ollama's template writes a token that the GGUF's template does not,
when the GGUF has no template, or when Ollama's template has no chat format and the GGUF's
has one. The parameter layer's `num_ctx`, `stop` and sampling values are printed as a note:
the launch command does not carry them. Notes go to stderr, so `--json` and `--command`
stay clean.

**`pull ollama://name:tag`** asks for the manifest fresh and downloads every layer and the
config into Ollama's store with the engine of ADR 0022 (resume, retries, sha256 per blob):
`blobs/sha256-<hex>`, then `manifests/registry.ollama.ai/<repository>/<tag>` with the bytes
the registry sent. The manifest is written last, by rename, so neither tool sees half a
model. A model of the second kind above is reported before the download, and `pull` asks;
`--yes` goes on. Checked by hand on 2026-12-22 with Ollama 0.21.0 and `smollm:135m`, in a
temporary store: `ollama list` shows the model.

**The tag list** (`pull ollama://name`, `--list`). The registry has none: OCI's
`/v2/<repository>/tags/list` answers 404 (checked 2026-12-22). The tags are read from the
links on the website's tags page, `https://ollama.com/<repository>/tags`
(`href="/library/llama3.2:1b"`). This is the weakest part of the design. When the page has no
such links, the command fails and points at the page; a pull of a named tag does not use it.

One manifest is read per tag, eight at a time. Tags on the same model digest are one row.
Tags that differ only in the quant (`3b-instruct-q4_K_M`, `3b-instruct-q8_0`) are one family:
one header is read, and the others are scaled to their size, as in the Hub quant table. Tags
named `text` or `base`, and models that only Ollama loads, are never recommended.

**A name with no tag** means "list the tags" for `pull` and `latest` for `plan`. `pull` asks
because `hf://org/repo` does too.

**Endpoint override.** `LOADMASTER_OLLAMA_REGISTRY` points the client at a mirror. The
tests use it for the fake registry. The tags page is then looked for on the same host.

**Dependencies.** None added.

## Consequences

- `plan ollama://name:tag` needs the network once, then works from the cache.
- A wrong "cannot load" warning is possible in both directions; the message names the
  reason, so a user can judge it.
- The template comparison finds a different prompt format, not a different wording of the
  same format.
- Models on other registries, and private models, are not supported.
