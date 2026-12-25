# 0014 — `suggest`: a live Hub search, not a catalog

Status: accepted · 2026-10-20 · Hub API behaviour checked live on that date

## Context

Users ask which models their machine and runtime can run. A catalog shipped with loadmaster
would need maintaining (a scheduled refresh, reviews) and would always lag new releases.

## Decision

- **Search the Hub live** with `GET /api/models`. Verified behaviour (anonymous requests,
  2026-10-20; the endpoint is not in the Hub's OpenAPI spec):
  - `filter` matches tags and repeats as AND (`gguf`, `safetensors`, `text-generation`,
    `image-text-to-text`, `feature-extraction`, `sentence-similarity`);
  - `search` matches the repo id loosely; `sort` takes `trendingScore`, `downloads`,
    `createdAt` (descending only); `limit` caps at 1000; `library` is ignored;
  - with `expand[]`, only `id` and the expanded fields come back; `gguf` gives `total`
    (parameters) and `architecture` for one representative file; `safetensors` gives counts
    per dtype; `baseModels` gives the parent and the relation (`quantized`, `finetune`);
  - rate limit: 500 API requests per 5 minutes anonymous, more with a token
    (https://huggingface.co/docs/hub/rate-limits); 429 when exceeded.
- **Known publishers by default.** Trending GGUF is dominated by community fine-tunes, and a
  fine-tuner's GGUF has its own fine-tune as base model, so "same organisation as the base"
  does not separate them. Two short lists in
  `suggest/candidates.rs` do: quantizers and model makers.
  They change rarely; `--any-publisher` turns the filter off.
- **Size before headers.** A repo's file list rules out quants bigger than the machine can
  hold; headers are fetched only for the rest.
- **Ranking** (replaced by the score of ADR 0035)**:** fits on the GPU, then with offload; then parameter count descending (a rough
  proxy for quality); then the Hub's order.
- **Planning reuses `plan hf://org/repo`** (`plan_repo_quants`), so a suggestion and its
  `exact plan` command agree.

## Amended on 2026-12-25: more repos, and less of each header

- **Pages.** One listing gives up to 300 repos, and the `Link` header of the answer has the address
  of the next page. `suggest` reads one more page for each 40 candidates when it needs them.
- **No `gguf` field.** The listing without it is faster, and the header gives the parameter count.
- **All types.** `--kind all` reads the listing of all GGUF repos and one for each type, and takes
  repos from each in turn. Types that loadmaster cannot plan (speech, music, image, video and 3D
  output) are skipped by their Hub tag.
- **A part of the header.** Most of a GGUF header is the vocabulary: often 5-15 MB. A plan needs the
  settings before it and the tensor table after it. The length of the vocabulary is not written
  down. So loadmaster reads the start, looks for the tensor table by the shape of its bytes with
  small range requests, and reads around it. It accepts the table only when it has as many
  tensors as the header says, when the tensors end where the file ends, and when each key that it
  left out is a key of the vocabulary. Else it reads the whole header, as before. On about 30 real
  files the tensors were equal in both ways, and only keys of the vocabulary were missing.
- **Every candidate is planned.** The search does not stop early any more (ADR 0035).

## Consequences

- `suggest` needs the network (or a cache from an earlier run) and downloads headers.
- New models appear as soon as the Hub lists them; architectures loadmaster does not know
  yet show as unreadable until its tables catch up.
- Non-model GGUFs found along the way (`imatrix*.gguf`, `MTP/mtp-*.gguf`) are excluded from
  quant tables; a quant below 1.2 bits per weight of the Hub's parameter count is dropped.
