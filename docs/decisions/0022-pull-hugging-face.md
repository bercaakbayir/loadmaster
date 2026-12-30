# 0022 — `pull`: a quant list and a download into the Hugging Face hub cache

Status: accepted · 2026-12-22 · Hub API shapes as recorded below; tests run against a fake Hub

## Context

Loadmaster told the user whether a model fits, but the user still had to find the right
file and download it with another tool. `plan hf://org/repo` already compared the quants of
a repo, and the printed `llama-server` command downloaded through `--hf-repo`. There was no
way to say "show me what exists for this model, mark what fits, and get me that one".
Loadmaster had written no model file before this decision.

## Decision

**CLI surface.** One new command, `loadmaster pull <model>`:

- `hf://org/repo[@rev]` lists every GGUF quant in the repo and asks which one to download.
  `hf://org/repo/file.gguf` or `--quant <label|file>` downloads with no question. `--yes`
  takes the recommended quant. `--list` prints the list and downloads nothing.
- `--all-repos` lists the quants of every GGUF repo of the same base model.
- `--gpu`, `--ctx` and `--pretend` mean what they mean for `plan`. `--json` prints the list
  or the pull result; it never asks, so it needs `--list`, `--quant` or `--yes`.
- Exit code 0 for a printed list or a finished pull, 3 for everything else. A list where
  nothing fits still exits 0: the list is the answer.

**The list is the `plan hf://org/repo` table.** `pull` calls `plan_repo_quants`, so a quant's
fit and tok/s in `pull`, `plan` and `suggest` agree. The recommended quant is `best_fit`. A
quant that does not fit stays in the list with `✗` and the budget it exceeds (GPU memory or
RAM, from the planner's `limit`). The quant-name rules moved from the CLI to
`loadmaster-store` (`quants.rs`) so the download code can use them.

**`--all-repos` uses the Hub's tags.** The repo's `base_model:quantized:<id>` tag names the
base model; a repo without one is taken as the base itself. One search
(`filter=gguf&filter=base_model:quantized:<id>`, sorted by downloads, 12 repos) finds the
others. Unlike `suggest`, the publisher is not filtered: the user asked for all repos. Each
repo costs one file list and one header, and a repo that cannot be read is named with the
reason. One quant is recommended across all repos.

**The download goes into the Hugging Face hub cache**, in the layout `huggingface_hub`
writes: `models--org--name/blobs/<etag>`, relative symlinks in `snapshots/<commit>/`, and
`refs/<rev>` with the commit. Reasons:

- `loadmaster scan` reads this layout already, and so do `hf download` and
  `llama-server -hf`. A file that `pull` downloaded is not downloaded again by any of them.
- A store of loadmaster's own would be one more place for duplicate files, which `gc`
  exists to find.

The blob name is the file's sha256 for an LFS file and its git blob id otherwise, as
`huggingface_hub` does. On Windows, where a symlink needs a privilege, the snapshot entry
is a hard link, else a copy.

**Hub endpoints used.**

- `GET /api/models/{repo}/revision/{rev}`: `sha` (the commit) and `tags`. Asked fresh for
  each pull, never cached. Every later request names the commit, so all files of a pull
  come from one revision.
- `GET /api/models/{repo}/tree/{commit}?recursive=true`: per file `path`, `size`, `oid`
  and, for LFS files, `lfs.oid` (the sha256). The header cache now keeps these fields; its
  file name changed to `.tree2.json` so a list cached by an older version is not read
  without hashes.
- `GET /{repo}/resolve/{commit}/{path}` with `Range: bytes=N-` for the file.

**Resume and verification.** The partial file is `blobs/<etag>.incomplete`, the name
`huggingface_hub` uses, so either tool resumes the other's download. On resume the bytes on
disk are hashed once and the request asks for the rest. A server that ignores `Range`
(status 200) restarts the file. A broken stream is retried four times in the same run. The
blob gets its final name only after its size and sha256 match the listing; a wrong hash
deletes the partial file. A file with no sha256 in the listing (not in LFS) is checked by
size only, and the output says so. A blob that is already there with the right size is not
downloaded and not hashed again: its name is its hash.

**Fit check before the download.** `pull` reads the chosen file's own header and plans it.
A model that does not fit gives a warning and the download starts anyway: the user named
the quant, and may want it for another machine. With no GPU found, the fit is `unknown`.

**Split models and projectors.** A quant is every `-0000N-of-0000M.gguf` part. The
projector is the one `plan` pairs with the model (`mmproj_candidates`, checked by header).

**Dependencies.** No new crate. `loadmaster-store` now uses `sha2`, which the workspace
already had (ADR 0002), and has a second HTTP client without a total timeout for downloads.

**The Ollama registry** is the second source of `pull`. Its protocol is not a documented
public API, so it has its own decision with the risk spelled out:
[ADR 0023](0023-ollama-registry.md). `pull ollama://name:tag` writes into Ollama's store,
not the hub cache, for the same reason as above: the tool that owns the layout finds the
file.

## Not done

- **Safetensors repos (vLLM, exl3).** There the quant is a whole repo or branch.
  `hf download` does that well; `pull` says so and stops.
- **A free disk space check.** The standard library has no call for it, and a new
  dependency for one warning was not worth it. A full disk stops the download with the
  system's error and the partial file stays.
- **A lock between two pulls of the same file.**
- **Parallel range requests.** One stream per file keeps resume simple.

## Consequences

- Loadmaster now writes model files, but only into a store another tool defines, and only
  under names that carry the content hash.
- `pull` needs the network. `--list` costs what `plan hf://org/repo` costs.
- The quant list inherits the limits of the estimate: one exact header per repo, the others
  scaled by file size (marked `~`).
- If the Hub changes the tree or revision API, `pull` fails with the URL and the reason;
  it cannot write a wrong file, because the hash is checked.
