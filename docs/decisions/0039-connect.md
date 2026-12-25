# 0039 — `connect`: connection details for a project

Status: accepted · 2026-12-24

## Context

`up` serves all models of `models.lock` on one OpenAI-compatible port. A developer who wants to
use them had to guess the path of the base URL, look up the model names, and find out how a
request gets a project label (ADR 0037).

## Decision

`loadmaster connect` prints, in one place:

- the base URL, `http://host:port/v1`. A server that listens on every interface is shown with
  the loopback address, as `up` shows it;
- each model with its kind (as `scan` names it: `chat`, `embed`, `vision`, `audio`, `omni`), its
  state and its aliases;
- three ready examples: environment variables (`OPENAI_BASE_URL`, `OPENAI_API_KEY`), one `curl`
  line, and a short Python program. They use the first model that can chat, else the first.

**The project label is in the API key**, `lm-<project>`. Each OpenAI client can set a key, and
not each can set a header. `--project` sets the label, in the clean form that the server stores.
Without it the examples say `lm-my-project`, and a line says that this is a placeholder. The
name of the current directory is not used: a wrong guess would be counted without a sign.

**Where the facts come from.** The running server at the address in `models.lock`, which gives
the models and their states. The kind comes from the model file, because the server does not
know it. When no server answers in 2 seconds, `connect` prints the same from `models.lock`, says
that the server is not running, and gives the command that starts it. Without a `models.lock` it
asks the default address, 127.0.0.1:8080. It exits with 0 in both cases, because the details are
right in both.

`--json` has `base_url`, `running`, `project`, `api_key`, `models`, `env`, `curl` and `python`,
with a format version (`connect: 1`).

## What it does not do

It makes no access key and checks none. The key in the examples is a label and protects
nothing. It opens no port and changes no firewall. Who can reach the server is decided by
`listen` in `models.lock` and by the network, as before.
