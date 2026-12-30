# 0028 — Context fit at request time: estimate, then route or refuse

Status: accepted · 2026-12-22

## Context

`models.lock` freezes one context length per entry, and the backend is started with it.
The proxy forwarded every request body without a look at its size. A prompt longer than
the context was truncated or refused by the backend, in the backend's own words, and after
the server had already loaded the model for it (and perhaps unloaded another).

The server has no tokenizer. An exact count needs the backend (`/tokenize` on
llama-server), and so a loaded model. The check must come before a load, and the same
request must get the same answer whatever is loaded.

## Decision

The precheck stage of the proxy (`proxy/precheck.rs`, with the rules in `context.rs`)
estimates the prompt of every request to a model and compares it with the context that
one request gets from the entry it names.

**The estimate.** `tokens = ceil(bytes / 4) + exact tokens`, where:

- `bytes` is the UTF-8 length of the text the model will read: each message's `content`
  (a string, or the `text` parts of an array), the name and arguments of earlier
  `tool_calls`, the `tools` (or `functions`) array as JSON, a completion `prompt`, and an
  embedding `input`.
- `exact tokens` are counted when `prompt` or `input` is an array of token numbers.
- A batch (`prompt` or `input` as an array of strings or of token arrays) counts as its
  longest item: each item is its own sequence.
- Images and audio count as nothing. The projector's token count per item is not known in
  the proxy.

4 bytes per token is OpenAI's rule of thumb for English text ("1 token ~= 4 chars",
help.openai.com, "What are tokens and how to count them?"). Code and most other languages
have more tokens per byte, and the estimate leaves out the chat template's own tokens. So
the estimate is on the low side: a prompt is refused only when it is too long by a
generous measure. A prompt that passes the estimate and is still too long reaches the
backend as before.

**The context of one request** is the entry's `ctx`. For an entry without `parallel`
whose flags give llama-server several slots (`-np N`), it is `ctx / N`, because
llama-server shares the context over the slots (ADR 0027).

**The rule**, set by `proxy.context_fit` in `models.lock`:

- `route` (the default). An estimate of at most the context: the request is forwarded
  unchanged. A larger one: the request goes to the entry with the same `source` and
  `runtime` that has the smallest context holding the estimate; of two entries with that
  context, the first in the lockfile. That entry is loaded like any other request for it.
  When no entry holds the estimate, the request is refused.
- `reject`. The same, without routing.
- `off`. No check.

The key is written to the lockfile only when it is not `route`, so an existing lockfile
keeps its bytes.

**The error** is HTTP 400 with the code `context_length_exceeded` (the status and code
OpenAI uses). The message names the three numbers:

```
the prompt is about 10000 tokens (estimated from 40000 bytes of text at 4 bytes per
token), but `small` is loaded with a context of 2048 tokens. The largest context that fits
this machine for this model is 40960 tokens: shorten the prompt, or raise the context
with `loadmaster plan small --update --ctx N`
```

The largest context that fits this machine is the planner's default context for that
entry's model file, runtime and slots: the largest that fits fully on the GPU (and, on
unified memory, leaves the RAM margin). `loadmaster up` computes it once per entry at
startup, from the hardware it detected. The message changes when that number does not
help: the prompt is larger than it, the entry already has it, or the model does not fit
at all.

**Determinism.** The answer depends on the request body, the lockfile and the hardware
found at startup. It does not depend on which models are loaded, on the queue or on time.

## Consequences

- A prompt that is far too long is refused at once, before any load or swap, with numbers
  the user can act on.
- A user who keeps two entries of one model, a short-context one and a long-context one,
  gets the short one for normal requests and the long one only when a prompt needs it.
  The response comes from the larger entry; the server logs the move.
- The estimate can be wrong both ways. Low (code, CJK text, images): the prompt passes
  and the backend decides, as before this decision. High (English text with long words,
  within about 15%): a prompt that would just fit is refused or routed. `context_fit =
  "off"` is the way out for a user who needs every token.
- The check costs one walk over the parsed JSON body per request.
- `max_tokens` is not part of the check. A prompt that fits with little room left gets a
  short answer that ends with `finish_reason: "length"`, which the client can see.

## Tests

- `context.rs` unit tests: a prompt under, at and one token over the limit; routing to the
  smallest larger entry of the same model and never to another model; each form of the
  error; the estimate for each body shape.
- `crates/loadmaster/tests/context.rs` runs `loadmaster up` with fake runtimes: prompts
  under and at the limit are answered by the named entry, one token over by the larger
  entry, and a prompt over every entry gets the 400 above with no model loaded for it.
