# 0035 — A score with four visible parts

Status: accepted · 2026-12-24 · replaces the ranking of ADR 0014

## Context

`suggest` ranked by placement, then size, then popularity, and `pull --list` marked the
largest quant that fits. Neither said why one model is above another. Users want one number,
and they want to check it.

## Decision

A score from 0 to 100 for each model that fits, as a pure function of the plan and the header
(`crates/loadmaster-plan/src/score.rs`). It has four parts, each a whole number from 0 to 100:

```
fit         = base x (75% + 25% x min(free, 15%) / 15%)
              base = 100 all on the GPU, else 50 x (share of the plan's bytes in GPU memory)
              free = unused share of the tightest budget (GPU memory, or RAM)
speed       = 100 x log2(tok/s / 5) / log2(80 / 5)
context     = 100 x log2(ctx / 2048) / log2(65536 / 2048)        (embedding: 256 to 8192)
capability  = 100 x (log2(params / 0.25B) - loss(bits per weight)) / 12
score       = sum of weight x part / sum of weights
```

Each part is cut to 0 and 100. The score is made from the rounded parts, so a reader can repeat
the sum from the table. The logarithm is computed with multiplications only, because a
platform's `log2` may differ in the last bit.

| Weights (%) | fit | speed | context | capability |
|---|---|---|---|---|
| `balanced` (default) | 15 | 20 | 10 | 55 |
| `speed` | 15 | 60 | 5 | 20 |
| `capability` | 10 | 5 | 5 | 80 |

- **A model that does not fit has no score.** It keeps its row, its ✗ and the reason.
- **No speed estimate:** the part is empty and the other weights are scaled up.
- **vLLM** fills its memory with KV cache by design, so its free share is not judged.
- **The quant to recommend** is the largest within 2 points of the best score of the model.
  Quants all on the GPU that reach 5 tok/s go first, as before.
- **`suggest`** plans every candidate, in the order of the Hub, and then sorts. So the answer does not
  depend on which download ends first. (Amended on 2026-12-25. Before, it planned the biggest
  models first and stopped early. Headers are cheap to read now (ADR 0014), and the filters need
  the small models too.)
- **Filters** (added on 2026-12-25): `--kind all`, `--size`, `--fit gpu|offload`, `--moe`,
  `--min-tok-s` and `--quants`. They hide rows after the plan and never change a score. The size
  classes are 4B, 12B and 30B parameters, our choice: about what 4, 8 to 12 and 24 GB of memory
  hold at 4 bits. The speed is the middle of the estimate, or the measured one.

## Where the constants come from

| Constant | Value | Source |
|---|---|---|
| Free memory for full marks | 15% | the RAM margin of ADR 0007 |
| Speed at 0 | 5 tok/s | the floor of `plan`'s best fit (`MIN_TOK_S`) |
| Speed at 100 | 80 tok/s | our choice: four doublings above the floor. llmfit uses 40 for chat; at 40 most small models on a good GPU tie |
| Speed measured at | 4k context | the reason of `MIN_TOK_S`: a long KV cache slows every quant alike |
| Context at 100 | 65,536 | "at least 64000 tokens" for agents and coding tools, https://docs.ollama.com/context-length (read 2026-12-24) |
| Context at 0 | 2,048 | our choice: one doubling under Ollama's 4k default (same page) |
| Embedding context | 256 to 8,192 | our choice: the same five doublings, around the 512 tokens of BERT encoders |
| Parameters, log scale | — | loss falls as a power law of size: Kaplan et al. 2020, https://arxiv.org/abs/2001.08361 |
| Parameters at 0 and 100 | 0.25B, 1,024B | our choice: the range of open models, twelve doublings |
| Loss per quant | below | perplexity of LLaMA 7B and 13B, https://github.com/ggml-org/llama.cpp/pull/1684 (read 2026-12-24) |
| 75%, 50, the weights, 2 points | — | our choice; no source |

**Loss per quant.** At F16 the 7B model has perplexity 5.9066 and the 13B model 5.2543. The files
are 13.0 and 25.0 GB, which is 0.943 doublings, so one doubling of parameters gains 0.692. The
loss of a quant against F16, divided by 0.692, is what the quant costs in doublings:

| Quant (7B) | Bits per weight (size / 13.0 x 16) | Perplexity | Doublings lost |
|---|---|---|---|
| Q2_K | 3.29 | 6.7764 | 1.26 |
| Q3_K_S | 3.38 | 6.4571 | 0.80 |
| Q3_K_M | 3.77 | 6.1503 | 0.35 |
| Q3_K_L | 4.12 | 6.0869 | 0.26 |
| Q4_K_S | 4.38 | 6.0215 | 0.17 |
| Q4_K_M | 4.68 | 5.9601 | 0.08 |
| Q5_K_S | 5.33 | 5.9419 | 0.05 |
| Q5_K_M | 5.48 | 5.9208 | 0.02 |
| Q6_K | 6.34 | 5.9110 | 0.01 |
| F16 | 16 | 5.9066 | 0 |

Between two rows the loss is a straight line. Below 3.29 bits the slope from Q3_K_M to Q2_K goes
on; no measurement backs that part.

## Compared with llmfit

llmfit (https://github.com/AlexsJones/llmfit, `llmfit-core/src/fit.rs` at bdc8c3b13132) also scores
quality, speed, fit and context, and adds them with weights (45/30/15/10 for general use).

| | llmfit | loadmaster |
|---|---|---|
| Input | a model table | the header of the real file: tensor bytes, KV dimensions, experts |
| Quality | steps by parameters (75 under 10B, 82 under 20B), plus points for the family name, the release date and per-family benchmarks | parameters on a log scale, less the measured loss of the quant; no names, no dates |
| Mixture of experts | quality from active parameters | capability from total parameters, speed from active ones |
| Speed | 100 at 40 tok/s, linear | 100 at 80 tok/s, per doubling |
| Fit | full marks up to 70% use, then a curve | full marks up to 85% use, then a line; half at most with offload |
| Context | 100, 70 or 30 by the context the model was trained for | the context that this plan can hold |
| Same input later | the recency points change with the date | the same bytes |

llmfit knows which families do better on benchmarks and loadmaster does not. We leave that out:
a hand-kept table is out of date the day a model is published (ADR 0014).

## Consequences

- Capability is an estimate from size and precision. It cannot tell a good 8B model from a bad
  one, and the output and the docs say so.
- The perplexities are from LLaMA 1. Newer models may lose more at low bits. Models trained at low
  bits (QAT, MXFP4) lose less than the table says.
- `suggest` reads more headers than before, up to one per candidate, because a small fast model
  can now score higher than a large slow one.
- `plan hf://org/repo` marks its best fit by the same rule, so it can name a smaller quant than
  before when the largest one uses almost all of the memory.

## Mixture-of-experts models

These models have two parameter counts. The capability part uses the total, because all the
experts hold what the model learned. The speed part uses the estimated speed, which reads only
the active parameters:

```
active = parameters outside the routed experts
       + parameters in routed experts x expert_used_count / expert_count
```

All of these come from the header, never from a name such as `A3B`. The token embeddings count
as active, as in Qwen's own 3.3B for Qwen3 30B A3B. OpenAI leaves them out: it says 3.6B for
gpt-oss 20B, and loadmaster says 4.2B.

Per-layer embedding tables (`per_layer_token_embd`) are in neither count, for any model. A token
reads one row of them, and makers leave them out of the size. Qwen4 35B A3B has 20B parameters
in such a table.

`suggest` shows one quant per repo. It adds a second row for a mixture-of-experts model when the
best quant that is whole on the GPU has a capability part more than 2 points lower than a quant
with its experts on the CPU.

## A lighter or stronger model

`suggest --instead-of <model>` uses the capability part to compare models, not the total score:
the total mixes in fit and speed, which have their own columns.

| Group | Rule |
|---|---|
| Stronger | capability more than 2 points higher, memory at most 5% more |
| Lighter or faster | memory more than 5% less, or speed more than 10% higher; capability at most 8 points lower |

A model that matches both rules is in "stronger". The limits are choices of loadmaster, not
measurements:

- 8 points are about one size class (a doubling is 100/12 points).
- 2 points are the limit under which this ADR already treats two scores as the same.
- 5% of memory and 10% of speed keep out differences that a user would not notice. The speed
  bands are wider than 10%, so a small speed difference is only a hint.
