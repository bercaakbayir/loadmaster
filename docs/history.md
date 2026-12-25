# History: what each model did and what it cost

`loadmaster up` records how each model is used and what it takes from the machine. The
record survives a restart. `loadmaster history` shows it, whether `up` runs or not:

```console
$ lm history --since 2h
loadmaster history · 2026-12-22 10:00 to 2026-12-22 12:00 UTC

USAGE  LOADED  LOADS  EVICTED  REQUESTS  PER DAY  TOKENS IN  TOKENS OUT         LAST USED
alpha  1h 40m      2        0         8      8.0       1800        1024  2026-12-22 11:00
beta       0s      0        0         0      0.0          0           0             never
total  1h 40m      2        0         8      8.0       1800        1024  2026-12-22 11:00

FINGERPRINT             MEMORY             GPU MEM   PLANNED  OF PLAN          CPU        GPU   LOAD  TOK/S  FIRST TOKEN
alpha        2.0 GiB / 2.0 GiB  10.0 GiB / 9.0 GiB  10.0 GiB     100%  120% / 120%  80% / 80%  2.5 s   40.0        50 ms
beta         3.0 GiB / 3.0 GiB             unknown   4.0 GiB      75%  120% / 120%    unknown      -      -            -
total        5.0 GiB / 5.0 GiB             unknown  14.0 GiB      36%  120% / 120%    unknown  2.5 s   40.0        50 ms
```

The numbers above are an example of the layout, not a measurement.

## Three questions

### Which models are used most?

`lm history` answers it. `REQUESTS` is the count in the range, and `PER DAY` is the count
divided by the days of the range that the history covers (at least one day). `LAST USED` is
the last request, also when it is before the range.

### Which project uses which model, and how often?

```console
$ lm history --by project
loadmaster history · 2026-12-17 10:00 to 2026-12-24 10:00 UTC

PROJECT  MODEL  REQUESTS  PER DAY  ERRORS  TOKENS IN  TOKENS OUT         LAST USED
blog     gemma         2      0.3       0        900         450  2026-12-23 09:12
shop     gemma       210     30.0       1     120000       51000  2026-12-24 09:58
shop     qwen          5      0.7       0       2100        1300  2026-12-23 17:40
```

`lm history --project shop` shows one project. `lm history gemma --by project` shows who uses
one model.

A project names itself. The first of these counts:

1. The header `X-Loadmaster-Project: shop`.
2. The API key `lm-shop`. Every OpenAI client can set a key. `lm connect --project shop`
   prints the lines to use.
3. The name of the client program, for example `python-requests`.
4. `unknown`.

Loadmaster never stores an API key: a key that does not start with `lm-` is ignored. `ERRORS`
are requests that failed. A request that the server refused while it waited for the model
counts here and not in `lm history`, so these numbers can add up to more. The rules are in
[ADR 0037](decisions/0037-project-labels.md).

### Which models does nobody use?

```console
$ lm history --unused 30
local models with no request in the last 30 days

UNUSED                                       STORE     SIZE                 LAST USED  IN LOCK AS
unsloth/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf      hf  4.7 GiB  never through loadmaster           -
llama3.2:1b                                 ollama  1.2 GiB          2026-11-02 08:15       small

5.9 GiB of files that no other model uses; `loadmaster rm --unused 30` removes them
only requests through `loadmaster up` are seen; use by Ollama, LM Studio or another program is not
```

- The list has the models that `lm scan` finds and can read, the largest first.
  `--path ~/models` adds a loose directory.
- **Loadmaster sees only the requests that go through `lm up`.** A model that you run with
  Ollama or LM Studio shows as unused here.
- When the history is younger than the days you ask for, a warning says so. A model that you
  used before it began shows as unused.
- The history knows a model by its name in `models.lock`. For a model that is not in the
  lockfile now, the name that `lm add` gives it counts.

(The layouts are real; the numbers are examples.)

## The fingerprint

| Column | Meaning |
|---|---|
| `MEMORY`, `GPU MEM` | Peak / mean while the model was loaded |
| `PLANNED` | The planned footprint from `models.lock`, less the shared headroom |
| `OF PLAN` | The measured peak in percent of the planned footprint: GPU memory, or system memory where GPU memory per process is unknown |
| `CPU`, `GPU` | Peak / mean; 100% is one CPU or one GPU |
| `LOAD` | Mean load time |
| `TOK/S`, `FIRST TOKEN` | Mean generation speed and mean time to the first token |

`unknown` means that the platform does not give the number for one process. On Apple Silicon
that is GPU memory and GPU use.

## One model, and other ranges

| Command | Shows |
|---|---|
| `lm history` | Every model and the total, for the last 7 days |
| `lm history NAME` | One model: also its use by hour or by day, and its loads and unloads |
| `lm history --since 24h` | The last 24 hours; also `90m`, `7d`, `4w` |
| `lm history --since 2026-12-01 --until 2026-12-08` | A range of UTC dates |
| `lm history --by project`, `--project NAME` | Projects by model |
| `lm history --unused 30` | Local models with no request in 30 days |
| `lm history --json` | The same numbers in the stable machine format |
| `lm history NAME --json --samples` | Also the raw samples of the last 24 hours |

## What is kept, and for how long

| Record | Kept |
|---|---|
| Resource samples, one per model every 10 seconds | 24 hours |
| Hourly totals per model, and per project and model | 90 days |
| The time of each model's last request | Always |
| Loads, unloads and evictions | 90 days |

The record holds names, counts, sizes and times. It holds no prompt text, no response text and
no API key. It is in the state database (`~/.loadmaster/state.db`; `$LOADMASTER_STATE_DB` moves it).
To delete it, stop `up` and delete the file. That also deletes the stored
[bench results](bench.md).

A history follows the model's name. After you change a model's quant, context or flags, use
`--since` to look only at the new config. The design is in
[ADR 0021](decisions/0021-history.md).
