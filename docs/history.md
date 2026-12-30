# History: what each model did and what it cost

`loadmaster up` records how each model is used and what it takes from the machine. The
record survives a restart. `loadmaster history` shows it, whether `up` runs or not:

```console
$ lm history --since 2h
loadmaster history · 2026-12-22 10:00 to 2026-12-22 12:00 UTC

USAGE  LOADED  LOADS  EVICTED  REQUESTS  TOKENS IN  TOKENS OUT     LAST ACTIVE
alpha  1h 40m      2        0         8       1800        1024  2026-12-22 11h
beta       0s      0        0         0          0           0  2026-12-22 11h
total  1h 40m      2        0         8       1800        1024  2026-12-22 11h

FINGERPRINT             MEMORY             GPU MEM   PLANNED  OF PLAN          CPU        GPU   LOAD  TOK/S  FIRST TOKEN
alpha        2.0 GiB / 2.0 GiB  10.0 GiB / 9.0 GiB  10.0 GiB     100%  120% / 120%  80% / 80%  2.5 s   40.0        50 ms
beta         3.0 GiB / 3.0 GiB             unknown   4.0 GiB      75%  120% / 120%    unknown      -      -            -
total        5.0 GiB / 5.0 GiB             unknown  14.0 GiB      36%  120% / 120%    unknown  2.5 s   40.0        50 ms
```

The numbers above are an example of the layout, not a measurement.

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
| `lm history --json` | The same numbers in the stable machine format |
| `lm history NAME --json --samples` | Also the raw samples of the last 24 hours |

## What is kept, and for how long

| Record | Kept |
|---|---|
| Resource samples, one per model every 10 seconds | 24 hours |
| Hourly totals per model | 90 days |
| Loads, unloads and evictions | 90 days |

The record holds names, counts, sizes and times. It holds no prompt text and no response
text. It is in the state database (`~/.loadmaster/state.db`; `$LOADMASTER_STATE_DB` moves it).
To delete it, stop `up` and delete the file. That also deletes the stored
[bench results](bench.md).

A history follows the model's name. After you change a model's quant, context or flags, use
`--since` to look only at the new config. The design is in
[ADR 0021](decisions/0021-history.md).
