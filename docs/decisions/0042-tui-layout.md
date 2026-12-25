# 0042 — `loadmaster tui`: four screens on one path

Status: accepted · 2026-12-24 · changes the screens, header and keys of ADR 0033. The rules of
ADR 0033 stay (no numbers of its own, a server that is its own process, nothing lost on one key).

## Context

The TUI of ADR 0033 has six screens. Each was built for a command, not for a step of the
user. To serve a first model a new user needs the screens 3, 1 and 2, in that order. The
captures in `crates/loadmaster/src/cmd/tui/snapshots/` show each screen and dialog at 80x24,
100x30 and 140x40. The test that writes them is `captures.rs` in the same directory. This review names
the defects that they show. The captures of the old screens are in the commit that adds this file.

## Defects

"Fixed by" is the task that must remove the defect: LDM-81 (screens and keys), LDM-82 (graphs
and cut text) or LDM-83 (endpoints and exit).

| # | Screen and size | Defect | Capture (snapshot: text in it) | Fixed by |
|---|---|---|---|---|
| 1 | All, all sizes | The header and the tabs take 5 lines. That is a fifth of a terminal with 24 lines | `library`: `╭ loadmaster ──`, `│ GPU0 …`, `│ RAM  …`, `╰── ctx auto …`, `1 Models   2 Served …` | LDM-81 |
| 2 | All, all sizes | The memory meters of the header fill with the memory in use, but the text next to them is the free memory. They have no scale | `library_no_fit`: `━━━━━━────  5.3 usable of 8.0 GiB` | LDM-81 |
| 3 | Served, 100x30 and 140x40 | One number is in several places. At 140x40 the memory of the model is in the server line, the table, the memory panel, the entry and the activity log, and the header has the memory of the machine | `serve`: `memory qwen3-30b-a3b-q4_k_m 5.0 GiB`, `MEM  5.0`, `# qwen3-30b-a3b-q4_k_m   5.00 GiB`, `GPU memory 5.0 GiB` | LDM-81 |
| 4 | Served, 80x24 | The border cuts the server line | `serve`: `planned on NVIDIA GeForce RTX 30│` | LDM-82 |
| 5 | Hub, 80x24 | The border of a cell cuts the repo names with no `…`. Two repos can look the same | `find_results`: `bartowski/Qwen3-30B-A3 Q4_K_M` | LDM-82 |
| 6 | Hub, 80x24 | The border cuts the note, and the lost part is what to do | `find_results`: `rate limited: s╯` | LDM-82 |
| 7 | Upkeep, 80x24 and 100x30 | The border cuts the source of a model | `cleanup`: `hf://bartowski/qwen3-8b-GGUF/qwen3-8b-Q4_K_│` | LDM-82 |
| 8 | Served, Hub, History, all sizes | The last column touches the border, so a cut number looks like a whole one | `serve`: `PLAN│`, `history`: `TOK/S│`, `find_results`: `41-58│` | LDM-82 |
| 9 | Layers, 80x24 | The launch command and the `-ngl` line are below the last line of the panel, and nothing says so | `layers_by_hand` 80x24 has no `llama-server`, 140x40 has it | LDM-81 |
| 10 | Models, 80x24 and 100x30 | The same for the launch command in the plan panel | `library` 100x30 ends at `! incomplete download?` | LDM-81 |
| 11 | Layers, all sizes | The name of the GPU runs into its bar | `layers`: `GeForce RTX 3090 …━━━━━━──` | LDM-82 |
| 12 | Models, Layers, Served, header | Four bar styles: `━━──` (header, Layers), `█▓▒+░` (plan), `[##::..]` (memory), `██ ░░` (layer map). No bar has a scale | `library`, `layers`, `serve_memory` | LDM-82 |
| 13 | History, all sizes | There is no chart, only tables. The use over time is a column of numbers, in the view of one model only | `history`, `history_model` | LDM-82 |
| 14 | History, all sizes | "No model was used" shows for up to 20 seconds after a request. The server writes to the database each 10 seconds and the screen reads it each 10 seconds. It is not a wait for the hour: each write updates the row of the hour | `history_unused`: `No model was used in the last 7 days.` | LDM-82 |
| 15 | All | The key line has a different form per screen: `⏎` or `Enter`, `Space`, verbs and nouns. Layers has a second key line in its panel | `layers`: `+ − layer to GPU / CPU …` above `↑↓ model  a add to lock …` | LDM-81 |
| 16 | All | One key has several meanings. `Enter`: quit and print, load, quants, download, open. `o`: CPU offload, unload, check for updates. `d`: stop the server, find duplicates. `p`: layers, copy the plan command. `L`: log, hard links | `keys` | LDM-81 |
| 17 | Models, all sizes | `Enter`, the key that a new user tries first, ends the program | `library` 140x40: `⏎ print & quit` | LDM-81 |
| 18 | Key help, all sizes | It has 69 lines, and 20 of them fit at 80x24. The keys of the open screen are not first | `keys`: `20 of 69 lines` | LDM-81 |
| 19 | Served, all sizes | It does not say what to put in an app: no `/v1`, no kind of the model, no line to copy | `serve`: `http://127.0.0.1:8080  · 1 model` | LDM-83 |
| 20 | Served, no `models.lock` | The first step ("Press 1 for Models") is of no use to a user with no model file | `serve_no_lockfile` | LDM-81 |
| 21 | All (not visible in a capture) | After its terminal closed, `lm tui` went on with parent process 1, and SIGTERM did not end it in 2 seconds | seen by hand on 2026-12-24 | LDM-83 |

The `memory` line of the activity log, and the llama-server command in Layers at 140x40, are
not cut: `d5f9d78` wraps them. The log line only repeats the memory panel (defect 3).

## Decision

### The path

| Key | Screen | Its question | Was |
|---|---|---|---|
| `1` | **Find** | What can this machine run, and how do I get it? | Hub |
| `2` | **Library** | What do I have, how does it run, and what can go? | Models, Layers, Upkeep |
| `3` | **Serve** | What do I point my app at, and what does it do now? | Served |
| `4` | **History** | What was used, and what did it cost? | History |

The TUI opens on Library. With no model on the machine, Library says to press `1`.

- **Header: one line.** The name, the four screens, and the state of the server. The state is
  there because a server goes on when the user looks at another screen. Memory is not in the header.
- **Plan line.** Find and Library have a second line: the hardware and the budget that plans
  use, and the context, runtime and GPU settings with their keys. The other screens do not
  use these settings, so they do not show them, and the keys do nothing there.
- **Key line: one form.** `Key what it does`, the most important first, `? all keys` last. Names
  of keys are words (`Enter`, `Esc`, `Space`). Each key that works on the screen and does not
  fit is under `?`, where the keys of the open screen come first.
- **Message line.** A message shows for some seconds on its own line above the key line. It never
  hides the keys: a new user needs them most after an action.
- **Views.** A panel that has several views names them in its title, with the open one in
  brackets. `v` goes to the next view. In Library this is the detail of one model: Plan,
  Explain, Layers, Speed. In Serve: activity, memory, entry. In History: requests, tokens,
  memory, fingerprint. A terminal of 130 columns or more shows the views of Serve side by side.
- **Each number has one place.** Memory in use is in the memory view of Serve, for the
  machine and for each model, also when no server runs. The memory that a plan needs is in Library.
- **No cut text.** Text wraps, or ends in `…`. A panel keeps one empty column at each border. A
  panel that has more lines says how many and scrolls with `PgUp` and `PgDn`.
- **One bar.** Each part has a character and a color. Below it are a scale in GiB and a legend.
  `█` weights, `▓` KV cache, `▒` compute, `#` projector, `+` headroom, `A` `B` `C` the loaded models,
  `:` other programs, `░` free. A plan over several GPUs has only one size for each: `=`. The last
  number of a legend has the unit.
- **One chart.** Columns over time with a value axis (0, the middle, the top) and the times below.
  The line above it names the value, its unit and the step. The numbers of the running server that
  are not in the database yet are added, so the use shows without a wait.

### Empty states

Each one says what is missing and the key of the next step.

| State | Text | Key |
|---|---|---|
| Find, nothing loaded (stopped, or exl3) | No model is listed yet | `Enter` lists them, `/` a name, `r` the runtime |
| Find, no network and no cache | The search failed, and why | `Enter` again |
| Find, no result | No model for this name runs on this machine | `/` another name, `←` a shorter context |
| Library, no model file | No model on this machine yet | `1` Find |
| Library, Speed, no bench | Not measured on this machine yet | `b` |
| Library, clean-up, not checked | Is there a newer file? Is a file here twice? | `n`, `i` |
| Serve, no `models.lock`, no model file | No model to serve yet | `1` Find |
| Serve, no `models.lock`, with model files | No model to serve yet | `2` Library, then `a` |
| Serve, server stopped | The server does not run | `u` |
| History, no database | Nothing was recorded yet | `3` Serve, then `u` |
| History, no use in the range | No model was used | `→` a longer range |

### Find opens with models

Amended on 2026-12-25. Before, Find showed only a hint until `Enter` or a search. A user who opens
Find wants to see the options for this machine, so the search for popular models starts by itself.

- **When.** Find is open, and it has no list, no failure and no search that the user stopped. So it
  starts once in a session. Library, Serve and History never use the network for it. With the runtime
  exl3 it does not start, because the search does not cover exl3.
- **One by one.** Each model shows when its header is read, in the order of the score.
- **The list stays** for the session. `R`, or `/` and `Enter` with no text, makes it again, and the old
  list shows until the answer. A new context, runtime or GPU does not change a list, as before:
  each search reads many headers, so the user decides when. `Esc` from the alternatives to a
  model (`i` in Library) brings the list back.
- **The cache first.** With no list on the screen, the search first runs as `suggest --offline`. Its
  result shows with its age, and then the search with the network replaces it. When the network
  fails, the list from the cache stays, and the reason is a message.
- **`s` changes what is best**: `balanced`, `speed`, `capability` (ADR 0035). `s` is the key that sorts
  Library, so it keeps one meaning. The search ranks the models for all three from the same
  headers, so `s` needs no network, and each list is the one of `suggest --for`.
- **`K` stops the search** with no question, because nothing is lost. On Find it stops the
  search first and a job after that.

### Find is a browser

Amended on 2026-12-25. The first list had 13 models, and its first row came after 49 seconds. A user
wants to see many models of all types, and to filter them, as in llmfit. llmfit has a static table
of models. We keep the live search of ADR 0014, so the list is never old.

- **More models.** The first list reads 80 repos of all types. It goes on by itself up to 240, until
  40 models run here. After that the user asks for more: `↓`, `PgDn` or `End` at the end of the list
  reads 80 more. A search with no end would use up the rate limit of the Hub (500 requests in 5
  minutes, one or more for each repo).
- **Types.** `v` goes through `all`, `chat`, `vision`, `audio`, `embed`, the values of `suggest --kind`.
  `v` is the next view of a panel on every screen, and a type is a view of the list. A type of the
  Hub that loadmaster cannot plan is not offered: a choice that is always empty helps nobody.
- **Filters.** `f` opens a panel, because nine filters need more keys than there are. In Library `f`
  changes what the list shows, so it keeps its meaning. `0` goes back to the default, as in the
  layer map. A line above the list always shows the state, because a filter that nobody sees
  looks like a missing model.
- **Two sorts of filter.** Size, fit, disk, quants, architecture and speed hide rows and use no
  network. Type, publisher and order ask the Hub, 0.4 seconds after the last change, so a user who
  goes through the values starts one search. The old list stays until then.
- **One code path.** `suggest` has the same filters as options (ADR 0035). Both use
  `suggest/pick.rs`, so the two lists agree.
- **Speed.** Find reads only a part of each header (ADR 0014), 16 repos at a time. On the same
  connection with an empty cache (Apple M5 Pro, 2026-12-25):

| | Before | Now |
|---|---|---|
| First model | 49 s | 3.4, 4.0 and 9.0 s |
| 10 models | 89 s | 5.9, 6.8 and 11.2 s |
| 40 models | never (13 in all) | 11.1, 11.4 and 19.6 s |
| End of the first list | 95 s | 23, 24 and 52 s |
| Received | 140 MB for 40 repos | 58 MB for 80 repos |

The three numbers are three runs; the third one was at a slower moment of the network or the Hub. Its
list had 63 models, and 54 of them run on that machine.

The listings take the first 1 to 2 seconds. Then each repo needs its file list and some small
requests of about 0.5 seconds each. That sets the limit now, not the size of the headers.

### The end

SIGINT, SIGTERM, SIGHUP and a closed terminal end the program within one second. No question is
asked. A thread watches for them, because the UI thread can be stuck:

- After its terminal closed, crossterm 0.29 reads the keys in a loop that does not end (the cause
  of defect 21). The watcher asks the system with `poll` if the terminal has hung up.
- A terminal that takes no text blocks the UI thread. The watcher drops the waiting text.

The UI thread has 0.4 seconds to end by itself. Then the watcher stops the runtime of a bench,
gives the terminal back and ends the program. The server is not stopped. A clean-up can end
between two files; each file is changed in one step.

### Keys

One key has one meaning on every screen. Every key and feature of the old TUI:

| Old screen | Old key | Feature | New place | New key |
|---|---|---|---|---|
| All | `1` to `6` | Go to a screen | All | `1` to `4` |
| All | `Tab`, `Shift-Tab` | Next, previous screen | All | same |
| All | `←` `→` | Context length | Find, Library | same |
| All | `r` | Runtime | Find, Library | same |
| All | `g` | GPU | Find, Library | same |
| All | `R` | Read the folders and the hardware again | All | same |
| All | `K` | Stop work in the background | All | same |
| All | `m` | Messages | All | same |
| All | `?` | Keys | All | same |
| All | `Esc` | Back | All | same |
| All | `q`, `Ctrl-C` | Quit | All | same |
| All | header | Memory of the GPUs and the RAM | Serve, memory view | `v` |
| Models | `↑` `↓` `PgUp` `PgDn` `Home` `End` | Select | Library | same |
| Models | `s` | Sort | Library | same |
| Models | `f` | Show all, runnable, on GPU | Library | same |
| Models | `/` | Filter by name | Library | same |
| Models | `e` | The full plan | Library, Explain view | `e` |
| Models | `a` | Add to `models.lock` | Library, list and detail | same |
| Models | `c` | Copy the launch command | Library, list and detail | same |
| Models | `p` | Layer map | Library, Layers view | `p` |
| Models | `b` | Bench | Library, list and detail | same |
| Models | `Space` | Mark a model | Library | same |
| Models | `P` | Plan the marked models together | Library | same |
| Models | `Enter` | Quit and print the launch command | Library | `Q` |
| Models | plan panel | Verdict, memory, facts, launch command, warnings | Library, Plan view | `Enter` |
| Models | plan panel | The measured speed next to the estimate | Library, Speed view | `v` |
| Set | `o` | CPU offload | Library, set | `O` |
| Set | `w` | Write a group | Library, set | same |
| Layers | `+` `−` | Move one layer | Library, Layers view | same |
| Layers | `[` `]` | Move experts | Library, Layers view | same |
| Layers | `G` | Everything on the GPU | Library, Layers view | `>` |
| Layers | `C` | Everything on the CPU | Library, Layers view | `<` |
| Layers | `0` | The split of the planner | Library, Layers view | same |
| Layers | `a`, `c`, `e` | Add, copy, explain, with this split | Library, detail | same |
| Upkeep | `6` | Open the clean-up | Library, clean-up | `U` |
| Upkeep | `o` | Look for newer files | Library, clean-up | `n` |
| Upkeep | `d` | Look for identical files | Library, clean-up | `i` |
| Upkeep | `Space`, `A` | Choose copies | Library, clean-up | same |
| Upkeep | `L` | Replace by hard links | Library, clean-up | `H` |
| Upkeep | `D` | Delete copies | Library, clean-up | same |
| Upkeep | `Enter` | The quants of a changed model | Library, clean-up | same |
| Upkeep | `e` | The details of a changed model | Library, clean-up | same |
| Hub | `/` | Search, or a `hf://` or `ollama://` name | Find | same |
| Hub | `Enter` | Popular models, quants, download | Find | same |
| Hub | `c` | Copy the pull command | Find | same |
| Hub | `p` | Copy the plan command | Find | `C` |
| Served | `u` | Start the server, with a group | Serve | same |
| Served | `Enter` | Load the model | Serve | same |
| Served | `o` | Unload the model | Serve | same |
| Served | `d` | Stop the server; again: at once | Serve | same |
| Served | `v` | Next panel | Serve | same |
| Served | `PgUp` `PgDn` `End` | Older and newer activity | Serve | same |
| Served | `L` | The log of the model | Serve | same |
| Served | `x` `x` | Remove from `models.lock` | Serve | same |
| Served | table | State, speed, first token, requests, queue, CPU, GPU | Serve, endpoints | |
| Served | table | Memory measured and planned | Serve, memory view | `v` |
| Served | table | Runtime, context, port, restarts, warm, verify | Serve, entry view | `v` |
| Served | `c` (new) | Copy a curl line for the model | Serve | `c` |
| History | `←` `→` | Range | History | same |
| History | `Enter` | One model by hour or day, and its loads | History | same |
| History | fingerprint | Memory, CPU, GPU, load time against the plan | History, fingerprint view | `v` |

`Enter` goes one step further on the path: a search, its quants, the download; a model, its
detail; load the model; one model of the history. It never quits.

### Sketches

The numbers are examples. The snapshots show the screens as they are.

#### 80x24

**1 Find**

```text
 loadmaster  [1 Find]   2 Library    3 Serve    4 History             ● serving
 plan for RTX 3090, 23.5 GiB usable     ←→ ctx auto  r runtime auto  g GPU auto
╭ search the Hub ──────────────────────────────────────────────────────────────╮
│ / qwen coder                                                                 │
╰──────────────────────────────────────────────────────────────────────────────╯
╭ models that run here ────────────────────────────────────────────────────────╮
│ FIT       REPO                  QUANT   PARAMS   SIZE   CTX    GPU     TOK/S │
│ ● GPU     bartowski/Qwen3-30B-… Q4_K_M   30.5B   17.0   32k   19.0   128-231 │
│ ● GPU     unsloth/Qwen3-Coder-… Q4_K_M   30.5B   18.0   32k   20.0   120-220 │
│ ◐ OFFLOAD ggml-org/gpt-oss-120… Q4_K_M    117B   60.0   32k   62.0      8-14 │
│                                                                              │
│                                                                              │
│                                                                              │
│                                                                              │
│                                                                              │
│                                                                              │
│                                                                              │
│                                                                              │
│                                                                              │
│                                                                              │
│                                                                              │
╰ 4 results of 40 repos · sizes in GiB ────────────────────────────────────────╯
 ! rate limited by the Hub: set HF_TOKEN for more
 Enter quants  / search  c copy pull command  C copy plan command  ? all keys
```

**2 Library**

```text
 loadmaster   1 Find   [2 Library]   3 Serve    4 History             ● serving
 plan for RTX 3090, 23.5 GiB usable     ←→ ctx auto  r runtime auto  g GPU auto
╭ models · 2 of 2 ────────────────────────────────── s sort: fit · f show: all ╮
│ FIT       MODEL                        QUANT    SIZE   CTX   GPU    TOK/S    │
│ ● GPU     qwen3-30b-a3b                Q4_K_M   16.1   40k  20.7  128-231  ◆ │
│ ● GPU     qwen3-8b                     Q4_K_M    4.9   40k  11.3   98-136    │
│                                                                              │
│                                                                              │
│                                                                              │
│                                                                              │
╰ ◆ in models.lock · sizes in GiB ─────────────────────────────────────────────╯
╭ qwen3-30b-a3b ───────────────────────────────────────────────────────────────╮
│ ✓ Fits on RTX 3090 · all 48 layers on the GPU · context 40960                │
│                                                                              │
│ GPU memory  20.7 of 23.5 GiB                                                 │
│ ████████████████████████████████████████████████████▓▓▓▓▓▓▓▓▓▓▓▓▒+++░░░░░░░░ │
│ 0               5               10               15                 23.5 GiB │
│ █ weights 16.0  ▓ KV 3.8  ▒ compute 0.2  + headroom 0.8  ░ free 2.8 GiB      │
│                                                                              │
│ speed 128-231 tok/s estimated · b measures it                                │
│                                                                              │
│                                                                              │
╰ Enter opens it: plan, explain, layers, speed ────────────────────────────────╯
 Enter open  a add to lock  b bench  c copy command  Space mark  ? all keys
```

**2 Library, one model open**

```text
 loadmaster   1 Find   [2 Library]   3 Serve    4 History             ● serving
 plan for RTX 3090, 23.5 GiB usable     ←→ ctx auto  r runtime auto  g GPU auto
╭ qwen3-30b-a3b ───────────────────────────────────────────────────── Esc back ╮
│ [Plan]  Explain  Layers  Speed                                               │
│                                                                              │
│ ✓ Fits on RTX 3090                                                           │
│                                                                              │
│ GPU memory  20.7 of 23.5 GiB                                                 │
│ ████████████████████████████████████████████████████▓▓▓▓▓▓▓▓▓▓▓▓▒+++░░░░░░░░ │
│ 0               5               10               15                 23.5 GiB │
│ █ weights 16.0  ▓ KV 3.8  ▒ compute 0.2  + headroom 0.8  ░ free 2.8 GiB      │
│ host RAM    0.2 GiB for token embeddings and buffers                         │
│                                                                              │
│ context   40960 tokens     layers   all 48 on the GPU                        │
│ KV cache  f16              runtime  llama.cpp                                │
│ speed     128-231 tok/s estimated                                            │
│                                                                              │
│ launch command                                                               │
│ llama-server -m ~/models/Qwen3-30B-A3B-Q4_K_M.gguf -c 40960 -ngl 49 -fa      │
│   on -np 1 --jinja                                                           │
│                                                                              │
│                                                                              │
╰──────────────────────────────────────────────────────────────────────────────╯
 v next view  a add to lock  b bench  c copy command  Esc back  ? all keys
```

**3 Serve**

```text
 loadmaster   1 Find    2 Library   [3 Serve]   4 History             ● serving
╭ endpoints · 2 models ──────────────────────────────────── ~/desk/models.lock ╮
│ ● serving   http://127.0.0.1:8080/v1                                         │
│ now         qwen3-30b-a3b generating · 42 tok/s · 2 requests · 3 waiting     │
│                                                                              │
│ STATE    NAME ("model" in a request) KIND   TOK/S 1ST TOK REQ WAIT  CPU  GPU │
│ ● ready  qwen3-30b-a3b               chat   ▶41.5  312 ms   2    3  87%  64% │
│ ○ idle   bge-m3                      embed      -       -   0    0    -    - │
╰ ▶ live, else the last answer · c copies a curl line ─────────────────────────╯
╭ [activity]  memory  entry ────────────────────────────────────── v next view ╮
│ 12:00:01  qwen3-30b-a3b  loading for a request · 6.0 GiB planned             │
│ 12:00:04  qwen3-30b-a3b  ready · loaded in 3.2 s                             │
│ 12:00:11  qwen3-30b-a3b  finished · 256 tokens · 41.2 tok/s                  │
│                                                                              │
│                                                                              │
│                                                                              │
│                                                                              │
│                                                                              │
│                                                                              │
│                                                                              │
│                                                                              │
│                                                                              │
╰──────────────────────────────────────────────────────────────────────────────╯
 Enter load  o unload  c copy curl  d stop  v next view  L log  ? all keys
```

**4 History**

```text
 loadmaster   1 Find    2 Library    3 Serve   [4 History]            ● serving
╭ usage ────────────────────────────────────────────────────── ← last 7 days → ╮
│ MODEL                   LOADED  LOADS  EVICTED    REQ       IN     OUT TOK/S │
│ total                    5h 0m      8        0    210   370200  120000  40.0 │
│ qwen3-30b-a3b           1h 40m      4        0     70   123400   40000  40.0 │
│ qwen3-8b                3h 20m      4        0    140   246800   80000  40.0 │
│                                                                              │
│                                                                              │
╰──────────────────────────────────────────────────────────────────────────────╯
╭ [requests]  tokens  memory  fingerprint · qwen3-8b ───────────── v next view ╮
│ requests per day, UTC                                                        │
│   60 ┤                                                                       │
│      ┤                                                            ████████   │
│      ┤                                                            ████████   │
│      ┤                                                  ████████  ████████   │
│   30 ┤                                                  ████████  ████████   │
│      ┤                                        ████████  ████████  ████████   │
│      ┤                                        ████████  ████████  ████████   │
│      ┤                              ████████  ████████  ████████  ████████   │
│      ┤                              ████████  ████████  ████████  ████████   │
│    0 └────────────────────────────────────────────────────────────────────── │
│       12-16                         12-19                         12-22      │
╰──────────────────────────────────────────────────────────────────────────────╯
 Enter open  ←→ range  v next view  ↑↓ select  ? all keys
```

#### 140x40

**1 Find**

```text
 loadmaster  [1 Find]   2 Library    3 Serve    4 History                                                       ● serving on 127.0.0.1:8080
 plan for RTX 3090, 23.5 GiB usable                                                           ←→ context auto   r runtime auto   g GPU auto
╭ search the Hub ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╮
│ / qwen coder                                                                                                                             │
╰──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
╭ models that run here ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╮
│ FIT       REPO                                                                              QUANT   PARAMS   SIZE   CTX    GPU     TOK/S │
│ ● GPU     bartowski/Qwen3-30B-A3B-GGUF                                                      Q4_K_M   30.5B   17.0   32k   19.0   128-231 │
│ ● GPU     unsloth/Qwen3-Coder-30B-A3B-Instruct-1M-GGUF                                      Q4_K_M   30.5B   18.0   32k   20.0   120-220 │
│ ◐ OFFLOAD ggml-org/gpt-oss-120b-GGUF                                                        Q4_K_M    117B   60.0   32k   62.0      8-14 │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
╰ 4 results of 40 repos · sizes in GiB ────────────────────────────────────────────────────────────────────────────────────────────────────╯
 ! rate limited by the Hub: set HF_TOKEN for more
 Enter quants  / search  c copy pull command  C copy plan command  ? all keys
```

**2 Library**

```text
 loadmaster   1 Find   [2 Library]   3 Serve    4 History                                                       ● serving on 127.0.0.1:8080
 plan for RTX 3090, 23.5 GiB usable                                                           ←→ context auto   r runtime auto   g GPU auto
╭ models · 2 of 2 ────────────────────────────────── s sort: fit · f show: all ╮╭ qwen3-30b-a3b ───────────────────────────────────────────╮
│ FIT       MODEL                        QUANT    SIZE   CTX   GPU    TOK/S    ││ ✓ Fits on RTX 3090                                       │
│ ● GPU     qwen3-30b-a3b                Q4_K_M   16.1   40k  20.7  128-231  ◆ ││                                                          │
│ ● GPU     qwen3-8b                     Q4_K_M    4.9   40k  11.3   98-136    ││ GPU memory  20.7 of 23.5 GiB                             │
│                                                                              ││ ██████████████████████████████████████▓▓▓▓▓▓▓▓▓▒++░░░░░░ │
│                                                                              ││ 0           5           10          15          23.5 GiB │
│                                                                              ││ █ weights 16.0  ▓ KV 3.8  ▒ compute 0.2                  │
│                                                                              ││ + headroom 0.8  ░ free 2.8 GiB                           │
│                                                                              ││                                                          │
│                                                                              ││ speed 128-231 tok/s estimated · b measures it            │
│                                                                              ││ context   40960 tokens                                   │
│                                                                              ││ layers    all 48 on the GPU                              │
│                                                                              ││ KV cache  f16                                            │
│                                                                              ││ runtime   llama.cpp                                      │
│                                                                              ││                                                          │
│                                                                              ││ launch command                                           │
│                                                                              ││ llama-server -m ~/models/Qwen3-30B-A3B-Q4_K_M.gguf       │
│                                                                              ││   -c 40960 -ngl 49 -fa on -np 1 --jinja                  │
│                                                                              ││                                                          │
│                                                                              ││                                                          │
│                                                                              ││                                                          │
│                                                                              ││                                                          │
│                                                                              ││                                                          │
│                                                                              ││                                                          │
│                                                                              ││                                                          │
│                                                                              ││                                                          │
│                                                                              ││                                                          │
│                                                                              ││                                                          │
│                                                                              ││                                                          │
│                                                                              ││                                                          │
│                                                                              ││                                                          │
│                                                                              ││                                                          │
│                                                                              ││                                                          │
│                                                                              ││                                                          │
│                                                                              ││                                                          │
│                                                                              ││                                                          │
╰ ◆ in models.lock · sizes in GiB ─────────────────────────────────────────────╯╰ Enter opens it ──────────────────────────────────────────╯
 Enter open  a add to lock  b bench  c copy command  Space mark  ? all keys
```

**2 Library, one model open**

```text
 loadmaster   1 Find   [2 Library]   3 Serve    4 History                                                       ● serving on 127.0.0.1:8080
 plan for RTX 3090, 23.5 GiB usable                                                           ←→ context auto   r runtime auto   g GPU auto
╭ qwen3-30b-a3b ───────────────────────────────────────────────────────────────────────────────────────────────────────────────── Esc back ╮
│ [Plan]  Explain  Layers  Speed                                                                                                           │
│                                                                                                                                          │
│ ✓ Fits on RTX 3090                                                                                                                       │
│                                                                                                                                          │
│ GPU memory  20.7 of 23.5 GiB                                                                                                             │
│ █████████████████████████████████████████████████████████████████████████████████████████████▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▒▒+++++░░░░░░░░░░░░░░ │
│ 0                            5                            10                           15                           20          23.5 GiB │
│ █ weights 16.0  ▓ KV 3.8  ▒ compute 0.2  + headroom 0.8  ░ free 2.8 GiB                                                                  │
│ host RAM    0.2 GiB for token embeddings and buffers                                                                                     │
│                                                                                                                                          │
│ context   40960 tokens     layers   all 48 on the GPU                                                                                    │
│ KV cache  f16              runtime  llama.cpp                                                                                            │
│ speed     128-231 tok/s estimated                                                                                                        │
│                                                                                                                                          │
│ launch command                                                                                                                           │
│ llama-server -m ~/models/Qwen3-30B-A3B-Q4_K_M.gguf -c 40960 -ngl 49 -fa                                                                  │
│   on -np 1 --jinja                                                                                                                       │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
╰──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
 v next view  a add to lock  b bench  c copy command  Esc back  ? all keys
```

**3 Serve**

```text
 loadmaster   1 Find    2 Library   [3 Serve]   4 History                                                       ● serving on 127.0.0.1:8080
╭ endpoints · 2 models ──────────────────────────────────────────────────────────────────────────────────────────────── ~/desk/models.lock ╮
│ ● serving   http://127.0.0.1:8080/v1                                                                                                     │
│ now         qwen3-30b-a3b generating · 42 tok/s · 2 requests · 3 waiting                                                                 │
│                                                                                                                                          │
│ STATE    NAME ("model" in a request)                                                             KIND   TOK/S 1ST TOK REQ WAIT  CPU  GPU │
│ ● ready  qwen3-30b-a3b                                                                           chat   ▶41.5  312 ms   2    3  87%  64% │
│ ○ idle   bge-m3                                                                                  embed      -       -   0    0    -    - │
╰ ▶ live, else the last answer · c copies a curl line ─────────────────────────────────────────────────────────────────────────────────────╯
╭ activity ──────────────────────────────────────────────────────────╮╭ memory ────────────────────────────────────────────────────────────╮
│ 12:00:01  qwen3-30b-a3b  loading for a request · 6.0 GiB planned   ││ GPU 0 · RTX 3090   7.0 of 24.0 GiB in use                          │
│ 12:00:04  qwen3-30b-a3b  ready · loaded in 3.2 s                   ││ AAAAAAAAAAAAAA:::::░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░ │
│ 12:00:11  qwen3-30b-a3b  finished · 256 tokens · 41.2 tok/s        ││ 0             5             10           15               24.0 GiB │
│                                                                    ││ A qwen3-30b-a3b   5.0 GiB measured, 6.0 planned                    │
│                                                                    ││ : other programs  2.0 GiB                                          │
│                                                                    ││ ░ free           17.0 GiB                                          │
│                                                                    ││ budget           22.0 GiB, 16.0 not planned yet                    │
│                                                                    ││                                                                    │
│                                                                    │╰────────────────────────────────────────────────────────────────────╯
│                                                                    │╭ entry · qwen3-30b-a3b ─────────────────────────────────────────────╮
│                                                                    ││ groups    desk                                                     │
│                                                                    ││ aliases   qwen                                                     │
│                                                                    ││ command   llama-server -c 40960 -ngl 49 -fa on -np 1 --jinja       │
│                                                                    ││ source    ~/models/Qwen3-30B-A3B-Q4_K_M.gguf                       │
│                                                                    ││                                                                    │
│                                                                    ││                                                                    │
│                                                                    ││                                                                    │
│                                                                    ││                                                                    │
│                                                                    ││                                                                    │
│                                                                    ││                                                                    │
│                                                                    ││                                                                    │
│                                                                    ││                                                                    │
│                                                                    ││                                                                    │
│                                                                    ││                                                                    │
│                                                                    ││                                                                    │
│                                                                    ││                                                                    │
│                                                                    ││                                                                    │
│                                                                    ││                                                                    │
╰────────────────────────────────────────────────────────────────────╯╰────────────────────────────────────────────────────────────────────╯
 Enter load  o unload  c copy curl  d stop  v next view  L log  ? all keys
```

**4 History**

```text
 loadmaster   1 Find    2 Library    3 Serve   [4 History]                                                      ● serving on 127.0.0.1:8080
╭ usage ────────────────────────────────────────────────────────────────────────────────────────────────────────────────── ← last 7 days → ╮
│ MODEL                                                                               LOADED  LOADS  EVICTED    REQ       IN     OUT TOK/S │
│ total                                                                                5h 0m      8        0    210   370200  120000  40.0 │
│ qwen3-30b-a3b                                                                       1h 40m      4        0     70   123400   40000  40.0 │
│ qwen3-8b                                                                            3h 20m      4        0    140   246800   80000  40.0 │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
│                                                                                                                                          │
╰──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
╭ [requests]  tokens  memory · qwen3-8b ──────────────────────────────────── v next view ╮╭ fingerprint ───────────────────────────────────╮
│ requests per day, 7 days to 2026-12-22 UTC                                             ││ memory       1.0 GiB peak, 1.0 mean            │
│   60 ┤                                                                                 ││ GPU memory   4.0 GiB peak, 4.0 mean            │
│      ┤                                                                  ▄▄▄▄▄▄▄▄▄      ││ planned      6.0 GiB, the peak was 67% of it   │
│      ┤                                                                  █████████      ││ CPU          53% peak, 52% mean                │
│      ┤                                                                  █████████      ││ GPU          80% peak, 80% mean                │
│      ┤                                                                  █████████      ││ load time    2.5 s                             │
│      ┤                                                                  █████████      ││ first token  100 ms                            │
│      ┤                                                       ▄▄▄▄▄▄▄▄▄  █████████      ││                                                │
│      ┤                                                       █████████  █████████      ││                                                │
│      ┤                                                       █████████  █████████      ││                                                │
│      ┤                                                       █████████  █████████      ││                                                │
│   30 ┤                                                       █████████  █████████      ││                                                │
│      ┤                                            ▄▄▄▄▄▄▄▄▄  █████████  █████████      ││                                                │
│      ┤                                            █████████  █████████  █████████      ││                                                │
│      ┤                                            █████████  █████████  █████████      ││                                                │
│      ┤                                            █████████  █████████  █████████      ││                                                │
│      ┤                                            █████████  █████████  █████████      ││                                                │
│      ┤                                 ▄▄▄▄▄▄▄▄▄  █████████  █████████  █████████      ││                                                │
│      ┤                                 █████████  █████████  █████████  █████████      ││                                                │
│      ┤                                 █████████  █████████  █████████  █████████      ││                                                │
│      ┤                                 █████████  █████████  █████████  █████████      ││                                                │
│      ┤                                 █████████  █████████  █████████  █████████      ││                                                │
│    0 └──────────────────────────────────────────────────────────────────────────────── ││                                                │
│       12-16                            12-19                            12-22          ││                                                │
╰────────────────────────────────────────────────────────────────────────────────────────╯╰────────────────────────────────────────────────╯
 Enter open  ←→ range  v next view  ↑↓ select  ? all keys
```

## Consequences

- The keys `5` and `6` go. `Enter` on a model, `o` in a set, `G` and `C` in the layer map, `o`, `d` and
  `L` in the clean-up, and `p` in the search have new keys. `docs/tui.md` lists each one.
- `$(lm tui)` still works, with `Q`.
- A change of a screen changes its snapshot, so a review sees the screen and not only the code.
