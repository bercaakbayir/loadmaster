# One screen for everything: `loadmaster tui`

`loadmaster tui` (`lm tui`) manages the models on this machine: what to download, what fits,
what runs, and what each model used. It shows the numbers of the other commands, from the same
code, and writes only what those commands write.

```bash
lm tui
lm tui --lock ~/desk/models.lock
lm tui --path ~/models            # an extra directory with model files
lm tui --pretend "rtx 4090"       # plan for hardware that you do not have
```

It needs a terminal of 60x16 or more, and reads well from 80x24. A terminal that is 130
columns wide or more shows its panels side by side. Without a terminal it exits with 3: for
scripts use `scan`, `plan`, `status` and `history` with `--json`.

There are four screens, in the order of the work: **1 Find** a model, keep it in the
**2 Library**, **3 Serve** it, and look at its **4 History**.

## The first minutes

Each screen says which key comes next, so you do not need this list.

1. The TUI starts on **Library**. With no model file here it says so: press `1` for **Find**.
2. Find lists the models that fit this machine, the best score first. You press nothing for it. The
   models show one by one while the search reads their headers. `/` searches for a name. `Enter` on a model shows its quants.
   `Enter` on a quant asks, and `y` downloads it.
3. Press `2` for **Library**. Select the model and press `a`. It goes into `models.lock`, with its
   context and flags frozen.
4. Press `3` for **Serve**, then `u`. The server starts on one OpenAI-compatible port.
5. Press `c`. It copies a `curl` line that asks the selected model. `Enter` loads the model now;
   a request loads it too.
6. Press `d`, then `y`, to stop the server.

The server is a process of its own. It goes on after you quit the TUI, and the TUI says so.
It also goes on when the terminal of the TUI closes.

## Every screen

- The **first line** has the four screens and what the server does, also when you look at another
  screen.
- The **second line**, in Find and Library, has the hardware that plans use and the settings of
  the plans, with their keys. It starts with `pretend` when `--pretend` is on.
- The **last line** has the keys of the open screen, the important ones first. `?` shows all of them.
- A panel with several **views** has their names in its title, the open one in brackets. `v` goes to
  the next one.

| Key | Does |
|---|---|
| `1` to `4`, `Tab`, `Shift-Tab` | Find, Library, Serve, History |
| `↑` `↓` `PgUp` `PgDn` | Select, or scroll |
| `Enter` | One step further: open, download, load. It never quits |
| `Esc` | Back. It never quits |
| `←` `→` | Find, Library: the context length to plan with, auto or 4k to 1M |
| `r`, `g` | Find, Library: the runtime; the GPUs |
| `R` | Read the model folders and the hardware again; in Find also search again |
| `K` | Stop a download, a bench, a test or a search |
| `m` | All messages of this session |
| `?` | All keys, the ones of the open screen first |
| `q`, `Ctrl-C` | Quit |

- Long work runs in the background: downloads, `bench`, `test`, hashing, checks. A line above the keys
  says what it does, how far it is and how to stop it. The screens stay usable.
- Plans use the hardware as it was at the last scan, so they do not change by themselves; `R`
  reads it again. The memory in use now is in the memory view of Serve.
- When you quit during such work, the TUI asks first and says what is lost. A download
  keeps its part on disk and resumes.
- SIGTERM, SIGHUP or a closed terminal end the TUI within a second, without a question. A download
  keeps its part on disk, a bench or a test stops its runtime, and the server goes on.
- Nothing is stopped, downloaded, linked or deleted on one key press. These actions ask a
  question, and only `y` is a yes. `Enter` is not. A search is the exception: `K` stops it at once,
  because nothing is lost.

## 1 Find

Find is a browser of what this machine can run. It opens with the popular models of the Hugging
Face Hub, of all types, as [`suggest`](suggest.md) `--kind all`. The search starts by itself when you
open Find for the first time, and runs in the background: each model shows when its header is
read. `K` stops it. `/` searches for a name. To open the quants of a model without a search, type
`hf://org/repo` or `ollama://name` after `/`.

- **The first list** reads 80 repos of the Hub. When fewer than 40 of them run here, it goes on by
  itself, up to 240 repos. The title says how many models show and how many repos were read:
  `65 shown · 80 read`.
- **More models**: press `↓`, `PgDn` or `End` at the end of the list. Find then reads 80 more repos.
- **The first search is the slow one.** It reads a part of each header, about 60 MB for 80 repos. The
  first models show after a few seconds. The parts stay on disk, and the next search needs only
  the new ones.
- **The list stays** until you quit, also when you go to another screen. `R`, or `/` and `Enter` with
  no text, searches again. The Hub's own list of models can be up to an hour old, as in `suggest`.
- **Other settings**: `←` `→`, `r` and `g` do not change a list that is on the screen. Press `R` to
  make it again with the new settings.
- **From the cache**: when an earlier session left results on disk, they show at once, and the line
  below the list says how old they are. The new results replace them when they arrive.
- **No network**: the screen says that the search failed and why. `Enter` tries again. With results from
  the cache the list stays, and `R` tries again.

### Types and filters

`v` shows the next type: `all`, `chat`, `vision`, `audio`, `embed`. The title of the list has them all,
with the open one in brackets. The models that are known already show at once, and a search in the
background adds more of that type. The KIND column says what each model is. The types are those of
`suggest --kind`: `audio` is speech input, and rerankers are in `embed`. Models that make speech,
music, images, video or 3D are not there, because loadmaster has no plan for them.

`f` opens the filters. `↑` `↓` go to a filter and `←` `→` change it. The list changes at once behind
the panel. The line above the list always shows the state of each filter, also with the panel
closed. `0` clears them all.

| Filter | Values | Searches again | `suggest` |
|---|---|---|---|
| type | all, chat, vision, audio, embed | yes | `--kind` |
| size in parameters | any, up to 4B, 4-12B, 12-30B, over 30B | no | `--size` |
| fit | all, runs here, all on the GPU, with offload | no | `--fit` |
| disk | all, has room | no | `--fits-disk` |
| quants of a model | the best one, every one | no | `--quants` |
| architecture | any, MoE only | no | `--moe` |
| speed | any, 10, 20, 40, 80 tok/s or more | no | `--min-tok-s` |
| publisher | known, anyone | yes | `--any-publisher` |
| order of the Hub | trending, downloads, newest | yes | `--sort` |

A filter that does not search only hides rows, and uses no network. A filter that searches keeps the
old list on the screen until new models arrive. When a filter hides every model, the list says
so.

### The list

The best [score](suggest.md) comes first. `s` changes what "best" means: `balanced`, `speed` or
`capability`, as `suggest --for`. The title of the list shows the choice. The new order comes at once,
without a new search. A model can then show another quant, the best one for that choice. For the selected model a panel shows the four parts of the
score as bars from 0 to 100 (fit, speed, context, capability) and how much each part weighs.

- **PARAMS**: a mixture-of-experts model has two numbers, `30.5B/3.4B`: all parameters, and those
  that one token uses.
- **TOK/S**: `~41-58` is an estimate. `61*` was measured on this machine with `bench`.
- **FIT**: `✗ DISK` is a model that is larger than the free disk space, which the line below the
  list shows. The panel says how much it needs.

Press `i` on a model in the Library to find lighter and stronger models than that one, as
`suggest --instead-of`. The panel shows the difference in memory, speed and capability. `Esc` goes
back to the Library.

`Enter` on a result opens its quants, as `pull --list`: score, size, fit or `✗` with the reason,
speed, the recommended one, and what is on disk.

`Enter` on a quant reads its size and header, then asks. The question names the files, the
bytes to download, the destination and the free disk space, and it says when the disk has no room. After a yes the download runs in
the background, and each file's sha256 is checked ([pull](pull.md)). Then the model is in the
Library. To resume a download that was stopped, choose the same quant again.

| Key | Does |
|---|---|
| `/` | Search, or a name |
| `Enter` | The quants of a model; download a quant; with no list, search |
| `v` | The next type of model |
| `f` | The filters. `↑` `↓` choose, `←` `→` change, `Esc` closes |
| `0` | Clear the type and all filters |
| `↓` at the end | Read more models |
| `s` | Best for: balanced, speed, capability |
| `R` | Search again |
| `K` | Stop the search |
| `c` | Copy the pull command |
| `C` | Copy the `loadmaster plan` command |

`loadmaster` downloads GGUF files. For a safetensors repo, `c` copies the `hf download` command.

## 2 Library

Every local model, planned at the context, runtime and GPUs of the second line. The panel shows
the plan of the selected model: the memory against the budget, the estimated speed, and whether it
is in `models.lock`. `◆` marks the models that are there.

The panel also has three lines about the model on this machine:

- **used**: the last request, how many a day, and the projects that sent them, in the last 30 days
  ([`history`](history.md)). Only requests through `loadmaster up` count.
- **on disk**: the bytes of its files, and what is free on that disk ([`disk`](lifecycle.md)).
- **tested**: the verdict and the day of the last [`test`](test.md).

| Key | Does |
|---|---|
| `Enter` | Open the model |
| `a` | Add to `models.lock` at this context, and with a split that you set by hand |
| `b` | Measure the real speed, as [`bench`](bench.md) |
| `t` | Test load, speed, tool calls and structured output, as [`test`](test.md) |
| `D` | Remove the files of the model, as [`rm`](lifecycle.md) |
| `i` | Find lighter and stronger models than this one |
| `c`, `Q` | Copy the launch command; quit and print it |
| `s`, `f`, `/` | Sort, show only what fits or only what is unused, filter by name |
| `Space`, then `C` | Mark two to four models, and compare them |
| `Space`, then `P` | Mark models, and plan the marked ones together |
| `U` | Clean up |

### One model

`Enter` opens the selected model. `v` goes to its next view, and `↑` `↓` to another model.

- **plan**: the verdict, the memory, the settings and the launch command.
- **explain** (`e` from the list): the full plan, as `plan --explain`.
- **layers** (`p` from the list): where each layer runs. `+` and `−` move one layer to the GPU or the CPU,
  `[` and `]` move the experts of an MoE layer, `>` and `<` move everything, and `0` goes back to the
  planner's split. Memory, speed and command follow. In the layer map each layer has two
  letters: `G0` is on the first GPU, `cp` on the CPU, and `g0` is on the GPU with its experts on the CPU. `a` adds the model with this split.
- **speed**: the estimate, and what the last `bench` measured.
- **test**: the sheet of the last `test`, with its date.

### Remove a model

`f` shows all models, the ones that run, the ones that fit on the GPU, and the ones with no request
in the last 30 days. For these, the line below the list says how many bytes they have on disk.

`D` looks at the disk first, and then shows each file that goes, each file that stays because another
model needs it, and the bytes that are free after it. Only `y` deletes. There is no undo. A model that
the server has loaded, or that is in `models.lock`, is refused with the reason: take it out of
`models.lock` in Serve with `x` `x` first. If a file changes while the question is open, nothing goes.

### Compare models

Mark two to four models with `Space` and press `C`. The table has the rows of [`compare`](compare.md),
at one context for all models. `←` and `→` change that context.

```text
╭ compare · 2 models ────────────────────────── at ctx 40k ╮╭ chart ───────────────────────────────╮
│              A Qwen3 8B        B Gemma 3 12B It          ││                speed                 │
│ parameters   8.2 B             11.8 B                    ││                 ⢀A⠦⣀                 │
│ active       8.2 B             11.8 B                    ││ tool calls   ⡀⡠⠔⠁ ⠁ ⠉⠒⢄⡀     memory  │
│ quant        Q4_K_M            Q4_K_M                    ││          ⡀ ⢀⠔⠊   B⠁    ⠈⠑⠢⣀          │
│ trained ctx  40960             131072                    ││        ⠂ ⡠⠒⠁      ⠓⠢  ⣀    ⠉⠒⢄⡀      │
│ file size    4.9 GiB ✓         7.7 GiB                   ││    ⠄ ⠁⢀⠔⠉         ⠁    ⠉⠁ ⠠⢄⣀ ⠈⠑⠢A   │
│ memory       11.7 GiB ✓        12.8 GiB                  ││  ⡁⠂A⣀⠔⠉           ⠁            ⠒B⡄⢹  │
│  on the GPU  11.3 GiB          12.2 GiB                  ││  ⡀  ⠱⡀⠄           ⠁          ⠠ ⠈⠸ ⢸  │
│ fit          GPU               GPU                       ││  ⡀   ⠘⡄ ⠁ ⠄       ⠁      ⠠ ⠈   ⢀  ⢸  │
│ tok/s        112               ~73-101                   ││  ⡀    ⠘⢄    ⠂ ⡀   ⠁  ⢀ ⠐       ⠞  ⢸  │
│ first token  48 ms             not tested                ││  ⡀     ⠈⢆       ⠂ ⠁⠐          ⢀   ⢸  │
│ load time    3.2 s             not tested                ││  ⡀      ⠈⢆      ⠄ ⡁⠠         ⢀⠇   ⢸  │
│ tool calls   part 5/6          not tested                ││  ⡀       BA⡀⠄ ⠁   ⡀  ⠈ ⠠          ⢸  │
│ structured   pass 3/3          not tested                ││  ⡀      ⡀ ⠱⠈⠉⠒⠒⠤⢄A⡀      ⠐ B⢠⠃    ⢸  │
│ requests 30d -                 -                         ││  ⡀  ⡀ ⠂    ⠁      ⠉⠉⠒⠒⠢⠤⢄⣀⣀⡠⠊⠐ ⢀  ⢸  │
│                                                          ││  ⡀⠄         ⠰⡀    ⡀        ⠉⠉⠑⠒⠢⠤A⣸  │
│ ✓ is the better value · ~ is an estimate                 ││   ⠁ ⠄        ⠑    ⡀    ⢀⠤⠂    ⢀ ⠐    │
│ speed has no mark, because not every model has a         ││       ⠁ ⡀     ⠠⡀  ⡀    ⠁    ⠠        │
│   measured one; the chart axis uses the estimates        ││ capability⠂ ⡀  ⠙  ⡀ ⢀⠔  ⠠ file size  │
│ not tested: B · Esc goes back, and t tests the selected  ││               ⠄  B⡀⠐⠁ ⠈              │
│   model                                                  ││               context                │
│                                                          ││                                      │
│                                                          ││ A ───── Qwen3 8B                     │
│                                                          ││ B ── ── Gemma 3 12B It · not tested: │
│                                                          ││         tool calls                   │
╰──────────────────────────────────────────────────────────╯╰ further out is better ───────────────╯
```

The spider chart has six axes: speed, memory, file size, context, capability and tool calls. Further
out is better on each axis, so a small file is far out on `file size`. The chart shows the
models against each other: its values do not compare with those of another set of models.

- Each model has a letter, a line style and a colour. The legend has all three.
- A model that has no value on an axis has no line to it, and the legend says `not tested`. It is
  never drawn as 0. `t` in the list tests a model.
- The chart needs a terminal of 100x24. A smaller one shows the table and the legend.

### Several models together

`P` shows the combined budget of the marked models, as [`plan A B`](co-residency.md). `O` lets a
model move layers to the CPU to make room. `w` writes the set to `models.lock` as a group. A model
that is new there is hashed first, which reads the whole file.

### Clean up

- `n` compares the models in `models.lock` with their source, as [`outdated`](lockfile.md#outdated).
  `Enter` on a changed model opens its quants, to download the new file, and `e` shows what
  changed. Then run `loadmaster plan --update NAME`, which takes the new file into `models.lock`.
- `i` looks for model files that are on disk more than once, as [`gc`](lifecycle.md). It hashes
  files of equal size and changes nothing.
- `Space` chooses an extra copy, `A` all of them. `H` replaces the chosen copies with hard
  links. `D` deletes them. Both first show each file with its size and what stays. The copy
  that stays cannot be chosen, and a file that changed since the search is left alone.

## 3 Serve

The panel **endpoints** has what a client needs: the base URL, and for each model of
`models.lock` the name to send as `"model"`, its kind (`chat`, `embed`, `vision`) and its state.
The line `now` says what the server does, as the live line of `up`. For each model there is also
tok/s (`▶` while it answers, else of the last answer), time to first token, requests at the model
(`REQ`) and in the queue (`WAIT`), and CPU and GPU use. A `-` is a number that is not known: a
request without `"stream": true` has no live speed and no time to first token.

Below it are four views, side by side on a wide terminal:

- **activity**: the events that `up` prints, in the same words.
- **memory**: each model, other programs, free, and the budget. Without a server it is the
  memory of the GPUs and the RAM now.
- **entry**: the selected model: its error if it failed, its split, context, port, groups, the projects
  that call it, and command.
- **projects**: the requests, errors and generated tokens of each project at each model since the server
  started, and the time of its last answer.

| Key | Does |
|---|---|
| `u` | Start the server. With groups in `models.lock` it asks which one to load |
| `c` | Copy a `curl` line that asks the selected model |
| `Enter` | Load the selected model |
| `o` | Unload it. It asks first when the model is answering |
| `d` | Stop the server, after a yes. Running answers may finish first ([how it stops](stop.md)) |
| `d` again | Stop at once, after a yes. This works for a server that this TUI started |
| `v` | The next view |
| `PgUp` `PgDn` `End` | Older and newer activity |
| `L` | The model's log |
| `x` `x` | Remove the entry from `models.lock`. The model file stays |

The TUI also shows a server that you started in another terminal. When a server does not
start, its output opens. It is also in `~/.loadmaster/logs/up.log`.

## 4 History

What each model served and used, as [`history`](history.md). `←` and `→` choose the last 24 hours,
7, 30 or 90 days. `Enter` shows one model by hour or by day, and its loads and unloads.

The panel below shows the selected model, or `total` for all of them. `v` goes to its next view:

- **requests**: how many per hour or per day (UTC).
- **tokens**: `█` generated and `▒` prompt, one on the other.
- **memory**: the highest use in GiB. It is the GPU memory when the server could measure it.
- **fingerprint**: memory, CPU, GPU and load time against the plan. A wide terminal shows it beside the chart.

`p` shows who used which model, as `history --by project`: requests, requests a day, errors, tokens and
the last use. `p` or `Esc` goes back to the models.

A long range on a narrow terminal has several days in one column, and the line above the chart
says how many. The server writes its numbers to the database every 10 seconds. Requests that are
not there yet are added from the running server, so an answer shows here after about 2 seconds.

## The memory bar

One bar shows memory on all screens. Below it are a scale in GiB and a legend with the sizes.

| Character | Is |
|---|---|
| `█` `▓` `▒` | Weights, KV cache, compute buffers |
| `#` `+` | The projector of a vision model; headroom |
| `=` | Weights, KV cache and buffers together, for a plan over several GPUs |
| `A` `B` `C` | The loaded models |
| `:` | Other programs |
| `░` | Free |

## Only on the command line

`import` (a llama-swap configuration), `probe` (tool-call conformance) and `report` (a plan
against a real load, for an issue) are not in the TUI.

## Without colour

`NO_COLOR` and `--color never` work. Bars, charts and the layer map use a character per part, and
the selected row is shown in reverse. On a terminal that does not announce 24-bit colour
(`COLORTERM=truecolor`), the TUI uses the 256-colour palette.

## From the six old screens

Before 0.5.0 the TUI had six screens: Models, Served, Hub, Layers, History, Upkeep. This is where
each key went ([ADR 0042](decisions/0042-tui-layout.md)).

| Old screen | Old key | Feature | New place | New key |
|---|---|---|---|---|
| All | `1` to `6` | Go to a screen | All | `1` to `4` |
| All | `Tab`, `Shift-Tab` | Next, previous screen | All | `Tab`, `Shift-Tab` |
| All | `←` `→` | Context length | Find, Library | `←` `→` |
| All | `r` | Runtime | Find, Library | `r` |
| All | `g` | GPU | Find, Library | `g` |
| All | `R` | Read the folders and the hardware again | All | `R` |
| All | `K` | Stop work in the background | All | `K` |
| All | `m` | Messages | All | `m` |
| All | `?` | Keys | All | `?` |
| All | `Esc` | Back | All | `Esc` |
| All | `q`, `Ctrl-C` | Quit | All | `q`, `Ctrl-C` |
| All | header | Memory of the GPUs and the RAM | Serve, memory view | `v` |
| Models | `↑` `↓` `PgUp` `PgDn` `Home` `End` | Select | Library | `↑` `↓` `PgUp` `PgDn` `Home` `End` |
| Models | `s` | Sort | Library | `s` |
| Models | `f` | Show all, runnable, on GPU | Library | `f` |
| Models | `/` | Filter by name | Library | `/` |
| Models | `e` | The full plan | Library, Explain view | `e` |
| Models | `a` | Add to `models.lock` | Library, list and detail | `a` |
| Models | `c` | Copy the launch command | Library, list and detail | `c` |
| Models | `p` | Layer map | Library, Layers view | `p` |
| Models | `b` | Bench | Library, list and detail | `b` |
| Models | `Space` | Mark a model | Library | `Space` |
| Models | `P` | Plan the marked models together | Library | `P` |
| Models | `Enter` | Quit and print the launch command | Library | `Q` |
| Models | plan panel | Verdict, memory, facts, launch command, warnings | Library, Plan view | `Enter` |
| Models | plan panel | The measured speed next to the estimate | Library, Speed view | `v` |
| Set | `o` | CPU offload | Library, set | `O` |
| Set | `w` | Write a group | Library, set | `w` |
| Layers | `+` `−` | Move one layer | Library, Layers view | `+` `−` |
| Layers | `[` `]` | Move experts | Library, Layers view | `[` `]` |
| Layers | `G` | Everything on the GPU | Library, Layers view | `>` |
| Layers | `C` | Everything on the CPU | Library, Layers view | `<` |
| Layers | `0` | The split of the planner | Library, Layers view | `0` |
| Layers | `a`, `c`, `e` | Add, copy, explain, with this split | Library, detail | `a`, `c`, `e` |
| Upkeep | `6` | Open the clean-up | Library, clean-up | `U` |
| Upkeep | `o` | Look for newer files | Library, clean-up | `n` |
| Upkeep | `d` | Look for identical files | Library, clean-up | `i` |
| Upkeep | `Space`, `A` | Choose copies | Library, clean-up | `Space`, `A` |
| Upkeep | `L` | Replace by hard links | Library, clean-up | `H` |
| Upkeep | `D` | Delete copies | Library, clean-up | `D` |
| Upkeep | `Enter` | The quants of a changed model | Library, clean-up | `Enter` |
| Upkeep | `e` | The details of a changed model | Library, clean-up | `e` |
| Hub | `/` | Search, or a `hf://` or `ollama://` name | Find | `/` |
| Hub | `Enter` | Popular models, quants, download | Find | `Enter` |
| Hub | `c` | Copy the pull command | Find | `c` |
| Hub | `p` | Copy the plan command | Find | `C` |
| Served | `u` | Start the server, with a group | Serve | `u` |
| Served | `Enter` | Load the model | Serve | `Enter` |
| Served | `o` | Unload the model | Serve | `o` |
| Served | `d` | Stop the server; again: at once | Serve | `d` |
| Served | `v` | Next panel | Serve | `v` |
| Served | `PgUp` `PgDn` `End` | Older and newer activity | Serve | `PgUp` `PgDn` `End` |
| Served | `L` | The log of the model | Serve | `L` |
| Served | `x` `x` | Remove from `models.lock` | Serve | `x` `x` |
| Served | table | State, speed, first token, requests, queue, CPU, GPU | Serve, endpoints | on the screen |
| Served | table | Memory measured and planned | Serve, memory view | `v` |
| Served | table | Runtime, context, port, restarts, warm, verify | Serve, entry view | `v` |
| History | `←` `→` | Range | History | `←` `→` |
| History | `Enter` | One model by hour or day, and its loads | History | `Enter` |
| History | fingerprint | Memory, CPU, GPU, load time against the plan | History, fingerprint view | `v` |
