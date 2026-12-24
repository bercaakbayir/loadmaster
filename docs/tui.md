# One screen for everything: `loadmaster tui`

`loadmaster tui` (`lm tui`) manages the models on this machine: what fits, what runs, what to
download, and what to clean up. It shows the numbers of the other commands, from the same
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

## The first minutes

1. The **Models** screen lists every model file that `scan` finds. Select one.
2. Press `a`. The model goes into `models.lock`, with its context and flags frozen.
3. Press `2` for **Served**, then `u`. The server starts on one OpenAI-compatible port.
4. Send a request, or press `Enter` to load the selected model now.
5. Press `d`, then `y`, to stop the server.

The server is a process of its own. It goes on after you quit the TUI, and the TUI says so.

## Everywhere

| Key | Does |
|---|---|
| `1` to `6`, `Tab` | Models, Served, Hub, Layers, History, Upkeep |
| `←` `→` | The context length to plan with: auto, 4k to 1M |
| `r`, `g` | The runtime; the GPUs |
| `R` | Read the model folders and the hardware again |
| `K` | Stop a download, a bench or a search |
| `m` | All messages of this session |
| `?` | All keys |
| `Esc` | Back. It never quits |
| `q`, `Ctrl-C` | Quit |

- Long work runs in the background: downloads, `bench`, hashing, checks. A line above the keys
  says what it does, how far it is and how to stop it. The screens stay usable.
- `RAM` in the header is the free memory now. Plans use the hardware as it was at the last
  scan, so they do not change by themselves; `R` reads it again.
- When you quit during such work, the TUI asks first and says what is lost. A download
  keeps its part on disk and resumes.
- Nothing is stopped, downloaded, linked or deleted on one key press. These actions ask a
  question, and only `y` is a yes. `Enter` is not.

## Models

Every local model, planned at the current context, runtime and GPUs. The panel shows the
memory footprint against the budget, the estimated speed, and the launch command.

| Key | Does |
|---|---|
| `a` | Add to `models.lock` at this context |
| `e` | The full plan, as `plan --explain` |
| `c`, `Enter` | Copy the launch command; quit and print it |
| `p` | The Layers screen for this model |
| `s`, `f`, `/` | Sort, show only what fits, filter by name |
| `b` | Measure the real speed, as [`bench`](bench.md) |
| `Space`, then `P` | Mark models, and plan the marked ones together |

After a `bench`, the panel shows the measured speed next to the estimate, also in the next
session.

`P` shows the combined budget, as [`plan A B`](co-residency.md). `o` lets a model move layers to
the CPU to make room. `w` writes the set to `models.lock` as a group. A model that is new
there is hashed first, which reads the whole file.

## Served

The entries of `models.lock`, and the server, live:

- One line says what the server does now, as the live line of `up`.
- For each model: its state, tok/s (`▶` while it answers, else of the last answer), time to
  first token, requests at the model (`REQ`) and in the queue (`WAIT`), CPU and GPU use, and
  memory measured (`MEM`) and planned (`PLAN`). A `-` is a number that is not known: a request
  without `"stream": true` has no live speed and no time to first token.
- **activity**: the events that `up` prints, in the same words.
- **memory**: the `MEMORY` bar of `status`: each model, other programs, free, and the budget.
- **entry**: the command, the groups, and the CPU/GPU split of the selected model.

| Key | Does |
|---|---|
| `u` | Start the server. With groups in `models.lock` it asks which one to load |
| `Enter` | Load the selected model |
| `o` | Unload it. It asks first when the model is answering |
| `d` | Stop the server, after a yes. Running answers may finish first ([how it stops](stop.md)) |
| `d` again | Stop at once, after a yes. This works for a server that this TUI started |
| `v` | The next panel, on a small terminal |
| `PgUp` `PgDn` | Older and newer activity |
| `L` | The model's log |
| `x` `x` | Remove the entry from `models.lock`. The model file stays |

The TUI also shows a server that you started in another terminal. When a server does not
start, its output opens. It is also in `~/.loadmaster/logs/up.log`.

## Hub

`/` searches the Hugging Face Hub for models that run on this machine, as
[`suggest`](suggest.md). `Enter` with no search shows trending models.

`Enter` on a result opens its quants, as `pull --list`: size, fit or `✗` with the reason,
estimated speed, the recommended one, and what is on disk. To open a list without a
search, type `hf://org/repo` or `ollama://name` after `/`.

`Enter` on a quant reads its size and header, then asks. The question names the files, the
bytes to download, the destination and the free disk space. After a yes the download runs in
the background, and each file's sha256 is checked ([pull](pull.md)). Then the model is in the
Models table. To resume a download that was stopped, choose the same quant again.

`loadmaster` downloads GGUF files. For a safetensors repo, `c` copies the `hf download` command.

## Layers

Where each layer of the selected model runs. `+` and `−` move one layer to the GPU or the CPU,
`[` and `]` move the experts of an MoE layer, `G` and `C` move everything, and `0` goes back to the
planner's split. Memory, speed and command follow. `a` adds the model with this split.

## History

What each model served and used, as [`history`](history.md). `←` and `→` choose the last 24 hours,
7, 30 or 90 days. The panel shows the fingerprint of the selected model against its plan.
`Enter` shows one model by hour or by day, and its loads and unloads.

## Upkeep

- `o` compares the models in `models.lock` with their source, as [`outdated`](lockfile.md#outdated).
  `Enter` on a changed model opens its quants, to download the new file. Then run
  `loadmaster plan --update NAME`, which takes the new file into `models.lock`.
- `d` looks for model files that are on disk more than once, as [`gc`](lifecycle.md). It hashes
  files of equal size and changes nothing.
- `Space` chooses an extra copy, `A` all of them. `L` replaces the chosen copies with hard
  links. `D` deletes them. Both first show each file with its size and what stays. The copy
  that stays cannot be chosen, and a file that changed since the search is left alone.

## Only on the command line

`import` (a llama-swap configuration), `probe` (tool-call conformance) and `report` (a plan
against a real load, for an issue) are not in the TUI.

## Without colour

`NO_COLOR` and `--color never` work. Bars, meters and the layer map use a character per part, and
the selected row is shown in reverse. On a terminal that does not announce 24-bit colour
(`COLORTERM=truecolor`), the TUI uses the 256-colour palette.
