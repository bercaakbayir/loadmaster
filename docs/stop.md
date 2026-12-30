# How `lm up` stops

Press Ctrl-C, run `lm down`, or send SIGTERM. All three do the same:

1. `up` refuses new requests. Requests that wait in the queue get a 503 `shutting_down`.
2. Models that answer nobody are unloaded.
3. Running responses get 5 seconds to finish. The screen shows the time that is left.
4. A response that still runs after that is cut. The client sees a broken connection.
5. Each runtime is asked to end (SIGTERM). One that does not end in 3 seconds is killed.

```console
18:42:07  loadmaster     stopping · Ctrl-C · waits up to 5 s for 1 response · a second Ctrl-C stops at once
18:42:12  loadmaster     5 s are over · 1 response cut
18:42:12  llama3.2:1b    unloading · the server stops
loadmaster: stopped
```

An idle server stops in well under a second. The longest normal stop is about 8 seconds.

**To stop at once**, press Ctrl-C a second time. Responses are cut and every runtime is killed.

| What happens to `lm up` | What it does | Runtimes left behind |
|---|---|---|
| Ctrl-C, `lm down`, SIGTERM | the steps above | none |
| A second Ctrl-C or SIGTERM, or Ctrl-\ | stops at once | none |
| The terminal is closed | the steps above. Under `nohup` it goes on | none |
| `kill -9` (SIGKILL), or the out-of-memory killer | nothing: no program can react to it | **yes** |

## After `kill -9`

The runtimes go on and keep their memory. To find and stop them:

1. List them with their ids: `pgrep -fl llama-server` (or `vllm`).
2. Check that each one is yours. `lm up` starts a runtime with `--host 127.0.0.1 --port`
   at the end of its command. `pgrep` also lists servers that you started by hand.
3. Stop one: `kill <id>`.

Under systemd (the unit in `packaging/systemd/`) and in a container, they end with the unit or
the container.

On Windows a runtime cannot be asked to end, so step 5 kills it directly.

The decisions behind this are in [ADR 0031](decisions/0031-stop.md).
