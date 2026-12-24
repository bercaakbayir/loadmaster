# Packaging

| What | File | Status |
|---|---|---|
| Release binaries, shell, PowerShell and Homebrew installers | `dist-workspace.toml` (cargo-dist) | used for every release since v0.3.0 (ADR 0006) |
| Docker (CUDA / CPU) | `docker/Dockerfile` | written for 0.4.0, **not yet built or run** |
| systemd | `systemd/loadmaster.service` | written for 0.4.0, **not yet tested** on a systemd host |
| AUR | `aur/PKGBUILD` | at 0.5.0, **not yet built** with makepkg; set `sha256sums` when the tag exists |

The systemd unit uses the `/etc/systemd/system` path in its install comment, but
`/usr/lib/systemd/system` (as the AUR package installs it) works the same.

## Where the state is kept

From 0.4.0, `loadmaster up` records usage and resources in a state database, `state.db` in
`$LOADMASTER_HOME` (default `~/.loadmaster`). `loadmaster history` and `loadmaster bench`
read and write the same file. The packaged service must keep that directory:

| Package | `LOADMASTER_HOME` | What keeps it |
|---|---|---|
| systemd | `/var/lib/loadmaster` | `StateDirectory=loadmaster`: systemd creates it for the service user and keeps it over restarts and upgrades |
| Docker | `/var/lib/loadmaster` | a named volume: `-v loadmaster-state:/var/lib/loadmaster`. Without one, each new container starts with an empty history |

`$LOADMASTER_STATE_DB` moves only the database. The runtime logs stay in
`$LOADMASTER_HOME/logs`. A test (`crates/loadmaster/tests/docs.rs`) checks that the unit and
the Dockerfile keep these paths.
