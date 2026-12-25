#!/bin/sh
# The unit tests of the TUI start this as `loadmaster` and as `llama-server`: it runs their
# own test binary, which then acts as the program (`stand_in` in src/cmd/tui/tests.rs). One
# file for all of them: macOS checks each new script before its first run, which can take
# minutes.
case "$1" in
up) ;;
*) set -- __fake-runtime --speed 1830,41.2 "$@" ;;
esac
LM_TUI_TEST_ARGS=$(printf '%s\037' "$@")
export LM_TUI_TEST_ARGS
exec "$LM_TUI_TEST_EXE" cmd::tui::tests::stand_in --exact --nocapture
