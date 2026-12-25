#!/bin/bash
# Run a heavy job in its own memory-limited box. If it uses too much memory,
# only the job is killed: tmux, the terminal and the rest of WSL carry on.
# Usage: scripts/safe_run.sh uv run --no-sync python scripts/two_seconds_full.py
# Limits can be changed: MEM=6G SWAP=1G scripts/safe_run.sh ...
[ $# -gt 0 ] || { echo "usage: $0 command [arguments]"; exit 2; }
exec systemd-run --user --scope --quiet --collect \
  -p MemoryMax="${MEM:-7G}" -p MemorySwapMax="${SWAP:-1G}" "$@"
