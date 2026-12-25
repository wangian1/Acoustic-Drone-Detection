#!/bin/bash
# Wait for the first install run ($1), store the extra thresholds, then test 2 s clips.
cd "$(dirname "$0")/.." || exit 1
while kill -0 "$1" 2>/dev/null; do sleep 5; done
uv run --no-sync python scripts/install_average.py > data/logs/install_average2.log 2>&1 || { echo "FAILED install"; exit 1; }
echo "$(date +%T) installed"
uv run --no-sync python scripts/two_seconds.py > data/logs/two_seconds.log 2>&1 || { echo "FAILED two_seconds"; exit 1; }
echo "$(date +%T) ALL DONE"
