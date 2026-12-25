#!/bin/bash
# Remaining experiments in order; stops at the first failure. Safe to rerun:
# finished trainings are cached and reused.
cd "$(dirname "$0")/.." || exit 1
L=data/logs
step() { echo "$(date +%T) start $1"; shift; "$@" || { echo "$(date +%T) FAILED: $*"; exit 1; }; }
py() { log=$1; shift; uv run --no-sync python "$@" > "$L/$log.log" 2>&1; }
step "AST with noise" py noise scripts/run_extra.py noise
step "small models, part 2" py small scripts/improve_small.py
step "distance test" py range_v2 scripts/range_curve.py _v2
step "false-alarm test" py false_alarms_v2 scripts/false_alarms.py _v2
echo "$(date +%T) ALL DONE"
