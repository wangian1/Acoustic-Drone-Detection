#!/bin/bash
# Rumble filter comparison, start to finish. Resumable; each step is tried twice.
cd "$(dirname "$0")/.." || exit 1
export PYTHONUNBUFFERED=1
run() {
  for try in 1 2; do
    scripts/safe_run.sh uv run --no-sync python scripts/rumble_test.py "$@" && return
    echo "$(date +%T) attempt $try failed: $*"; sleep 20
  done
  echo "$(date +%T) GAVE UP on: $*"; exit 1
}
for s in 0 1 2; do for n in hp_ddl hp; do for k in 2 0 1 3 4; do run train $n $k $s; done; done; done
run final
echo "$(date +%T) ALL DONE"
