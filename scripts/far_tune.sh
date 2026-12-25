#!/bin/bash
# Gentler distance training, start to finish. One process per model, so memory
# is released in between; each step is tried twice. Finished work is skipped.
cd "$(dirname "$0")/.." || exit 1
export PYTHONUNBUFFERED=1
run() {
  for try in 1 2; do
    scripts/safe_run.sh uv run --no-sync python scripts/far_tune.py "$@" && return
    echo "$(date +%T) attempt $try failed: $*"; sleep 20
  done
  echo "$(date +%T) GAVE UP on: $*"; exit 1
}
for s in 0 1; do for n in few few_own_noise more; do for k in 0 1 3 4; do run train $n $k $s; done; done; done
run choose
w=$(cat data/processed/far_tune/winner.txt)
if [ "$w" = none ]; then echo "$(date +%T) ALL DONE: no setting qualified"; exit 0; fi
for s in 0 1 2; do for k in 2 0 1 3 4; do run train "$w" $k $s; done; done
run final
echo "$(date +%T) ALL DONE"
