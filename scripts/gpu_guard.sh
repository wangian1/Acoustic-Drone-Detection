#!/bin/bash
# Logs GPU health every 20 s and pauses our training if the GPU gets hot.
# Usage: gpu_guard.sh [pause at C] [resume at C] [PID to follow; stop when it ends]
# RTX 5070 limits: 84 C max operating, 86 C slowdown, 89 C shutdown.
cd "$(dirname "$0")/.." || exit 1
HOT=${1:-78}; COOL=${2:-62}; FOLLOW=$3; LOG=data/logs/gpu.csv; EV=data/logs/gpu_events.log
JOBS='python.* scripts/(average_small|install_average|two_seconds|two_seconds_full|far_test|far_tune|ddl_test|rumble_test|wsu_test|improve_small|run_extra|range_curve|false_alarms)\.py'
paused=0; hot=0; bad=0
say() { echo "$(date '+%F %T') $*" >> $EV; }
resume() { pkill -CONT -f "$JOBS"; paused=0; }
trap '[ $paused = 1 ] && resume; say "guard stopped"; exit' EXIT INT TERM
[ -f $LOG ] || echo "time,temp_c,fan_pct,power_w,util_pct,mem_mib,heat_slowdown,paused" > $LOG
say "guard started: pause at $HOT C, resume at $COOL C"
while [ -z "$FOLLOW" ] || kill -0 "$FOLLOW" 2>/dev/null; do
  r=$(timeout 15 nvidia-smi --query-gpu=temperature.gpu,fan.speed,power.draw,utilization.gpu,memory.used,clocks_event_reasons.hw_thermal_slowdown --format=csv,noheader,nounits | tr -d ' ')
  t=${r%%,*}
  if [[ $t =~ ^[0-9]+$ ]]; then
    bad=0; echo "$(date '+%F %T'),$r,$paused" >> $LOG
    if (( t >= HOT )); then hot=$((hot + 1)); else hot=0; fi
    # Two hot readings in a row, or one very hot one.
    if (( paused == 0 && (hot >= 2 || t >= HOT + 4) )); then
      pkill -STOP -f "$JOBS"; paused=1; say "PAUSED training at $t C"
    elif (( paused == 1 && t <= COOL )); then resume; say "resumed training at $t C"; fi
  else
    bad=$((bad + 1)); say "could not read the GPU ($bad)"
    # No reading for a minute: pause rather than run blind.
    (( bad == 3 && paused == 0 )) && { pkill -STOP -f "$JOBS"; paused=1; say "PAUSED: GPU not readable"; }
  fi
  sleep "${EVERY:-20}"
done
