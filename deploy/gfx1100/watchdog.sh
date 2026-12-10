#!/bin/bash
# Restarts qwen4-serve if loom-serve's resident host memory passes LIMIT_PERCENT
# of host RAM (default 40, above the 35% parking budget), saving its status,
# metrics and memory first. Parking is never turned off.
# Runs as the qwen4-watchdog user unit.
set -u
S=$HOME/qwen4/service
LIMIT_KB=$(( $(awk '/^MemTotal:/{print $2}' /proc/meminfo) * ${LIMIT_PERCENT:-40} / 100 ))
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
while true; do
  pid=$(systemctl --user show -p MainPID --value qwen4-serve)
  if [ -n "$pid" ] && [ "$pid" != 0 ]; then
    rss=$(awk '/^VmRSS:/{print $2}' /proc/$pid/status 2>/dev/null || echo 0)
    if [ "${rss:-0}" -gt "$LIMIT_KB" ]; then
      echo "$(date -Is) loom-serve rss ${rss} kB over ${LIMIT_KB} kB; restarting" >> $S/watchdog.log
      t=$(date +%Y%m%dT%H%M%S)
      curl -s -m 10 http://127.0.0.1:8001/v1/status > $S/status.$t.json
      curl -s -m 10 http://127.0.0.1:8001/metrics > $S/metrics.$t.txt
      grep -E "^(Vm|Rss)" /proc/$pid/status > $S/memory.$t.txt
      systemctl --user reset-failed qwen4-serve 2>/dev/null
      systemctl --user restart qwen4-serve
    fi
  fi
  sleep 30
done
