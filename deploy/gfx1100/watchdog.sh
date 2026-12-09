#!/bin/bash
# Restarts qwen4-serve with K/V parking off if loom-serve's resident host memory
# passes LIMIT_PERCENT of host RAM (default 40, above the 35% parking budget).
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
      echo "$(date -Is) loom-serve rss ${rss} kB over ${LIMIT_KB} kB; parking off, restarting" >> $S/watchdog.log
      for f in $S/deploy-s0.json $S/deploy-s1.json; do
        python3 -I -c 'import json,sys
p=sys.argv[1]; d=json.load(open(p))
for k in ("spill_directory","spill_ram_bytes","spill_file_prefix"): d["definition"].pop(k,None)
json.dump(d,open(p,"w"),indent=2)' "$f"
      done
      systemctl --user restart qwen4-serve
    fi
  fi
  sleep 30
done
