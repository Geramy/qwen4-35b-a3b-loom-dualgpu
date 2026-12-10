#!/bin/bash
# Every 30 s, per replica: restart it if any shard reports a failed registration or
# phase (a ring whose peer died emits garbage until restarted), and restart it with
# K/V parking off if its loom-serve's resident host memory passes LIMIT_PERCENT of
# host RAM (default 42, above each replica's 40% parking budget).
set -u
S=$HOME/qwen4/service
LIMIT_KB=$(( $(awk '/^MemTotal:/{print $2}' /proc/meminfo) * ${LIMIT_PERCENT:-42} / 100 ))
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
while true; do
  for r in a b; do
    pid=$(systemctl --user show -p MainPID --value qwen4-serve@$r)
    [ -n "$pid" ] && [ "$pid" != 0 ] || continue
    port=$(sed -n 's/^PORT=//p' $S/$r/env)
    if curl -s -m 10 "http://127.0.0.1:$port/v1/status" | python3 -I -c 'import json,sys
d=json.load(sys.stdin)["data"]
sys.exit(0 if any(m["loom"].get("registration")=="failed" or (m["loom"].get("status") or {}).get("phase")=="failed" for m in d) else 1)' 2>/dev/null; then
      echo "$(date -Is) replica $r reports a failed shard; restarting" >> $S/watchdog.log
      systemctl --user restart qwen4-serve@$r
      continue
    fi
    rss=$(awk '/^VmRSS:/{print $2}' /proc/$pid/status 2>/dev/null || echo 0)
    if [ "${rss:-0}" -gt "$LIMIT_KB" ]; then
      echo "$(date -Is) replica $r loom-serve rss ${rss} kB over ${LIMIT_KB} kB; parking off, restarting" >> $S/watchdog.log
      for f in $S/$r/deploy-s0.json $S/$r/deploy-s1.json; do
        python3 -I -c 'import json,sys
p=sys.argv[1]; d=json.load(open(p))
for k in ("spill_directory","spill_ram_percent","spill_ram_bytes","spill_disk_percent","spill_disk_bytes","spill_file_prefix"): d["definition"].pop(k,None)
json.dump(d,open(p,"w"),indent=2)' "$f"
      done
      systemctl --user restart qwen4-serve@$r
    fi
  done
  sleep 30
done
