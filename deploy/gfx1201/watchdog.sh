#!/bin/bash
# Every 30 s, per replica: restart it if any shard reports a failed registration or
# phase (a ring whose peer died emits garbage until restarted) or a request running
# longer than STALL_SECONDS (default 900; a wedged ring never finishes one) or a
# queue that waited QUEUE_STALL_SECONDS (default 180) with nothing running or the shard idle,
# saving its status and metrics first, and restart it the same way if its
# unreclaimable memory (cgroup anon + shmem + kernel, which counts pinned host
# buffers that VmRSS can miss) passes LIMIT_PERCENT of the container's memory
# limit (default 42: each replica parks up to 40% and needs a few GB besides).
# Parking is never turned off.
set -u
S=$HOME/qwen4/service
total=$(cat /sys/fs/cgroup/memory.max 2>/dev/null)
case "$total" in ''|max) total=$(( $(awk '$3=="MemTotal:"{s+=$4} END{print s}' /sys/devices/system/node/node*/meminfo) * 1024 ));; esac
LIMIT_KB=$(( total / 1024 * ${LIMIT_PERCENT:-42} / 100 ))
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
while true; do
  for r in a b; do
    pid=$(systemctl --user show -p MainPID --value qwen4-serve@$r)
    [ -n "$pid" ] && [ "$pid" != 0 ] || continue
    port=$(sed -n 's/^PORT=//p' $S/$r/env)
    if why=$(curl -s -m 10 "http://127.0.0.1:$port/v1/status" | python3 -I -c 'import json,sys
d=json.load(sys.stdin)["data"]
stall=float(sys.argv[1]); queue_stall=float(sys.argv[2])
def st(m): return m["loom"].get("status") or {}
bad=[m for m in d if m["loom"].get("registration")=="failed" or st(m).get("phase")=="failed"
     or (st(m).get("active_requests") or 0) and (st(m).get("oldest_active_age_seconds") or 0) > stall
     or (st(m).get("queued_requests") or 0) and (not st(m).get("active_requests") or st(m).get("phase")=="idle") and (st(m).get("oldest_queued_age_seconds") or 0) > queue_stall]
print("; ".join(m["id"]+" "+m["loom"].get("registration","")+"/"+str((m["loom"].get("status") or {}).get("phase"))+" active "+str(st(m).get("active_requests"))+" oldest "+str(round(st(m).get("oldest_active_age_seconds") or 0))+"s queued "+str(st(m).get("queued_requests"))+" oldest "+str(round(st(m).get("oldest_queued_age_seconds") or 0))+"s "+json.dumps((m["loom"].get("error") or {}).get("message","")) for m in d))
sys.exit(0 if bad else 1)' "${STALL_SECONDS:-900}" "${QUEUE_STALL_SECONDS:-180}" 2>/dev/null); then
      echo "$(date -Is) replica $r has a failed or stalled shard; restarting: $why" >> $S/watchdog.log
      t=$(date +%Y%m%dT%H%M%S)
      cp $S/$r/loom-serve.log $S/$r/loom-serve.$t.log
      curl -s -m 10 "http://127.0.0.1:$port/v1/status" > $S/$r/status.$t.json
      curl -s -m 10 "http://127.0.0.1:$port/metrics" > $S/$r/metrics.$t.txt
      systemctl --user reset-failed qwen4-serve@$r 2>/dev/null
      systemctl --user restart qwen4-serve@$r
      continue
    fi
    cg=/sys/fs/cgroup$(systemctl --user show -p ControlGroup --value qwen4-serve@$r)
    rss=$(awk '$1=="anon"||$1=="shmem"||$1=="kernel"{s+=$2} END{print int(s/1024)}' $cg/memory.stat 2>/dev/null)
    if [ "${rss:-0}" -gt "$LIMIT_KB" ]; then
      echo "$(date -Is) replica $r loom-serve memory ${rss} kB over ${LIMIT_KB} kB; restarting" >> $S/watchdog.log
      t=$(date +%Y%m%dT%H%M%S)
      cp $S/$r/loom-serve.log $S/$r/loom-serve.$t.log
      curl -s -m 10 "http://127.0.0.1:$port/v1/status" > $S/$r/status.$t.json
      curl -s -m 10 "http://127.0.0.1:$port/metrics" > $S/$r/metrics.$t.txt
      { grep -E "^(Vm|Rss)" /proc/$pid/status; cat $cg/memory.stat; } > $S/$r/memory.$t.txt
      systemctl --user reset-failed qwen4-serve@$r 2>/dev/null
      systemctl --user restart qwen4-serve@$r
    fi
  done
  sleep 30
done
