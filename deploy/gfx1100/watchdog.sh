#!/bin/bash
# Every 30 s: restart qwen4-serve if either shard reports a failed registration or
# phase (a ring whose peer died emits garbage until restarted), if requests are
# active but the server's input and output token totals have not moved for
# STALL_SECONDS (default 300; a long generation keeps them moving, a wedged ring
# does not), if a queue waited QUEUE_STALL_SECONDS (default 180) with nothing
# running or the shard idle, or if the replica's unreclaimable memory (cgroup anon +
# shmem + kernel, which counts pinned host buffers that VmRSS can miss) passes
# LIMIT_PERCENT of host memory (default 46: the two shards park up to 40% between
# them and the process needs a few GB besides). The replica's log, status and
# metrics are saved first, and the unit's start limit is cleared so a fourth restart
# in fifteen minutes still runs. Parking is never turned off.
set -u
S=$HOME/qwen4/service
PORT=8001
STALL=${STALL_SECONDS:-300}
total=$(cat /sys/fs/cgroup/memory.max 2>/dev/null)
case "$total" in ''|max) total=$(( $(awk '$3=="MemTotal:"{s+=$4} END{print s}' /sys/devices/system/node/node*/meminfo) * 1024 ));; esac
LIMIT_KB=$(( total / 1024 * ${LIMIT_PERCENT:-46} / 100 ))
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
last_tokens=""
last_moved=$(date +%s)
restart() {
  t=$(date +%Y%m%dT%H%M%S)
  cp $S/loom-serve.log $S/loom-serve.$t.log
  curl -s -m 10 http://127.0.0.1:$PORT/v1/status > $S/status.$t.json
  curl -s -m 10 http://127.0.0.1:$PORT/metrics > $S/metrics.$t.txt
  { grep -E "^(Vm|Rss)" /proc/$1/status; cat $cg/memory.stat; } > $S/memory.$t.txt
  systemctl --user reset-failed qwen4-serve 2>/dev/null
  systemctl --user restart qwen4-serve
  last_tokens=""
  last_moved=$(date +%s)
}
while true; do
  pid=$(systemctl --user show -p MainPID --value qwen4-serve)
  cg=/sys/fs/cgroup$(systemctl --user show -p ControlGroup --value qwen4-serve)
  if [ -n "$pid" ] && [ "$pid" != 0 ]; then
    now=$(date +%s)
    tokens=$(curl -s -m 10 http://127.0.0.1:$PORT/metrics | awk '$1=="loom_serve_server_input_tokens_total"||$1=="loom_serve_server_output_tokens_total"{s+=$2} END{printf "%d", s}')
    if [ -n "$tokens" ] && [ "$tokens" != "$last_tokens" ]; then
      last_tokens=$tokens
      last_moved=$now
    fi
    if why=$(curl -s -m 10 http://127.0.0.1:$PORT/v1/status | python3 -I -c 'import json,sys
d=json.load(sys.stdin)["data"]
idle=float(sys.argv[1]); stall=float(sys.argv[2]); queue_stall=float(sys.argv[3])
def st(m): return m["loom"].get("status") or {}
bad=[m for m in d if m["loom"].get("registration")=="failed" or st(m).get("phase")=="failed"
     or (st(m).get("active_requests") or 0) and idle > stall
     or (st(m).get("queued_requests") or 0) and (not st(m).get("active_requests") or st(m).get("phase")=="idle") and (st(m).get("oldest_queued_age_seconds") or 0) > queue_stall]
print("no tokens for "+str(round(idle))+"s; "+"; ".join(m["id"]+" "+m["loom"].get("registration","")+"/"+str(st(m).get("phase"))+" active "+str(st(m).get("active_requests"))+" oldest "+str(round(st(m).get("oldest_active_age_seconds") or 0))+"s queued "+str(st(m).get("queued_requests"))+" oldest "+str(round(st(m).get("oldest_queued_age_seconds") or 0))+"s "+json.dumps((m["loom"].get("error") or {}).get("message","")) for m in d))
sys.exit(0 if bad else 1)' "$(( now - last_moved ))" "$STALL" "${QUEUE_STALL_SECONDS:-180}" 2>/dev/null); then
      echo "$(date -Is) a shard has failed or stalled; restarting: $why" >> $S/watchdog.log
      restart $pid
    else
      rss=$(awk '$1=="anon"||$1=="shmem"||$1=="kernel"{s+=$2} END{print int(s/1024)}' $cg/memory.stat 2>/dev/null)
      if [ "${rss:-0}" -gt "$LIMIT_KB" ]; then
        echo "$(date -Is) loom-serve memory ${rss} kB over ${LIMIT_KB} kB; restarting" >> $S/watchdog.log
        restart $pid
      fi
    fi
  fi
  sleep 30
done
