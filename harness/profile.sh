#!/bin/bash
# usage: [BIN=path PKG_SRC=dir PRESET=chat-r9700 ROWS=2 CTX=32768 PROMPT=3 N=2 CONC=1 MODE=dispatch-events STATS=1 PROF=0 EPOCHS=0] profile.sh LABEL PORT GPUS REPO
# Serves REPO with device statistics (MODE= empty: the lightweight execution
# statistics; STATS=0: none, for wall time; PROF=1: MODE written to
# LABEL/profile.ireeprof instead), sends golden.py's prompt PROMPT in N rounds
# of CONC concurrent requests, stops the server with SIGINT so the statistics
# are printed, and leaves them in ~/qwen4/runs/LABEL/server.log. EPOCHS=1 also
# summarizes every model's epoch telemetry into LABEL/epochs.txt.
set -u
H=$(cd "$(dirname "$0")" && pwd)
LABEL=$1; PORT=$2; GPUS=$3; REPO=$4
BIN=${BIN:-$HOME/tp/loom-serve}
D=$HOME/qwen4/runs/$LABEL; mkdir -p "$D"
SRC=${PKG_SRC:-$HOME/qwen4/pkg}; PKG=$D/pkg
rm -rf "$PKG"; mkdir -p "$PKG"
ln -s "$SRC/parameter" "$SRC/tokenizer.json" "$PKG/"
cp "$REPO"/package/*.json "$REPO"/package/*.loom "$PKG/"
cp -a "$REPO/program" "$PKG/program"
python3 -I "$H/mkcfg.py" "$D" "$PKG" "$GPUS"
ARGS="--devices=$D/devices.json"; for f in "$D"/deploy-s*.json; do ARGS="$ARGS --model=$f"; done
STATS_ARGS="--print_device_statistics --device_profiling_mode=${MODE-dispatch-events} --device_profiling_flush_interval_ms=${FLUSH_MS:-20}"
[ "${STATS:-1}" = 0 ] && STATS_ARGS=
[ "${PROF:-0}" = 1 ] && STATS_ARGS="--device_profiling_mode=${MODE:-dispatch-events} --device_profiling_output=$D/profile.ireeprof --device_profiling_flush_interval_ms=${FLUSH_MS:-20}"
"$BIN" $ARGS $STATS_ARGS --listen=127.0.0.1:$PORT > "$D/server.log" 2>&1 < /dev/null &
SP=$!
echo $SP > "$D/server.pid"
for i in $(seq 1 600); do
  grep -q '"event":"ready"' "$D/server.log" 2>/dev/null && break
  kill -0 $SP 2>/dev/null || { echo "server died: $(grep -vE '^\s+0x' "$D/server.log" | tail -5)"; exit 1; }
  sleep 1
done
EP=
if [ "${EPOCHS:-0}" = 1 ]; then
  rm -f "$D/epochs.stop"
  python3 -I "$H/epoch_timeline.py" $PORT "$D" > "$D/epochs.txt" 2>&1 &
  EP=$!
fi
PORT=$PORT PROMPT=${PROMPT:-3} N=${N:-2} CONC=${CONC:-1} GEN=${GEN:-16} python3 -I "$H/profile_requests.py"
if [ -n "$EP" ]; then touch "$D/epochs.stop"; wait $EP; cat "$D/epochs.txt"; fi
python3 -I -c 'import sys,urllib.request;print(urllib.request.urlopen(sys.argv[1],timeout=20).read().decode())' "http://127.0.0.1:$PORT/v1/status" > "$D/status.json" 2>&1
for path in metrics logz; do python3 -I -c 'import sys,urllib.request;print(urllib.request.urlopen(sys.argv[1],timeout=20).read().decode())' "http://127.0.0.1:$PORT/$path" 2>/dev/null | grep -iE 'draft|accepted|proposed' | head -20 | sed "s/^/$path: /"; done
kill -INT $SP; wait $SP 2>/dev/null
grep -vE '^\s+0x' "$D/server.log" | tail -${TAIL:-120}
