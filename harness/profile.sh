#!/bin/bash
# usage: [BIN=path PKG_SRC=dir PRESET=chat-r9700 ROWS=2 CTX=32768 PROMPT=3 N=2] profile.sh LABEL PORT GPUS REPO
# Serves REPO with per-dispatch device statistics, sends golden.py's prompt
# PROMPT N times serially, stops the server with SIGINT so the statistics are
# printed, and leaves them in ~/qwen4/runs/LABEL/server.log.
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
"$BIN" $ARGS --print_device_statistics --device_profiling_mode=${MODE:-dispatch-events} \
  --listen=127.0.0.1:$PORT > "$D/server.log" 2>&1 < /dev/null &
SP=$!
for i in $(seq 1 600); do
  grep -q '"event":"ready"' "$D/server.log" 2>/dev/null && break
  kill -0 $SP 2>/dev/null || { echo "server died: $(grep -vE '^\s+0x' "$D/server.log" | tail -5)"; exit 1; }
  sleep 1
done
PORT=$PORT PROMPT=${PROMPT:-3} N=${N:-2} GEN=${GEN:-16} python3 -I "$H/profile_requests.py"
python3 -I - "$PORT" <<'PY'
import json, re, sys, urllib.request
text = urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/v1/status", timeout=30).read().decode()
for key, value in re.findall(r'"((?:draft|accepted|proposed)[a-z_]*)"\s*:\s*([0-9]+)', text):
    print("status", key, value)
PY
kill -INT $SP; wait $SP 2>/dev/null
grep -vE '^\s+0x' "$D/server.log" | tail -${TAIL:-120}
