#!/bin/bash
# usage: [BIN=path PKG_SRC=dir PRESET=chat-r9700 ROWS=2 CTX=32768] run_golden.sh LABEL PORT GPUS REPO [REFERENCE.json]
# Serves REPO's program/ and package/ (with PKG_SRC's checkpoint and tokenizer) on
# GPUS (one card, or two as a ring), runs golden.py (or CHECK=sample_check), stops.
set -u
H=$(cd "$(dirname "$0")" && pwd)
LABEL=$1; PORT=$2; GPUS=$3; REPO=$4; REF=${5:-}
BIN=${BIN:-$HOME/tp/loom-serve}
D=$HOME/qwen4/runs/$LABEL; mkdir -p "$D"
SRC=${PKG_SRC:-$HOME/qwen4/pkg}; PKG=$D/pkg
rm -rf "$PKG"; mkdir -p "$PKG"
ln -s "$SRC/parameter" "$SRC/tokenizer.json" "$PKG/"
cp "$REPO"/package/*.json "$REPO"/package/*.loom "$PKG/"
cp -a "$REPO/program" "$PKG/program"
python3 -I "$H/mkcfg.py" "$D" "$PKG" "$GPUS"
ARGS="--devices=$D/devices.json"; for f in "$D"/deploy-s*.json; do ARGS="$ARGS --model=$f"; done
"$BIN" $ARGS --listen=127.0.0.1:$PORT > "$D/server.log" 2>&1 < /dev/null &
SP=$!
echo $SP > "$D/server.pid"
for i in $(seq 1 600); do
  grep -q '"event":"ready"' "$D/server.log" 2>/dev/null && break
  kill -0 $SP 2>/dev/null || { echo "server died: $(grep -vE '^\s+0x' "$D/server.log" | tail -5)"; exit 1; }
  sleep 1
done
PORT=$PORT MODEL=bench0 python3 -I "$H/${CHECK:-golden}.py" "$D/${CHECK:-golden}.json" $REF 2>&1 | tee "$D/${CHECK:-golden}.txt"
grep -iE 'resident|memory' "$D/server.log" | tail -4
kill $SP; wait $SP 2>/dev/null
