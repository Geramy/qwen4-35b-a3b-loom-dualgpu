#!/bin/bash
# usage: [TOKENIZER=path] deploy/gfx1100/install.sh WEIGHTS_DIR [HRX_OUT_DIR]
# Installs the package, descriptors, binaries and user units under ~/qwen4/service.
# WEIGHTS_DIR holds the GGUF files and tokenizer.json named in package/model.json.lock;
# HRX_OUT_DIR is scripts/build_hrx.sh's output (default ~/hrx-system/out).
# Nothing is enabled or started.
set -eu
H=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$H/../.." && pwd)
WEIGHTS=$(cd "$1" && pwd)
OUT=${2:-$HOME/hrx-system/out}
S=$HOME/qwen4/service
UNITS=$HOME/.config/systemd/user

mkdir -p "$S/bin" "$S/spill"
rm -rf "$S/pkg"; mkdir -p "$S/pkg"
cp "$R"/package/*.json "$R"/package/*.loom "$S/pkg/"
TOKENIZER=${TOKENIZER:-$WEIGHTS/tokenizer.json}
[ -f "$TOKENIZER" ] || { echo "no tokenizer.json in $WEIGHTS; set TOKENIZER=path" >&2; exit 1; }
cp "$TOKENIZER" "$S/pkg/tokenizer.json"
cp -a "$R/program" "$S/pkg/program"
ln -sfn "$WEIGHTS" "$S/pkg/parameter"
install -m 0755 "$OUT/loom-serve" "$OUT/loom-router" "$S/bin/"
install -m 0755 "$H/watchdog.sh" "$S/watchdog.sh"
cp "$H/devices.json" "$H/router.json" "$S/"
for shard in 0 1; do
  sed "s#%h#$HOME#g" "$H/deploy-s$shard.json" > "$S/deploy-s$shard.json"
done

mkdir -p "$UNITS"
cp "$H/qwen4-serve.service" "$H/qwen4-router.service" "$H/qwen4-watchdog.service" "$UNITS/"
XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)} systemctl --user daemon-reload
echo "installed; start with: systemctl --user enable --now qwen4-serve qwen4-router qwen4-watchdog"
