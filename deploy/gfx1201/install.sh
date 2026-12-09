#!/bin/bash
# usage: [TOKENIZER=path] deploy/gfx1201/install.sh WEIGHTS_DIR [HRX_OUT_DIR]
# Installs the package, binaries and user units under ~/qwen4/service for two
# tensor-parallel replicas on four R9700 cards: a on amdgpu://0,1 (port 8001) and
# b on amdgpu://2,3 (port 8002), behind loom-router on port 8000.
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
cp "$H/router.json" "$S/"

while read -r r g0 g1 port; do
  mkdir -p "$S/$r"
  sed "s#@G0@#$g0#; s#@G1@#$g1#" "$H/devices.json" > "$S/$r/devices.json"
  for shard in 0 1; do
    sed "s#%h#$HOME#g; s#@R@#$r#g" "$H/deploy-s$shard.json" > "$S/$r/deploy-s$shard.json"
  done
  echo "PORT=$port" > "$S/$r/env"
done <<LIST
a 0 1 8001
b 2 3 8002
LIST

mkdir -p "$UNITS"
cp "$H/qwen4-serve@.service" "$H/qwen4-router.service" "$H/qwen4-watchdog.service" "$UNITS/"
XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)} systemctl --user daemon-reload
echo "installed; start with: systemctl --user enable --now qwen4-serve@a qwen4-serve@b qwen4-router qwen4-watchdog"
