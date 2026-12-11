#!/bin/bash
# usage: scripts/build_hrx.sh [DIR]
# Clones hrx-system into DIR (default ./hrx-system), merges the pull-request
# branches this program needs, and builds loom-serve and loom-router into DIR/out.
set -euo pipefail

DIR=${1:-hrx-system}
REPO=${HRX_REPO:-https://github.com/Geramy/hrx-system.git}
# The serve base holds the conflict resolutions between these branches; merging
# them on top picks up anything pushed to them since. w7900-serve is the commit
# validated on the W7900 pair; SERVE_BASE=r9700-serve builds the R9700's.
SERVE_BASE=${SERVE_BASE:-w7900-serve}
SERVE_MERGE=(loom-serve-kv-pools-parking loom-timer-backpressure
  loom-serve-dead-peer-timeout loom-serve-deferred-epoch
  loom-serve-tool-history-fields loom-serve-tool-name-from-call-id)
ROUTER=loom-router-cancel
ROUTER_MERGE=(loom-serve-dead-peer-timeout)
BAZEL=${BAZEL:-$(command -v bazelisk || command -v bazel || true)}
[ -n "$BAZEL" ] || { echo "bazelisk not found; set BAZEL=/path/to/bazelisk" >&2; exit 1; }
FLAGS=(--linkopt=-fuse-ld=lld --host_linkopt=-fuse-ld=lld)
GIT=(git -c advice.detachedHead=false -c user.name=build -c user.email=build@localhost)

[ -d "$DIR/.git" ] || git clone --filter=blob:none "$REPO" "$DIR"
cd "$DIR"
"${GIT[@]}" fetch origin "$SERVE_BASE" "${SERVE_MERGE[@]}" "$ROUTER" "${ROUTER_MERGE[@]}"
mkdir -p out

"${GIT[@]}" checkout --detach "origin/$SERVE_BASE"
for branch in "${SERVE_MERGE[@]}"; do
  "${GIT[@]}" merge --no-edit "origin/$branch"
done
"$BAZEL" build "${FLAGS[@]}" //loom/src/loom/tools/loom-serve:loom-serve
cp -fL bazel-bin/loom/src/loom/tools/loom-serve/loom-serve out/

"${GIT[@]}" checkout --detach "origin/$ROUTER"
for branch in "${ROUTER_MERGE[@]}"; do
  "${GIT[@]}" merge --no-edit "origin/$branch"
done
"$BAZEL" build "${FLAGS[@]}" //loom/src/loom/tools/loom-router:loom-router
cp -fL bazel-bin/loom/src/loom/tools/loom-router/loom-router out/

echo "built $(pwd)/out/loom-serve and $(pwd)/out/loom-router"
