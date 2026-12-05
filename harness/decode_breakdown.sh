#!/bin/bash
# usage: decode_breakdown.sh TAG GPUS REPO
# Drafting off, decode-dominated requests ("count to 400", 256 tokens), at 1 and
# 8 concurrent streams: one run without statistics for wall time, one with the
# lightweight execution statistics, one with per-dispatch events over 64
# tokens. Writes ~/qwen4/runs/TAG-{c1,c8}-{wall,light,events}.out.
set -u
H=$(cd "$(dirname "$0")" && pwd)
TAG=$1; GPUS=$2; REPO=$3
export PRESET=${PRESET:-chat-r9700} STORE_BYTES=${STORE_BYTES:-36gib} STATE_BYTES=${STATE_BYTES:-6gib} ROWS=${ROWS:-8} CTX=${CTX:-16384}
export DEFEXTRA='{"checkpoint_capacity":4,"session_cache_capacity":4,"prefix_cache_capacity":8,"draft_depth":0}'
for c in 1 8; do
  STATS=0 PROMPT=count GEN=256 N=2 CONC=$c bash "$H/profile.sh" $TAG-c$c-wall 8000 $GPUS $REPO > ~/qwen4/runs/$TAG-c$c-wall.out 2>&1
  MODE= PROMPT=count GEN=256 N=1 CONC=$c TAIL=400 bash "$H/profile.sh" $TAG-c$c-light 8000 $GPUS $REPO > ~/qwen4/runs/$TAG-c$c-light.out 2>&1
  MODE=dispatch-events PROMPT=count GEN=64 N=1 CONC=$c TAIL=400 bash "$H/profile.sh" $TAG-c$c-events 8000 $GPUS $REPO > ~/qwen4/runs/$TAG-c$c-events.out 2>&1
done
grep -h "^round" ~/qwen4/runs/$TAG-c*-*.out
