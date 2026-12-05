#!/usr/bin/env python3
# usage: kernel_diff.py SHORT_LOG LONG_LOG TOKENS
# Per-dispatch totals of LONG minus SHORT (same prompt, fewer generated tokens),
# divided by TOKENS: device time and launches per generated token, per kernel
# and per family, summed over every session (card).
import re
import sys
from collections import defaultdict

UNIT = {"ns": 1e-6, "us": 1e-3, "ms": 1.0, "s": 1e3}
LINE = re.compile(r"session=(\d+) dispatch (\S+)\s+count=(\d+) total=([\d.]+) (ns|us|ms|s)\b")
FAMILIES = [
    ("exchange", r"peer|head_cand|head_merge|llm_head"),
    ("hyper-connection", r"(^|_)hc"),
    ("moe experts", r"moe_ggu|moe_gdn|moe_combine|moe_bucket|swiglu"),
    ("moe routing", r"moe_route|moe_topk|moe_shared_gate"),
    ("gdn", r"gdn|split_qkv_gate"),
    ("attention", r"attention|qk_rope|split_qgate"),
    ("projection gemv/gemm", r"gemm|(^|_)mv_"),
    ("norm/scale", r"norm|row_scale|rms"),
    ("ple/embed", r"ple|embed"),
    ("sampling", r"sample|topk|argmax|logit"),
]


def load(path):
    out = defaultdict(lambda: [0, 0.0])
    sessions = set()
    text = open(path, errors="replace").read()
    for m in LINE.finditer(text):
        sessions.add(m.group(1))
        entry = out[m.group(2)]
        entry[0] += int(m.group(3))
        entry[1] += float(m.group(4)) * UNIT[m.group(5)]
    dropped = [int(x) for x in re.findall(r"dropped_records=(\d+)", text)]
    return out, len(sessions), dropped


short, _, dropped_short = load(sys.argv[1])
long, sessions, dropped_long = load(sys.argv[2])
tokens = float(sys.argv[3])
rows = []
for name in set(long) | set(short):
    count = long[name][0] - short[name][0]
    ms = long[name][1] - short[name][1]
    if count or abs(ms) > 1e-9:
        rows.append((ms / tokens, count / tokens, name))
rows.sort(reverse=True)
family = defaultdict(lambda: [0.0, 0.0])
for ms, count, name in rows:
    key = next((f for f, pattern in FAMILIES if re.search(pattern, name)), "other")
    family[key][0] += ms
    family[key][1] += count
total_ms = sum(r[0] for r in rows)
total_count = sum(r[1] for r in rows)
cards = max(sessions, 1)
print(f"sessions={sessions} dropped short={dropped_short} long={dropped_long}")
print(f"device time per token: {total_ms:.3f} ms over all cards, {total_ms / cards:.3f} ms per card; "
      f"launches per token {total_count:.0f} ({total_count / cards:.0f} per card)")
print("family                    ms/token(all cards)  launches/token")
for key, (ms, count) in sorted(family.items(), key=lambda kv: -kv[1][0]):
    print(f"  {key:24s} {ms:9.3f}  {100 * ms / total_ms:5.1f}%  {count:7.0f}")
print("top kernels")
for ms, count, name in rows[:40]:
    print(f"  {ms * 1000:9.1f} us  {count:6.1f}/tok  {1000 * ms / count if count else 0:7.2f} us/launch  {name}")
