#!/usr/bin/env python3
# usage: kernel_compare.py A_SHORT A_LONG B_SHORT B_LONG TOKENS
# kernel_diff.py's per-token device time and launches for two builds side by
# side (B minus A), per family and per kernel, summed over every card.
import re
import sys

LINE = re.compile(r"session=(\d+) dispatch (\S+)\s+count=(\d+) total=([\d.]+) (ns|us|ms|s)\b")
UNIT = {"ns": 1e-6, "us": 1e-3, "ms": 1.0, "s": 1e3}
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
    out = {}
    for m in LINE.finditer(open(path, errors="replace").read()):
        entry = out.setdefault(m.group(2), [0, 0.0])
        entry[0] += int(m.group(3))
        entry[1] += float(m.group(4)) * UNIT[m.group(5)]
    return out


def per_token(short, long, tokens):
    rows = {}
    for name in set(long) | set(short):
        count = long.get(name, [0, 0.0])[0] - short.get(name, [0, 0.0])[0]
        ms = long.get(name, [0, 0.0])[1] - short.get(name, [0, 0.0])[1]
        if count or abs(ms) > 1e-9:
            rows[name] = (ms / tokens, count / tokens)
    return rows


tokens = float(sys.argv[5])
a = per_token(load(sys.argv[1]), load(sys.argv[2]), tokens)
b = per_token(load(sys.argv[3]), load(sys.argv[4]), tokens)
family = lambda name: next((f for f, p in FAMILIES if re.search(p, name)), "other")
totals = {}
for name in set(a) | set(b):
    fa, fb = a.get(name, (0.0, 0.0)), b.get(name, (0.0, 0.0))
    t = totals.setdefault(family(name), [0.0, 0.0, 0.0, 0.0])
    t[0] += fa[0]; t[1] += fb[0]; t[2] += fa[1]; t[3] += fb[1]
sa = sum(v[0] for v in a.values()); sb = sum(v[0] for v in b.values())
la = sum(v[1] for v in a.values()); lb = sum(v[1] for v in b.values())
print(f"device ms/token over all cards: A {sa:.3f}  B {sb:.3f}  B-A {sb - sa:+.3f}; launches/token A {la:.0f}  B {lb:.0f}")
print("family                     A ms     B ms     B-A ms   A launches  B launches")
for key, (ma, mb, ca, cb) in sorted(totals.items(), key=lambda kv: -abs(kv[1][1] - kv[1][0])):
    print(f"  {key:24s} {ma:7.3f}  {mb:7.3f}  {mb - ma:+8.3f}  {ca:10.0f}  {cb:10.0f}")
print("kernels by |B-A| (us/token, launches/token, us/launch)")
names = sorted(set(a) | set(b), key=lambda n: -abs(b.get(n, (0, 0))[0] - a.get(n, (0, 0))[0]))
for name in names[:40]:
    (ma, ca), (mb, cb) = a.get(name, (0.0, 0.0)), b.get(name, (0.0, 0.0))
    print(f"  {1000 * (mb - ma):+9.1f}  A {1000 * ma:8.1f} ({ca:5.1f}x {1000 * ma / ca if ca else 0:6.2f})  "
          f"B {1000 * mb:8.1f} ({cb:5.1f}x {1000 * mb / cb if cb else 0:6.2f})  {name}")
