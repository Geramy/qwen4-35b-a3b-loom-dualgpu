#!/usr/bin/env python3
# usage: dispatch_kernels.py A.jsonl [B.jsonl]
# From `iree-profile dispatch --dispatch_events --format=jsonl` output: per
# device, the command buffer executed most often (the decode stage), its
# executions after the first two, and per kernel the mean device time and
# launches per execution. With two captures, B minus A per family and per
# kernel. Every line starting SUMMARY is machine-readable:
#   SUMMARY <file> <device> <buffer> <executions> <span_us> <busy_us> <gap_us>
import json
import re
import statistics
import sys
from collections import defaultdict

FAMILIES = [
    ("exchange", r"peer|head_cand|head_merge|llm_head"),
    ("hyper-connection", r"(^|_)hc"),
    ("moe experts", r"moe_ggu|moe_gdn|moe_gu|moe_dn|moe_combine|moe_bucket|swiglu"),
    ("moe routing", r"moe_route|moe_topk|moe_shared_gate"),
    ("gdn", r"gdn|split_qkv_gate"),
    ("attention", r"attention|qk_rope|split_qgate|attn_compact"),
    ("projection gemv/gemm", r"gemm|(^|_)mv_"),
    ("norm/scale/quant", r"norm|row_scale|rms|quant"),
    ("ple/embed", r"ple|embed"),
    ("sampling", r"sample|topk|argmax|logit"),
]


def family(key):
    return next((f for f, p in FAMILIES if re.search(p, key)), "other")


def load(path):
    rows = defaultdict(list)
    scale = defaultdict(list)
    for line in open(path):
        if not line.startswith('{"type":"dispatch_event"'):
            continue
        r = json.loads(line)
        if not r["valid"]:
            continue
        dev = r["physical_device_ordinal"]
        if r["duration_ticks"] and r["duration_ns"]:
            scale[dev].append(r["duration_ns"] / r["duration_ticks"])
        rows[(dev, r["command_buffer_id"], r["submission_id"])].append(r)
    nspt = {d: statistics.median(v) for d, v in scale.items()}
    by_buffer = defaultdict(list)
    for (dev, buf, sub), rs in rows.items():
        by_buffer[(dev, buf)].append(sorted(rs, key=lambda r: r["command_index"]))
    out = {}
    for dev in sorted({d for d, _ in by_buffer}):
        buf, execs = max(((b, e) for (d, b), e in by_buffer.items() if d == dev), key=lambda x: len(x[1]))
        execs = sorted(execs, key=lambda e: e[0]["start_tick"])[2:]
        us = lambda t: t * nspt[dev] / 1000.0
        per_key = defaultdict(lambda: [0.0, 0])
        spans, busys = [], []
        for e in execs:
            spans.append(us(max(r["end_tick"] for r in e) - min(r["start_tick"] for r in e)))
            busys.append(us(sum(r["end_tick"] - r["start_tick"] for r in e)))
            for r in e:
                per_key[r["key"]][0] += us(r["end_tick"] - r["start_tick"])
                per_key[r["key"]][1] += 1
        n = max(len(execs), 1)
        out[dev] = {
            "buffer": buf, "executions": len(execs),
            "span": statistics.median(spans) if spans else 0.0,
            "busy": statistics.median(busys) if busys else 0.0,
            "keys": {k: (v[0] / n, v[1] / n) for k, v in per_key.items()},
        }
    return out


captures = [(p, load(p)) for p in sys.argv[1:3]]
for path, data in captures:
    for dev, d in data.items():
        print(f"SUMMARY {path} {dev} {d['buffer']} {d['executions']} {d['span']:.1f} {d['busy']:.1f} {d['span'] - d['busy']:.1f}")
if len(captures) == 2:
    (pa, a), (pb, b) = captures
    for dev in sorted(set(a) & set(b)):
        ka, kb = a[dev]["keys"], b[dev]["keys"]
        print(f"device {dev}: span {a[dev]['span']:.1f} -> {b[dev]['span']:.1f} us, busy {a[dev]['busy']:.1f} -> {b[dev]['busy']:.1f} us")
        fam = defaultdict(lambda: [0.0, 0.0])
        for k in set(ka) | set(kb):
            fam[family(k)][0] += ka.get(k, (0.0, 0))[0]
            fam[family(k)][1] += kb.get(k, (0.0, 0))[0]
        print("  family                    A us     B us     B-A    B/A")
        for f, (x, y) in sorted(fam.items(), key=lambda kv: -abs(kv[1][1] - kv[1][0])):
            print(f"  {f:24s} {x:8.1f} {y:8.1f} {y - x:+8.1f}  {y / x if x else 0:5.3f}")
        print("  kernels by |B-A| (us per execution, launches per execution)")
        for k in sorted(set(ka) | set(kb), key=lambda k: -abs(kb.get(k, (0, 0))[0] - ka.get(k, (0, 0))[0]))[:30]:
            (x, cx), (y, cy) = ka.get(k, (0.0, 0)), kb.get(k, (0.0, 0))
            print(f"  {y - x:+8.1f}  A {x:8.1f} ({cx:5.1f})  B {y:8.1f} ({cy:5.1f})  {y / x if x else 0:5.3f}  {k[:70]}")
