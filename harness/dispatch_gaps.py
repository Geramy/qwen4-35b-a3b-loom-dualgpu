#!/usr/bin/env python3
# usage: iree-profile dispatch --dispatch_events --format=jsonl X.ireeprof > d.jsonl
#        dispatch_gaps.py d.jsonl
# Device-timestamped gaps between consecutive dispatches of one command-buffer
# execution, split by whether a barrier was emitted between them (the command
# index skips one for every emitted barrier), and the device idle between
# executions. Dispatch-event capture adds a partial flush and a clock write on
# each side of every dispatch, so absolute gaps include that cost; the split
# between barrier and plain gaps is what isolates the barrier.
import json
import statistics
import sys
from collections import defaultdict

events = []
for line in open(sys.argv[1]):
    if line.startswith('{"type":"dispatch_event"'):
        row = json.loads(line)
        if row["valid"]:
            events.append(row)

scale = defaultdict(list)
for row in events:
    if row["duration_ticks"] and row["duration_ns"]:
        scale[row["physical_device_ordinal"]].append(row["duration_ns"] / row["duration_ticks"])
ns_per_tick = {dev: statistics.median(v) for dev, v in scale.items()}

executions = defaultdict(list)
for row in events:
    executions[(row["physical_device_ordinal"], row["submission_id"], row["command_buffer_id"])].append(row)


def med(values):
    return statistics.median(values) if values else 0.0


def us(dev, ticks):
    return ticks * ns_per_tick.get(dev, 0.0) / 1000.0


per_buffer = defaultdict(lambda: defaultdict(list))
pairs = defaultdict(lambda: [0, 0.0])
timeline = defaultdict(list)
for (dev, submission, buffer), rows in executions.items():
    rows.sort(key=lambda r: r["command_index"])
    stats = per_buffer[(dev, buffer)]
    busy = sum(r["end_tick"] - r["start_tick"] for r in rows)
    first = min(r["start_tick"] for r in rows)
    last = max(r["end_tick"] for r in rows)
    barrier_gaps, plain_gaps = [], []
    for p, q in zip(rows, rows[1:]):
        gap = us(dev, max(0, q["start_tick"] - p["end_tick"]))
        if q["command_index"] - p["command_index"] > 1:
            barrier_gaps.append(gap)
            entry = pairs[(dev, buffer, p["key"][:48], q["key"][:48])]
            entry[0] += 1
            entry[1] += gap
        else:
            plain_gaps.append(gap)
    stats["dispatches"].append(len(rows))
    stats["span"].append(us(dev, last - first))
    stats["busy"].append(us(dev, busy))
    stats["barriers"].append(len(barrier_gaps))
    stats["barrier_sum"].append(sum(barrier_gaps))
    stats["plain_sum"].append(sum(plain_gaps))
    stats["barrier_each"].extend(barrier_gaps)
    stats["plain_each"].extend(plain_gaps)
    timeline[dev].append((first, last, buffer))

print(f"ns per tick: {ns_per_tick}")
print("per command buffer, medians over executions (us):")
print("  dev  buffer  execs  dispatches  barriers  span      busy      barrier-gaps  plain-gaps  per-barrier  per-plain")
for (dev, buffer), s in sorted(per_buffer.items(), key=lambda kv: (kv[0][0], -len(kv[1]["span"]))):
    print(f"  {dev:3d}  {buffer:6d}  {len(s['span']):5d}  {med(s['dispatches']):10.0f}  {med(s['barriers']):8.0f}  "
          f"{med(s['span']):8.1f}  {med(s['busy']):8.1f}  {med(s['barrier_sum']):12.1f}  {med(s['plain_sum']):10.1f}  "
          f"{med(s['barrier_each']):11.2f}  {med(s['plain_each']):9.2f}")

print("device idle between consecutive executions (us):")
for dev, spans in sorted(timeline.items()):
    spans.sort()
    idle = defaultdict(list)
    for (a0, a1, ab), (b0, b1, bb) in zip(spans, spans[1:]):
        idle[(ab, bb)].append(us(dev, b0 - a1))
    for (ab, bb), values in sorted(idle.items(), key=lambda kv: -len(kv[1]))[:12]:
        print(f"  dev {dev} {ab:6d} -> {bb:6d}  n={len(values):5d}  median {med(values):9.1f}  "
              f"p90 {sorted(values)[int(0.9 * (len(values) - 1))]:9.1f}")

print("largest barrier gaps by kernel pair (total us / executions of that buffer):")
for (dev, buffer, a, b), (count, total) in sorted(pairs.items(), key=lambda kv: -kv[1][1])[:25]:
    execs = len(per_buffer[(dev, buffer)]["span"])
    print(f"  dev {dev} buf {buffer}  {total / execs:8.1f} us/exec  {count / execs:5.1f}x  {total / count:6.2f} us each  {a} -> {b}")
