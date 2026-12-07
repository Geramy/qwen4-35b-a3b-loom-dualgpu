#!/usr/bin/env python3
# usage: epoch_timeline.py PORT RUNDIR
# Follows every model's /logz until RUNDIR/epochs.stop exists, then reports,
# over decode-only epochs: host-observed submit-to-readiness time (model_ns),
# the host turnaround between one epoch's readiness and the next submission,
# and, for two shards, how far apart the shards submit and observe the same
# epoch. Times are host clock, one process.
import glob
import json
import os
import statistics
import sys
import time
import urllib.request

port, rundir = sys.argv[1], sys.argv[2]
models = []
for path in sorted(glob.glob(os.path.join(rundir, "deploy-s*.json"))):
    with open(path) as handle:
        models.append(json.load(handle)["name"])
cursors = {m: "" for m in models}
epochs = {m: {} for m in models}
gaps = {m: 0 for m in models}


def poll(model):
    request = urllib.request.Request(f"http://127.0.0.1:{port}/logz", headers={"X-Loom-Model": model})
    if cursors[model]:
        request.add_header("X-Loom-Cursor", cursors[model])
    records = 0
    with urllib.request.urlopen(request, timeout=10) as response:
        for line in response.read().decode(errors="replace").splitlines():
            if not line.startswith("{"):
                continue
            row = json.loads(line)
            event = row.get("event")
            if event == "cursor":
                cursors[model] = row["value"]
            elif event == "gap":
                gaps[model] += 1
            elif event not in ("stream", "counters"):
                records += 1
                if event == "epoch":
                    epochs[model][row["epoch"]] = row
    return records


stop = os.path.join(rundir, "epochs.stop")
draining = 0
while draining < 2:
    if os.path.exists(stop):
        draining += 1
    busy = False
    for model in models:
        try:
            busy |= poll(model) >= 64
        except Exception as error:  # the server may still be compiling
            print(f"poll {model}: {error}", file=sys.stderr)
    if not busy:
        time.sleep(0.01)


def pct(values, q):
    if not values:
        return float("nan")
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def line(label, values):
    us = [v / 1000 for v in values]
    if not us:
        return f"  {label:34s} n=0"
    return (f"  {label:34s} n={len(us):5d} median {statistics.median(us):9.1f} us  "
            f"p10 {pct(us, 0.1):9.1f}  p90 {pct(us, 0.9):9.1f}  mean {statistics.fmean(us):9.1f}")


def decode(row):
    return row["prefill_tokens"] == 0 and row["decode_tokens"] > 0


print(f"models={models} telemetry_gaps={gaps}")
for spans in sorted({r["spans"] for m in models for r in epochs[m].values() if decode(r)}):
    print(f"decode epochs with {spans} span(s)")
    for model in models:
        rows = [epochs[model][k] for k in sorted(epochs[model])]
        model_ns = [r["model_ns"] for r in rows if decode(r) and r["spans"] == spans]
        turnaround = []
        for a, b in zip(rows, rows[1:]):
            if b["epoch"] == a["epoch"] + a["device_epochs"] and decode(a) and decode(b) and b["spans"] == spans:
                turnaround.append((b["time_ns"] - b["model_ns"]) - a["time_ns"])
        print(line(f"{model} submit->ready (model_ns)", model_ns))
        print(line(f"{model} ready->next submit", turnaround))
    if len(models) == 2:
        a, b = (epochs[m] for m in models)
        shared = [k for k in sorted(a) if k in b and decode(a[k]) and decode(b[k]) and a[k]["spans"] == spans]
        submit = [abs((b[k]["time_ns"] - b[k]["model_ns"]) - (a[k]["time_ns"] - a[k]["model_ns"])) for k in shared]
        ready = [abs(b[k]["time_ns"] - a[k]["time_ns"]) for k in shared]
        later = sum(1 for k in shared if (b[k]["time_ns"] - b[k]["model_ns"]) > (a[k]["time_ns"] - a[k]["model_ns"]))
        print(line("|submit skew| between shards", submit))
        print(line("|ready skew| between shards", ready))
        print(f"  {models[1]} submits after {models[0]} in {later} of {len(shared)} shared epochs")
