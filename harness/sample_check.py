#!/usr/bin/env python3
# usage: PORT=8000 sample_check.py OUT.json [REFERENCE.json]
# Seeded sampling at several top_k / top_p settings, then with penalties and min_p,
# each request twice; with a reference file, every reply must match it exactly.
import json
import os
import sys
import time
import urllib.error
import urllib.request

PORT = os.environ.get("PORT", "8000")
MODEL = os.environ.get("MODEL", "bench0")
PROMPTS = ["Write one sentence about a lighthouse.", "Name three rivers and one fact about each."]
SETTINGS = [{"top_k": 0, "top_p": 1.0}, {"top_k": 1, "top_p": 1.0}, {"top_k": 20, "top_p": 1.0},
            {"top_k": 64, "top_p": 0.9}, {"top_k": 0, "top_p": 0.9}]
PENALTIES = [{"top_k": 20, "top_p": 0.95, "presence_penalty": 1.5},
             {"top_k": 0, "top_p": 1.0, "frequency_penalty": 0.5, "repetition_penalty": 1.1, "min_p": 0.05},
             {"temperature": 0, "presence_penalty": 1.0, "frequency_penalty": 0.5}]


def ask(prompt, setting):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": 96,
            "temperature": 0.7, "seed": 1234, "presence_penalty": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    body.update(setting)
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                     json.dumps(body).encode(), {"Content-Type": "application/json"})
    for attempt in range(120):
        try:
            reply = json.loads(urllib.request.urlopen(request, timeout=600).read())
            break
        except urllib.error.HTTPError as error:
            text = error.read().decode(errors="replace")
            if error.code != 503 or attempt == 119 or "loom_route_error" in text:
                raise SystemExit(f"request failed with HTTP {error.code}: {text}")
            time.sleep(5)
    return reply["choices"][0]["message"].get("content") or ""


runs = []
for settings in (SETTINGS, PENALTIES):
    for prompt in PROMPTS:
        for setting in settings:
            first, second = ask(prompt, setting), ask(prompt, setting)
            runs.append({"prompt": prompt, "setting": setting, "first": first, "second": second})
with open(sys.argv[1], "w") as handle:
    json.dump(runs, handle, indent=1)
ok = all(r["first"] == r["second"] for r in runs)
print("repeat identical:", [r["first"] == r["second"] for r in runs])
if len(sys.argv) > 2:
    with open(sys.argv[2]) as handle:
        reference = json.load(handle)
    same = [a["first"] == b["first"] for a, b in zip(runs, reference)]
    ok &= all(same)
    print("equal to reference:", same)
for r in runs:
    print(r["setting"], repr(r["first"][:70]))
print("PASS" if ok else "FAIL")
