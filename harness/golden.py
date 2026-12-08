#!/usr/bin/env python3
# usage: PORT=8000 golden.py OUT.json [REFERENCE.json]
# Four prompts of distinct lengths at temperature 0, run serially twice and all
# four at once twice. Serial runs must match bit for bit, within the run and
# against the reference file. The program is not batch-invariant (concurrent
# output depends on arrival timing), so concurrent runs are judged by each
# answer's key facts.
import concurrent.futures as cf
import json
import os
import sys
import time
import urllib.error
import urllib.request

PORT = os.environ.get("PORT", "8000")
MODEL = os.environ.get("MODEL", "bench0")
MAX_TOKENS = int(os.environ.get("GEN", "160"))


def passage(words):
    lines, i = [], 0
    while sum(len(line.split()) for line in lines) < words:
        i += 1
        lines.append(f"Record {i}: the depot at station {i * 7 % 97} shipped {i * 13 % 89} crates "
                     f"of {['copper', 'tin', 'salt', 'wool', 'grain'][i % 5]} on day {i % 30 + 1}.")
    return "\n".join(lines)


PROMPTS = [
    "What is 17 times 23? Reply with only the number.",
    "Explain in two sentences why the sky is blue.\n\n" + passage(200),
    passage(1100) + "\n\nWhich material did record 41 ship, and on which day?",
    passage(3600) + "\n\nHow many crates did record 200 ship? Answer briefly.",
]


FACTS = [
    [["391"]],
    [["rayleigh", "scatter"]],
    [["tin"], ["88"], ["day 12"]],
    [["19"]],
]


def holds(index, reply):
    text = reply["content"].lower()
    return all(any(word in text for word in group) for group in FACTS[index])


def status_text():
    try:
        return urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/status", timeout=20).read().decode(errors="replace")
    except Exception as error:
        return f"unavailable ({error})"


def registration_failed():
    text = status_text()
    return '"registration":"failed"' in text.replace(" ", "")


def ask(prompt):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": MAX_TOKENS, "temperature": 0}
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                     json.dumps(body).encode(), {"Content-Type": "application/json"})
    for attempt in range(120):
        try:
            reply = json.loads(urllib.request.urlopen(request, timeout=1800).read())
            break
        except urllib.error.HTTPError as error:
            text = error.read().decode(errors="replace")
            if error.code != 503 or attempt == 119 or "loom_route_error" in text or registration_failed():
                raise SystemExit(f"request failed with HTTP {error.code}: {text}\nstatus: {status_text()}")
            time.sleep(5)
    message = reply["choices"][0]["message"]
    return {"reasoning": message.get("reasoning_content") or "", "content": message.get("content") or "",
            "prompt_tokens": reply.get("usage", {}).get("prompt_tokens"),
            "completion_tokens": reply.get("usage", {}).get("completion_tokens")}


def main():
    serial = [ask(p) for p in PROMPTS]
    again = [ask(p) for p in PROMPTS]
    def together():
        with cf.ThreadPoolExecutor(len(PROMPTS)) as pool:
            return list(pool.map(ask, PROMPTS))
    concurrent = together()
    concurrent2 = together()
    result = {"serial": serial, "again": again, "concurrent": concurrent, "concurrent2": concurrent2}
    with open(sys.argv[1], "w") as handle:
        json.dump(result, handle, indent=1)
    checks = [("again == serial", [x == y for x, y in zip(again, serial)])]
    if len(sys.argv) > 2:
        with open(sys.argv[2]) as handle:
            reference = json.load(handle)
        checks.append(("serial == reference", [all(x.get(k) == v for k, v in y.items()) for x, y in zip(serial, reference["serial"])]))
    for name, run in (("serial facts", serial), ("concurrent facts", concurrent), ("concurrent2 facts", concurrent2)):
        checks.append((name, [holds(i, r) for i, r in enumerate(run)]))
    ok = True
    for name, same in checks:
        ok &= all(same)
        print(f"{name:22s} {same}")
    for i, r in enumerate(serial):
        print(i, r["prompt_tokens"], repr(r["content"][:80]))
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
