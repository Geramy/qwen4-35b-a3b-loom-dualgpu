#!/usr/bin/env python3
# usage: run.py --url URL --model MODEL --out RUNS.jsonl [--limit N] [--settings REGEX] [--category C] ...
# Runs loop-test cases against any /v1/chat/completions endpoint
# over a settings matrix and appends one JSON record per run. Runs already in
# the output without an error are skipped, so an interrupted run resumes.
import argparse
import concurrent.futures as cf
import itertools
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent_env import history_message, run_episode, turn_record
from cases import CATEGORIES, build_cases

RETRY_STATUS = {429, 502, 503, 504}


def chat_url(url):
    url = url.rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    return url + ("/chat/completions" if url.endswith("/v1") else "/v1/chat/completions")


def number(text):
    if text == "unset":
        return None
    value = float(text)
    return int(value) if value.is_integer() else value


def setting_name(s):
    return f"eff={s['effort']},temp={s['temperature']},seed={s['seed']},pres={s['presence_penalty']}"


def settings_matrix(args):
    out = []
    for effort, temperature, seed, presence in itertools.product(
            args.efforts.split(","), [number(x) for x in args.temperatures.split(",")],
            args.seeds.split(","), [number(x) for x in args.presence.split(",")]):
        s = {"effort": effort, "temperature": temperature, "seed": seed, "presence_penalty": presence}
        s["name"] = setting_name(s)
        if not args.settings or re.search(args.settings, s["name"]):
            out.append(s)
    return out


def request_body(args, case, setting):
    body = {"model": args.model, "max_tokens": min(case["max_tokens"], args.max_tokens or case["max_tokens"])}
    for key in ("temperature", "presence_penalty"):
        if setting[key] is not None:
            body[key] = setting[key]
    if setting["seed"] == "fixed":
        body["seed"] = args.seed_value
    thinking = setting["effort"] not in ("none", "off")
    if args.think_via in ("effort", "both"):
        body["reasoning_effort"] = setting["effort"]
    if args.think_via in ("kwargs", "both"):
        body["chat_template_kwargs"] = {"enable_thinking": thinking}
    if case.get("tools"):
        body["tools"] = case["tools"]
    body.update(args.extra)
    return body


def post(args, body):
    data = json.dumps(body).encode()
    headers = {"Content-Type": "application/json", **args.headers}
    for attempt in range(args.retries + 1):
        try:
            request = urllib.request.Request(args.url, data, headers, method="POST")
            with urllib.request.urlopen(request, timeout=args.timeout) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            detail = error.read()[:300].decode(errors="replace")
            if error.code not in RETRY_STATUS or attempt == args.retries:
                raise RuntimeError(f"HTTP {error.code}: {detail}") from None
        except (urllib.error.URLError, ConnectionError, TimeoutError) as error:
            if attempt == args.retries:
                raise RuntimeError(f"{type(error).__name__}: {error}") from None
        time.sleep(min(60, 5 * 2 ** attempt))


def run_one(args, case, setting, run_id):
    base = request_body(args, case, setting)
    send = lambda messages: post(args, {**base, "messages": messages})
    record = {"run_id": run_id, "case_id": case["id"], "category": case["category"], "split": case["split"],
              "case_hash": case["hash"], "setting": setting, "max_tokens": base["max_tokens"],
              "url": args.url, "model": args.model, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    started = time.time()
    try:
        if case.get("agent"):
            record.update(run_episode(send, case, args.max_turns))
        else:
            messages = [dict(m) for m in case["messages"]]
            turns = []
            for followup in [None] + list(case.get("followups") or []):
                if followup is not None:
                    messages.append({"role": "user", "content": followup})
                t = time.time()
                reply = send(messages)
                turns.append(turn_record(reply, time.time() - t))
                messages.append(history_message(reply))
            record["turns"] = turns
        last = record["turns"][-1]
        record["finish_reason"] = last["finish_reason"]
        record["usage"] = {key: sum(t["usage"].get(key) or 0 for t in record["turns"])
                           for key in ("prompt_tokens", "completion_tokens")}
    except Exception as error:
        record["error"] = str(error)[:500]
    record["wall"] = round(time.time() - started, 3)
    return record


def interleave(pairs, rng):
    rng.shuffle(pairs)
    by_category = {c: [p for p in pairs if p[0]["category"] == c] for c in CATEGORIES}
    out = []
    while any(by_category.values()):
        for c in CATEGORIES:
            if by_category[c]:
                out.append(by_category[c].pop())
    return out


def done_ids(path):
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if "error" not in record:
                    done.add(record["run_id"])
    return done


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--efforts", default="none,high", help="comma list; none/off disables thinking")
    p.add_argument("--temperatures", default="0,0.6,1.0")
    p.add_argument("--seeds", default="fixed,unset")
    p.add_argument("--presence", default="0,1.5")
    p.add_argument("--seed-value", type=int, default=1234)
    p.add_argument("--settings", help="regex over setting names, e.g. 'eff=high,temp=0,'")
    p.add_argument("--category", help="comma list of categories")
    p.add_argument("--cases", help="regex over case ids")
    p.add_argument("--split", choices=["tune", "heldout", "all"], default="all")
    p.add_argument("--limit", type=int, help="run a deterministic, category-interleaved sample of N runs")
    p.add_argument("--sample-seed", type=int, default=0)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--max-tokens", type=int, help="cap every case's max_tokens")
    p.add_argument("--max-turns", type=int, help="cap agent episode turns")
    p.add_argument("--think-via", choices=["effort", "kwargs", "both"], default="effort")
    p.add_argument("--extra", default="{}", help="JSON merged into every request body")
    p.add_argument("--header", action="append", default=[], help="'Name: value', repeatable")
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--retries", type=int, default=4)
    p.add_argument("--list", action="store_true", help="print the planned runs and exit")
    args = p.parse_args()
    args.url = chat_url(args.url)
    args.extra = json.loads(args.extra)
    args.headers = dict(h.split(":", 1) for h in args.header)
    args.headers = {k.strip(): v.strip() for k, v in args.headers.items()}
    if os.environ.get("API_KEY") and "Authorization" not in args.headers:
        args.headers["Authorization"] = "Bearer " + os.environ["API_KEY"]
    return args


def main():
    args = parse_args()
    cases = build_cases()
    if args.category:
        wanted = set(args.category.split(","))
        cases = [c for c in cases if c["category"] in wanted]
    if args.cases:
        cases = [c for c in cases if re.search(args.cases, c["id"])]
    if args.split != "all":
        cases = [c for c in cases if c["split"] == args.split]
    settings = settings_matrix(args)
    pairs = [(c, s, r) for c in cases for s in settings for r in range(args.repeats)]
    pairs = interleave(pairs, random.Random(args.sample_seed))
    if args.limit:
        pairs = pairs[:args.limit]
    run_id = lambda c, s, r: f"{c['id']}@{s['name']}" + (f"#{r}" if args.repeats > 1 else "")
    if args.list:
        for c, s, r in pairs:
            print(run_id(c, s, r))
        print(f"{len(pairs)} runs over {len(cases)} cases and {len(settings)} settings", file=sys.stderr)
        return
    done = done_ids(args.out)
    todo = [(c, s, r) for c, s, r in pairs if run_id(c, s, r) not in done]
    print(f"{len(pairs)} planned, {len(pairs) - len(todo)} already done, {len(todo)} to run -> {args.url}",
          file=sys.stderr)
    lock = threading.Lock()
    with open(args.out, "a", encoding="utf-8") as out, cf.ThreadPoolExecutor(max(1, args.concurrency)) as pool:
        futures = [pool.submit(run_one, args, c, s, run_id(c, s, r)) for c, s, r in todo]
        for n, future in enumerate(cf.as_completed(futures), 1):
            record = future.result()
            with lock:
                out.write(json.dumps(record) + "\n")
                out.flush()
            tail = record.get("error") or (f"finish={record['finish_reason']} turns={len(record['turns'])} "
                                           f"completion={record['usage']['completion_tokens']}")
            print(f"[{n}/{len(todo)}] {record['run_id']} {record['wall']:.1f}s {tail}", file=sys.stderr)


if __name__ == "__main__":
    main()
