#!/usr/bin/env python3
# usage: template_cases.py --out BODIES.jsonl
#        template_cases.py --serve URL --model MODEL --out COUNTS.jsonl [--limit N] [--concurrency C]
#        template_cases.py --llamacpp BASE_URL --out COUNTS.jsonl [--add-special] [--limit N]
#        template_cases.py --compare A.jsonl B.jsonl
# Multi-turn request bodies for chat-template diffing. --serve sends each body
# with max_tokens 1 and records usage.prompt_tokens; --llamacpp renders each
# body with /apply-template and counts it with /tokenize; --compare reports the
# ids whose prompt token counts differ, grouped by feature.
import argparse
import collections
import concurrent.futures as cf
import json
import random
import sys
import urllib.error
import urllib.request

COUNT = 300
EFFORTS = [None, "none", "low", "medium", "high", "xhigh"]
KWARGS = [None, {"enable_thinking": False}, {"enable_thinking": True}, {"preserve_thinking": False},
          {"enable_thinking": True, "preserve_thinking": False}]
SYSTEM_MODES = ["none", "system", "developer", "system+developer", "system-parts"]
ASSISTANT_KINDS = ["plain", "reasoning_content", "reasoning", "tool_single", "tool_parallel", "tool_reasoning",
                   "tool_with_content"]


def fn(name, description, properties, required=()):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": list(required)}}}


TOOLS = [
    fn("get_weather", "Current weather for a city.",
       {"city": {"type": "string"}, "units": {"type": "string", "enum": ["metric", "imperial"]}}, ["city"]),
    fn("search_docs", "Search documentation.",
       {"query": {"type": "string"}, "filter": {"type": "object", "properties": {
           "tags": {"type": "array", "items": {"type": "string"}},
           "range": {"type": "object", "properties": {"min": {"type": "integer"}, "max": {"type": "integer"}}}}},
        "limit": {"type": "integer"}}, ["query"]),
    fn("run_sql", "Run a read-only SQL query.", {"sql": {"type": "string"}, "params": {"type": "array"}}, ["sql"]),
    fn("create_event", "Create a calendar event.",
       {"title": {"type": "string"}, "when": {"type": "object", "properties": {
           "start": {"type": "string"}, "end": {"type": "string"}, "tz": {"type": "string"}}},
        "attendees": {"type": "array", "items": {"type": "object", "properties": {
            "email": {"type": "string"}, "optional": {"type": "boolean"}}}}}, ["title", "when"]),
    fn("noop", "Takes no arguments.", {}),
]


def arguments(rng, tool, nested):
    name = tool["function"]["name"]
    if name == "get_weather":
        return {"city": rng.choice(["Paris", "Zürich", "São Paulo", "東京", "Reykjavík"]),
                "units": rng.choice(["metric", "imperial"])}
    if name == "search_docs":
        args = {"query": rng.choice(["kv cache \"eviction\"", "rope scaling", "line1\nline2", "a\\b"])}
        if nested:
            args["filter"] = {"tags": rng.sample(["gpu", "tp", "moe", "ring"], 2),
                              "range": {"min": rng.randrange(5), "max": 10 + rng.randrange(90)}}
            args["limit"] = rng.choice([1, 10, None])
        return args
    if name == "run_sql":
        return {"sql": "SELECT id, name FROM users WHERE age > ? AND city = ?", "params": [30, "Oslo"]}
    if name == "create_event":
        args = {"title": rng.choice(["Standup", "Design review", "1:1"]),
                "when": {"start": "2026-03-01T09:00", "end": "2026-03-01T09:15", "tz": "Europe/Berlin"}}
        if nested:
            args["attendees"] = [{"email": "a@example.com", "optional": False}, {"email": "b@example.com",
                                                                                 "optional": True}]
        return args
    return {}


def result_for(rng, name):
    return {"get_weather": json.dumps({"temp": rng.randrange(-5, 30), "sky": "clear"}),
            "search_docs": "1. Ring exchange\n2. Pool sizing",
            "run_sql": json.dumps([{"id": 1, "name": "Ada"}, {"id": 2, "name": "Lin"}]),
            "create_event": "created event ev_" + str(rng.randrange(1000, 9999)),
            "noop": "ok"}[name]


def text(rng, kind, i):
    pool = {"user": ["What's the weather like?", "Find the docs on ring exchange.", "How many users are over 30?",
                     "Book a standup for tomorrow.", "Thanks! Can you also check Paris?", "Summarise that.",
                     "Why?", "Ok, and then?", "Explain like I'm five.", "Use metric units please."],
            "assistant": ["Sure, here it is.", "It is 14 °C and clear.", "Done — the event is booked.",
                          "There are two users over 30.", "Here is a short summary.", "Because the cache is full."],
            "thought": ["The user wants weather; I should call the tool.", "Let me think about which tool fits.",
                        "Two lookups are independent, so I can call both at once.",
                        "I already have the result; answer directly."]}[kind]
    return pool[(i + rng.randrange(len(pool))) % len(pool)]


def content(value, parts):
    return [{"type": "text", "text": value}] if parts else value


def build(i):
    rng = random.Random(f"template-{i}")
    effort = EFFORTS[i % len(EFFORTS)]
    kwargs = KWARGS[(i // len(EFFORTS)) % len(KWARGS)]
    system_mode = SYSTEM_MODES[(i // 30) % len(SYSTEM_MODES)]
    history = (i // 7) % 4
    end_on_tool = i % 3 == 2
    use_tools = rng.random() < 0.75 or end_on_tool
    parts = rng.random() < 0.15
    nested = rng.random() < 0.5
    args_as_object = rng.random() < 0.15
    features = [f"system:{system_mode}", f"history:{history}", f"end:{'tool' if end_on_tool else 'user'}"]
    tools = rng.sample(TOOLS, rng.randrange(1, len(TOOLS) + 1)) if use_tools else []
    features.append(f"tools:{len(tools)}")
    messages = []
    if system_mode in ("system", "system+developer"):
        messages.append({"role": "system", "content": "You are a helpful assistant. Be concise."})
    if system_mode in ("developer", "system+developer"):
        messages.append({"role": "developer", "content": "Prefer tools when they apply. Never invent results."})
    if system_mode == "system-parts":
        messages.append({"role": "system", "content": [{"type": "text", "text": "You are helpful."},
                                                       {"type": "text", "text": "Answer in English."}]})
    if parts:
        features.append("content:parts")
    call_counter = [0]

    def calls(n):
        out = []
        for tool in rng.sample(tools, min(n, len(tools))) if n > 1 else [rng.choice(tools)]:
            call_counter[0] += 1
            args = arguments(rng, tool, nested)
            out.append({"id": f"call_{i}_{call_counter[0]}", "type": "function", "function": {
                "name": tool["function"]["name"], "arguments": args if args_as_object else json.dumps(args,
                                                                                                    ensure_ascii=False)}})
        return out

    def tool_turn(kind, last):
        n = rng.randrange(2, 5) if kind == "tool_parallel" or (last and rng.random() < 0.5) else 1
        made = calls(n)
        entry = {"role": "assistant", "content": text(rng, "assistant", i) if kind == "tool_with_content" else None,
                 "tool_calls": made}
        if kind == "tool_reasoning":
            entry[rng.choice(["reasoning_content", "reasoning"])] = text(rng, "thought", i)
        order = list(made)
        if len(order) > 1:
            rng.shuffle(order)
            if order == made:
                order.reverse()
            features.append(f"parallel:{len(made)}:reordered")
        results = []
        for call in order:
            name = call["function"]["name"]
            result = {"role": "tool", "tool_call_id": call["id"], "content": result_for(rng, name)}
            if rng.random() < 0.5:
                result["name"] = name
            results.append(result)
        return [entry] + results

    for h in range(history):
        messages.append({"role": "user", "content": content(text(rng, "user", i + h), parts)})
        kind = rng.choice(ASSISTANT_KINDS if tools else ASSISTANT_KINDS[:3])
        features.append(f"assistant:{kind}")
        if kind.startswith("tool"):
            messages += tool_turn(kind, False)
            messages.append({"role": "assistant", "content": text(rng, "assistant", i + h)})
        else:
            entry = {"role": "assistant", "content": text(rng, "assistant", i + h)}
            if kind in ("reasoning_content", "reasoning"):
                entry[kind] = text(rng, "thought", i + h)
            messages.append(entry)
    messages.append({"role": "user", "content": content(text(rng, "user", i + history), parts)})
    if end_on_tool:
        kind = rng.choice(["tool_single", "tool_parallel", "tool_reasoning", "tool_with_content"])
        features.append(f"assistant:{kind}")
        messages += tool_turn(kind, True)
    if tools and any(m.get("tool_calls") for m in messages):
        features.append("args:" + ("object" if args_as_object else "string") + (":nested" if nested else ""))
    body = {"messages": messages}
    if tools:
        body["tools"] = tools
    if effort is not None:
        body["reasoning_effort"] = effort
        features.append(f"effort:{effort}")
    if kwargs is not None:
        body["chat_template_kwargs"] = kwargs
        features.append("kwargs:" + ",".join(f"{k}={str(v).lower()}" for k, v in kwargs.items()))
    return {"id": f"tpl-{i:03d}", "features": sorted(set(features)), "body": body}


def build_all():
    return [build(i) for i in range(COUNT)]


def post(url, body, timeout):
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def measure(args, case):
    out = {"id": case["id"], "features": case["features"]}
    try:
        if args.serve:
            url = args.serve.rstrip("/")
            url = url if url.endswith("/chat/completions") else url + "/v1/chat/completions"
            reply = post(url, {**case["body"], "model": args.model, "max_tokens": 1, "temperature": 0,
                               "stream": False}, args.timeout)
            out["prompt_tokens"] = reply["usage"]["prompt_tokens"]
        else:
            base = args.llamacpp.rstrip("/")
            prompt = post(base + "/apply-template", case["body"], args.timeout)["prompt"]
            tokens = post(base + "/tokenize", {"content": prompt, "add_special": args.add_special,
                                               "parse_special": True}, args.timeout)["tokens"]
            out["prompt_tokens"], out["prompt"] = len(tokens), prompt
    except urllib.error.HTTPError as error:
        out["error"] = f"HTTP {error.code}: {error.read()[:300].decode(errors='replace')}"
    except Exception as error:
        out["error"] = f"{type(error).__name__}: {error}"[:300]
    return out


def compare(path_a, path_b):
    load = lambda p: {r["id"]: r for r in map(json.loads, open(p, encoding="utf-8")) if r}
    a, b = load(path_a), load(path_b)
    same, differ, missing = 0, [], []
    for key in sorted(set(a) | set(b)):
        x, y = a.get(key, {}), b.get(key, {})
        if "prompt_tokens" not in x or "prompt_tokens" not in y:
            missing.append(key)
        elif x["prompt_tokens"] == y["prompt_tokens"]:
            same += 1
        else:
            differ.append((key, x, y))
    print(f"same {same}  differ {len(differ)}  missing or error {len(missing)}")
    by_feature, totals = collections.Counter(), collections.Counter()
    for r in a.values():
        totals.update(r.get("features") or [])
    for key, x, y in differ:
        by_feature.update(x.get("features") or y.get("features") or [])
        line = f"{key} {x['prompt_tokens']} vs {y['prompt_tokens']}"
        if x.get("prompt") and y.get("prompt"):
            n = next((k for k, (c, d) in enumerate(zip(x["prompt"], y["prompt"])) if c != d),
                     min(len(x["prompt"]), len(y["prompt"])))
            line += f"  first diff at char {n}: {x['prompt'][n:n + 40]!r} vs {y['prompt'][n:n + 40]!r}"
        print(line)
    if differ:
        print("features of differing cases (differing/total):")
        for feature, count in by_feature.most_common():
            print(f"  {feature:40s} {count}/{totals[feature]}")
    for key in missing:
        print(f"{key} missing: {a.get(key, {}).get('error', 'absent')} | {b.get(key, {}).get('error', 'absent')}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out")
    p.add_argument("--serve", help="base URL or /v1/chat/completions URL")
    p.add_argument("--model")
    p.add_argument("--llamacpp", help="llama.cpp server base URL")
    p.add_argument("--add-special", action="store_true")
    p.add_argument("--compare", nargs=2)
    p.add_argument("--limit", type=int)
    p.add_argument("--ids", help="comma list of case ids")
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--timeout", type=int, default=600)
    args = p.parse_args()
    if args.compare:
        compare(*args.compare)
        return
    cases = build_all()
    if args.ids:
        wanted = set(args.ids.split(","))
        cases = [c for c in cases if c["id"] in wanted]
    cases = cases[:args.limit] if args.limit else cases
    if not (args.serve or args.llamacpp):
        out = open(args.out, "w", encoding="utf-8") if args.out else sys.stdout
        for case in cases:
            out.write(json.dumps(case, ensure_ascii=False) + "\n")
        features = collections.Counter(f.split(":")[0] + ":" + f.split(":")[1] for c in cases for f in c["features"])
        print(f"{len(cases)} bodies; " + ", ".join(f"{k} {v}" for k, v in sorted(features.items())), file=sys.stderr)
        return
    if args.serve and not args.model:
        p.error("--serve needs --model")
    with open(args.out, "w", encoding="utf-8") as out, cf.ThreadPoolExecutor(max(1, args.concurrency)) as pool:
        for result in pool.map(lambda c: measure(args, c), cases):
            out.write(json.dumps(result, ensure_ascii=False) + "\n")
            out.flush()
            print(result["id"], result.get("prompt_tokens", result.get("error")), file=sys.stderr)


if __name__ == "__main__":
    main()
