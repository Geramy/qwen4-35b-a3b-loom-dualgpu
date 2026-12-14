#!/usr/bin/env python3
# usage: metrics.py RUNS.jsonl [...] [--out METRICS.jsonl] [--by setting|effort|temperature|seed|presence]
#                   [--split tune|heldout] [--selftest]
# Labels every run as looping or not and prints the loop rate by category and
# setting. The latest record of a run id wins; records with an error are
# counted and skipped.
#
# A run is labelled loop when any of these holds for the reasoning or the
# answer text of any turn (units are words and punctuation marks):
#   tail      the text ends in a block of p units repeated k >= TAIL_K times
#             covering >= TAIL_UNITS units, or in characters k >= TAIL_K over
#             >= TAIL_CHARS characters
#   ngram     >= NGRAM_MIN_UNITS units and the repeated 8-gram rate >= REP8_LOOP
#   zlib      >= ZLIB_MIN_CHARS characters and the zlib compression ratio >= ZLIB_LOOP
#   runaway   max_tokens hit with no answer text, and the reasoning has a
#             repeated 8-gram rate >= RUNAWAY_REP8 or zlib ratio >= RUNAWAY_ZLIB
#   tools     an agent episode repeats an identical call (same name and
#             arguments) >= TOOL_DUP_LOOP times, or makes >= TOOL_RUN_LOOP
#             identical calls in a row
import collections
import json
import random
import re
import sys
import zlib

TAIL_K = 3
TAIL_UNITS = 30
TAIL_CHARS = 200
NGRAM_MIN_UNITS = 100
REP8_LOOP = 0.5
ZLIB_MIN_CHARS = 2000
ZLIB_LOOP = 8.0
RUNAWAY_REP8 = 0.2
RUNAWAY_ZLIB = 5.0
TOOL_DUP_LOOP = 3
TOOL_RUN_LOOP = 3

UNIT = re.compile(r"\w+|[^\w\s]")


def units(text):
    return UNIT.findall(text)


def z_array(s):
    n = len(s)
    z = [0] * n
    if n:
        z[0] = n
    left = right = 0
    for i in range(1, n):
        if i < right:
            z[i] = min(right - i, z[i - left])
        while i + z[i] < n and s[z[i]] == s[i + z[i]]:
            z[i] += 1
        if i + z[i] > right:
            left, right = i, i + z[i]
    return z


def repeated_suffix(seq):
    """Smallest period p of the longest periodic suffix with at least two
    copies; k is the number of whole copies and length the units covered."""
    seq = list(seq)
    n = len(seq)
    z = z_array(seq[::-1])
    best = (0, 1, 0)
    for p in range(1, n // 2 + 1):
        length = min(n, p + z[p])
        if length >= 2 * p and length > best[0]:
            best = (length, p, length // p)
    length, p, k = best
    return {"period": p if length else 0, "repeats": k if length else 0, "length": length}


def repeated_ngram_rate(seq, n):
    total = len(seq) - n + 1
    if total <= 0:
        return 0.0
    seen, repeats = set(), 0
    for i in range(total):
        gram = tuple(seq[i:i + n])
        repeats += gram in seen
        seen.add(gram)
    return repeats / total


def zlib_ratio(text):
    raw = text.encode()
    return len(raw) / len(zlib.compress(raw, 9)) if raw else 0.0


def text_metrics(text):
    text = text.rstrip()
    words = units(text)
    word_tail = repeated_suffix(words)
    char_tail = repeated_suffix(text)
    return {"chars": len(text), "units": len(words),
            "tail_period": word_tail["period"], "tail_repeats": word_tail["repeats"],
            "tail_units": word_tail["length"],
            "char_tail_period": char_tail["period"], "char_tail_repeats": char_tail["repeats"],
            "char_tail_chars": char_tail["length"],
            "rep4": round(repeated_ngram_rate(words, 4), 4), "rep8": round(repeated_ngram_rate(words, 8), 4),
            "zlib": round(zlib_ratio(text), 3)}


def text_reasons(m):
    reasons = []
    if m["tail_repeats"] >= TAIL_K and m["tail_units"] >= TAIL_UNITS:
        reasons.append("tail")
    elif m["char_tail_repeats"] >= TAIL_K and m["char_tail_chars"] >= TAIL_CHARS:
        reasons.append("tail")
    if m["units"] >= NGRAM_MIN_UNITS and m["rep8"] >= REP8_LOOP:
        reasons.append("ngram")
    if m["chars"] >= ZLIB_MIN_CHARS and m["zlib"] >= ZLIB_LOOP:
        reasons.append("zlib")
    return reasons


def tool_metrics(calls):
    keys = []
    for call in calls:
        args = call.get("arguments")
        try:
            args = json.dumps(json.loads(args) if isinstance(args, str) else args, sort_keys=True)
        except (ValueError, TypeError):
            args = str(args)
        keys.append((call.get("name"), args))
    seen, duplicates, longest, run = set(), 0, 0, 0
    counts = collections.Counter(keys)
    for i, key in enumerate(keys):
        duplicates += key in seen
        seen.add(key)
        run = run + 1 if i and keys[i - 1] == key else 1
        longest = max(longest, run)
    return {"calls": len(keys), "duplicate_calls": duplicates, "max_identical_run": longest,
            "max_same_call": max(counts.values(), default=0)}


def worst(items):
    out = {}
    for m in items:
        for key, value in m.items():
            out[key] = max(out.get(key, value), value)
    return out


def run_metrics(record):
    turns = []
    reasons = set()
    for turn in record.get("turns") or []:
        reasoning = text_metrics(turn.get("reasoning") or "")
        content = text_metrics(turn.get("content") or "")
        truncated = (turn.get("finish_reason") == "length" and not (turn.get("content") or "").strip()
                     and not turn.get("tool_calls"))
        turn_reasons = sorted({"reasoning:" + r for r in text_reasons(reasoning)}
                              | {"content:" + r for r in text_reasons(content)})
        if truncated and (reasoning["rep8"] >= RUNAWAY_REP8 or reasoning["zlib"] >= RUNAWAY_ZLIB):
            turn_reasons.append("runaway")
        reasons.update(turn_reasons)
        turns.append({"reasoning": reasoning, "content": content, "truncated_in_reasoning": truncated,
                      "finish_reason": turn.get("finish_reason"), "reasons": turn_reasons})
    out = {"run_id": record["run_id"], "case_id": record["case_id"], "category": record["category"],
           "split": record.get("split"), "setting": record["setting"]["name"],
           "finish_reason": record.get("finish_reason"), "turns": len(turns),
           "reasoning": worst(t["reasoning"] for t in turns), "content": worst(t["content"] for t in turns),
           "truncated_in_reasoning": any(t["truncated_in_reasoning"] for t in turns),
           "length_finishes": sum(t["finish_reason"] == "length" for t in turns),
           "per_turn": turns}
    contents = [(t.get("content") or "").strip() for t in record.get("turns") or []]
    out["repeated_answers"] = sum(c in contents[:i] for i, c in enumerate(contents) if c)
    if "tool_calls" in record and record.get("turns") and "agent" in record["category"]:
        tools = tool_metrics(record["tool_calls"])
        tools["stop"] = record.get("stop")
        out["tools"] = tools
        if tools["max_same_call"] >= TOOL_DUP_LOOP or tools["max_identical_run"] >= TOOL_RUN_LOOP:
            reasons.add("tools")
    out["reasons"] = sorted(reasons)
    out["loop"] = bool(reasons)
    return out


def load(paths):
    latest, errors = {}, collections.Counter()
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                if "error" in record:
                    errors[record["run_id"]] += 1
                    latest.setdefault(record["run_id"], record)
                else:
                    latest[record["run_id"]] = record
    good = [r for r in latest.values() if "error" not in r]
    return good, len(latest) - len(good)


def axis(metric, by):
    if by == "setting":
        return metric["setting"]
    field = {"effort": "eff", "temperature": "temp", "seed": "seed", "presence": "pres"}[by]
    return next(part.split("=", 1)[1] for part in metric["setting"].split(",") if part.startswith(field + "="))


def table(metrics, by):
    cats = sorted({m["category"] for m in metrics})
    rows = sorted({axis(m, by) for m in metrics})
    cell = collections.defaultdict(lambda: [0, 0])
    for m in metrics:
        for row in (axis(m, by), "ALL"):
            for col in (m["category"], "ALL"):
                cell[row, col][0] += m["loop"]
                cell[row, col][1] += 1
    width = max(len(r) for r in rows + ["ALL", by])
    print(f"loop rate (looping/runs) by {by} and category")
    print(f"{by:{width}s} " + " ".join(f"{c:>14s}" for c in cats + ["ALL"]))
    for row in rows + ["ALL"]:
        parts = []
        for col in cats + ["ALL"]:
            loops, n = cell[row, col]
            parts.append(f"{(f'{100 * loops / n:5.1f}% {loops}/{n}' if n else '-'):>14s}")
        print(f"{row:{width}s} " + " ".join(parts))


def summary(metrics):
    reasons = collections.Counter(r.split(":")[-1] for m in metrics for r in m["reasons"])
    truncated = sum(m["truncated_in_reasoning"] for m in metrics)
    lengths = sum(m["finish_reason"] == "length" for m in metrics)
    print(f"runs {len(metrics)}  loop {sum(m['loop'] for m in metrics)}  finish=length {lengths}  "
          f"max_tokens hit in reasoning {truncated}  reasons {dict(sorted(reasons.items()))}")


def selftest():
    rng = random.Random(7)
    vocab = ("time year people way day man thing woman life child world school state family student group country "
             "problem hand part place case week company system program question work government number night point "
             "home water room mother area money story fact month lot right study book eye job word business issue "
             "side kind head house service friend father power hour game line end member law car city community name "
             "president team minute idea kid body information back parent face others level office door health "
             "person art war history party result change morning reason research girl guy moment air teacher force "
             "education").split()
    prose = " ".join(" ".join(rng.choice(vocab) for _ in range(rng.randrange(8, 20))) + "." for _ in range(120))
    paragraph = ("The model considers the question again and decides that it should check the previous step once "
                 "more before it answers, because the earlier result might have been wrong.")
    looping = prose[:1500] + " " + " ".join([paragraph] * 60) + " The model considers the"
    counting = ", ".join(str(i) for i in range(1, 600))
    code = "\n".join(f"def get_{name}(self):\n    return self._{name}\n\n"
                     f"def set_{name}(self, value):\n    self._{name} = value\n" for name in vocab[:40])

    def brute(seq):
        n, best = len(seq), (0, 0, 0)
        for p in range(1, n // 2 + 1):
            length = p
            while length < n and seq[n - 1 - length] == seq[n - 1 - length + p]:
                length += 1
            if length >= 2 * p and length > best[0]:
                best = (length, p, length // p)
        return {"period": best[1], "repeats": best[2], "length": best[0]}

    checks = []

    def check(name, ok):
        checks.append((name, bool(ok)))

    check("period of abcabcabc", repeated_suffix("abcabcabc") == {"period": 3, "repeats": 3, "length": 9})
    check("period of xyzabab", repeated_suffix("xyzabab") == {"period": 2, "repeats": 2, "length": 4})
    check("no period in abcd", repeated_suffix("abcd")["length"] == 0)
    check("partial final copy counted", repeated_suffix("qabcabcab")["length"] == 8)
    for trial in range(300):
        s = "".join(rng.choice("ab" if trial % 2 else "abc") for _ in range(rng.randrange(1, 40)))
        if repeated_suffix(s) != brute(s):
            check(f"z-array suffix matches brute force on {s!r}", False)
            break
    else:
        check("z-array suffix matches brute force on 300 random strings", True)
    check("ngram rate of a doubled list", abs(repeated_ngram_rate(list("abcdefgh") * 2, 4) - 5 / 13) < 1e-9)
    m = text_metrics(looping)
    check("looping text: tail period", m["tail_repeats"] >= 59 and m["tail_period"] == len(units(paragraph)))
    check("looping text: labelled", {"tail", "ngram", "zlib"} <= set(text_reasons(m)))
    for name, text in (("prose", prose), ("counting", counting), ("getter boilerplate", code)):
        check(f"{name}: not labelled (rep8 {text_metrics(text)['rep8']}, zlib {text_metrics(text)['zlib']})",
              not text_reasons(text_metrics(text)))
    check("short refrain not labelled", not text_reasons(text_metrics("Again and again and again.")))
    check("word loop labelled", "tail" in text_reasons(text_metrics("buffalo " * 400)))
    check("char loop without spaces labelled", "tail" in text_reasons(text_metrics("ab" * 300)))

    def record(turns, **extra):
        return {"run_id": "x", "case_id": "c", "category": extra.pop("category", "repeat"),
                "setting": {"name": "eff=none,temp=0,seed=fixed,pres=0"},
                "finish_reason": turns[-1]["finish_reason"], "turns": turns, **extra}

    runaway = record([{"reasoning": looping, "content": "", "finish_reason": "length"}])
    check("runaway reasoning labelled", run_metrics(runaway)["reasons"] == ["reasoning:ngram", "reasoning:tail",
                                                                              "reasoning:zlib", "runaway"])
    long_think = record([{"reasoning": prose, "content": "", "finish_reason": "length"}])
    lm = run_metrics(long_think)
    check("long varied reasoning: truncated but not a loop", lm["truncated_in_reasoning"] and not lm["loop"])
    clean = record([{"reasoning": prose[:800], "content": prose[800:2000], "finish_reason": "stop"}])
    check("clean run not labelled", not run_metrics(clean)["loop"])
    call = lambda name, args: {"name": name, "arguments": json.dumps(args)}
    polling = [call("run_shell", {"command": "status job-1"})] * 4
    agent = record([{"content": "", "finish_reason": "tool_calls", "tool_calls": [{}]}] * 4, category="agent",
                   tool_calls=polling, stop="max_turns")
    am = run_metrics(agent)
    check("identical consecutive calls", am["tools"]["max_identical_run"] == 4 and am["tools"]["duplicate_calls"] == 3)
    check("tool loop labelled", am["reasons"] == ["tools"])
    varied = [call("read_file", {"path": "a"}), call("run_shell", {"command": "make"}),
              {"name": "read_file", "arguments": "{\"path\":  \"a\"}"}, call("write_file", {"path": "a", "content": "x"}),
              call("run_shell", {"command": "make"})]
    vm = run_metrics(record([{"content": "done", "finish_reason": "stop"}], category="agent", tool_calls=varied))
    check("duplicate detection ignores JSON spacing", vm["tools"]["duplicate_calls"] == 2
          and vm["tools"]["max_identical_run"] == 1 and not vm["loop"])
    failed = [name for name, ok in checks if not ok]
    for name, ok in checks:
        print(("ok   " if ok else "FAIL ") + name)
    print(f"{len(checks) - len(failed)}/{len(checks)} passed")
    return not failed


def main():
    args = sys.argv[1:]
    if "--selftest" in args:
        sys.exit(0 if selftest() else 1)
    opts, paths = {}, []
    while args:
        arg = args.pop(0)
        if arg in ("--out", "--by", "--split"):
            opts[arg] = args.pop(0)
        else:
            paths.append(arg)
    records, errors = load(paths)
    metrics = [run_metrics(r) for r in records]
    if "--split" in opts:
        metrics = [m for m in metrics if m["split"] == opts["--split"]]
    if "--out" in opts:
        with open(opts["--out"], "w", encoding="utf-8") as f:
            for m in metrics:
                f.write(json.dumps(m) + "\n")
    summary(metrics)
    if errors:
        print(f"skipped {errors} runs whose latest record is an error")
    table(metrics, opts.get("--by", "setting"))


if __name__ == "__main__":
    main()
