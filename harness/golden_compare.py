#!/usr/bin/env python3
# usage: golden_compare.py RUN.json REFERENCE.json
# Compares golden.py serial answers with a reference from another engine: the
# prompt token count must match exactly and the key facts must hold wherever
# they hold in the reference; the text is reported as the length of the common
# prefix, since two engines agree only up to their first near-tied token.
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from golden import holds


def common(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def main():
    run = json.load(open(sys.argv[1]))["serial"]
    ref = json.load(open(sys.argv[2]))["serial"]
    ok = True
    for i, (x, y) in enumerate(zip(run, ref)):
        same_prompt = x["prompt_tokens"] == y["prompt_tokens"]
        facts = holds(i, x)
        ok &= same_prompt and (facts or not holds(i, y))
        tx = x["reasoning"] + "\x00" + x["content"]
        ty = y["reasoning"] + "\x00" + y["content"]
        n = common(tx, ty)
        print(f"{i} prompt_tokens {x['prompt_tokens']}/{y['prompt_tokens']} facts={facts} "
              f"completion {x['completion_tokens']}/{y['completion_tokens']} "
              f"common {n}/{max(len(tx), len(ty))} chars identical={tx == ty}")
        if tx != ty:
            print(f"   run: {tx[max(0, n - 40):n + 60]!r}")
            print(f"   ref: {ty[max(0, n - 40):n + 60]!r}")
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
