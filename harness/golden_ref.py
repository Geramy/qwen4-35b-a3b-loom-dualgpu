#!/usr/bin/env python3
# usage: PORT=18093 golden_ref.py OUT.json
# The four golden prompts, serially and twice, against any OpenAI-compatible
# server; writes the "serial" and "again" sections golden.py reads.
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from golden import PROMPTS, ask


def main():
    serial = [ask(p) for p in PROMPTS]
    again = [ask(p) for p in PROMPTS]
    with open(sys.argv[1], "w") as handle:
        json.dump({"serial": serial, "again": again}, handle, indent=1)
    print("again == serial", [x == y for x, y in zip(again, serial)])
    for i, r in enumerate(serial):
        print(i, r["prompt_tokens"], r["completion_tokens"], repr(r["content"][:80]))


if __name__ == "__main__":
    main()
