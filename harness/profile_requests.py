#!/usr/bin/env python3
# Sends golden.py's prompt PROMPT N times, CONC requests at a time, each behind a
# distinct first line so the prefix cache cannot serve it, and prints each
# round's wall time, generated tokens and tokens per second. PROMPT=count asks
# for a long counted answer, for a decode-dominated profile.
import concurrent.futures as cf
import importlib.util
import os
import time

spec = importlib.util.spec_from_file_location("golden", os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden.py"))
golden = importlib.util.module_from_spec(spec)
spec.loader.exec_module(golden)
COUNT = "Count from 1 to 400, one number per line, with no other text."
choice = os.environ.get("PROMPT", "3")
prompt = COUNT if choice == "count" else golden.PROMPTS[int(choice)]
conc = int(os.environ.get("CONC", "1"))
for i in range(int(os.environ.get("N", "2"))):
    start = time.time()
    with cf.ThreadPoolExecutor(conc) as pool:
        replies = list(pool.map(lambda j: golden.ask(f"Session {time.time_ns()} request {i}.{j}. " + prompt), range(conc)))
    wall = time.time() - start
    tokens = sum(r["completion_tokens"] or 0 for r in replies)
    print(f"round {i}: {wall:.3f} s, {conc} requests, {tokens} generated tokens, {tokens / wall:.1f} tok/s, "
          f"{replies[0]['prompt_tokens']} prompt tokens, {replies[0]['content'][:40]!r}")
