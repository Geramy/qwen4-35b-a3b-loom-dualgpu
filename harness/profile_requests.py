#!/usr/bin/env python3
# Sends golden.py's prompt PROMPT N times serially, each behind a distinct first
# line so the prefix cache cannot serve it, and prints each latency.
import importlib.util
import os
import time

spec = importlib.util.spec_from_file_location("golden", os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden.py"))
golden = importlib.util.module_from_spec(spec)
spec.loader.exec_module(golden)
prompt = golden.PROMPTS[int(os.environ.get("PROMPT", "3"))]
for i in range(int(os.environ.get("N", "2"))):
    start = time.time()
    reply = golden.ask(f"Session {time.time_ns()} request {i}. " + prompt)
    print(f"request {i}: {time.time() - start:.3f} s, {reply['prompt_tokens']} prompt tokens, {reply['content'][:60]!r}")
