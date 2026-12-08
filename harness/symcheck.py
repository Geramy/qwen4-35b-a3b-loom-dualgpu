#!/usr/bin/env python3
# usage: symcheck.py FILE.loom [FILE.loom ...]
# Each Loom file is its own module: a symbol it launches, calls or applies must
# be defined or declared in that same file. Reports every reference with no
# definition or declaration in its file (loom-serve otherwise fails the model's
# registration with SYMBOL/002 and answers every request 503).
import re
import sys

DEFINES = re.compile(r"^\s*(?:kernel|command|func|template|low\.func)\.(?:def|decl)\b.*?@(\w[\w.]*)\s*[(<]")
USES = re.compile(r"(?:kernel\.launch|command\.launch|func\.call|low\.invoke|template\.apply<)\s*@(\w[\w.]*)")

bad = 0
for path in sys.argv[1:]:
    text = open(path, errors="replace").read()
    defined = set()
    for line in text.split("\n"):
        m = DEFINES.match(line)
        if m:
            defined.add(m.group(1))
    defined |= set(re.findall(r"(?:target|config)\.(?:def|decl)\s+@(\w[\w.]*)", text))
    for number, line in enumerate(text.split("\n"), 1):
        for name in USES.findall(line):
            if name not in defined:
                print(f"{path}:{number}: @{name} is referenced but not defined or declared in this file")
                bad += 1
    print(f"{path}: {len(defined)} symbols defined or declared")
sys.exit(1 if bad else 0)
