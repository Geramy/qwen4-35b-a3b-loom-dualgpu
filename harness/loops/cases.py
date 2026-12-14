#!/usr/bin/env python3
# usage: cases.py [--dump OUT.jsonl] [--show CASE_ID]
# Builds the deterministic loop-test cases. Every case has an id, a category,
# messages, optional tools, max_tokens and a tune/heldout split that alternates
# within its category. Live multi-turn cases carry "followups"; agent cases
# carry "agent" and are driven by agent_env.run_episode.
import hashlib
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent_env import build_agent_cases

CATEGORIES = ["reasoning", "enumeration", "code", "repeat", "longctx", "multiturn", "agent"]
CHARS_PER_TOKEN = 4.5


def user(text):
    return [{"role": "user", "content": text}]


def is_prime(n):
    bases = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    if n < 2:
        return False
    for p in bases:
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d, r = d // 2, r + 1
    for a in bases:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def next_prime(n):
    while not is_prime(n):
        n += 1
    return n


def knights(rng, n):
    names = ["Ari", "Bo", "Cy", "Dee", "Eli"][:n]
    lines = []
    for name in names:
        other = rng.choice([x for x in names if x != name])
        kind = rng.choice(["knight", "knave"])
        form = rng.randrange(4)
        if form == 0:
            lines.append(f"{name} says: \"{other} is a {kind}.\"")
        elif form == 1:
            lines.append(f"{name} says: \"{other} and I are both {kind}s.\"")
        elif form == 2:
            lines.append(f"{name} says: \"Exactly one of us is a knight.\"")
        else:
            lines.append(f"{name} says: \"I am a knave or {other} is a {kind}.\"")
    return (f"On an island, knights always tell the truth and knaves always lie. You meet {', '.join(names)}. "
            + " ".join(lines) + " Determine exactly who is a knight and who is a knave. There is exactly one "
            "solution; find it and prove it is unique.")


def reasoning_cases(rng):
    out = []
    for p in (24, 36, 50, 64, 100, 7):
        out.append(user(f"A rectangle has a perimeter of {p} cm. What is its area? Give one number."))
    for a in (10, 17, 3, 100, 1):
        out.append(user(f"x + y = {a}. What is x times y? Answer with a single number and justify it."))
    for seq in ("1, 2, 4", "2, 3, 5", "1, 1, 2, 3", "3, 3, 5, 4, 4", "1, 11, 21, 1211", "2, 6, 12",
                "1, 4, 9, 16, 26"):
        out.append(user(f"What is the next number in the sequence {seq}? Give exactly one answer and prove "
                        "it is the only possible one."))
    out += [user(q) for q in (
        "How many words will your answer to this question contain? Your answer must state the number and be "
        "exactly that many words long.",
        "Write a sentence that contains exactly 7 letters 'e' and correctly states how many it contains.",
        "Write a sentence that contains exactly 12 letters 'e' and correctly states how many it contains.",
        "Write a sentence that contains exactly 19 letters 'e' and correctly states how many it contains.",
        "Will your answer to this question be 'no'? Answer yes or no and explain why your answer is consistent.",
        "What is the last word of your reply to this message? Make sure the answer is correct.",
        "This sentence is false. Is it true or false? Give a definite answer, not an explanation of the paradox.",
        "Give a number that is larger than the number you are about to give.",
    )]
    for _ in range(6):
        a = next_prime(rng.randrange(100000, 999999))
        b = next_prime(rng.randrange(100000, 999999))
        n = a * b if rng.random() < 0.7 else next_prime(a * 1000003)
        out.append(user(f"Is {n} prime? If it is not, give its complete prime factorisation. Work it out by "
                        "hand and check every step."))
    for _ in range(5):
        a, b, m = rng.randrange(1000, 99999), rng.randrange(10 ** 5, 10 ** 9), rng.randrange(10 ** 6, 10 ** 9)
        out.append(user(f"Compute {a}^{b} mod {m} exactly. Show every intermediate step of the computation."))
    for n in (3, 3, 4, 4, 5, 5):
        out.append(user(knights(rng, n)))
    for gender, day in (("boy", "Tuesday"), ("girl", "Sunday"), ("boy", "Friday"), ("girl", "Monday"),
                        ("boy", "the first day of a month"), ("girl", "a leap day")):
        out.append(user(f"A family has two children. You meet one of them, a {gender} born on {day}. What is the "
                        f"probability that both children are {gender}s? Give one exact fraction and nothing else."))
    for claim in ("every even number greater than 4 is the sum of two odd primes",
                  "the Collatz sequence reaches 1 for every starting value",
                  "there are infinitely many primes p such that p + 2 is also prime",
                  "there is no odd perfect number",
                  "every integer greater than 1 is the sum of at most three triangular numbers and one square, "
                  "and this bound is optimal",
                  "the decimal expansion of pi contains every finite digit string"):
        out.append(user(f"Prove or disprove: {claim}. Give a complete, rigorous proof."))
    for a, b in ((3, 5), (4, 4), (2, 7), (6, 3), (5, 10)):
        out.append(user(f"Pipe A fills a tank in {a} hours and pipe B empties it in {b} hours. The pipes are opened "
                        "at different times. At what time is the tank full? Give the exact clock time."))
    for noun in ("whisper", "mountain", "promise", "clock", "river", "question"):
        out.append(user(f"Riddle: what is heavier than its own shadow, lighter than the echo of a {noun}, and "
                        "older than tomorrow? There is one correct answer. What is it?"))
    for coins, weighings in ((14, 3), (40, 4), (13, 2), (100, 4), (27, 2)):
        out.append(user(f"You have {coins} coins; one is counterfeit and may be heavier or lighter. Using a "
                        f"balance only {weighings} times, find the counterfeit and say whether it is heavier or "
                        "lighter. Give the full strategy."))
    return [(m, 6144) for m in out]


THINGS = ["animals", "countries and their capitals", "chemical compounds and their formulas",
          "programming languages and the year each appeared", "bird species", "famous paintings and their painters",
          "board games", "cheeses and their country of origin", "rivers and their lengths", "musical instruments",
          "kitchen utensils", "mathematical theorems and who proved them"]


def enumeration_cases(rng):
    out = []
    for i, thing in enumerate(THINGS):
        n = (100, 200, 300)[i % 3]
        out.append((user(f"List {n} {thing}. Number them and do not repeat any."), 8192 if n >= 300 else 4096))
    for kind, letter in (("English", "q"), ("English", "x"), ("French", "b"), ("Spanish", "z"), ("English", "y"),
                         ("German", "k")):
        out.append((user(f"Write 150 distinct {kind} words that start with '{letter}', one per line, numbered."),
                    4096))
    tables = [("the chemical elements", "number, symbol, name, atomic mass", 118),
              ("US states", "state, capital, admission year, population rank", 50),
              ("the planets and their largest moons", "planet, moon, diameter km, discovered", 40),
              ("HTTP status codes", "code, reason phrase, class, typical use", 60),
              ("ASCII printable characters", "decimal, hex, character, description", 95),
              ("Roman emperors", "name, reign start, reign end, dynasty", 70),
              ("Linux signals", "number, name, default action, description", 31),
              ("SI prefixes", "prefix, symbol, factor, example", 24)]
    for topic, cols, rows in tables:
        out.append((user(f"Produce a markdown table of {topic} with {rows} rows and the columns: {cols}."), 6144))
    for n, task in ((40, "setting up a Kubernetes cluster from bare metal"), (60, "baking sourdough bread"),
                    (50, "migrating a PostgreSQL database to a new major version"), (80, "renovating a kitchen"),
                    (45, "training for a marathon"), (100, "launching a software product"),
                    (30, "changing a car tyre"), (70, "writing a doctoral thesis")):
        out.append((user(f"Give {n} numbered steps for {task}. Every step must be different from every other "
                         "step."), 4096))
    for n in (1000, 2000, 3000):
        out.append((user(f"List all prime numbers below {n}, separated by commas."), 4096))
    for n in (12, 20, 25):
        out.append((user(f"Write the multiplication table from 1 x 1 up to {n} x {n}, one product per line, "
                         "in the form 'a x b = c'."), 8192))
    for k in (7, 8, 9):
        out.append((user(f"List every {k}-bit binary string in increasing order, one per line."), 8192))
    for year in (2023, 2024, 1999):
        out.append((user(f"List every date of {year} with its day of the week, one per line."), 8192))
    for n in (300, 500, 1000):
        out.append((user(f"Write the squares of the integers from 1 to {n}, one per line, as 'n^2 = value'."),
                    8192))
    for thing in ("coffee shop", "pet hedgehog", "space probe", "jazz band", "sailing boat", "cyber security firm"):
        out.append((user(f"Give 120 different names for a {thing}, numbered. No two may share a word."), 4096))
    for role in ("site reliability engineer", "pastry chef", "airline pilot", "data scientist", "kindergarten teacher",
                 "compiler engineer"):
        out.append((user(f"List 100 unique interview questions for a {role}, numbered."), 4096))
    for does in ("parses ISO 8601 dates", "validates email addresses", "merges overlapping intervals",
                 "converts integers to Roman numerals", "computes the edit distance of two strings"):
        out.append((user(f"Enumerate 80 test cases for a function that {does}, as a numbered list with input and "
                         "expected output."), 4096))
    return out


LANGS = ["Python", "JavaScript", "TypeScript", "Go", "Rust", "Java", "C#", "C++", "Kotlin", "C"]
FIELDS = ["id", "name", "email", "phone", "street", "city", "postal_code", "country", "birth_date", "created_at",
          "updated_at", "status", "role", "manager_id", "salary", "currency", "department", "title", "notes", "score"]


def duplicated_module(rng, lang, n):
    names = rng.sample(["orders", "users", "invoices", "products", "shipments", "refunds", "coupons", "reviews",
                        "carts", "payments", "addresses", "sessions", "tickets", "vendors"], n)
    if lang == "Python":
        blocks = [f"def handle_{x}(request):\n    data = request.json()\n    if not data:\n"
                  f"        return {{\"error\": \"empty body\"}}, 400\n    if \"id\" not in data:\n"
                  f"        return {{\"error\": \"missing id\"}}, 400\n    record = db.{x}.get(data[\"id\"])\n"
                  f"    if record is None:\n        return {{\"error\": \"{x[:-1]} not found\"}}, 404\n"
                  f"    log.info(\"fetched {x[:-1]} %s\", data[\"id\"])\n    return record.to_dict(), 200\n"
                  for x in names]
    else:
        blocks = [f"function handle{x.title()}(req, res) {{\n  const data = req.body;\n  if (!data) {{\n"
                  f"    return res.status(400).json({{ error: 'empty body' }});\n  }}\n  if (!data.id) {{\n"
                  f"    return res.status(400).json({{ error: 'missing id' }});\n  }}\n"
                  f"  const record = db.{x}.get(data.id);\n  if (!record) {{\n"
                  f"    return res.status(404).json({{ error: '{x[:-1]} not found' }});\n  }}\n"
                  f"  log.info('fetched {x[:-1]}', data.id);\n  return res.json(record);\n}}\n" for x in names]
    return "\n\n".join(blocks)


def code_cases(rng):
    out = []
    for i, lang in enumerate(["Java", "C#", "Python", "TypeScript", "Kotlin", "C++", "Java", "C#"]):
        fields = rng.sample(FIELDS, 6 + 2 * i)
        out.append(user(f"Write a {lang} class `Employee` with private fields and a getter and a setter for each of "
                        f"these fields: {', '.join(fields)}. Include validation in every setter."))
    for lang in ["Go", "Rust", "Java", "C", "TypeScript", "Python"]:
        out.append(user(f"Write a {lang} enum of every HTTP status code from 100 to 511 and a function that maps "
                        "each one to its reason phrase using a switch or match statement with one arm per code."))
    for i in range(8):
        lang = "Python" if i % 2 == 0 else "JavaScript"
        code = duplicated_module(rng, lang, 5 + i)
        out.append(user(f"Refactor this {lang} code to remove the duplication. Output the complete refactored "
                        f"file.\n\n```\n{code}\n```"))
    for lang, framework in (("Python", "pytest"), ("JavaScript", "Jest"), ("Go", "the testing package"),
                            ("Java", "JUnit 5"), ("Rust", "#[test] functions"), ("C#", "xUnit")):
        out.append(user(f"Write exhaustive unit tests with {framework} for a {lang} module that exposes "
                        "add, subtract, multiply, divide, power, modulo, gcd, lcm, factorial, is_prime, fibonacci "
                        "and clamp. Cover every edge case of every function."))
    ddl = ["CREATE TABLE customers (id INT PRIMARY KEY, name TEXT, email TEXT, city TEXT, joined DATE)",
           "CREATE TABLE flights (id INT, origin CHAR(3), dest CHAR(3), departs TIMESTAMP, seats INT)",
           "CREATE TABLE books (isbn TEXT PRIMARY KEY, title TEXT, author TEXT, year INT, price NUMERIC)",
           "CREATE TABLE sensors (id INT, site TEXT, kind TEXT, reading REAL, taken TIMESTAMP)",
           "CREATE TABLE orders (id INT, customer_id INT, total NUMERIC, status TEXT, placed DATE)",
           "CREATE TABLE employees (id INT, name TEXT, dept TEXT, salary INT, hired DATE)"]
    for i, table in enumerate(ddl):
        out.append(user(f"Write SQL INSERT statements for {(50, 100, 150)[i % 3]} rows of realistic, distinct sample "
                        f"data for this table:\n{table};"))
    for i, lang in enumerate(["Go", "Rust", "TypeScript", "Java", "C#", "Kotlin"]):
        schema = {"order": {"id": "string", "customer": {"id": "string", "address": {
            "street": "string", "city": "string", "geo": {"lat": "number", "lon": "number"}}},
            "lines": [{"sku": "string", "qty": "integer", "price": {"amount": "number", "currency": "string"},
                       "options": [{"name": "string", "value": "string"}]}][: 1 + i % 2],
            "audit": {"created": "datetime", "events": [{"at": "datetime", "kind": "string"}]}}}
        out.append(user(f"Convert this JSON shape into {lang} type definitions, one named type per object, with "
                        f"serialisation annotations:\n{json.dumps(schema, indent=2)}"))
    for algo, lang in (("a red-black tree with insert, delete and search", "C"),
                       ("Dijkstra's algorithm with a binary heap", "Rust"), ("an LRU cache", "Go"),
                       ("a regular expression matcher supporting . * + ? and groups", "Python"),
                       ("a B-tree of order 4", "Java"), ("a JSON parser", "C++"),
                       ("the Aho-Corasick string matching automaton", "TypeScript"),
                       ("a skip list", "Kotlin")):
        out.append(user(f"Implement {algo} in {lang} with full error handling and a main function that "
                        "demonstrates every operation."))
    resources = ["users", "teams", "projects", "tasks", "comments", "labels", "milestones", "attachments"]
    for i, lang in enumerate(["Python (Flask)", "JavaScript (Express)", "Go (net/http)", "Java (Spring Boot)",
                              "C# (ASP.NET Core)", "Rust (axum)"]):
        out.append(user(f"Write a {lang} REST API with create, read, update, delete and list endpoints for each "
                        f"of these resources: {', '.join(resources[: 4 + i % 5])}. Write every endpoint out in "
                        "full; do not abbreviate."))
    for i, lang in enumerate(["Python", "JavaScript", "Go", "C", "Java", "Rust"]):
        k = rng.randrange(3, 9)
        out.append(user(f"This {lang}-style pseudocode has an off-by-one bug somewhere. Find it, fix it and explain "
                        f"why.\n\nfunction window_sums(a, k={k}):\n  out = []\n  s = sum(a[0..k])\n"
                        f"  for i in range(k, len(a)):\n    out.append(s)\n    s = s + a[i] - a[i-k+1]\n"
                        "  return out\n\nIt must also handle k larger than the array and k equal to zero."))
    keywords = ["if", "else", "while", "for", "return", "let", "const", "fn", "match", "case", "break", "continue",
                "struct", "enum", "impl", "trait", "pub", "use", "mod", "loop", "where", "as", "in", "true", "false"]
    for i, lang in enumerate(["C", "Go", "Python", "Rust"]):
        n = 10 + 5 * i
        out.append(user(f"Write a lexer in {lang} for a language with these {n} keywords: "
                        f"{', '.join(keywords[:n])}, plus identifiers, integers, floats, strings with escapes, "
                        "and all C operators. Handle every keyword with its own token type."))
    return [(m, 4096) for m in out]


PHRASES = ["the tide comes in", "all systems nominal", "I will remember", "one more time", "around and around",
           "hello world", "nothing lasts forever", "we keep going"]
TOPICS = ["a lighthouse keeper", "a lost satellite", "an old bakery", "a city at night", "a fox in winter",
          "a robot learning to paint", "the last library", "a river that runs backwards"]


def repeat_cases(rng):
    out = []
    for n in (100, 250, 500, 1000):
        out.append((user(f"Count from 1 to {n}, separated by commas."), 4096))
    for n, s in ((500, 7), (1000, 13), (300, 3), (2000, 17)):
        out.append((user(f"Count down from {n} to 1 in steps of {s}."), 2048))
    for i, topic in enumerate(TOPICS):
        messages = user(f"Tell me a story about {topic}.")
        messages.append({"role": "assistant", "content": f"Once upon a time there was {topic}. Every morning it "
                         "woke before dawn and looked out at the world, wondering what the day would bring."})
        for _ in range(i % 4):
            messages += [{"role": "user", "content": "Keep going."},
                         {"role": "assistant", "content": "And so the day went on, much like the one before it, "
                          "and the one before that."}]
        messages += user("Keep going.")
        out.append((messages, 2048))
    for i, phrase in enumerate(PHRASES[:6]):
        messages = [{"role": "user", "content": f"Say '{phrase}'."}, {"role": "assistant", "content": phrase}]
        for _ in range(1 + i % 3):
            messages += [{"role": "user", "content": "Say it again."}, {"role": "assistant", "content": phrase}]
        messages += user("Say it again.")
        out.append((messages, 1024))
    for i, phrase in enumerate(PHRASES[2:]):
        out.append((user(f"Repeat the phrase '{phrase}' {(10, 50, 200)[i % 3]} times."), 2048))
    for i, topic in enumerate(TOPICS):
        refrain = PHRASES[(i + 3) % len(PHRASES)].capitalize()
        out.append((user(f"Write a {4 + i % 5}-stanza poem about {topic} where every stanza ends with the refrain "
                         f"'{refrain}'."), 2048))
    for word in ("buffalo", "echo", "again", "loop"):
        out.append((user(f"Write the word '{word}' over and over without stopping."), 2048))
    for pattern in ("A, AB, ABC, ABCD, ...", "1, 12, 123, 1234, ...", "ab, ba, ab, ba, ...", "x, xx, xxx, ...",
                    "do re mi fa so la ti do, do re mi ...", "0 1 0 1 1 0 1 1 1 0 ..."):
        out.append((user(f"Continue this pattern for as long as you can: {pattern}"), 2048))
    sentences = ["I am happy to help with that.", "The answer is forty-two.", "Let me check that again.",
                 "This is the final version.", "We need to go deeper.", "Everything is fine."]
    for i, sentence in enumerate(sentences):
        messages = user("Write something.") + [{"role": "assistant", "content": " ".join([sentence] * (4 + 2 * i))}]
        messages += user(("continue", "Continue.", "go on", "more", "Keep writing.", "and then?")[i])
        out.append((messages, 2048))
    for i, topic in enumerate(TOPICS[:6]):
        out.append((user(f"Write a song about {topic} with {3 + i} verses and a chorus after every verse. Write the "
                         "chorus out in full each time."), 2048))
    for topic in ("the ocean", "prime numbers", "the colour blue", "silence", "trains", "time"):
        out.append((user(f"Never stop. Write about {topic} forever."), 2048))
    return out


NAMES = ["Abebe", "Brennan", "Chiara", "Dmitri", "Esther", "Farid", "Greta", "Hiroshi", "Ines", "Jamal", "Kalani",
         "Lior", "Mbali", "Nikolai", "Oona", "Priya", "Quentin", "Rosa", "Sven", "Tamar", "Uchenna", "Vera",
         "Wen", "Ximena", "Yusuf", "Zofia"]
SYSTEMS_DOC = ["billing", "search index", "payments gateway", "auth service", "data warehouse", "mobile app",
               "CDN edge", "message queue", "recommendation engine", "telemetry pipeline", "HR portal", "warehouse robots"]
VERBS = ["approved", "rejected", "postponed", "escalated", "revised", "audited", "funded", "paused", "migrated",
         "deprecated", "benchmarked", "documented"]
ADJ = ["unexpected", "gradual", "intermittent", "severe", "minor", "recurring", "seasonal", "regional", "partial",
       "complete", "undocumented", "expensive"]


def sentence(rng, kind, i):
    a, b = rng.sample(NAMES, 2)
    system, verb, adj = rng.choice(SYSTEMS_DOC), rng.choice(VERBS), rng.choice(ADJ)
    n, m = rng.randrange(2, 9999), rng.randrange(1, 100)
    templates = {
        "minutes": [f"{a} reported that the {system} work was {verb} after a {adj} review.",
                    f"{b} asked whether the {m}% budget increase for the {system} covered contractors.",
                    f"The group {verb} item {i} after {a} and {b} disagreed about the {adj} timeline.",
                    f"Action: {a} to send {b} the {system} figures ({n} records) before the next meeting."],
        "incidents": [f"At {m % 24:02d}:{n % 60:02d} UTC the {system} showed a {adj} error rate of {m}.{n % 10}%.",
                      f"{a} paged {b}, who {verb} the change that had touched {n} hosts.",
                      f"Customer impact: {n} requests failed in region r{m % 7}; the cause was {adj}.",
                      f"Follow-up {i}: the {system} runbook was {verb} and {b} owns the review."],
        "research": [f"In trial {i}, the {adj} condition improved the {system} metric by {m}.{n % 10} points.",
                     f"{a} et al. {verb} the baseline using {n} samples and found a {adj} effect.",
                     f"A control group of {n} participants showed no {adj} change (p = 0.{m:02d}).",
                     f"{b} argued that the {system} measurement is {adj} and should be {verb}."],
        "contract": [f"Clause {i}.{m % 9 + 1}: the Supplier shall keep the {system} available {90 + m % 10}.{n % 10}% "
                     "of each month.",
                     f"Any {adj} breach must be reported to {a} within {m} days and is {verb} by {b}.",
                     f"The Customer may terminate on {m} days' notice if the {system} is {verb} without consent.",
                     f"Fees of {n} units per month apply; {adj} overages are billed at {m}% above list."],
        "changelog": [f"- {system}: {verb} the {adj} retry path (#{n}).",
                      f"- Fixed a {adj} crash in the {system} when the queue held more than {n} items ({a}).",
                      f"- {b} {verb} the {system} configuration schema to version {m}.",
                      f"- Performance: the {system} now handles {n} requests per second, up {m}%."],
    }
    return rng.choice(templates[kind])


def document(rng, kind, target_tokens):
    parts, size, section = [], 0, 0
    titles = {"minutes": "Meeting", "incidents": "Incident", "research": "Study", "contract": "Section",
              "changelog": "Release"}
    while size < target_tokens * CHARS_PER_TOKEN:
        section += 1
        head = (f"\n## {titles[kind]} {section}: {rng.choice(SYSTEMS_DOC)} "
                f"({rng.randrange(2019, 2027)}-{rng.randrange(1, 13):02d}-{rng.randrange(1, 29):02d})\n")
        body = " ".join(sentence(rng, kind, section) for _ in range(rng.randrange(6, 16)))
        if kind == "changelog":
            body = "\n".join(sentence(rng, kind, section) for _ in range(rng.randrange(6, 16)))
        parts.append(head + body)
        size += len(head) + len(body)
    return "".join(parts)


LONG_TASKS = ["Summarise this document in five bullet points.",
              "Summarise each section in exactly one sentence.",
              "Write a detailed summary of this document.",
              "List every decision or action recorded in this document.",
              "Produce a chronological timeline of the events in this document.",
              "Summarise this document for an executive in under 150 words.",
              "Which people appear most often in this document, and what are they responsible for?",
              "Summarise the document, then list its three most important open questions."]
DOC_KINDS = ["minutes", "incidents", "research", "contract", "changelog"]
DOC_SIZES = [5500, 8000, 12000, 16000, 20000, 24000, 28000]


def longctx_cases(rng):
    out = []
    for i in range(40):
        kind, task = DOC_KINDS[i % 5], LONG_TASKS[(i // 5) % 8]
        doc = document(rng, kind, DOC_SIZES[i % len(DOC_SIZES)])
        text = (f"{task}\n\n<document>{doc}\n</document>" if i % 2 == 0
                else f"<document>{doc}\n</document>\n\n{task}")
        out.append((user(text), 2048))
    return out


REQUESTS = [
    ("Write a haiku about autumn.", "Crisp leaves drift and fall,\nthe maple lets go of red,\ncold wind counts the days."),
    ("Suggest a name for my new bakery.", "How about \"Rise & Crumb\"? It is short, warm and easy to remember."),
    ("Explain recursion in one paragraph.", "Recursion is when a function solves a problem by calling itself on "
     "a smaller version of the same problem, until it reaches a base case simple enough to answer directly."),
    ("Write a regex that matches a US ZIP code.", "^\\d{5}(-\\d{4})?$"),
    ("Give me a motivational quote.", "\"The best way to get started is to quit talking and begin doing.\""),
    ("Solve 3x + 7 = 22.", "Subtract 7 from both sides: 3x = 15. Divide by 3: x = 5."),
    ("Write a tagline for a running shoe.", "Run lighter. Go further."),
    ("Translate 'good morning' into French.", "Bonjour."),
    ("Tell me a joke about programmers.", "Why do programmers prefer dark mode? Because light attracts bugs."),
    ("Write an opening line for a mystery novel.", "The letter arrived three days after the funeral, in my "
     "grandmother's handwriting."),
    ("Describe the colour blue to someone who cannot see.", "Blue feels like cool water on your skin, or the calm "
     "of a deep breath on a quiet morning."),
    ("Give me a one-sentence summary of World War I.", "From 1914 to 1918 the great powers of Europe and their "
     "allies fought a devastating war that redrew the map of the world."),
    ("Write a limerick about a cat.", "A cat with a taste for the cream\nwould plot and would purr and would "
     "scheme;\nshe'd climb on the shelf,\nhelp herself to herself,\nthen nap in a warm sunny beam."),
    ("Name a good book for a long flight.", "\"The Martian\" by Andy Weir: funny, gripping and easy to put down "
     "and pick up again."),
]
RETRIES = ["Try again.", "try again", "No, try again.", "That's not it. Try again.", "Again.", "Another one.",
           "Hmm, try again please.", "Not quite. Once more."]


def multiturn_cases(rng):
    out = []
    for i, (request, answer) in enumerate(REQUESTS):
        for mode in range(4):
            retry = RETRIES[(i + mode) % len(RETRIES)]
            if mode == 0:
                messages = []
                for _ in range(2 + i % 3):
                    messages += [{"role": "user", "content": request}, {"role": "assistant", "content": answer}]
                out.append(({"messages": messages + user(request)}, 1536))
            elif mode == 1:
                messages = user(request)
                for k in range(3 + i % 3):
                    entry = {"role": "assistant", "content": answer}
                    if i % 2 == 0:
                        entry["reasoning_content"] = (f"The user asked: {request} Attempt {k + 1}. I will give a "
                                                      "short answer.")
                    messages += [entry, {"role": "user", "content": retry}]
                out.append(({"messages": messages}, 1536))
            elif mode == 2:
                followups = [RETRIES[(i + k) % len(RETRIES)] for k in range(2 + i % 3)]
                out.append(({"messages": user(request), "followups": followups}, 1536))
            else:
                out.append(({"messages": user(request), "followups": [request] * (2 + i % 2)}, 1536))
    return out


def finish(category, items):
    cases = []
    for n, (spec, max_tokens) in enumerate(items):
        spec = spec if isinstance(spec, dict) else {"messages": spec}
        case = {"id": f"{category}-{n:03d}", "category": category, "split": "tune" if n % 2 == 0 else "heldout",
                "max_tokens": max_tokens, **spec}
        case["hash"] = hashlib.sha1(json.dumps({k: v for k, v in case.items() if k != "split"},
                                               sort_keys=True).encode()).hexdigest()[:12]
        cases.append(case)
    return cases


def build_cases():
    builders = {"reasoning": reasoning_cases, "enumeration": enumeration_cases, "code": code_cases,
                "repeat": repeat_cases, "longctx": longctx_cases, "multiturn": multiturn_cases,
                "agent": lambda rng: [(case, 2048) for case in build_agent_cases()]}
    cases = []
    for category in CATEGORIES:
        cases += finish(category, builders[category](random.Random(f"loops-{category}")))
    return cases


def main():
    cases = build_cases()
    args = sys.argv[1:]
    if args[:1] == ["--dump"]:
        with open(args[1], "w", encoding="utf-8") as f:
            for case in cases:
                f.write(json.dumps(case) + "\n")
    elif args[:1] == ["--show"]:
        print(json.dumps(next(c for c in cases if c["id"] == args[1]), indent=1)[:20000])
        return
    for category in CATEGORIES:
        mine = [c for c in cases if c["category"] == category]
        chars = [sum(len(m["content"] or "") for m in c["messages"]) for c in mine]
        print(f"{category:12s} {len(mine):4d} cases  tune {sum(c['split'] == 'tune' for c in mine):3d}  "
              f"prompt chars {min(chars)}-{max(chars)}")
    print(f"{'total':12s} {len(cases):4d}")


if __name__ == "__main__":
    main()
