#!/usr/bin/env python3
"""Checks that OpenAI logit_bias changes what a chat endpoint generates.

For each prompt, serialized: a greedy baseline with thinking off; the same
request with -100 on the answer's first token (it must not appear); with +100 on
a chosen token (it must come first). Then, with thinking on, +100 on the
end-of-thinking token must close the reasoning before it says anything. Prints
one JSON document.

Token IDs come from POST /tokenize and /detokenize at --tokenize-url (default
--url; loom-serve and llama-server both serve them), or from --token-map, a
JSON object of {text: [ids]} such as a previous run's --save-token-map wrote.

usage: python3 -I logit_bias_check.py --url http://127.0.0.1:8001 \\
           --model qwen4-35b-a3b [--tokenize-url URL] [--token-map FILE] \\
           [--save-token-map FILE] [--thinking-style effort|kwargs|both] \\
           [--output FILE]

Run it against llama-server (the oracle, --thinking-style kwargs) and against
loom-serve before and after; the same prompts, seed and settings go to each.
Exit status 0 only if every ban and force run and the thinking check passed.
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request

PROMPTS = [
    "Name a color.",
    "What is 2 + 2?",
    "Say hello in French.",
    "What is the capital of Japan?",
    "Name one planet in the solar system.",
    "Give me a synonym for the word happy.",
    "What is the chemical symbol for gold?",
    "Which animal is known as the king of the jungle?",
    "Write the first three letters of the English alphabet.",
    "What is the largest ocean on Earth? Answer in one sentence.",
    "Translate the word 'water' into Spanish and say nothing else.",
    "How many days are there in a leap year? Reply with just the number.",
    "Who wrote the play Romeo and Juliet? Give only the author's full name.",
    "Complete the sentence with one word: The opposite of cold is",
    "List two primary colors, separated by a comma, with no other text at all.",
    "In which year did the first person walk on the Moon? Answer with the year only.",
    "What is the boiling point of water at sea level in degrees Celsius? One number, please.",
    "Name the tallest mountain in the world above sea level, and answer with only its common English name.",
    "If a train travels sixty miles in one hour, how far does it travel in three hours at the same speed? Answer briefly.",
    "Describe the color of a clear daytime sky to someone in exactly one short sentence, without using the word blue.",
]


class Endpoint:
    def __init__(self, url, timeout):
        self.base = url.rstrip("/")
        if self.base.endswith("/v1"):
            self.base = self.base[: -len("/v1")]
        self.timeout = timeout

    def post(self, path, body):
        data = json.dumps(body).encode()
        request = urllib.request.Request(
            self.base + path, data=data, headers={"Content-Type": "application/json"}
        )
        started = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode())
                return response.status, payload, time.monotonic() - started
        except urllib.error.HTTPError as error:
            text = error.read().decode(errors="replace")
            try:
                payload = json.loads(text)
            except ValueError:
                payload = {"error": text}
            return error.code, payload, time.monotonic() - started


class Tokenizer:
    def __init__(self, endpoint, model, known):
        self.endpoint = endpoint
        self.model = model
        self.known = dict(known)
        self.pieces = {}

    def encode(self, text):
        if text in self.known:
            return list(self.known[text])
        if self.endpoint is None:
            return None
        body = {"content": text, "add_special": False, "parse_special": True}
        if self.model:
            body["model"] = self.model
        status, payload, _ = self.endpoint.post("/tokenize", body)
        if status != 200:
            raise RuntimeError(f"/tokenize returned {status}: {payload}")
        ids = [token["id"] if isinstance(token, dict) else token for token in payload["tokens"]]
        self.known[text] = ids
        return list(ids)

    def piece(self, token):
        if token in self.pieces:
            return self.pieces[token]
        if self.endpoint is None:
            return None
        body = {"tokens": [token]}
        if self.model:
            body["model"] = self.model
        status, payload, _ = self.endpoint.post("/detokenize", body)
        piece = payload.get("content") if status == 200 else None
        self.pieces[token] = piece
        return piece


def thinking_fields(enabled, style):
    fields = {}
    if style in ("both", "effort"):
        fields["reasoning_effort"] = "high" if enabled else "none"
    if style in ("both", "kwargs"):
        fields["chat_template_kwargs"] = {"enable_thinking": enabled}
    return fields


def chat(endpoint, args, prompt, thinking, max_tokens, bias=None):
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "seed": args.seed,
        "max_tokens": max_tokens,
        "stream": False,
    }
    body.update(thinking_fields(thinking, args.thinking_style))
    if bias is not None:
        body["logit_bias"] = {str(token): value for token, value in bias.items()}
    status, payload, seconds = endpoint.post("/v1/chat/completions", body)
    result = {"status": status, "seconds": round(seconds, 3)}
    if status != 200:
        result["error"] = payload
        return result
    choice = payload["choices"][0]
    message = choice.get("message", {})
    result["content"] = message.get("content") or ""
    result["reasoning"] = message.get("reasoning_content") or message.get("reasoning") or ""
    result["finish_reason"] = choice.get("finish_reason")
    return result


def first_id(tokenizer, text):
    ids = tokenizer.encode(text) if text else []
    if ids is None:
        return None, None
    return (ids[0] if ids else None), ids


def check_prompt(endpoint, tokenizer, args, prompt, force_id):
    record = {"prompt": prompt}
    base = chat(endpoint, args, prompt, False, args.max_tokens)
    record["baseline"] = base
    if base["status"] != 200:
        return record
    banned, base_ids = first_id(tokenizer, base["content"])
    if banned is None:
        record["skipped"] = "baseline answer could not be tokenized" if base_ids is None else "empty answer"
        return record
    record["first_token"] = {"id": banned, "piece": tokenizer.piece(banned)}

    ban = chat(endpoint, args, prompt, False, args.max_tokens, {banned: -100})
    if ban["status"] == 200:
        ban_first, ban_ids = first_id(tokenizer, ban["content"])
        ban["first_id"] = ban_first
        ban["output_differs"] = ban["content"] != base["content"]
        ban["first_differs"] = ban_first != banned if ban_ids is not None else None
        # Informational: other tokens can spell the banned token's text, which
        # retokenization then reports as the banned ID.
        ban["banned_absent"] = banned not in ban_ids if ban_ids is not None else None
        ban["passed"] = bool(ban["output_differs"] and ban["first_differs"])
    record["ban"] = ban

    chosen = force_id if force_id != banned else args.force_fallback_id
    force = chat(endpoint, args, prompt, False, args.force_tokens, {chosen: 100})
    force["forced_id"] = chosen
    piece = tokenizer.piece(chosen)
    force["forced_piece"] = piece
    if force["status"] == 200:
        force_first, force_ids = first_id(tokenizer, force["content"])
        force["first_id"] = force_first
        by_id = force_first == chosen if force_ids is not None else False
        by_text = bool(piece and piece.strip()) and force["content"].lstrip().startswith(piece.strip())
        force["passed"] = by_id or by_text
    record["force"] = force
    return record


def check_thinking(endpoint, tokenizer, args, prompt):
    record = {"prompt": prompt, "think_end_id": args.think_end_id}
    record["think_end_piece"] = tokenizer.piece(args.think_end_id) if tokenizer.endpoint else None
    plain = chat(endpoint, args, prompt, True, args.think_tokens)
    record["unbiased"] = plain
    forced = chat(endpoint, args, prompt, True, args.think_tokens, {args.think_end_id: 100})
    if forced["status"] == 200:
        forced["reasoning_empty"] = forced["reasoning"].strip() == ""
        forced["passed"] = forced["reasoning_empty"]
    record["biased"] = forced
    if plain["status"] == 200:
        record["unbiased_reasoned"] = plain["reasoning"].strip() != ""
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", required=True, help="server base URL (with or without /v1)")
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenize-url", help="server for /tokenize and /detokenize (default --url)")
    parser.add_argument("--tokenize-model", help="model member for the tokenizer requests on a shared server")
    parser.add_argument("--token-map", help="JSON {text: [ids]} used before asking the tokenizer")
    parser.add_argument("--save-token-map", help="write every tokenization this run used")
    parser.add_argument("--no-tokenizer", action="store_true", help="use only --token-map")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--force-tokens", type=int, default=8)
    parser.add_argument("--think-tokens", type=int, default=16)
    parser.add_argument("--force-text", default=" banana", help="its first token is the one forced with +100")
    parser.add_argument("--force-fallback-id", type=int, default=0, help="forced instead when --force-text's token is the banned one")
    parser.add_argument("--think-end-id", type=int, default=248069)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--thinking-style", choices=("effort", "kwargs", "both"), default="effort",
                        help="how thinking is switched: reasoning_effort (loom-serve), "
                        "chat_template_kwargs.enable_thinking (llama-server), or both")
    parser.add_argument("--prompts", type=int, default=len(PROMPTS))
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--output", help="also write the JSON here")
    args = parser.parse_args()

    endpoint = Endpoint(args.url, args.timeout)
    known = {}
    if args.token_map:
        with open(args.token_map) as source:
            known = json.load(source)
    tokenizer_endpoint = None if args.no_tokenizer else Endpoint(args.tokenize_url or args.url, args.timeout)
    tokenizer = Tokenizer(tokenizer_endpoint, args.tokenize_model, known)

    force_ids = tokenizer.encode(args.force_text)
    if not force_ids:
        sys.exit(f"--force-text {args.force_text!r} has no token IDs")
    force_id = force_ids[0]

    prompts = PROMPTS[: args.prompts]
    records = [check_prompt(endpoint, tokenizer, args, prompt, force_id) for prompt in prompts]
    thinking = check_thinking(endpoint, tokenizer, args, prompts[0])

    def tally(kind):
        runs = [r[kind] for r in records if kind in r and r[kind]["status"] == 200]
        return {
            "run": len(runs),
            "passed": sum(1 for r in runs if r.get("passed")),
            "rejected": sum(1 for r in records if kind in r and r[kind]["status"] != 200),
        }

    report = {
        "url": endpoint.base,
        "model": args.model,
        "settings": {
            "temperature": 0,
            "seed": args.seed,
            "max_tokens": args.max_tokens,
            "force_tokens": args.force_tokens,
            "think_tokens": args.think_tokens,
            "thinking_style": args.thinking_style,
            "force_text": args.force_text,
            "force_id": force_id,
        },
        "summary": {
            "prompts": len(records),
            "baseline_ok": sum(1 for r in records if r["baseline"]["status"] == 200),
            "skipped": sum(1 for r in records if "skipped" in r),
            "ban": tally("ban"),
            "force": tally("force"),
            "thinking_closed": thinking["biased"].get("passed"),
        },
        "prompts": records,
        "thinking": thinking,
    }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.output:
        with open(args.output, "w") as sink:
            sink.write(text + "\n")
    if args.save_token_map:
        with open(args.save_token_map, "w") as sink:
            json.dump(tokenizer.known, sink, ensure_ascii=False, indent=1)
    summary = report["summary"]
    ok = (
        summary["ban"]["passed"] == summary["ban"]["run"] > 0
        and summary["force"]["passed"] == summary["force"]["run"] > 0
        and summary["thinking_closed"]
    )
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
