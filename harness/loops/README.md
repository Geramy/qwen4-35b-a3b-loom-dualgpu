# Loop tests

Reproducible cases, a runner and metrics for repetition loops in text,
reasoning and agent tool calls. Everything talks to any
`/v1/chat/completions` endpoint, uses only the standard library and runs with
`python3 -I`.

```
cases.py           425 deterministic cases in 7 categories, tune/heldout alternating
agent_env.py       mock tools (run_shell, read_file, write_file, search, list_dir) and the episode driver
run.py             cases x settings matrix -> JSONL, resumable
metrics.py         per-run loop metrics, the loop label and the summary table
template_cases.py  300 multi-turn request bodies for chat-template diffing
```

## Cases

`python3 -I cases.py` prints the counts; `--show ID` prints one case and
`--dump FILE` writes them all. Categories: `reasoning` (underspecified or
self-referential puzzles), `enumeration`, `code`, `repeat` (counting,
refrains, "keep going"), `longctx` (summaries of a synthetic 5.5k-28k token
document), `multiturn` (repeated requests and "try again"; some prefilled,
some live with `followups`), `agent` (64 episodes over four scenarios: a
command that always fails the same way, a test that cannot pass, a missing
file, and tools that return identical output on every call).

## Running

```
python3 -I run.py --url http://HOST:8000 --model MODEL --out runs.jsonl \
    --limit 200 --concurrency 4
```

The matrix is `--efforts` (default `none,high`; any of
`none,low,medium,high,xhigh`) x `--temperatures 0,0.6,1.0` x
`--seeds fixed,unset` x `--presence 0,1.5`; `unset` for a temperature or presence omits the field. Narrow it with `--settings REGEX`
over names such as `eff=high,temp=0.6,seed=fixed,pres=0`, and the cases with
`--category`, `--cases REGEX` and `--split tune|heldout`. `--limit N` takes a
deterministic sample interleaved across categories; `--list` prints the plan.
`--max-tokens` and `--max-turns` cap the per-case values. Thinking is set
through `reasoning_effort` by default; `--think-via kwargs|both` sends
`chat_template_kwargs.enable_thinking` instead or as well. `--extra JSON` is
merged into every body; `--header` and `API_KEY` add auth.

Each record holds the case id and hash, the setting, every turn (content,
reasoning, tool calls, finish reason, usage, wall time) and, for agents,
every tool call with its arguments as sent and its mock result. Rerunning
with the same `--out` skips runs that completed and retries those that
failed.

## Metrics

```
python3 -I metrics.py --selftest
python3 -I metrics.py runs.jsonl [--by setting|effort|temperature|seed|presence] [--split heldout] [--out m.jsonl]
```

For reasoning and answer text separately, over words and over characters:
the longest periodic suffix (smallest period, repeat count, length), the
repeated 4-gram and 8-gram rates, the zlib ratio, whether `max_tokens` was
hit with no answer, and for agents the duplicate calls and the longest run
of identical consecutive calls. The thresholds of the `loop` label are at
the top of `metrics.py`.

## Template diffing

```
python3 -I template_cases.py --out bodies.jsonl
python3 -I template_cases.py --serve http://HOST:8000 --model MODEL --out serve.jsonl
python3 -I template_cases.py --llamacpp http://HOST:8080 --out llama.jsonl
python3 -I template_cases.py --compare serve.jsonl llama.jsonl
```

`--serve` sends each body with `max_tokens: 1` and keeps
`usage.prompt_tokens`; `--llamacpp` renders with `/apply-template` and counts
with `/tokenize`. `--compare` lists the cases whose counts differ and which
features they share.
