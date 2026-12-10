# Qwen4-35B-A3B, tensor-parallel across two AMD GPUs

The Qwen4-35B-A3B Loom program split across two AMD GPUs and served by
`loom-serve` from hrx-system.

## Performance

Decode in tokens/s summed over all streams, prefill in prompt tokens/s.

| Radeon Pro W7900 (gfx1100) | cards | 1 stream | 2 streams | 4 streams | 8 streams | 16 streams | 32 streams | prefill |
|---|---|---|---|---|---|---|---|---|
| MTP drafting | 1 | 253.0 | 254.4 | 390.3 | 549.5 | 691.3 | 1,038.8 | 6,387 |
| MTP drafting | 2 | 315.8 | 318.8 | 488.4 | 744.1 | 931.0 | 1,449.1 | 8,191 |
| no drafting | 1 | 156.1 | 252.4 | 395.0 | 560.2 | 693.1 | 763.1 | 6,323 |
| no drafting | 2 | 191.5 | 322.4 | 496.5 | 762.7 | 948.6 | 1,065.5 | 8,378 |

| Radeon AI PRO R9700 (gfx1201) | cards | 1 stream | 2 streams | 4 streams | 8 streams | 16 streams | 32 streams | prefill |
|---|---|---|---|---|---|---|---|---|
| MTP drafting | 2 | 283.0 | 267.4 | 388.9 | 581.1 | 824.5 | 1,252.8 | 8,031 |

R9700: one replica of `deploy/gfx1201` (amdgpu://0,1, 32 rows, 262,144-token
context, 18 GiB model pool and 12 GiB K/V pool per card), measured 2026-12-09
with `harness/bench.py` (best of two runs per level; prefill is the median of
three 1,667-token prompts). `harness/golden.py` passes on both replicas, and the
two replicas' serial answers are identical.

R9700 on 2026-12-10, after the parking, preemption and ring-agreement branches
and the program's sampling digest (pair a, `harness/bench.py` at 1, 8 and 32
streams, two runs per program): 264.1-275.0 tokens/s at one stream,
607.6-630.6 at eight, 819.8-837.8 at thirty-two, prefill 7,450-8,449. The
previous program measured 266.6-280.7, 607.2-641.6, 833.2-842.3 and
7,111-8,503 in the same session, so the program change costs nothing
measurable. Freshly started, best of two at 1, 2, 4, 8, 16 and 32 streams, the
current build measured 275.1, 257.9, 402.4, 611.2, 863.6 and 836.2, prefill
8,353.5; the 2026-12-09 build, measured the same way right before it, 286.5,
262.3, 399.7, 619.1, 869.6 and 853.0, prefill 8,450.7. The 2026-12-09 table
above no longer reproduces with its own build on this host (853.0 against
1,252.8 at thirty-two streams); that drift is not explained. A replica still
holding the parked K/V of a long load measures lower again (prefill about
6,060).

W7900: Q4_K_M, 32 rows, 8k context, `loom-serve` built by `scripts/build_hrx.sh`,
measured 2026-12-08 with `harness/bench.py`, before the per-card K/V and the
262,144-token context below (those change no arithmetic at short context).

W7900 on 2026-12-10 with the current serve build and `deploy/gfx1100` (one run
each, `harness/bench.py`): 328.6 tokens/s at one stream, 779.8 at eight, 1,402.3
at thirty-two, prefill 8,518. The 2026-12-08 build measured 315.0, 746.0,
1,404.0 and 8,589 the same way in the same session. `harness/golden.py` passes
with serial answers identical to the 2026-12-08 reference. Under
`harness/kvtest.py` with 32 users at 60-100k tokens (2.59 million prompt
tokens against a 1.87-million-token pool), 29 of 32 answered correctly on both
turns with no foreign answers, 37 suspensions and 37 resumes matched on both
cards, and 2,505,791 of 2,592,234 second-turn tokens came from cache; the
other 3 were cut by `loom-router`'s then-default 600 s inactivity limit while
queued, which `deploy/gfx1100/router.json` now raises to 30 minutes.

## Context and K/V

Each conversation can hold up to **262,144 tokens**. Each card stores only its
own attention head's K/V and its own half of the recurrent state, 12,288 bytes
of K/V per token including the draft layer. On the W7900 the 24 GiB K/V pool
per card holds 1,867,408 tokens at 32 rows (as reported by loom-serve): for
example 7 conversations at 262k, 28 at 65k, or 16 at 16k plus 4 at 200k, since
conversations share one pool. The model pool needs its 18 GiB cap (both the
2026-12-08 and current builds refuse requests below 17.875 GiB), and 24 GiB
keeps about 2.9 GB of VRAM free per card with the model pool full; under load
the cards peaked at 45.37 of 48.30 GB. Recall was checked by needle at
68,345, 136,515 and 214,606 prompt tokens; prefill runs at 4,882 tokens/s at 34k
and 2,274 at 137k.

When the pool is full, the oldest idle conversation is parked to host memory,
and to disk once its RAM budget is used; it is restored, not recomputed, when it
returns. Nothing is parked while the pool has room. If parking idle
conversations cannot make room for a queued prompt, the youngest running
request is suspended to host memory (and on to disk the same way) and resumed
once room returns. Both cards of a pair park, suspend and resume the same
conversations at the same step.

The RAM budget is per card: on the R9700 host each card's shard parks up to 20%
of host memory and 7.5% of disk, so a replica uses at most 40% and 15%; on the
W7900 host each shard parks up to 20% of host memory and 25% of disk, 40% and
50% for the replica.

A request is cancelled when its client's connection is closed (a reset or a
failed send) or times out (20 s of unanswered TCP keepalive). End of input is
not a disconnect: a client that half-closes still gets its answer.

The two cards of a pair compare every step's plan, including each request's
sampling, on the host and on the device. A pair whose cards disagree stops with
an error instead of answering; `qwen4-watchdog` saves its status and metrics and
restarts it. On 2026-12-10, 16 coding agents per pair with prompts of 60-105k
tokens (about 1.25 million tokens of K/V against an 818k-token pool) completed
32 of 32 with no errors, 100-127 suspensions per pair matched on both cards,
and stopping a replica with 45.7 GB parked took 4.3 s.

## Building loom-serve and loom-router

`scripts/build_hrx.sh` clones hrx-system, merges the pull-request branches this
program needs and builds both tools. It needs git, `bazelisk` and `lld`.

    scripts/build_hrx.sh ~/hrx-system
    ls ~/hrx-system/out          # loom-serve  loom-router

`r9700-serve` on [Geramy/hrx-system](https://github.com/Geramy/hrx-system) is
the integration branch the build starts from: upstream main with everything
below merged. The build then merges the branches named in the script on top.

### Building a release candidate

Everything the service needs, as pull requests against
[ROCm/hrx-system](https://github.com/ROCm/hrx-system) `main`. The ring stack is
linear: each branch is built on the one above it, so its pull request also
carries the commits of every pull request above it. Merge it top to bottom;
merging `loom-serve-kv-pools-parking` alone brings in the whole stack up to it.

| order | pull request | branch | adds |
|---|---|---|---|
| 1 | #3577 | `amd-peer-atomics` | system-scope atomics on device-pinned storage |
| 2 | #3579 | `runtime-device-groups` | exchanging partial results across the devices of a group |
| 3 | #3578 | `serve-device-groups` | device groups and a separate exchange pool in deployments |
| 4 | #3580 | `text-shard-ring` | tensor-parallel text models across a ring of shards (`loom.shards`, `loom.shard`) |
| 5 | #3603 | `loom-serve-ring-packet-agreement` | admitting a row on every shard in the same pass; reading reduce faults after every epoch |
| 6 | #3604 | `loom-serve-ring-uncached-pools` | uncached pool backing as an explicit setting |
| 7 | #3605 | `loom-serve-kv-spill` | spilling parked K/V to disk past a RAM budget |
| 8 | #3606 | `loom-serve-nonspecial-tokens` | decoding listed special tokens in output |
| 9 | #3607 | `loom-serve-ring-checkpoints` | checkpoint controls and resumes on every shard |
| 10 | #3608 | `loom-serve-kv-eviction` | parking idle histories by size; waking or recomputing by cost |
| 11 | #3609 | `loom-serve-spill-io-off-owner` | spill file I/O off the ring's owner thread; host bytes charged to the RAM budget |
| 12 | #3613 | `loom-serve-kv-pools-parking` | a separate K/V pool, ring-wide park agreement, plan comparison and fault stop, and suspending running requests to host memory when a queued prompt needs room |

Independent of the stack, each against `main`:

| pull request | branch | adds |
|---|---|---|
| #3551 | `loom-serve-tool-args-object` | JSON-object tool call arguments in chat history |
| #3552 | `loom-serve-tool-call-type-default` | defaulting the tool call type to function |
| #3554 | `loom-serve-tool-name-from-call-id` | tool messages named after their call |
| needs a pull request | `loom-timer-backpressure` | arming host timers through the poll owner, so a burst of disconnects cannot exhaust the submission queue |
| local only, not upstreamed | `loom-serve-dead-peer-timeout` | TCP keepalive and a 20 s user timeout on accepted connections (upstream fixes this in its own pull request) |
| needs a pull request | `loom-serve-deferred-epoch` | retrying an epoch whose residency admission is deferred instead of failing it |
| #3612 | `loom-router` | `loom-router` |
| #3621 (base #3612) | `loom-router-cancel` | resetting the replica connection when a router client goes away |

`loom-serve-tool-history-fields` only merges #3551 and #3552 and needs no pull
request of its own. Not needed by the service: #3553 (documentation), #3566
(analysis tools). Superseded: #3620 (closed; upstream main now cancels on a
reset or failed send, and `loom-serve-dead-peer-timeout` adds the timeout).

A release candidate is upstream `main` plus, in this order, #3613, the three
tool pull requests, the two branches that need pull requests, and #3621 (which
contains #3612). `scripts/build_hrx.sh` builds that set and adds
`loom-serve-dead-peer-timeout` to both loom-serve and the router, so they drop
clients that vanish; that branch stays local to this deployment.

Set `HRX_REPO` to build from another clone, or `BAZEL` to point at bazelisk.

## Running the service

On a four-card R9700 host, `deploy/gfx1201/install.sh WEIGHTS_DIR ~/hrx-system/out`
then `systemctl --user enable --now qwen4-serve@a qwen4-serve@b qwen4-router qwen4-watchdog`
serves two replicas (cards 0,1 and 2,3) behind `loom-router` on port 8000.
On the W7900 host:

    deploy/gfx1100/install.sh WEIGHTS_DIR ~/hrx-system/out
    systemctl --user enable --now qwen4-serve qwen4-router qwen4-watchdog

`WEIGHTS_DIR` holds the GGUF files and `tokenizer.json` named in
`package/model.json.lock`. The service runs one tensor-parallel replica on GPUs
0 and 3 (32 rows, 262,144-token context, MTP drafting, an 18 GiB model pool and
a 24 GiB K/V pool per card, K/V parked to RAM and disk under pressure) behind
`loom-router` on port 8000, as model `qwen4-35b-a3b`. On both hosts
`qwen4-watchdog` restarts a replica, parking still on, whose shard has failed or
stalled (a request running 15 minutes, or a queue waiting 3 minutes with nothing
running) or whose loom-serve passes 46% of host RAM, saving its log, status and
metrics first. The watchdog needs `curl`. The API
is OpenAI-compatible:

    curl http://HOST:8000/v1/chat/completions -H "Content-Type: application/json" \
      -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello"}],"stream":true}'

`AGENTS.md` has the full build, install and run steps.

## Layout

    program/   the program (source of record)
    package/   weights.loom, model.json, llm_config.json and the rest of the package
    harness/   correctness and K/V tests, benchmarks, scope checker
    scripts/   build_hrx.sh
    deploy/    descriptors, user units and install.sh for the service
    docs/      plan and measurements

The weights are the GGUF checkpoint named in `package/model.json.lock`; they are
not stored in git. `git diff upstream main -- program` shows the split against
the single-card program.
