# Qwen4-35B-A3B, tensor-parallel across two AMD GPUs

The Qwen4-35B-A3B Loom program split across two AMD GPUs and served by
`loom-serve` from hrx-system. It serves Unsloth's `UD-Q4_K_XL` checkpoint
(`unsloth/Qwen4-35B-A3B-GGUF`, revision `3260a77d`), with ggml-org's MTP draft
and vision projector.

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
| MTP drafting, UD-Q4_K_XL | 2 | 249.5 | | | 672.1 | | 817.1 | 6,396 |

The UD-Q4_K_XL row is one run of `harness/bench.py` at 1, 8 and 32 streams on
pair a, freshly started, on 2026-12-11. Q4_K_M measured the same way that day
gave 253.6, 661.4 and 811.2 tokens/s and 7,240.9 prompt tokens/s.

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

Q4_K_M, 32 rows, 8k context, `loom-serve` built by `scripts/build_hrx.sh`,
measured 2026-12-08 with `harness/bench.py`, before the per-card K/V and the
262,144-token context below (those change no arithmetic at short context).

## Context and K/V

On the R9700 each card has a 15,712 MiB model pool and a 13,984 MiB K/V pool.
Each pair holds **1,050,048 tokens** of K/V on its GPUs (measured
`pool_capacity`), four full 262,144-token conversations; Q4_K_M with an 18 GiB
model pool and 11 GiB K/V pool held 817,952. The K/V pool also carries a fixed
1,760,165,888 bytes of per-row state, and the model pool needs the parameters
(12,885,676,032 bytes per card, measured) plus a 1,762,832,896-byte command
workspace (compiled, measured on the host) for its largest stage. That
workspace was 7,384,748,288 bytes before every stage's span count was bounded
by the rows a deploy actually has and gated delta-net replay inputs were kept
only for speculative tokens. The lowest free VRAM on any card during a 32-agent load was 2,636 MiB.

Each conversation can hold up to **262,144 tokens**. Each card stores only its
own attention head's K/V and its own half of the recurrent state, 12,288 bytes
of K/V per token including the draft layer. With the 26 GiB K/V pool per card
the pair holds about 2.08 million tokens at once (derived from the storage
layout): for example 8 conversations at 262k, 32 at 65k, or 16 at 16k plus 4 at
200k, since conversations share one pool. Recall was checked by needle at
68,345, 136,515 and 214,606 prompt tokens; prefill runs at 4,882 tokens/s at 34k
and 2,274 at 137k.

When the pool is full, the oldest idle conversation is parked to host memory,
and to disk once its RAM budget is used; it is restored, not recomputed, when it
returns. Nothing is parked while the pool has room. If parking idle
conversations cannot make room for a queued prompt, the youngest running
request is suspended to host memory (and on to disk the same way) and resumed
once room returns. Both cards of a pair park, suspend and resume the same
conversations at the same step.

The RAM budget is per card: on the R9700 host each card's shard parks up to 8%
of the container's memory and 7.5% of disk, so a replica parks at most 16% and
15%, and each replica is held to 28 GiB (31 GiB hard) so both fit the 64 GiB
container; the W7900 replica parks up to 35% of host memory.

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

Both cards also agree on where a request starts and on the step at which a row
enters the batch: each card records the position it would resume from, and if
the cards hold different histories for a conversation both replay it from the
first token rather than answer from different contexts. A request is never
refused for this. On 2026-12-11 the same 32-agent load completed 32 of 32 with
no errors, 128 and 139 suspensions matched, peak host memory 40.5 and 47.7 GiB
per replica against the watchdog's 51.2 GiB restart line, and afterwards both
cards of each pair held identical pools, host snapshots and spill files.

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
| 12 | #3613 | `loom-serve-kv-pools-parking` | a separate K/V pool, ring-wide park agreement, plan comparison and fault stop, suspending running requests to host memory when a queued prompt needs room, and ring agreement on each request's start and on the step a row enters the batch |

Independent of the stack, each against `main`:

| pull request | branch | adds |
|---|---|---|
| #3551 | `loom-serve-tool-args-object` | JSON-object tool call arguments in chat history |
| #3552 | `loom-serve-tool-call-type-default` | defaulting the tool call type to function |
| #3554 | `loom-serve-tool-name-from-call-id` | tool messages named after their call |
| needs a pull request | `loom-serve-error-on-end` | answering a request that ends inside the service (model failure, cancel by the ring, failed resume) with a JSON error instead of closing the connection with nothing written |
| to fold into #3613 | `ring-error-responses` | the ring half of the same fix: a request a peer shard ended answers its waiting client with the peer's code instead of closing; built on an older #3613 head and needs a merge onto the current one |
| needs a pull request | `tool-xml-multiple-functions` | parsing several `<function=...>` blocks inside one `<tool_call>` as separate calls instead of failing the response |
| needs a pull request | `parse-tools-error-retryable` | answering an output failure with type `server_error`, as HTTP 500 before a stream starts and as an error frame after it |
| local only, not upstreamed | `loom-serve-dead-peer-timeout` | TCP keepalive and a 20 s user timeout on accepted connections (upstream fixes this in its own pull request) |
| #3612 | `loom-router` | `loom-router` |
| #3621 (base #3612) | `loom-router-cancel` | resetting the replica connection when a router client goes away |

`loom-serve-tool-history-fields` only merges #3551 and #3552 and needs no pull
request of its own. Not needed by the service: #3553 (documentation), #3566
(analysis tools). Superseded: #3620 (closed; upstream main now cancels on a
reset or failed send, and `loom-serve-dead-peer-timeout` adds the timeout).
Landed upstream in their own form, so no pull request is needed:
`loom-timer-backpressure` (#3724) and `loom-serve-deferred-epoch` (upstream's
residency admission retries a deferred epoch); both branches now equal `main`.

A release candidate is upstream `main` plus, in this order, #3613 (with
`ring-error-responses` folded in), the three tool pull requests,
`loom-serve-error-on-end`, `tool-xml-multiple-functions`,
`parse-tools-error-retryable`, and #3621 (which contains #3612), with
`loom-serve-dead-peer-timeout` added to both loom-serve and the router so they
drop clients that vanish; that branch stays local to this deployment.

`scripts/build_hrx.sh` builds that set from `r9700-serve` (`92d9a69ed9`), which
is upstream `main` at `0b7ea5ff23` with every branch above merged. It carries
the two error-response commits as cherry-picks, and the two tool-call fixes
through `tool-xml-multiple-functions-r9700` and
`parse-tools-error-retryable-r9700`, the same changes based on `0b7ea5ff23`.
The pull-request branches themselves sit on a newer upstream `main`, whose
other commits have not run on these GPUs. The branches the script merges on top
are already contained in it. Production runs this build (loom-serve
`cef4d7f4`).

On a ring, `/v1/completions` (raw text) answers 501: a ring copies only the
chat request to the peer card, so the two cards could not agree on a raw
completion. `/v1/chat/completions` is unaffected.

Set `HRX_REPO` to build from another clone, or `BAZEL` to point at bazelisk.
The build passes your `PATH` to Bazel's actions, so an `ld.lld` found only on
your `PATH` is used.

## Running the service

On a four-card R9700 host, `deploy/gfx1201/install.sh WEIGHTS_DIR ~/hrx-system/out`
then `systemctl --user enable --now qwen4-serve@a qwen4-serve@b qwen4-router qwen4-watchdog`
serves two replicas (cards 0,1 and 2,3) behind `loom-router` on port 8000.
On the W7900 host:

    deploy/gfx1100/install.sh WEIGHTS_DIR ~/hrx-system/out
    systemctl --user enable --now qwen4-serve qwen4-router qwen4-watchdog

`WEIGHTS_DIR` holds the files named in `package/model.json.lock`:
`Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` and `-00002-of-00002.gguf`
from `unsloth/Qwen4-35B-A3B-GGUF` at revision
`3260a77d6f04ad2a5b227b1915b6a1d148140fad` (folder `UD-Q4_K_XL`), and
`mtp-Qwen4-35B-A3B-Q4_K_M.gguf`, `mmproj-Qwen4-35B-A3B-BF16.gguf` and
`tokenizer.json` from the `checkpoint` origin. `Qwen4-35B-A3B-Q4_K_M.gguf` is
read only by the single-card `chat` service, which neither deploy registers;
keep it in `WEIGHTS_DIR` until a start without it has been tried.

The W7900 deploy uses the same program and `chat-r9700` preset as the R9700,
with 32 rows, an 18 GiB model pool and a 26 GiB K/V pool per card. The UD
program has not yet run on gfx1100: its new Q8_0 and Q5_K kernels compile for
RDNA3, and with 12.0 GiB of parameters the 18 GiB model pool leaves about
6 GiB for the 32-row command workspace, which has not been measured. Check it
with one request after the start (registration fails with code 8 if it does
not fit), then `PORT=8001 MODEL=qwen4-35b-a3b python3 -I harness/golden.py
run.json` and `python3 -I harness/golden_compare.py run.json
harness/ref-udxl.json`, which compares with llama.cpp's greedy answers on the
same checkpoint (`harness/golden_ref.py` made them), and a load before serving
traffic. The service runs one tensor-parallel replica on GPUs
0 and 3 (32 rows, 262,144-token context, MTP drafting, an 18 GiB model pool and
a 26 GiB K/V pool per card, K/V parked to RAM and disk under pressure) behind
`loom-router` on port 8000, as model `qwen4-35b-a3b`. `qwen4-watchdog` restarts
the service, parking still on, if loom-serve's host memory passes 40% of host RAM;
on the R9700 host it also restarts a replica whose shard has failed or stalled
(a request running 15 minutes, or a queue waiting 3 minutes with nothing
running), or whose memory passes 46%. The API
is OpenAI-compatible:

    curl http://HOST:8000/v1/chat/completions -H "Content-Type: application/json" \
      -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello"}],"stream":true}'

`AGENTS.md` has the full build, install and run steps.

### Sampling

Prompts render exactly as the checkpoint's own chat template renders them. The
program reads `temperature`, `top_p`, `top_k`, `min_p`, `seed`,
`presence_penalty`, `frequency_penalty` and `repetition_penalty`; penalties
count the request's generated tokens, and both cards of a pair apply them
identically. A request that omits a setting gets the checkpoint's recommended
value: temperature 1.0, `top_p` 0.95, `top_k` 20 with thinking on; 0.7, 0.8,
20 and `presence_penalty` 1.5 with thinking off. `reasoning_effort` takes
`none`/`off`, `low`, `medium` (rendered as `high`), `high` and `xhigh`.

For coding agents, send `presence_penalty` 1.5. Replaying two looping agent
sessions 20 times each at temperature 0.6, `top_p` 0.95, `top_k` 20, the share
of next turns that re-ran a command already run was 8 and 9 of 20 without it
and 4 and 1 of 20 with it (before this program, 12 and 7 of 20 either way,
since penalties were ignored).

## Known issues

- **Intermittent failed requests under load with UD-Q4_K_XL.** Two 32-agent
  loads on the build without the error-response commits each lost 3 agents on
  pair a (closed connections, one answered "retained state leaves insufficient
  completion capacity"); two loads on the build with them completed 32 of 32
  with both cards of each pair identical. The error-response commits would
  turn such a failure into a 503, not hide it, so whether they prevent it or
  it is intermittent is not yet known.
- **Continuations re-prefill their history on a parking ring.** A conversation
  that grows by one turn and carries no session tag can miss its cached
  history: one turn with 41,463 tokens cached reused 2,048 of them and took
  7.9 s, where the same request fully cached took 1.7 s.
- **Restarting the router or a replica cuts open streams.** On SIGTERM
  `loom-router` aborts every relay without an error frame, then answers 502
  until a replica is ready (about 51 s per replica). Restart one replica at a
  time behind a running router.
- **Some failures reach clients as a cut or a 502.** A stream that fails after
  its headers is closed with no frame, and a non-streamed output failure
  answers 500, which the router counts as a replica failure and retries
  elsewhere before answering 502. Tool-call parse failures are the exception:
  they now answer `server_error`.
- **A tool call written inside the reasoning block is lost.** With thinking on,
  a `<tool_call>` the model writes before `</think>` is returned as
  `reasoning_content`, and the reply has no content and no tool calls.
- **Request options the server ignores.** `tool_choice`, `stop`,
  `response_format`, `parallel_tool_calls`, `n`, `logprobs` and `logit_bias`
  are accepted and ignored; invalid values are not rejected. `stop` needs a
  loom-serve change; the others belong in the program.
- **Tool-call arguments do not stream.** A call is parsed when it closes and
  sent as one delta, so a long call is silent until it ends.
- **Ids repeat.** Response and tool-call ids come from a per-process counter, so
  both replicas and every restart reissue the same ids.
- **Model behaviour, not changed by the server.** Boolean and null tool
  arguments can come back as the strings `True`, `False` and `None`; files
  written through a tool can lose their final newline; asked to write an empty
  file with thinking on, the model sometimes writes `null` or `EMPTY`.

Every issue is tracked, with its cause, priority and upstream status, on the
[Gs Loom HRX Board](https://github.com/orgs/AMD-Ecosystem/projects/1).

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
