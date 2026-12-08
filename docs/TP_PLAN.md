# Two-card tensor-parallel plan for Qwen4-35B-A3B

Analysis of the single-card program on the `upstream` branch and a plan to split
it across two cards. Nothing here has been run. **Every byte count below is derived** from the
tensor views the program declares (`command.parameter ... : view<N...>`) or from
constants in the source; none is a measurement.

Citations are `file:line` into this repository unless prefixed `hrx:`
(hrx-system, branch `tp/ring-eviction-v10`).

---

## 1. The architecture as the program implements it

### Entry points

| command | line | what it runs |
|---|---|---|
| `@llm_advance` | `program/llm.loom:67669` | target forward, prefill and decode |
| `@llm_verify` | `program/llm.loom:85336` | target forward over drafted rows, acceptance, GDN rollback |
| `@llm_mtp_warm` | `program/llm.loom:102010` | drafter catch-up over committed tokens |
| `@llm_mtp_propose` | `program/llm.loom:102448` | one MTP draft round |

All 40 layers are unrolled inline in `@llm_advance` and again in `@llm_verify`.
Every projection has a decode path (Q8 activations, `g_mv_*`, t ≤ 16), an f16
GEMM path (`%mm`, t ≥ 17) and 128/256-row tile paths (`%big`, `%huge`)
(`program/llm.loom:67677`, `:67731-67733`, `:67750`). Control dispatches the stages at
`program/control.loom:2755` (advance), `:3550` (propose), `:3555` (verify), `:3563`
(advance in the draft loop) and `:3577` (warm).

### Shape

| item | value | source |
|---|---|---|
| hidden | 2048 | `program/llm.loom:67683`, `package/llm_config.json:5` |
| layers | 40, plus MTP layer 40 | `package/llm_config.json:6`, `:123` |
| residual | 4 hyper-connection streams × 2048, f16, `%x16` (16,384 B/token) | `program/llm.loom:67772-67775`, `package/llm_config.json:142` |
| full attention | layers 3, 7, …, 39 (10) | `package/llm_config.json:80-111`, `:122` |
| Gated DeltaNet | the other 30 layers | same |
| MoE | every layer, 256 experts, top 8, normalized, + 1 shared expert | `package/llm_config.json:129-141` |
| n-gram PLE | layer 1 only | `program/llm.loom:68310-68387`, `package/llm_config.json:147` |
| vocab | 248,320 | `package/llm_config.json:11`, `program/llm.loom:41784` |

**Hyper-connections.** Every sublayer is wrapped: a pre step normalizes the 8192
stream values, projects them 8192 → 256 → 8192 (Q4_0, converted from BF16 at load,
`package/weights.loom:1-3`) and mixes them into the 2048-wide sublayer input
`%h`; a post step folds the sublayer output `%y` back into the four streams
(`g_hc_pp_post_*`). Layer 0's pre step is `program/llm.loom:67888-67989`; its FFN
post step is `:68109-68122`; the final mixer is `:85196-85296`.

**Full attention** (layer 3 at `program/llm.loom:69334-69500`): 16 query heads,
2 KV heads, head_dim 256, QK-norm, NeoX RoPE on 64 dims, sigmoid output gate fused
into `attn_q` (2048 → 8192, laid out `[head][q|gate][256]`,
`g_split_qgate` `program/llm.loom:51448-51477`). Query head `h` reads KV head
`h / 8` (`head = kv_head * 8 + wave`, `program/llm.loom:49245`).
`attn_output` contracts 4096 → 2048 into `%y` (`:69471`).

**Gated DeltaNet** (layer 0 at `program/llm.loom:67990-68100`):
`attn_qkv_gate` 2048 → 12288, split as q 2048 | k 2048 | v 4096 | z 4096
(`g_split_qkv_gate` `:47956-48043`); 16 key heads and 32 value heads of 128;
`ssm_alpha`, `ssm_beta` 2048 → 32 (Q8_0); causal conv of width 4 over the 8192
q/k/v channels (`:68062`); the recurrence maps value head `vh` to key head
`vh % 16` (`:52635`) — tiled, not grouped; state is 32 × 128 × 128 f32 per layer
(`:52621-52622`); gated RMSNorm with `ssm_norm` (128) and z; `ssm_out` 4096 → 2048
into `%y` (`:68092`).

**MoE** (layer 0 at `program/llm.loom:68214-68309`): router BF16 256 × 2048
(`:68289`), top-8 (`:68295`); expert gate/up 2048 → 512, down 512 → 2048; shared
expert of width 512 with a sigmoid scalar gate `ffn_gate_inp_shexp` (`:68283-68287`).
The combine is `y = sg · y_shared + Σ w_k · ys_k` (`g_moe_combine`
`:63240-63293`), linear in every down projection.

**PLE** (layer 1): `per_layer_token_embd` is one hashed n-gram table of
160,003,086 rows × 128 (Q5_0, 16 heads of 128 = 2048 per token;
`package/llm_config.json:147-200`); `g_ple_embed` gathers it (`:56845`),
`ple_key` 2048 → 8192 and `ple_value` 2048 → 2048 project it, `g_ple_gate_norm_x16`
gates it against the four streams, a width-4 conv adds it in, and `g_ple_commit`
keeps the token history and conv state per row (`:68321-68386`).

**Head and sampling.** `output.weight` is Q6_K, 1,680 B a row
(`program/llm.loom:85298`, `:41785`), applied in 1,940 chunks of 128 rows
(`:41757`). `g_head_select` (`:50749`) takes greedy rows from the per-chunk maxima
and every other row as: top-k candidates (k = `top_k`, default and maximum 64,
`:50815-50817`), top-p prefix over their softmax, one seeded counter-based draw.

### Weight formats per tensor

| tensor | per layer | format | layers |
|---|---|---|---|
| `ffn_gate_exps`, `ffn_up_exps` | 256 × 512 × 2048 | Q4_K | all 41 |
| `ffn_down_exps` | 256 × 2048 × 512 | Q6_K in 21 layers (0-4, 7, 10, …, 31, 34-40), Q4_K in 20 | 41 |
| `ffn_gate_shexp`, `ffn_up_shexp` | 512 × 2048 | Q4_K | 41 |
| `ffn_down_shexp` | 2048 × 512 | Q6_K / Q4_K, same layers as `ffn_down_exps` | 41 |
| `ffn_gate_inp` | 256 × 2048 | BF16 | 41 |
| `attn_qkv_gate` | 12288 × 2048 | Q6_K in 14 (0-2, 4, 10, 13, 16, 22, 25, 28, 34, 36-38), Q4_K in 16 | 30 |
| `ssm_out` | 2048 × 4096 | Q4_K | 30 |
| `ssm_alpha`, `ssm_beta` | 32 × 2048 | Q8_0 (from BF16 at load) | 30 |
| `attn_q` | 8192 × 2048 | Q4_K | 11 |
| `attn_k` | 512 × 2048 | Q4_K | 11 |
| `attn_v` | 512 × 2048 | Q6_K in 7 (3, 7, 19, 31, 35, 39, 40), Q4_K in 4 | 11 |
| `attn_output` | 2048 × 4096 | Q4_K | 11 |
| `hc_*_down`, `hc_*_up` | 256 × 8192, 8192 × 256 | Q4_0 (from BF16) | 41 × 2 |
| `per_layer_token_embd` | 160,003,086 × 128 | Q5_0 | 1 |
| `ple_key`, `ple_value` | 8192 × 2048, 2048 × 2048 | Q4_K | 1 |
| `token_embd` | 248320 × 2048 | Q4_K | — |
| `output.weight` | 248320 × 2048 | Q6_K | — |
| proposal head | 65,812 × 2048 | Q4_0 (from Q6_K at load) | — |

Formats follow from declared byte sizes (Q4_K 144 B, Q6_K 210 B, Q5_0 22 B,
Q4_0 18 B, Q8_0 34 B per block); the Q6_K/Q4_K choice per layer comes from the
two view sizes each such tensor is declared with.

### State the program keeps

- **K/V:** 20 planes (10 layers × K, V) of `pool × 1024` B — 2 KV heads × 256 ×
  f16 — in pages of 16 positions (`program/storage.loom:1`, `:51-53`, `:191`).
  20,480 B per token.
- **Recurrent slot per row:** 66,158,848 B (`program/storage.loom:2`, `:41`) =
  30 × 2,195,456 (2,097,152 recurrence state + 98,304 conv state, 3 × 8192 × f32;
  `program/llm.loom:1153`) + 295,168 B of PLE state starting at byte 65,863,680
  (`program/llm.loom:56863`). Slots are `rows`, or `2 × rows + pins` with pinned
  prefixes (`program/storage.loom:49`).
- **Drafter:** 2 K/V planes of `pool × 1024` B (`program/storage.loom:113-115`)
  and one 32,768-B carry row per owner.

### MTP draft

`@llm_mtp_propose` gathers the target's final hidden rows, embeds the next token
(`nextn.enorm`), normalizes the four carried streams (`nextn.hnorm`), concatenates
and projects them with `nextn.eh_proj` 4096 → 2048, then runs layer 40 — a full
attention + MoE layer with its own hyper-connections
(`program/llm.loom:102745-103166`) — a head mixer (`nextn.hc_*`) and the proposal
head: the first 65,812 rows of `output.weight` converted to Q4_0 by
`package/head_weights.loom` (`program/llm.loom:44861-44862`, `:102663`,
`:103281`). Depth 3 (`package/llm_config.json:4552`, `package/model.json` preset
`chat`). `@llm_verify` reruns the target over the drafted rows, captures GDN
inputs per layer (`g_gdn_capture`, `:85717`) and restores state on rejection.

### Vision

A separate component: `program/vision_prepare.loom` (`text_image_prepare_v1`),
`vision_encoder.loom`, projector `mmproj-Qwen4-35B-A3B-BF16.gguf` (902,822,368 B,
`package/model.json.lock`). Projected rows replace placeholder-token embeddings
inside `g_embed` (`program/control.loom:2816-2819`, `program/llm.loom:48680-48760`).

**Correction to the first version of this plan.** It said the `chat-r9700`
programs drop the PLE table and are a different function. They do not: they keep
the table in the checkpoint file on the host and stream the rows each epoch needs.
A request stage `llm_ple_requests` (declared per packing shape,
`program/r9700/prepare.loom:305-325`) hashes the epoch's n-grams against a
524K-slot cache on the card and lists the misses (`g_ple_req`,
`program/r9700/llm.loom:106827-106837`); control reads exactly those rows from
`per_layer_token_embd.weight` with `experimental.hal.file` `read_indirect`
into the residual allocation and joins on it before advance or verify
(`program/r9700/control.loom:21-29`, `:3061-3105`). The request records live in
host storage (`import("prepare", "host_storage")`,
`program/r9700/prepare.loom:22`). That is why the views of
`program/r9700/llm.loom` total 20.13 GiB against 33.59 GiB here. The r9700
programs differ in more than PLE — 1,901 changed lines in `llm.loom` (router and
shared-gate kernels among them, no image features in `g_embed`), a fixed
124,780,544-B residual allocation (`program/r9700/storage.loom:79`), a 36-B
metadata record (`:83`), a 32,768 context limit (`program/r9700/prepare.loom:92`)
and no image component — so their golden set is recorded on themselves, not
borrowed from the source programs.

**So the split is built on the `chat-r9700` programs.** They fit one W7900, they
already keep PLE out of VRAM, and they ran: the coordinator measured
`chat-r9700` on one W7900 (rows 2, context 32,768, 36 GiB model pool, 6 GiB fixed
state pool) at 220.1 tok/s decode at one stream with MTP, 211.2 / 337.8 / 437.9 at
2 / 4 / 8 streams, and 6,369 pps prefill. The source `chat` preset did not fit a
40 GiB model pool. Vision is ported onto the r9700 programs last (step 10).

---

## 2. What each card owns

Card `c` ∈ {0, 1}. Every row range below is whole rows; every column range is
whole 256-element superblocks.

| part | card `c` owns | after it |
|---|---|---|
| hyper-connections, router, shared gate, norms | everything, replicated | — |
| attention Q / gate | query heads 8c … 8c+7: `attn_q` rows [4096c, 4096c+4096) | — |
| attention K / V | KV head c: `attn_k`, `attn_v` rows [256c, 256c+256) | — |
| `attn_output` | columns [2048c, 2048c+2048) (8 of 16 superblocks) | **reduce `%y`** |
| GDN heads | key heads 8c … 8c+7; value heads 8c … 8c+7 and 16+8c … 16+8c+7 | — |
| `attn_qkv_gate` | rows in 1024-blocks {c, 2+c, 4+c, 6+c, 8+c, 10+c} (q, k, v lo, v hi, z lo, z hi) | — |
| conv, `ssm_alpha`, `ssm_beta`, `ssm_a`, `ssm_dt` | the same channels / value heads | — |
| `ssm_out` | columns [1024c, +1024) and [2048+1024c, +1024) | **reduce `%y`** |
| routed experts | all 256 experts, channels [256c, 256c+256) of each: gate/up rows, down columns (1 of 2 superblocks) | — |
| shared expert | channels [256c, 256c+256), same cuts | **reduce `%y`** after the combine |
| output head | vocab rows [124160c, 124160c+124160) = chunks [970c, 970c+970) | **candidate exchange** |
| PLE | host-resident table, streamed independently by each card; card cache and request stage replicated | — |
| `token_embd` | replicated | — |
| MTP layer, proposal head, draft K/V | replicated | — |
| vision encoder | replicated | — |

Card-local GDN order is `[k-group c of heads 0-15 | k-group c of heads 16-31]`, so
locally there are 8 key heads, 16 value heads and `vh_local % 8` is the key head —
the same tiled mapping with halved constants.

### Exchanges

| exchange | per forward | payload per token row |
|---|---|---|
| reduce after the mixer (`ssm_out` or `attn_output`) | 40 | 2048 × f32 = 8,192 B (bf16: 4,096 B) |
| reduce after the MoE combine | 40 | 8,192 B (bf16: 4,096 B) |
| head: greedy best (value, id) + up to 64 candidates (value, id) | 1 | 520 B per sampled row |

**81 exchanges per forward pass** of `@llm_advance` or `@llm_verify`; none in
propose or warm. A one-row decode step pushes 80 × 8,192 = 655,360 B per card at
f32 (327,680 B at bf16) plus 520 B; a T-token prefill epoch pushes T × 8,192 B per
reduce point.

The head exchange is exact for every mode this sampler has: the global top 64 is
contained in the union of each card's top 64, and the greedy maximum in the
maximum of the two. Merging in `(value desc, index asc)` order reproduces the
order `g_head_select` uses (`program/llm.loom:50821`), so the softmax, top-p cut
and draw are the same arithmetic on both cards; `top_p < 1` needs no
logit-slice gather.

### What does not split cleanly

- **Bit-identical inputs on both cards.** The router, shared gate, hyper-connection
  mixing and every replicated part assume both cards hold the same residual bit for
  bit. The reduce must therefore be symmetric: f32 `a + b` is, and the bf16 form
  must sum each card's *own rounded* partial with the peer's
  (`llm_peer_accumulate`, `program/r9700/peer_sync.loom:320`).
- **GDN value heads are tiled** (`program/llm.loom:52635`), so a card's value heads
  are two ranges. Handled by the 1024-row block cut above and local constants.
- **Q6_K superblocks are 210 B**, not a multiple of 4, so a 4-byte row gather
  cannot cut the 21 Q6_K `ffn_down_exps` / `ffn_down_shexp`; the column slice
  gathers bytes (`g_weight_slice_rows`, `program/r9700/weight_slice.loom:18`).
- **PLE table** (13.11 GiB) — stays on the host, as the r9700 programs already
  do. Each card runs the same request stage and reads the same rows from the same
  page-cached file, so no exchange and no VRAM beyond the card's row cache.
- **MTP** — replicate. Both cards run the same propose on the same carry rows and
  produce the same drafts with no exchange; cost 527 MiB of layer-40 weights,
  72 MiB of proposal head and 2,048 B/token of draft K/V per card. Splitting it
  later costs 2 reduces per draft round.
- **Vision** — replicate per shard. Whether loom-serve projects the image for every
  shard's packet is not established (`hrx:loom/src/loom/serve/service/text/media_projector.c`
  has no shard handling); confirm before step 10.
- **f16 row scales.** On the GEMM paths a K-split input's power-of-two scale is
  taken over the card's half (`g_row_scale_f16`, `program/llm.loom:48853-48912`);
  Q8 decode quantization is per 32 values (`:24720-24780`) and is unaffected.
- **`llm.logits`** exports full rows (`program/llm.loom:85324-85327`); refuse it
  together with a split head.

---

## 3. What the split adds

| piece | where |
|---|---|
| reduce protocol: gate, await, raise, digest agreement, sticky fault, NaN poison | `program/r9700/peer_sync.loom`, target `@device` |
| push copy / accumulate | 2048 lanes; f32 first, then the symmetric bf16 |
| plan digest | over this program's metadata records (16-B header + 40 B a span, `program/storage.loom:82-85`) |
| reduce insertion, guarded on `loom.shards` | 80 sites in each of `@llm_advance` and `@llm_verify`, after `:68092`-style `ssm_out`/`attn_output` launches and after each `g_moe_combine*` (`:68299`, `:68308`, …) |
| head exchange | candidate publish + merge in `g_head_select` (`program/llm.loom:50749`) and its verify call (`:101820`) |
| `weight_slice` gather | Q4_K column cuts (`attn_output`, `ssm_out`, Q4_K down) and the byte-granular cut for Q6_K |
| row-range residency | per-expert `@input` captures and contiguous declarations for `attn_q/k/v`, GDN blocks, expert gate/up, `output.weight`; needs `@prepare_weight(%key, %options)` (`hrx:loom/src/loom/runtime/parameter/weights.c:427-435`); `package/weights.loom` today takes only `%key` and covers only the BF16 conversions |
| per-card view extents | `view<[%n]xi8>` from stage config for every sliced `command.parameter` and the `@sel*` template signatures that spell static sizes (`program/llm.loom:67617`, …) |
| shard identity parsing and checks | `program/prepare.loom:79`, which ignores `%options` today |
| exchange storage roots (published, adopted, flags; stubs at one shard) | region = 2 × maximum epoch tokens × 8,192 B + 520 B × spans; flags = shards × 4096 |
| control passing the roots | `program/control.loom`: `import("storage") @buffer`, advance `execute_6 → execute_9`, verify `execute_7 → execute_10` (the runner sizes `execute_N` to the widest stage, `hrx:loom/src/loom/runtime/program/module.c:440-455`) |
| per-shard storage sizing | `%shards` argument to `@llm_storage` (`program/prepare.loom:311`, `program/control.loom:2799`); K/V 1024 → 512 B a plane position, page 16,384 → 8,192 B (`program/storage.loom:51`, `:191`), recurrent 66,158,848 → 33,227,008 B (`:41`); the shard count is carried for `@resize_state` in control-state bytes [0, 8), documented unused at `program/prepare.loom:76` |
| deployment | `shards` 2, `ring_pool` fixed and `uncached`, separate `state_pool`, preset `chat` |
| new kernels | K=256 decode GEMV for Q4_K and Q6_K (from `g_mv_q{4,6}_k_k512_*`, `:28414-30229`, `:37538-39382`); K=256 expert down for decode (`g_moe_dn_q{4,6}_k_q8_k512_r4`, `:62746`, `:63068`) and prefill (`g_moe_gdn_q{4,6}_k_k512*`, `:9464-10247`, `:10983-12109`); local-head constants in the GDN kernels (`g_split_qkv_gate`, `g_gdn_conv`, `_conv_commit`, `_qk_norm`, `_recurrence`, `_recurrence_short`, `g_gdn_chunk11`, `_norm_gate*`, `_capture`, `_restore`) and attention kernels (`g_qk_rope_store*`, `g_attention_*`: 2 KV heads → 1, `program/llm.loom:49166`) |

The upstream program has no reduce stub and no `%shards` storage argument, so
shard identity, the exchange roots, control passing and per-shard storage are new
work.

---

## 4. Memory per card (derived)

From the declared views of `program/llm.loom` (proposal head from
`package/head_weights.loom`):

| | one card | per card, two cards |
|---|---|---|
| MoE, layers 0-39 | 18.235 GiB | 9.118 GiB |
| GDN projections | 0.619 GiB | 0.310 GiB |
| attention projections, layers 0-39 | 0.144 GiB | 0.072 GiB |
| `output.weight` | 0.389 GiB | 0.194 GiB |
| PLE table (source programs only; host-resident in r9700) | 13.113 GiB | 0 |
| MTP layer 40 | 0.515 GiB | 0.515 GiB |
| proposal head | 0.071 GiB | 0.071 GiB |
| everything else (embeddings, HC, routers, norms) | 0.507 GiB | 0.507 GiB |
| **weights** | **33.594 GiB** | **23.900 GiB** |
| projector (file size) | 0.841 GiB | 0.841 GiB |

On the r9700 programs, whose views total 20.13 GiB, the same split gives
**10.79 GiB per card** (derived: 23.900 − 13.113), plus the fixed 124,780,544-B
residual allocation that holds the PLE row cache.

| state | one card | per card |
|---|---|---|
| target K/V per token | 20,480 B | 10,240 B |
| draft K/V per token | 2,048 B | 2,048 B (replicated) |
| recurrent slot per row | 66,158,848 B | 33,227,008 B = 30 × (16 × 128 × 128 × 4 + 3 × 4096 × 4) + 295,168 |
| K/V tokens per GiB, with draft | 47,662 | 87,381 |

Stage scratch (`buffer.alloca<global>` in each command,
`program/llm.loom:67705-67880`) scales with epoch tokens and is not included.

---

## 5. Implementation plan

Every step follows the verification order in `AGENTS.md`: edit `program/`,
`python3 -I harness/scopecheck.py <file>`, install, **one two-shard request**,
then correctness. One trial per card pair; never two servers on one pair.

**"Identical to single card"** means: steps 2-3 are bit-identical by construction
and are checked token for token. From step 4 a contraction is summed in two groups,
which floating point does not preserve bit for bit, so the check is identical
greedy token streams against the step-1 golden set on every prompt, spec on and
off, serial and concurrent, on both shards. A divergence is investigated with the
logits at the divergent position, never waived. Each later step is also compared to
the previous two-card step where the arithmetic is unchanged.

| # | step | acceptance |
|---|---|---|
| 0 | **Harness.** A distinct-prompt probe, an output checker and a gate script, and a golden recorder: greedy token ids for four prompts of distinct lengths chosen to reach t = 1, t ≤ 16, t ≥ 17 and t ≥ 256 epochs (about 30, 300, 1,500 and 5,000 tokens), thinking on and off. | scripts run against one card |
| 1 | **Single-card W7900 baseline**, `chat-r9700` preset, fixed pool (throughput already measured by the coordinator, above). Record resident memory, the golden set twice serialized, spec on vs off, 4 concurrent vs serial, decode tok/s at 1/4/8 streams, prefill pps. | both golden runs identical; spec on = off; concurrent = serial; numbers stored with their run |
| 2 | **Shard plumbing, compute replicated.** Parse and check `loom.shards`, `loom.shard`, `loom.sampling_decomposable` in `prepare.loom`; publish them to all four stages; declare the three exchange roots; pass them from `control.loom`; carry shards into `@llm_storage`; add `deploy/gfx1100`. Both cards run the whole model, no reduce. | one shard: golden bit-identical; two shards: both cards' text equals golden; per-card resident ≈ step 1 |
| 3 | **Exchange proven on a throwaway branch.** Write `peer_sync.loom` (f32 payload, 2048 lanes, digest over this program's records); at all 80 sites each card publishes `0.5 · y` and sums. `0.5·y + 0.5·y = y` exactly, so the output must not move. | golden bit-identical at two shards, serial and 4 concurrent; no digest fault; negative control (drop the peer term) changes the output |
| 4 | **Attention split** (10 layers): heads and KV head per card, `attn_output` columns, reduce at the 10 attention mixer sites only, residency sliced (rows by `@input`, columns by `weight_slice`), K/V planes 512 B. Existing K=2048 Q4_K kernels serve the half contraction. | golden-identical tokens; spec on = off; geometry reports 512 B a plane position; `harness/kvtest.py` at 32k passes; resident −0.072 GiB |
| 5 | **MoE split** (40 layers): expert and shared channels, K=256 down kernels, reduce after every combine (40 sites), residency sliced incl. the 2-byte Q6_K slice. | as step 4; resident −9.118 GiB |
| 6 | **GDN split** (30 layers): head blocks, local-constant kernels, reduce at the 30 GDN mixer sites, residency sliced, recurrent slot 33,227,008 B. | as step 4; spec on = off (exercises capture/restore); a pinned-prefix fork reproduces its parent; resident −0.310 GiB |
| 7 | **Head split** with `sampling_decomposable: 1`: vocab rows by `@input`, candidate exchange in advance and verify. | greedy golden-identical; at temperature 0.7, fixed seed, top_k 0/1/20/64 and top_p 1/0.9, output **bit-identical to step 6** (same hidden state, exact merge); resident −0.194 GiB |
| 8 | **bf16 payload**, symmetric form. Kept only if it is faster; otherwise dropped — no option gate. | golden-identical tokens; two-card decode and prefill absolutes before and after |
| 9 | **Performance**: decode at 1/4/8 streams and prefill pps. | reported as two-card absolutes beside step 1's numbers |
| 10 | **Vision**: confirm each shard's packet carries the projected rows, then an image request. | two-shard answer identical to step 1 single card |
| 11 | Optional, only on a measured need: PLE split (memory), MTP split (draft time). | as step 4 |

Steps 4-6 edit both `@llm_advance` and `@llm_verify`; each has its own 80 sites.

### Performance phase, after steps 4-7 are correct

The target is two-card absolutes close to a roofline computed the way the package
card computes it (loom-roofline): decode = read bandwidth / bytes read per token
(weights, the active 8 of 256 experts, K/V), prefill = peak FLOP/s / FLOPs per
token, with per-card bytes after the split and the W7900's measured 734.6 GB/s
read bandwidth.

Derived from the `@llm_advance` views of the r9700 programs, short context, no
K/V and no PLE rows: one card reads 2,223.5 MB a token (ceiling 330 tok/s per
single pass); each of two cards reads 1,262.0 MB (ceiling 582 tok/s). The head is
417 MB of the single-card figure, so the head split matters. MTP multiplies a
pass by 1 + acceptance × depth; acceptance is measured, never assumed. Each run
reports decode at 1, 4 and 8 streams and prefill pps as a percentage of its
roofline, beside the single-card 220.1 tok/s and 6,369 pps.

Levers: push rather than pull (already the
protocol here), fewest gate round trips per reduce, the reduce push fused into
the producing kernel (`g_moe_combine*`, the `ssm_out`/`attn_output` GEMV), the
head split with a top-k exchange, and bf16 payload. Every numeric choice is a
knob that is the same on gfx11 and gfx12 with no gating; cold-ring
microbenchmarks use a working set larger than the 96 MiB cache; a sanitiser pass
precedes timing; answers stay identical to the reference at every step.

### Dispatches and barriers in a decode step

Measured on s23 (step24, dispatch events): the decode advance runs 1,261
dispatches and 1,260 barriers a card a step on two cards, 1,087 on one card;
every dispatch is its own wave, and each barrier gap is 0.84-0.88 µs, 1.09 ms a
step on two cards (0.94 ms on one). Host turnaround between epochs is 60 µs (c1)
and 119-145 µs (c8), shard skew 47-50 µs and 96-118 µs: the step is GPU-bound.

The waves come from the source, not the driver: a command program's lexical
launches are serial, one wave each, and only siblings of `command.concurrent`
share a wave (hrx `loom/src/loom/target/arch/cmd/README.md`, Scheduling). The
program uses no `command.concurrent`. On gfx1100 a wave barrier is a
`CS_PARTIAL_FLUSH` and an `ACQUIRE_MEM` with the shader-cache mask `0x103e0`, no
L2 action (hrx `queue/pm4/barrier.c`, `barrier_test.cc` gfx11 rows).

Decode launches per layer, t ≤ 4 (`program/r9700/llm.loom:87304-87691`, layer 2):

| part | launches | dependencies |
|---|---|---|
| hyper-connection pre (twice a layer) | `g_hc_pp_post_q8_x16`, `g_mv_q4_0_k8192_*`, `g_hc_up_mix_q8` | serial |
| GDN mixer (30 layers) | qkvz GEMV, `g_split_qkv_gate`, alpha GEMV, beta GEMV, `g_gdn_conv`, `_conv_commit`, `_qk_norm`, `_recurrence`, `_norm_gate`, `g_quant_q8`, `ssm_out` GEMV | alpha and beta read `h` only; `_conv_commit` and `_qk_norm` both follow `_conv` only |
| attention mixer (10 layers) | q GEMV, `g_split_qgate_tp`, k GEMV, v GEMV, `g_qk_rope_store_tp`, split attention, `g_attention_combine`, `llm_attn_compact`, `g_quant_q8`, `attn_output` GEMV | q, k and v GEMVs read `h16q` only |
| FFN | shared swiglu GEMV, `g_row_scale_f16`, shared down, `g_moe_shared_gate_f32`, `g_moe_route_logits`, `_route_select`, `g_moe_gu_*`, `g_quant_q8`, `g_moe_dn_*`, `g_moe_combine` | the shared chain, the shared gate and the routing chain are independent until `g_moe_combine` |
| reduce (twice a layer, two cards) | `llm_peer_reduce`: send, receive | follows its producer |

That is 31 launches a GDN layer and 30 an attention layer on two cards, 27 and 26
on one: 1,230 and 1,070, plus 31 and 17 outside the layers, which accounts for
the measured 1,261 and 1,087.

Plan, cheapest first. Counts are derived from the inventory above, a card a step,
two cards / one card; every phase is verified and measured before the next.

| phase | change | dispatches | barriers |
|---|---|---|---|
| now | | 1,261 / 1,087 | 1,260 / 1,086 |
| 1 | `command.concurrent` around independent launches, no kernel change: {qkvz, alpha, beta}, {`_conv_commit`, `_qk_norm`}, {q, k, v}, and the FFN as {shared swiglu, shared gate, route logits}, {row scale, route select}, {shared down, gate-up}, then quant, down, combine. −7 waves a GDN layer, −6 an attention layer | 1,261 / 1,087 | 990 / 816 |
| 2 | folds into an existing kernel: alpha+beta one launch, `_conv_commit` into `_conv`, `g_quant_q8` into `_norm_gate`, `g_split_qkv_gate` into the qkvz GEMV epilogue, `g_split_qgate_tp` into the q GEMV, k+v one launch, quant into `llm_attn_compact`, row scale into the shared down, the shared gate into route logits, the expert quant into `g_moe_dn_*`'s prologue. −7 a GDN layer, −6 an attention layer | 991 / 817 | about 870 / 700 |
| 3 | route logits + select in one launch (the uniform-branch form; s18's fold failed every request), `g_hc_pp_post_q8_x16` recomputed in the k8192 GEMV's prologue as `g_hc_up_mix_q8` recomputes the activation. −3 a layer | 871 / 697 | about 750 / 580 |
| 4 | reduce folded into its neighbours: send into the producer's epilogue (`ssm_out`/`attn_output` GEMV, `g_moe_combine`), receive into the hyper-connection prologue. −4 a layer, two cards only | 711 / 697 | about 590 / 580 |

Phase 1 needs one probe first: one layer's {qkvz, alpha, beta} under
`command.concurrent`, checking in the dispatch events that the three command
indices are consecutive (no barrier between them) and that prefill, whose
branches have different dependencies, still matches the reference. Phase 4 is
the only two-card-specific phase and changes the in-band word layout, so it
comes last.

---

### What an exchange costs

Measured card 0 ↔ 3 (step48 microbenchmark, step49 in-program counters):

- the signalling floor is 1.9-2.3 µs one way (flag in host memory 1.88 µs, flag in the receiver's VRAM with an acquire poll 2.33 µs); a plain poll never sees the update, an acquire or read-modify-write poll does, at 300-400 ns a poll;
- 32 KB one way is 5.0-5.8 µs (16 × 2 KB chunks 5.01 µs, 8 × 4 KB 5.81 µs), of which the sender's release drain is about 1.0-1.4 µs and the receiver's uncached read of 4 KB after the flag 1.1-1.8 µs;
- a launch and barrier cost about 0.6-0.86 µs on each side;
- the program's c8 exchange (send 2.5 µs + receive 5.5-6.0 µs) sits at that floor plus its launches;
- the cards are not paced alike: at c8 card 1's receive waits 5.42 µs from start to flag against card 0's 3.38 µs, with waits over 2 µs in 239 against 187 of 300 sampled exchanges, so card 0 runs about 2 µs behind an exchange. Card 0 (e3:00.0) runs 13-16 °C hotter and about 5% lower in sclk at the 240 W cap.

The s49 counter build's send-duration, send-start-to-receive-end and over-20 µs words came out corrupt (an overflow or a wrong readout word); any reuse needs that fixed first.

### Occupancy of the split decode kernels at c8

Checked against step38's per-kernel times (derived, a card a step): the split path is not starved of workgroups.

- `g_gdn_recurrence` already runs 16 heads × 8 column tiles × 8 spans = 1,024 one-wave workgroups at c8. Each launch reads and writes 16.8 MB of f32 state (22.8 µs at 734.6 GB/s against 29.82 µs measured, about 77% of bandwidth), and it halves cleanly with the head split (54.92 µs on one card).
- `g_attention_split_sk_tp` runs tokens × 1 KV head × 64 splits = 512 workgroups of 256 lanes; one card, with twice the work, is only 12% slower, so a fixed per-split cost dominates at short context, not occupancy. Fewer splits might save about 0.5% but change the softmax combine order; not taken.
- `g_gdn_conv` (3.13 µs), `g_gdn_qk_norm` (1.76 µs) and `g_gdn_norm_gate` (1.6 µs) sit at or near the launch floor; the K/V projections (64 workgroups) could gain about 2 µs each from split-K.

All of it together is about 70-140 µs a step, 0.7-1.5% at c8; not built.

### Scaling with streams (measured, step58)

Current main (s53) against the one-card base (one27), drafting off, ctx 8k, median of rounds 1-2, tok/s:

| streams | one card | two cards | ratio |
|---|---|---|---|
| 8 | 616.9 | 820.2 | 1.33 |
| 16 | 687.1 | 955.4 | 1.39 |
| 32 | 757.2 | 1,065.1 | 1.41 |

The ratio rises with streams, as the fit predicts (the fixed per-step cost does not grow with rows; the expert bytes do), but stays well below 1.8.

Derived from the same runs: two independent one-card replicas would serve 2 × 616.9 = 1,233.8 tok/s at 16 streams in total (8 each) and 2 × 687.1 = 1,374.2 tok/s at 32 (16 each), against 955.4 and 1,065.1 tok/s for the two-card split at the same totals, about 29% more in both cases. What the split keeps over replicas is single-stream speed (c1 about 190-200 against 150-157 tok/s on one card, steps 27-42) and about 9.7 GiB less weight per card for K/V and state (section 4).

## Refuted

Measured on W7900 cards 0 and 3, chat-r9700, rows 8, context 16k, decode tok/s
at 1/2/4/8 streams.

| hypothesis | result |
|---|---|
| Routing the rdna3 GDN recurrence through the 8-way tiled per-token `g_gdn_recurrence` beats `g_gdn_chunk11` at 16 heads | slower: 212.1 ms over 144 launches against 111.5 ms over 140; prefill 7,269.9 against 7,945.6 pps |
| The batched-decode cost of drafting is the verify spans | mostly not: drafting only while one row decodes (loom-serve `draft_rows`, branch `tp/adaptive-draft`) gave 256.1 / 242.0 / 394.3 / 542.8 against 253.6 / 241.1 / 389.6 / 534.9 drafting always; draft_depth 0 gives 244.1 / 402.5 / 561.7 at 2/4/8 |
| The rest of that cost is the drafter's warm stage | no: skipping warm on steps that do not draft gave 246.0 / 231.7 / 380.7 / 537.4, flat to lower |
| The streamed PLE path causes the c8 idle gap (step19, drafting off, rounds 1-3, c1 / c8) | no: removing it gave one card 142.3-143.9 / 446.2-470.8 against 139.1-139.8 / 475.5-477.8, two cards 156.9-157.0 / 594.0-651.9 against 155.9-160.8 / 654.0-661.2 |
| Naming transfer scopes only on waves holding a fill or copy shortens each wave barrier (hrx patch, step24) | no change on gfx1100: the transfer edge promotes the cache action only where the command processor bypasses L2 (gfx12), and the DMA join is already dropped without a pending CP DMA, so the packets are the same; walls s23 186.7 / 735.8 against 185.6 / 736.6, one card 145.5 / 559.3 against 146.5 / 563.1 (c1 / c8) |
| Host turnaround between epochs is the two-card idle gap (step24) | no: ready → next submit is 60 µs at c1 and 119-145 µs at c8, shard skew 47-50 µs and 96-118 µs, against submit → ready of 5,231 and 10,142 µs |
| The fused hyper-connection chain costs time at c1 on two cards (step21: 161.2 against 164.1) | not in the kernels: device time 9.784 against 10.275 ms a token over both cards, launches 2,459 against 2,713 (step24) |
| Quantizing the expert activation inside the expert down kernel saves its `g_quant_q8` launch (s28, step28) | slower: every workgroup re-quantizes its expert's whole activation for its four rows; two cards 187.1 / 648.5 against 202.5 / 798.7, one card 149.7 / 511.0 against 154.3 / 604.5 (c1 / c8), device step at c8 11,706 against 9,523 µs |
| A drafting-configured step that proposes nothing costs 7% at c8 on two cards (step26) | about 1.8%: device step 9,608 against 9,436 µs on two cards, 12,843 against 12,821 µs on one (step28); the extra work is the `@llm_mtp_warm` stage |
| Phase-2 folds that remove a wave shorten the decode step (s28a: `g_gdn_norm_gate_q8`; s29: also the qkvz and q/gate splits written by their GEMVs' stores and `llm_attn_compact_q8`; step29, bit-exact) | neutral: barriers 990 → 910 a step on two cards, 816 → 776 on one, but device step c1 / c8 s27 4,996 / 9,425, s28a 5,000 / 9,295, s29 4,935 / 9,488 µs, one27 6,160 / 12,655, one29 6,095 / 12,454 µs, within about 1.5%; not kept. Two-card c1 walls of the same trees swing about 10% between server starts while the device step stays flat |
| Host CPU placement causes the two-card c1 swing between server starts (step30, s27, drafting off, medians of rounds 1-3 per start) | no: unpinned 189.4 / 202.5 / 203.6, pinned to one CCD (`taskset 0-7,32-39`) 193.0 / 204.7 / 192.4; both bimodal at about 190 or 204, steady within a start; c8 786.6 against 794.9; host load average 0.66 → 6.61 from other users during the run |
| Shift work from the hotter, slower card 0 (about 5% lower sclk at the 240 W cap) to card 3 with an uneven split | not buildable where it matters: each card's expert share is 256 channels, and the down projection's K-cut must fall on 256-element Q4_K/Q6_K super-blocks, so 256/256 is the only split short of 0/512 (the shared expert likewise); a card owns one KV head with its 8 query heads, so moving query heads splits a KV group and duplicates K/V; GDN heads go in blocks of 8. Only the head's vocabulary rows cut freely, one exchange a step. step48 put most of the c8 exchange in P2P latency and launches rather than skew. Dropped |
| Raise the in-band flag in host memory instead of the peer's VRAM (2.33 → 1.88 µs measured floor, about 0.45 µs an exchange, about 36 µs a step, ≈0.4% at c8) | skipped: it needs a new ring-shared host region in loom-serve (a host-storage root cannot adopt storage another model owns, hrx `loom/src/loom/runtime/program/storage.c:94-100`), and with the payload in peer VRAM and the flag in host memory their order would rest only on the sender's release drain, since PCIe does not order writes to different destinations |
| Fold the receive into the decode hyper-connection pre/post's prologue (s54: g_hc_pp_post_q8_x16_rx polls the row's chunk flags and adds the peer's halves; the send clears its own flags of the other half) | slower, bit-exact: the folded kernel costs 6.26 µs at c1 and 10.38 µs at c8 against pre/post plus receive at 6.16 and 9.44 µs; device time a token 8.666 → 9.011 ms at c1 and 2.116 → 2.220 ms at c8. The wait is not removed, and all four of a token's workgroups poll and read the peer's data |
| Carry the stage tag in every 128-byte line (120 B of bf16 + 8 B tag, 35 lines a row, one store per line, no release or flag; s55) to save the sender's drain | correct and bit-exact, not faster: c8 combine-and-push 3.00 → 3.65 µs, send 2.45 → 2.70 µs, receive 5.71 → 5.56 µs, exchange family 0.157 → 0.158 ms a token; c1 combine-and-push 1.97 → 2.58 µs, receive 2.37 → 2.77 µs; c8 walls within noise (834 / 807 / 822 against 823 / 830 / 832 tok/s). The 288-lane row packing and 35 tag polls cost more than the drain they save |
| A persistent fused layer, kernels joined by a grid barrier instead of a wave boundary, removes the per-launch cost (step57a, step57: s57 fuses layer 4's GDN tail) | slower, bit-exact: a grid barrier costs as much as a wave boundary (counter 0.58 / 0.85 / 1.82 µs and flag 0.79 / 1.03-1.09 / 1.99-2.00 µs at 48 / 96 / 192 workgroups, against 0.83-0.85 µs for an empty kernel), and 96 co-resident workgroups lose occupancy on the recurrence (1,024 workgroups) and on `ssm_out`. `llm_fused_gdn_tail` costs 35.70 µs at c1 and 83.74 µs at c8 against about 23.5 and 61.6 µs for the 10 kernels it replaces; device time a token over both cards 9.074 → 9.184 ms at c1 and 2.149 → 2.187 ms at c8 |
| The bimodality is the physical placement of weights or workspace in the elastic store (step32, step33) | no: a fixed store pool is rejected by design (`pool 'store.0' is a fixed state region`); dispatch events of six starts put the slow mode in `llm_peer_stage`, 42.2 → 185.0 µs a step on card 0 (fastest against slowest start), +142.8 of the +158 µs busy; every other kernel moves 2-10% with launches per execution also ~5% higher. The slow mode is a cross-shard skew at the stage handshake, fixed for the life of a server: one card arrives about 140 µs after the other every step |

## Blocked

| idea | state |
|---|---|
| Hold the PLE table whole in host storage, loaded once by one `read_indirect` of 210 × 64 MiB records, and copy cache-miss rows from it inside `g_ple_req`, so no step waits on a host file read before its first exchange (s34; worth at most the slow mode, about 4% at c1 on two cards) | untested: the model never registered. The first request never completes (step34probe: no file read, no pinned memory, idle cards, every thread parked, server log only "ready"); a registration failure answers every request 503, which the harness retried, so the probe saw only silence. Its files define and call nothing across modules (`harness/symcheck.py` is clean), so the registration error itself is still to be read from `/v1/status`. Each shard would hold its own copy because a host-storage root cannot adopt storage another model owns (hrx `loom/src/loom/runtime/program/storage.c:94-100`) |
| Submit the next decode epoch without waiting for the previous epoch's output task (hrx option A), to remove the host hand-offs behind the c1 start-to-start skew | blocked by design: the output task runs the chat policy's `output_next` on the same program invocation the epoch submit uses (hrx `loom/src/loom/serve/service/text/chat.c:596`, `control.c:193-196`, `model.c:1249-1258`), which only `loom_serve_text_has_work` keeps apart, and it is the output task that sets a row FINISHING and advances `output_count`, so planning ahead of it would decode an extra token into recurrent state that cannot be rolled back. Running decode output inline on the owner (A2) would keep the order; parked because the priority is 8 streams |
| Push the FFN reduce from inside the MoE combine (`g_moe_combine_send` under a new `@llm_moe_combine_reduce`; s39, derived +1.8% at c8) | was a link error, now fixed and untested: the model never registered (`/v1/status` registration failed, SYMBOL/002) because each Loom file is its own module and `llm.loom` called `@llm_moe_combine_reduce` without a `command.decl`, while `peer_sync.loom` launched `@g_moe_combine` from `llm.loom`. Every request was answered 503 and the harness retried until timeout. The fixed build declares the command and keeps its fallback inside `peer_sync.loom` |
