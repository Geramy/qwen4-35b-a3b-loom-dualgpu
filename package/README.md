---
base_model: ggml-org/Qwen4-35B-A3B-GGUF
license: mit
tags:
- loom
- loom-serve
- gguf
- strix-halo
- radeon-r9700
- speculative-decoding
- mtp
- vision
- image-text-to-text
---

# Qwen4-35B-A3B (Q4_K_M) for AMD Loom

A [Loom](https://github.com/ROCm/hrx-system) package (`.loom` programs and a `model.json` card) for the unmodified GGUF checkpoint [ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) (`Qwen4-35B-A3B-Q4_K_M.gguf`), for the AMD Ryzen AI Max+ 395 "Strix Halo" and AMD Radeon AI PRO R9700 GPUs, generated with the [loom-skills](https://github.com/loom-fun/loom-skills) workflow. Learn more on the [Loom ecosystem website](https://loom-fun.github.io/loom-dev/).

## Quick start

With [Lemonade](https://lemonade-server.ai/docs/guide/install/):

```bash
lemonade pull loom-fun/Qwen-Qwen4-35B-A3B-loom
```

To run with `loom-serve` directly, open your GPU and copy its commands:

<details>
<summary>AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151)</summary>

```bash
pipx install "hrx-loom[hf]==0.3.0"
loom-fetch huggingface:loom-fun/Qwen-Qwen4-35B-A3B-loom:chat --output=Qwen4-35B-A3B
loom-serve --model=Qwen4-35B-A3B '--device=amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed
```

- `completion_spin_ns=4294967295` enables active waiting for GPU completions (uses CPU while GPU work is in flight); the card's performance measurements use this setting.
- `--pool_backing=fixed` commits the preset's memory pool up front instead of growing elastic backing.

</details>

<details>
<summary>AMD Radeon AI PRO R9700 (gfx1201, 32 GB)</summary>

```bash
pipx install "hrx-loom[hf]==0.3.0"
loom-fetch huggingface:loom-fun/Qwen-Qwen4-35B-A3B-loom:chat-r9700 --output=Qwen4-35B-A3B
loom-serve --model=Qwen4-35B-A3B '--device=amdgpu://?completion_spin_ns=4294967295' --memory_bytes=33800000000
```

- `completion_spin_ns=4294967295` enables active waiting for GPU completions (uses CPU while GPU work is in flight); the card's performance measurements use this setting.
- `--memory_bytes` sets the serving memory budget for this GPU.

On this GPU, `--memory_bytes=33800000000` bounds the memory pool: this package serves up to 32,768 tokens per request (its native context is 1,048,576).

</details>

## Send a request

In another terminal (optional thinking is turned off):

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "Qwen/Qwen4-35B-A3B", "messages": [{"role": "user", "content": "Hello"}], "chat_template_kwargs": {"enable_thinking": false}}'
```

## Performance vs llama.cpp

### Strix Halo (gfx1151)

| metric | Loom | margin vs best llama.cpp | Loom % of roofline |
|---|---|---|---|
| decode tok/s, short prompt | 70.2 | +42 % | 84 % |
| decode tok/s, 2k context | 68.2 | +39 % | 83 % |
| decode tok/s, 32k context | 59.9 | +35 % | 73 % |
| prefill tok/s, 1k document | 2047.0 | +131 % | 27 % |
| prefill tok/s, 2k document | 2216.2 | +128 % | 29 % |
| prefill tok/s, 8k document | 2564.2 | +153 % | 35 % |
| prefill tok/s, 16k document | 2349.3 | +146 % | 32 % |
| prefill tok/s, 32k document | 2046.1 | +141 % | 28 % |
| 4 streams, aggregate decode tok/s | 147.3 | +33 % | 45 % |
| speculative decoding, drafted tokens accepted | — | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1397`, llama.cpp Vulkan `llamacpp-vulkan/b12973`; the same GGUF, the same DevLab runner type, different jobs, the same prompts; Loom served with the active wait. Values are the median of 3 sessions (4 streams: median of 3); Loom is timed by the client, llama.cpp by its server.
- llama.cpp measured on 2026-12-04 ([DevLab Dispatch run 47272617823](https://github.com/loom-fun/loom-skills/actions/runs/47272617823)), Loom on 2026-12-04 ([DevLab Dispatch run 47332789738](https://github.com/loom-fun/loom-skills/actions/runs/47332789738/job/145040503274)): same runner type, different jobs (llama.cpp was not re-measured for this package).
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots, and on the 1-stream rows the drafting flags that match Loom's drafting). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): MTP on both engines; draft depth: Loom 3, llama.cpp --spec-draft-n-max llama.cpp default (each engine its own). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `-ngl 99 -cram 0 --spec-type draft-mtp --spec-draft-model hf:ggml-org/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_K_M.gguf -ngl 99 -c 65536 -np 1`.
- llama.cpp Vulkan server arguments: `-ngl 99 -cram 0 --spec-type draft-mtp --spec-draft-model hf:ggml-org/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_K_M.gguf -ngl 99 -c 36864 -np 1`.
- Not supported / not measured: llama.cpp Vulkan: context: -c 36864 on the 1-stream rows (ROCm: -c 65536): the Vulkan per-slot size devlab_perf.sh uses; llama.cpp Vulkan: 4 streams: per-slot KV caches (-c 147456 -np 4, 4 x 36864) instead of ROCm's one unified pool (-c 65536 -kvu -np 4).
- Measured on AMD DevLab Dispatch Strix Halo runners (`devlab-perf` jobs); runners differ between sessions.
- Margin vs best llama.cpp: (Loom / max(ROCm, Vulkan) - 1) × 100 %, using the available measured tokens/s for each row on this GPU. With only one valid backend, that backend is used.
- Raw throughput, roofline ceilings and measurement sources are in [info.json](info.json).
- Measured 2026-12-04; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S04-D01), Linux; hrx-loom `0.3.0` (hrx-system `e2c41a7`, recovered); source: [DevLab Dispatch run 47332789738](https://github.com/loom-fun/loom-skills/actions/runs/47332789738/job/145040503274).
- llama.cpp Vulkan: measured 2026-12-04; source: [DevLab Dispatch run 47272617823](https://github.com/loom-fun/loom-skills/actions/runs/47272617823). Archive sha256 `aadbc4f`.
- Drafted tokens accepted: the share of the drafter's proposed tokens the model accepted during the `spec` gate's requests.
- Roofline: the hardware ceiling for this GGUF on AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151) at 228 GB/s and 44 TFLOP/s sustained at 85 W (spec 59), from loom-roofline `roofline.py` (loom-skills `0f96588`); single-pass ceiling (no acceptance measured on this package) for decode, decode at 2k, decode at 32k; 4 streams run without drafting, so its ceiling is single-pass; the 4-stream ceiling of this mixture-of-experts model assumes the four streams route to the same experts (the bound a run may not exceed).
- — not measured; n/a not applicable.

### Radeon AI PRO R9700 (gfx1201, 32 GB)

| metric | Loom | margin vs best llama.cpp | Loom % of roofline |
|---|---|---|---|
| decode tok/s, short prompt | 143.7 | +40 % | 64 % |
| decode tok/s, 2k context | 134.9 | +28 % | 61 % |
| decode tok/s, 32k context | n/a | n/a | n/a |
| prefill tok/s, 1k document | 5916.6 | +145 % | 16 % |
| prefill tok/s, 2k document | 6493.5 | +132 % | 18 % |
| prefill tok/s, 8k document | 7029.1 | +129 % | 20 % |
| prefill tok/s, 16k document | 6104.8 | +106 % | 17 % |
| prefill tok/s, 32k document | n/a | n/a | n/a |
| 4 streams, aggregate decode tok/s | 316.0 | +29 % | 36 % |
| speculative decoding, drafted tokens accepted | — | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1397`, llama.cpp Vulkan `llamacpp-vulkan/b12973`; the same GGUF, the same DevLab runner type, different jobs, the same prompts; Loom served with the active wait. Values are the median of 3 sessions (a session's value is the median of its samples: 3 samples for decode_2k, prefill_8k; one sample for the others) (4 streams: median of 3); Loom is timed by the client, llama.cpp by its server.
- llama.cpp measured on 2026-12-04 ([DevLab Dispatch run 47272617823](https://github.com/loom-fun/loom-skills/actions/runs/47272617823)), Loom on 2026-12-04 ([DevLab Dispatch run 47344838493](https://github.com/loom-fun/loom-skills/actions/runs/47344838493/job/145081793081)): same runner type, different jobs (llama.cpp was not re-measured for this package).
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots, and on the 1-stream rows the drafting flags that match Loom's drafting). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): MTP on both engines; draft depth: Loom 3, llama.cpp --spec-draft-n-max llama.cpp default (each engine its own). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `-ngl 99 -cram 0 --spec-type draft-mtp --spec-draft-model hf:ggml-org/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_K_M.gguf -ngl 99 -c 40960 -np 1`.
- llama.cpp Vulkan server arguments: `-ngl 99 -cram 0 --spec-type draft-mtp --spec-draft-model hf:ggml-org/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_K_M.gguf -ngl 99 -c 36864 -np 1`.
- Not supported / not measured: llama.cpp Vulkan: context: -c 36864 on the 1-stream rows (ROCm: -c 40960): the Vulkan per-slot size devlab_perf.sh uses; llama.cpp Vulkan: 4 streams: per-slot KV caches (-c 147456 -np 4, 4 x 36864) instead of ROCm's one unified pool (-c 40960 -kvu -np 4).
- Measured on AMD DevLab Dispatch R9700 runners (`devlab-perf` jobs); runners differ between sessions.
- Margin vs best llama.cpp: (Loom / max(ROCm, Vulkan) - 1) × 100 %, using the available measured tokens/s for each row on this GPU. With only one valid backend, that backend is used.
- Raw throughput, roofline ceilings and measurement sources are in [info.json](info.json).
- Measured 2026-12-04; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-7-145081793081, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.3.0` (hrx-system commit unknown, recovered); source: [DevLab Dispatch run 47344838493](https://github.com/loom-fun/loom-skills/actions/runs/47344838493/job/145081793081).
- llama.cpp Vulkan: measured 2026-12-04; source: [DevLab Dispatch run 47272617823](https://github.com/loom-fun/loom-skills/actions/runs/47272617823). Archive sha256 `aadbc4f`.
- Drafted tokens accepted: the share of the drafter's proposed tokens the model accepted during the `spec` gate's requests.
- Roofline: the hardware ceiling for this GGUF on AMD Radeon AI PRO R9700S (gfx1201, 32 GB, 2.35 GHz) at 613 GB/s and 214 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `7dde0e9`); single-pass ceiling (no acceptance measured on this package) for decode, decode at 2k; 4 streams run without drafting, so its ceiling is single-pass; the 4-stream ceiling of this mixture-of-experts model assumes the four streams route to the same experts (the bound a run may not exceed).
- — not measured; n/a not applicable (decode_32k, prefill_32k: the document is longer than the 32,768-token context this GPU serves).

## Features

| feature | status | detail |
|---|---|---|
| API | ✅ | OpenAI-style `/v1/chat/completions` |
| tool calling | ✅ | OpenAI-style `tools` and `tool_calls` |
| reasoning / thinking | ✅ | on by default; `chat_template_kwargs: {"enable_thinking": false}` turns it off |
| reasoning effort | ✅ | `reasoning_effort`: low, high, xhigh (default high) |
| speculative decoding | ✅ | MTP, depth 3, on by default |
| image input | ✅ | OpenAI-style `image_url` parts; projector `mmproj-Qwen4-35B-A3B-BF16.gguf` |
| audio input / output | — | not applicable |
| sampling | ✅ | `temperature`, `top_p`, `top_k`, `seed` |
| context size | ✅ | 131,072 tokens per request; Radeon AI PRO R9700 up to 32,768 (its memory) |
| concurrency | ✅ | 4 concurrent requests |
| max output tokens | ✅ | 4,096 (preset `max_tokens`) |

## Correctness

| gate | description | Strix Halo | Radeon AI PRO R9700 |
|---|---|---|---|
| `kernel_tests` | Unit tests of the generated kernels against reference implementations | ❌ no evidence | ❌ no evidence |
| `golden` | llama.cpp reference recorded on the same GGUF: greedy tokens and top-5 log-probs, short prompts and 1k-32k documents | ✅ pass ¹ | ❌ no evidence |
| `compare` | Greedy output vs the llama.cpp reference, token by token; every divergence is a near-tie | ❌ fail ¹ | ❌ no evidence |
| `vision` | Image input vs llama.cpp with the same projector: identical prompt tokens, replies equal up to near-ties | ❌ fail ¹ | ❌ no evidence |
| `consistency` | Concurrent requests give the same output as the same requests run alone | ✅ pass ¹ | ✅ pass ² |
| `spec` | Speculative decoding on gives exactly the output of speculative decoding off | ✅ pass ¹ | ✅ pass ² |
| `agent` | Multi-turn tool-calling loop: exact prompt rendering, history reuse, valid tool calls, output vs llama.cpp | ❌ fail ¹ | ❌ no evidence |
| `agent_think_off` | The tool-calling loop with thinking off | ❌ fail ¹ | ❌ no evidence |
| `sampling` | temperature, top_k and seed behave as specified (and min_p and the presence / frequency / repeat penalties, in packages that have them); first-token distribution matches llama.cpp | ✅ pass ¹ | ❌ no evidence |
| `logits` | Host logits readback (llm.logits on): at T=0 every returned row's argmax is the device's token, the top-k matches llama.cpp, greedy text is unchanged | ❌ no evidence | ❌ no evidence |
| `decision` | Decision answers (choice, score, noul probabilities) vs llama.cpp on the same prompts | — not applicable | — not applicable |

- ¹ [DevLab Dispatch run 47332789738](https://github.com/loom-fun/loom-skills/actions/runs/47332789738/job/145040503274), LEVEL=full, 2026-12-04; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S04-D01), Linux; hrx-loom `0.3.0` (hrx-system `e2c41a7`, recovered).
- ² [DevLab Dispatch run 47344838493](https://github.com/loom-fun/loom-skills/actions/runs/47344838493/job/145081793081), LEVEL=full, 2026-12-04; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-7-145081793081, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.3.0` (hrx-system commit unknown, recovered).
- Gates are the loom-benchmark correctness gates (`gates.sh`); a gate without a recorded run shows no evidence.

## Files

- `model.json` / `model.json.lock`: the card and the pinned source files (sha256 checked by `loom-fetch`).
- `program/*.loom`, `weights.loom`: the generated Loom programs.
- `tokenizer.json`: the tokenizer.
- `llm_config.json`: the configuration the programs were generated from.
- `info.json`: the measurements, gate evidence and versions this card shows; everything else comes from the files above.
- `REPORT.md`: how the values above were measured: setup, commands and the value of every run.

Versions: card schema `loom-card/3`; loom-skills unknown; hrx-loom unknown; card generator unknown.

Source files, fetched by `loom-fetch` from their own repositories:

- checkpoint: [ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) @ `1397301`, `Qwen4-35B-A3B-Q4_K_M.gguf`
- projector: [ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) @ `1397301`, `mmproj-Qwen4-35B-A3B-BF16.gguf`
