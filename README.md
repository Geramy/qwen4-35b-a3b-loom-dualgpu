# Qwen4-35B-A3B, tensor-parallel across two AMD GPUs

The Qwen4-35B-A3B Loom program split across two AMD GPUs and served by
`loom-serve` from hrx-system, following
[inkling-2-mini-dualgpu](https://github.com/Geramy/inkling-2-mini-dualgpu).

## Performance

| GPU | cards | 1 stream | 4 streams | 8 streams | prefill |
|---|---|---|---|---|---|
| Radeon Pro W7900 (gfx1100) | 1 | — | — | — | — |
| Radeon Pro W7900 (gfx1100) | 2 | — | — | — | — |

Not measured yet.

## Source

The single-card program and package are
[loom-fun/Qwen-Qwen4-35B-A3B-loom](https://huggingface.co/loom-fun/Qwen-Qwen4-35B-A3B-loom)
at revision `e34c293c`, imported unchanged on the `upstream` branch.
`git diff upstream main -- program` shows the split.

## Layout

    program/   the program (source of record)
    package/   weights.loom, model.json, llm_config.json and the rest of the package
    harness/   correctness and K/V tests, benchmarks, scope checker
    deploy/    device and deployment descriptors
    docs/      notes and measurements

## Getting loom-serve and loom-router

See the Inkling repository's README: build from the `loom-serve-kv-pools-parking`
and `loom-router` branches of [Geramy/hrx-system](https://github.com/Geramy/hrx-system).
