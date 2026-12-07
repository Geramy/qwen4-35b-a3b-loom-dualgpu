# Qwen4-35B-A3B, tensor-parallel across two AMD GPUs

The Qwen4-35B-A3B Loom program split across two AMD GPUs and served by
`loom-serve` from hrx-system.

## Performance

Decode in tokens/s summed over all streams, prefill in prompt tokens/s.

| GPU | cards | 1 stream | 4 streams | 8 streams | prefill |
|---|---|---|---|---|---|
| Radeon Pro W7900 (gfx1100) | 1 | 252.0 | 394.6 | 544.5 | 6,212 |
| Radeon Pro W7900 (gfx1100) | 2 | 321.9 | 504.9 | 752.9 | 8,163 |

Q4_K_M with MTP drafting, 8 rows, 16k context, `loom-serve` built by
`scripts/build_hrx.sh`, measured 2026-12-07 with `harness/bench.py`.

## Building loom-serve and loom-router

`scripts/build_hrx.sh` clones hrx-system, merges the pull-request branches this
program needs and builds both tools. It needs git, `bazelisk` and `lld`.

    scripts/build_hrx.sh ~/hrx-system
    ls ~/hrx-system/out          # loom-serve  loom-router

| branch on [Geramy/hrx-system](https://github.com/Geramy/hrx-system) | adds |
|---|---|
| `loom-serve-kv-pools-parking` | the two-card ring (`loom.shards`, `loom.shard`), separate model and K/V pools, K/V parking to RAM and disk |
| `loom-serve-cancel-on-close` | stops generation when the client disconnects |
| `loom-router-cancel` | `loom-router`, forwarding client disconnects to the replica |

Set `HRX_REPO` to build from another clone, or `BAZEL` to point at bazelisk.

## Layout

    program/   the program (source of record)
    package/   weights.loom, model.json, llm_config.json and the rest of the package
    harness/   correctness and K/V tests, benchmarks, scope checker
    scripts/   build_hrx.sh
    deploy/    device and deployment descriptors
    docs/      plan and measurements

The weights are the GGUF checkpoint named in `package/model.json.lock`; they are
not stored in git. `git diff upstream main -- program` shows the split against
the single-card program.
