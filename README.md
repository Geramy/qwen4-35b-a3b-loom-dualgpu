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

Q4_K_M, 32 rows, 8k context, `loom-serve` built by `scripts/build_hrx.sh`,
measured 2026-12-08 with `harness/bench.py`.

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

## Running the service

    deploy/gfx1100/install.sh WEIGHTS_DIR ~/hrx-system/out
    systemctl --user start qwen4-serve qwen4-router

`WEIGHTS_DIR` holds the GGUF files and `tokenizer.json` named in
`package/model.json.lock`. The service runs one tensor-parallel replica on GPUs
0 and 3 (32 rows, 32,768-token context, MTP drafting, K/V parked to RAM and
disk) behind `loom-router` on port 8000, as model `qwen4-35b-a3b`. The API is
OpenAI-compatible:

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
