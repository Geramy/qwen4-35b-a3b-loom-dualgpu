# Start here

This repository splits the Qwen4-35B-A3B Loom program across two AMD GPUs
(tensor parallel), served by `loom-serve` from hrx-system. It follows the
approach of [inkling-2-mini-dualgpu](https://github.com/Geramy/inkling-2-mini-dualgpu):
read that repository's `program/kernel/peer_sync.loom`, `program/kernel/weight_slice.loom`
and its `docs/` before changing anything here.

```
program/   the program — THE SOURCE OF RECORD (llm.loom is the forward pass)
package/   the rest of the served package (weights.loom, model.json, llm_config.json, ...)
harness/   correctness and K/V tests, benchmarks, the static scope checker
deploy/    device and deployment descriptors
docs/      notes and measurements
```

The unmodified single-card package is on the `upstream` branch:
`git diff upstream main -- program`.

The package comes from
[loom-fun/Qwen-Qwen4-35B-A3B-loom](https://huggingface.co/loom-fun/Qwen-Qwen4-35B-A3B-loom)
at revision `e34c293c342087b38a2d00282e0b578acd8e9413`. Its weights are the GGUF
checkpoint named in `package/model.json.lock` (36 GB Q4_K_M, an MTP draft and a
vision projector); they are not stored in git.

## Serving stack

Build `loom-serve` and `loom-router` from the hrx-system pull request branches
listed in the Inkling repository's README (top of stack:
`loom-serve-kv-pools-parking` on `Geramy/hrx-system`). Those carry the ring
(`loom.shards`, `loom.shard`, `loom.sampling_decomposable`), separate model and
K/V pools, K/V parking to RAM and disk, and the router.

## Rules that are not negotiable

**Nothing** written into this repository — code, comments, commit messages, PR
descriptions — may reference AI assistance, or name any AI vendor, model or
tool. No co-author trailers or generated-with notices. A commit message is a
subject line and a body describing the change.

**Edit `program/` directly. Never write a patch script.**

**Verification order**, every time:

1. edit `program/…`
2. `python3 -I harness/scopecheck.py <file>` — must pass
3. install the package on the host
4. **one two-shard request** — the program parses lazily at first request, so a
   successful registration proves nothing
5. correctness on prompts of distinct lengths, repeated and concurrent, with
   answers identical to the single-card program
6. performance, as two-card absolutes

**One trial per card pair.** Two servers on one pair produce garbage that looks
exactly like a model bug.

**Never reload `amdgpu` or reset a GPU.**

**No option gates on the serving path.** A proven path becomes the default.

**Near-zero comments.** Comment only what the code cannot say for itself.

**State a number only if a run produced it.** Never present an estimate as a
measurement, and record refutations as carefully as confirmations.
