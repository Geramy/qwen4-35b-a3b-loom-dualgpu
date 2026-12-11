# Start here

This repository splits the Qwen4-35B-A3B Loom program across two AMD GPUs
(tensor parallel), served by `loom-serve` from hrx-system. Read
`docs/TP_PLAN.md` before changing anything here.

```
program/   the program — THE SOURCE OF RECORD (llm.loom is the forward pass)
package/   the rest of the served package (weights.loom, model.json, llm_config.json, ...)
harness/   correctness and K/V tests, benchmarks, the static scope checker
deploy/    device and deployment descriptors
docs/      notes and measurements
```

The unmodified single-card package is on the `upstream` branch:
`git diff upstream main -- program`.

The weights are the GGUF files named in `package/model.json.lock` (Unsloth's
36 GB UD-Q4_K_XL in two parts, ggml-org's MTP draft and vision projector); they
are not stored in git.

## Serving stack

`scripts/build_hrx.sh` builds `loom-serve` and `loom-router` from the
hrx-system pull request branches listed in `README.md`. Those carry the ring
(`loom.shards`, `loom.shard`, `loom.sampling_decomposable`), separate model and
K/V pools, K/V parking to RAM and disk, cancel on disconnect, and the router.

## Build, install and run

On a Linux host with two gfx1100 cards, ROCm's amdgpu driver, git, `bazelisk`,
`lld` and `curl`:

```
git clone git@github.com:Geramy/qwen4-35b-a3b-loom-dualgpu.git
cd qwen4-35b-a3b-loom-dualgpu
scripts/build_hrx.sh ~/hrx-system                 # -> ~/hrx-system/out/{loom-serve,loom-router}
deploy/gfx1100/install.sh WEIGHTS_DIR ~/hrx-system/out
systemctl --user enable --now qwen4-serve qwen4-router qwen4-watchdog  # boot start needs loginctl enable-linger
```

- `WEIGHTS_DIR` holds the files named in `package/model.json.lock`:
  `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`,
  `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf`,
  `mtp-Qwen4-35B-A3B-Q4_K_M.gguf`, `mmproj-Qwen4-35B-A3B-BF16.gguf`,
  `tokenizer.json`, and for now `Qwen4-35B-A3B-Q4_K_M.gguf`. Pass `TOKENIZER=path`
  if the tokenizer lives elsewhere.
- `install.sh` writes everything under `~/qwen4/service`: the package
  (`pkg/`, with `parameter` linked to `WEIGHTS_DIR`), the binaries (`bin/`),
  the descriptors, the K/V spill directory, the watchdog and the three user
  units.
- `deploy/gfx1100/devices.json` pins the cards (`amdgpu://0` and `amdgpu://3`)
  and the pools: a 16,576 MiB elastic model pool, a 26,422 MiB fixed K/V pool
  (2,024,496 tokens at 32 rows) and an uncached ring pool per card. The model
  pool registers from 14,848 MiB and fills to its cap under load; the K/V pool
  cannot grow without leaving under about 2.97 GB of VRAM free per card.
  Resize both together, then re-run golden, `harness/bench.py` and
  `harness/kvtest.py` while sampling free VRAM.
- `deploy-s0.json`/`deploy-s1.json` are the two shards: 32 rows, 262,144-token
  context (the program's maximum), MTP drafting. K/V is parked to RAM, then disk,
  only when the K/V pool needs room. The budgets apply per shard: 20% of host
  memory and 25% of disk each, 40% and 50% for the replica.
- `qwen4-watchdog` (`watchdog.sh`) checks the replica every 30 s and restarts it,
  parking still on, if a shard reports a failed registration or phase, a request
  runs 15 minutes, a queue waits 3 minutes with nothing running, or loom-serve
  passes 46% of host RAM. It saves the log, status and metrics first and logs to
  `watchdog.log`.
- `router.json` raises `loom-router`'s inactivity limit to 30 minutes; at the
  600 s default, long prompts queued behind a full pool were cut off.
- loom-serve listens on `127.0.0.1:8001`; `loom-router` serves
  `0.0.0.0:8000` with the model name `qwen4-35b-a3b`.
- The first request after a start compiles the program (about 40 s).
- Logs: `~/qwen4/service/loom-serve.log` and `router.log`. Status:
  `curl http://127.0.0.1:8001/v1/status`.
- Stop the service before running any harness script on the same cards.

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
