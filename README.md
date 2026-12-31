# DeepSeek-V4.1-Flash-1214 on four CMP 170HX GPUs

Run [the FITQ 2.60 bpw checkpoint](https://huggingface.co/Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw) with [TensorFold](https://github.com/ashhart/TensorFold) on a single Linux host. The launcher starts four tensor-parallel ranks and exposes an OpenAI-compatible chat endpoint. It verifies the checkpoint and builds the pinned engine on first use.

[Quick start](#quick-start) · [Configuration](#configuration) · [Results](docs/speed/RESULTS.md) · [Hardware limits](docs/speed/ROOFLINE.md) · [Docker](docker/README.md)

## Serve the optimized build

This fork keeps the [tested 25-client configuration](https://github.com/Morrowmake/DeepSeek-V4.1-Flash-1214-4x170HX-FITQ2-TensorFold/pull/1#issuecomment-8258256051). Compose starts 16 active slots with 7,340,032 shared KV tokens and 2,048-row prefill pieces. The 36 GiB snapshot tmpfs uses host RAM on demand with a budget of 8 GiB per rank.

For 4–16 rows on the direct four-GPU SM80 path, Compose selects TensorFold's existing A2 kernel. Each GPU adds one quarter of the values in rank order, then sends that quarter to the other three. The mHC boundary runs next on the same stream. The row count includes speculative verification, so one client can also use this path. Smaller windows keep the fused kernel.

Use a Linux host with the hardware below, NVIDIA Container Toolkit, Docker Compose and the downloaded checkpoint. Export `MODEL_DIR` with its absolute path and supply `API_KEY` from a secret store. Build the patched engine first. Drain and stop any previous deployment before starting the new one. Only one instance should own the GPUs and runtime volume.

```bash
docker compose config --quiet
docker compose build deepseek
docker volume create fitq-serve-a2
docker compose up -d --no-build
docker compose logs -f deepseek
```

The port defaults to `127.0.0.1:8000`. Configure `BIND_ADDRESS` for remote access. Check the banner for `Shared KV  7340032 tokens`. After a 16-row decode, verify the selected kernels with the following command.

```bash
docker compose exec deepseek grep -F 'tp_mailbox_w4_a2 + separate mHC, rows=16' .runtime/logs/rank-0.log
```

To compare the original fused path, drain requests and run `TF_DSV41_MHC_A2=0 TF_DSV41_MHC_UNTILED=0 docker compose up -d --no-build`. Set only `TF_DSV41_MHC_UNTILED=1` with A2 off to test the packed variant. Restore the Compose default with `TF_DSV41_MHC_A2=1 TF_DSV41_MHC_UNTILED=0 docker compose up -d --no-build`. Drain before every switch. Each path keeps its own calibration data. See [how to compare the kernels](docs/speed/EXCHANGE.md). The [previous deployment](https://github.com/mrsage-AI/DeepSeek-V4.1-Flash-1214-4x170HX-FITQ2-TensorFold/tree/baseline/long-sessions) uses the upstream image and its own `fitq-serve` volume.

## Before you start

- Use four 64 GiB CMP 170HX cards with working direct peer access **between every pair**. Check both directions with a CUDA peer-copy correctness test. A topology listing alone cannot establish that the copies preserve data.
- Use a 64-bit Linux host, Bash, Git, GNU coreutils, util-linux, Python 3.10+, Zig **0.17.0**, CUDA Toolkit **13.3**, a compatible NVIDIA driver and NCCL. Make `nvcc` and `zig` available on `PATH` and `libnccl.so.2` discoverable by the loader.
- [Measured] The [checkpoint](https://huggingface.co/Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw) occupies **314.48 GiB** across **49 safetensors shards** and metadata. GPU weights total **175.67 GiB**, including the **6.74 GiB fq4** DSpark drafter. The **138.76 GiB** packed fq6 Engram tables stay in host memory. Allow extra storage for the build and assets.
- [Estimated] Plan for at least 256 GiB of host RAM, preferably more for filesystem cache. Allow 192 MiB or more of free shared memory, a common PID namespace and access to sibling process file descriptors through procfs.

## Quick start

Run from the recipe directory. Skip the download if the complete checkpoint is already present.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install 'git+https://github.com/Morrowmake/fitq.git@v2.0.4' tokenizers
export MODEL_DIR="$HOME/models/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw"
hf download Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw --local-dir "$MODEL_DIR"
cp scripts/local.sh.example scripts/local.sh
chmod 600 scripts/local.sh
./start.sh
```

Set any persistent overrides in `scripts/local.sh`. The template respects environment overrides. `./start.sh prepare` performs verification, patching, compilation and asset generation without starting a server. Run it again to force full verification. Subsequent starts check the patch hashes, model metadata and shard file statistics.

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"Why is the sky blue?"}],"max_tokens":128}'
```

The default endpoint binds to loopback. Set `API_KEY` before changing `HOST` to a public interface. For an authenticated request include `-H "Authorization: Bearer $API_KEY"`. Use a TLS proxy for remote clients. Rank logs and generated files live under `.runtime/`.

## Measured performance (`4× CMP 170HX`, `180 W`)

[Measured] Default launch configuration (`CONTEXT=524288`, `ROWS_CAP=16`, `TF_DSV41_GRAPHS_MAX=128`, `CONCURRENT_DRAFT=1`, `DRAFT_1AG=1`, `WKV_COMPACT=1`, `GUMBEL_DIRECT=1`, persistent `TF_DSV41_CALIB=zig`) benchmarked with [sparkDash](https://github.com/MiaAI-Lab/sparkDash) (`temperature=1.0`, `thinking=false`, `max_tokens=400`, `56.9 GiB/GPU`, `0` ECC, `0%` post-load idle):

### Cold prefill (`0` cached tokens)

| Context | `4K` | `8K` | `16K` | `32K` | `64K` | `128K` | `256K` | `1M` Needle (`CONTEXT=1048576`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Prefill (`tok/s`)** | `6,499` | `8,044` | `11,408` | `12,258` | **`12,444`** | `11,455` | **`12,028`** | **`~10,983`** (`PASS`) |
| **TTFT / Wall** | `0.63 s` | `1.02 s` | `1.44 s` | `2.67 s` | `5.27 s` | `11.44 s` | `21.80 s` | **`95.46 s`** (`50%` depth) |

### Concurrent decode (`sparkDash`, `T=1.0`, aggregate `tok/s`)

| Workload | `C1` | `C2` | `C4` | `C8` | `C16` |
|---|---:|---:|---:|---:|---:|
| **Prose** | `243.8` | `344.9` | `460.8` | `557.4` | **`662.3`** |
| **JSON** | **`417.7`** | **`582.0`** | **`590.5`** | **`630.8`** | **`695.5`** |

[Measured] **Exactness & runtime checks:** `18/18` `0.000000` per-token logprob diff across `B=1,2,3,4,8,16` (vs solo), `22/22` short-prompt sweep (`pt=15..36`), `34/34` `96`-token repeats, `28/28` vs solo, exact seeded `T=0.7` & `T=1.0` (`B=1` & `B=4`), strict `xgrammar` JSON schema PASS, and `1M` needle PASS (`56.9 GiB/GPU` at `512K` default / `58.4 GiB/GPU` at `1M`, `0%` idle at `42–60 W`). See [docs/speed/RESULTS.md](docs/speed/RESULTS.md) for the full A/B breakdown.

## Configuration

| Setting | Default | Effect |
|---|---|---|
| `MODEL_DIR` | Download directory above | Absolute path containing the manifest, tokenizer, config and shards |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | HTTP listener. The ranks use loopback port 29500 for coordination. |
| `API_KEY` | Empty | Bearer key for chat requests |
| `FITQ_PROFILE` | `default` | Use [`long-sessions`](#many-long-running-sessions) for clients that take turns returning to long histories. |
| `TF_DSV41_MHC_A2` | `0` native, `1` Compose | Use the two-phase four-GPU mailbox on eligible 4–16 row windows. Leave untiled mode off. |
| `TF_DSV41_MHC_UNTILED` | `0` | Use the untiled four-GPU mailbox with separate mHC on eligible 4–16 row decode boundaries. Requires this fork's build. |
| `CONTEXT` | `524288` | Per-request context window (`512K` default; supports up to `1048576` / `1M`) |
| `DRAFT_DEPTH` | `7` | Solo proposal limit. Supported values are 5, 6 and 7. |
| `CONCURRENT_DRAFT` | `1` | Adaptive speculative drafting across 1–16 streams from measured host timings (`TF_DSV41_CALIB=zig`) |
| `DRAFT_1AG` | `1` | Keyed `INT8` shortlist drafter head across `T >= 0` (`-21.8%` draft pass time vs `BF16`; set `0` for `BF16` device chain) |
| `ROWS_CAP` | `16` | Forward verification row cap (`16` keeps all `C1–C16` batches inside the single-pass bit-exact path) |
| `GUMBEL_DIRECT` | `1` | Direct on-GPU full-vocabulary Gumbel-Max sampling for `T=1.0, top_p=1.0` (auto-falls back on non-finite rows) |
| `EDIT_LEARNER` | `1` | Try prompt and edit matches before neural proposals |
| `WKV_COMPACT` | `1` | Reuse complete histories during prefill |
| `MAX_TOKENS` | `262144` | Default per-request completion cap |
| `SESSION_RAM_MIB` | `8192` | Host session KV cache budget per rank (`32 GiB` total across 4 ranks) |

The default profile uses devices `0,1,2,3` in PCI bus order, a `524,288`-token (`512K`) default per-request context limit (configurable up to `1,048,576` via `CONTEXT`), 16 slots and **3,145,728 pooled KV tokens**. The pool is shared across slots. Independent long prompts compete for that capacity.

Complete 16,384-token replay chunks use replicated attention. Decode always uses the local shard. Packed Engram exchange uses host shared memory during decode. The direct mailbox uses ordered BF16 reductions. A2 transfers uncompressed values for the selected decode windows. First startup measures host verify/draft latencies once (`TF_DSV41_CALIB=zig`, ~3.5 s) and caches them under `.runtime/calib/` for subsequent restarts.

**Concurrent exactness:** Single-pass 1–16-row ordered reductions preserve solo execution across `B=1..16` (`ROWS_CAP=16` default), delivering `0.000000` logprob parity across batch sizes with `CONCURRENT_DRAFT=1` and `DRAFT_1AG=1` enabled. See [docs/speed/RESULTS.md](docs/speed/RESULTS.md) for the complete verification matrix.

```bash
./start.sh restart
WKV_COMPACT=0 EDIT_LEARNER=0 ./start.sh restart
./stop.sh
```

### Many long-running sessions

When more clients than slots alternate between generation and tool calls, the shared KV pool can fill up with independent histories. An evicted prefix has to be processed again on the next turn. Look for repeated `cache=evicted`, low `cached` counts and rising `queued` times in `.runtime/logs/rank-0.log`.

```bash
FITQ_PROFILE=long-sessions ./start.sh
```

To persist the choice, set `FITQ_PROFILE=long-sessions` in `scripts/local.sh`. Drain active work before using `./start.sh restart`. Set `FITQ_PROFILE=default` to switch back. See [Docker instructions](docker/README.md#many-long-running-sessions) for container launches.

The profile keeps **16 active slots** and the same per-request context limit. It trades the wide prefill workspace and replicated attention for **7,340,032 pooled KV tokens**. TensorFold interleaves 2,048-row prefill pieces with decode at a target prefill share of 0.5. Large cold prompts can take longer to process. Check free GPU memory and queue times with your workload.

Each active slot also reserves space for its requested output. For example, 16 requests allowing 32,768 output tokens each reserve 524,288 tokens in total. That leaves about 6.82M tokens for histories before overhead, compared with 2.62M under the default profile.

## Verify a running server

In a new shell, activate the Python environment first. Source the configuration in a subshell to pass the endpoint, model directory and key to the tools.

```bash
(
  source scripts/config.sh
  python3 tools/smoke.py
  python3 tools/needle.py --tokens 16384 --depth 0.5
  python3 tools/needle.py --tokens 500000 --depth 0.8   # or start with CONTEXT=1048576 for --tokens 1048576
  python3 tools/bench.py --users 1 2 4 8 16 --tokens 256
)
```

The full smoke test also checks reasoning and tool-call arguments without executing any tool. The needle test reserves space for the chat template and answer and checks actual server token counts. The benchmark reports client-observed rates, including scheduling and network time. Run it on an otherwise idle server.

## Build and attribution

[Upstream series](patches/upstream/README.md) · [Recipe-only series](patches/recipe-only/README.md) · [Changelog](CHANGELOG.md) · [Full credits and licenses](CREDITS.md)

### Credits

- **[DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** — base model.
- **[ashhart / TensorFold](https://github.com/ashhart/TensorFold)** — inference engine and server (Apache 2.0).
- **[knapcio / ds41-fast](https://github.com/knapcio/ds41-fast)** — inspired the one-AllGather shortlist rollout, INT8 Markov drafter head, host shared-memory Engram exchange, and prefill compact WKV ideas adapted in this recipe.
- **[MiaAI Lab](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks)** — inspired the serving recipe structure and workflow, and created **[sparkDash](https://github.com/MiaAI-Lab/sparkDash)** used for the benchmark measurements above.
- **[XGrammar](https://github.com/mlc-ai/xgrammar)** (`v0.2.8`, Apache 2.0) — structured JSON and grammar-constrained decoding (`libtfgrammar.so`) bundled in the Docker image.
- **[Hugging Face Tokenizers](https://github.com/huggingface/tokenizers)** (Apache 2.0) — tokenizer support for asset generation and verification tools.

If startup fails, inspect `.runtime/logs/rank-0.log` and the three follower logs. Check GPU peer access, free memory, listening ports and the checkpoint directory. `./stop.sh` only signals recorded rank processes whose executable and start time still match.
