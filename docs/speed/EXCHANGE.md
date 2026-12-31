# Comparing decode exchanges

This fork changes how the four GPUs exchange the 5,120 BF16 values in each decode row before the mHC boundary. The queue still has 16 slots. A client can contribute several rows during speculative verification.

| Path | TF_DSV41_MHC_A2 | TF_DSV41_MHC_UNTILED | Test arm |
| --- | ---: | ---: | ---: |
| Original fused exchange | 0 | 0 | 3 |
| Packed exchange followed by mHC | 0 | 1 | 2 |
| Two-phase exchange followed by mHC | 1 | 0 | 5 |

Set both flags identically on every rank. The launcher rejects two enabled flags. Native startup keeps the original default. Compose selects A2. Each path has a separate calibration directory because the engine's calibration key omits this selection.

A2 uses TensorFold's existing `tp_mailbox_w4_a2` kernel with one block of 512 threads. Each GPU receives a quarter of the original values from its peers, adds the four contributions in logical rank order using FP32 and rounds the sum to BF16. It distributes that quarter to the other three GPUs. Ordinary inboxes and release flags keep these writes separate from the packed path's clear-on-read buffers. The next two kernels perform the existing mHC boundary and coefficient calculation on the same CUDA stream.

The change applies to eligible direct four-rank SM80 windows of 4–16 rows with deferred mHC and aligned buffers. One to three rows retain the original fused kernel. The benchmark times all three implementations at smaller row counts for comparison.

## Run the isolated GPU test

Use four idle, directly connected SM80 GPUs with working peer transfers, a CUDA 13.3 toolkit, Bash, Git, GNU coreutils and Python 3. No model or endpoint credentials are needed. From the recipe root run the following command.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 tools/bench-exchange.sh
```

The script uses a temporary checkout of the pinned TensorFold revision. Set `TENSORFOLD_SOURCE` to an existing local Git checkout containing that revision to avoid fetching it again. The script verifies the patch manifest, applies the entire series, compiles `gpu_decode_mhc.cu` and runs one process per GPU. It validates all 16 row counts against the CPU reduction and checks the boundary buffers and the corruption detector. The comparison takes the slowest rank per trial and reports the median of four trials. A trial covers 2,000 operations after warmup.

The inputs are synthetic. The packed transport sometimes needs an extra word when a group spans a wide range of exponents. The amount of traffic depends on how the values are grouped. A2 transfers fixed-size blocks. The isolated timing excludes attention, experts, scheduling and the rest of generation.

## Check serving performance

Drain requests before each switch. Use the same checkpoint, client prompts, sampling settings and concurrency across the builds. Wait for the model to finish loading. For the original, packed and A2 runs respectively, use one of these commands.

```bash
TF_DSV41_MHC_A2=0 TF_DSV41_MHC_UNTILED=0 docker compose up -d --no-build
TF_DSV41_MHC_A2=0 TF_DSV41_MHC_UNTILED=1 docker compose up -d --no-build
TF_DSV41_MHC_A2=1 TF_DSV41_MHC_UNTILED=0 docker compose up -d --no-build
```

With `API_KEY` and `BASE_URL` set for the server, run the client checks.

```bash
python3 tools/smoke.py
python3 tools/bench.py --users 1 4 8 16 --lines 32 --tokens 256
```

The client generates a random prefix for each request and estimates aggregate decode from the first content event to the last. The server also logs per-reply decode speed after the first token. For repeated prompts, measure total tokens divided by wall time as well. Include queued requests when assessing end-to-end throughput. Compare generated outputs and token scores alongside speed before adopting a setting.
