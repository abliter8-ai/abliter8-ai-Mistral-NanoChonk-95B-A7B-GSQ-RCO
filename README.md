**Agents** · Read [AGENTS.md](./AGENTS.md) before setup. [Project data](./docs/abliter8/repo.json)

![GSQ-RCO builds of NemoChonk Nano 95B read fewer bytes for each token. The files run on llama.cpp, Crucible and faf. Ten of 512 experts are selected for each token in one specialist layer. The positions are illustrative.](./docs/abliter8/hero.png)

# NemoChonk Nano GSQ-RCO

Run **NemoChonk Nano 95B** faster on machines where memory speed sets the pace: AMD Strix Halo, DGX Spark and desktop GPUs that spill into system RAM. GSQ-RCO compresses the dense layers of the model so that each generated token reads fewer bytes, and it leaves the routed experts as published. This repository holds the scripts, recipes and measurements behind the released files.

The portable file is 48.11 GiB. The project ran it on 128 GB unified-memory machines and on desktop GPUs with spillover into system RAM. The fastest path needs an AMD Strix Halo and the project Crucible fork. The calibration data and the draft head are mostly English and code, so other languages were not benchmarked. The base model is a Preview release.

[Source](https://github.com/abliter8-ai/abliter8-ai-Mistral-NanoChonk-95B-A7B-GSQ-RCO/tree/4d7e90965d12fcc95d14d98da0c796872d56fc5c) · [All model files](https://huggingface.co/collections/abliter8-ai/abliter8-ai-nanochonk-95b-a7b-gsq-rco) · [Benchmarks](./benchmarks/README.md) · [Recipes](./recipes/README.md) · [Live report](https://artifacts.abliter8.ai/reports/nemochonk-c4-vs-qwen38-flash-next-strix-halo.html)

## What this is

`Mistral-NanoChonk-95B-A7B-GSQ-RCO` applies **Gumbel-Softmax Quantization (GSQ)** ([arXiv:2604.18556](https://arxiv.org/abs/2604.18556)) and **Riemannian Constrained Optimization (RCO)** ([arXiv:2605.00649](https://arxiv.org/abs/2605.00649)) to the dense layers of `mistralai/NemoChonk-Nano-95B-A7B-Preview`, the model also known as Mistral 5 Nano.

The goal is not aggressive compression to shrink a frontier model onto a tiny card. It is to reduce the **bytes read per generated token** on devices where memory bandwidth sets the speed, such as AMD Strix Halo (`gfx1151`), DGX Spark and desktop GPUs with RAM spillover. The routed `MXFP4` experts stay untouched in the portable build. As a side benefit, the published 51.66 GB GGUF also leaves a little more headroom for 64 GB unified-memory systems than larger dense builds.

This is the engineering repository for the weights on Hugging Face:

- **[Portable GGUF with an MTP drafter](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO)** for `llama.cpp`. MTP is multi-token prediction: a small draft head proposes several tokens and the main model verifies them.
- **[Crucible Strix Halo overlays](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO-cruc)**, the fastest path on AMD Strix Halo.
- **[A faf pack with a Depth-5 MTP drafter on Cheblan's `speedy_ht4` base](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO-faf)**.

The [live benchmark report](https://artifacts.abliter8.ai/reports/nemochonk-c4-vs-qwen38-flash-next-strix-halo.html) holds a full 20-cell concurrency matrix, LiveCodeBench, audited tool calling and literary prose. It compares NemoChonk-Nano-95B `C4` against Qwen3.8-Flash-Next `HT43` on twin 128 GB AMD Strix Halo nodes.

## What is in the repository

| Part | Path | What it does |
| --- | --- | --- |
| **Portable GGUF packer** | `scripts/pack_gguf.py` | Packs GSQ dense checkpoints into standard `Q3_K`, `Q4_0`, `Q5_0` and `Q8_0` tensors, and keeps the native `MXFP4` routed experts for `llama.cpp`. |
| **GSQ calibration wrapper** | `scripts/nemochonk_gsq.py` | Drives block-wise Gumbel-Softmax calibration, with regex exclusions for sensitive attention outputs and latent projections. |
| **Depth-5 MTP trainer** | `scripts/mtp_train_v2.py` | Trains Crucible-matched Depth-5 speculative drafters with exact `Q4/G32` and `Q8/G64` fake quantisation, full 262K-vocabulary top-K distillation and chunked checkpointed loss. |
| **Strix Halo engine forks** | `crucible-strix-halo` · `faf` | Host the GSQ-RCO overlay loader, the rollout harness, the low-bit expert kernels and the Mistral 5 multi-stream batched-decode patch. |
| **Recipes and benchmarks** | [`recipes/`](./recipes/README.md) · [`benchmarks/`](./benchmarks/README.md) | Build flags, serving configurations, and single-stream, concurrency (total and per stream) and prefill measurements. |

## How it works

```mermaid
flowchart LR
    A([NemoChonk-Nano MXFP4]) --> B[GSQ dense calibration]
    B --> C[RCO layer allocation]
    C --> D[Portable GGUF]
    C --> E[Strix Halo overlays]
    E --> F[Depth-5 MTP trainer]
    D & F --> G([Verified engine packs])
```

The portable build leaves all routed `MXFP4` experts intact and compresses the dense body (`132 Q3_K`, `71 Q4_0`, `17 Q5_0`, `174 Q8_0`, `598 F32`, `56 MXFP4`).

For Strix Halo serving, **`C4` is the recommended choice**: native routed experts with a calibrated Depth-5 drafter. It was faster and higher in quality than every alternative we tested. We also publish an experimental `Wave 4` overlay with 3-bit and 2-bit hot experts for kernel and quantisation research. It is slower than `C4` on Strix Halo, because of the remaining cost of decoding weights below 4 bits.

## Will it run on my machine?

All figures are output tokens per second (tok/s). Rows with several streams give the **total / per-stream median** where both were measured.

| Platform | Engine and build | Measured | Status |
| --- | --- | --- | --- |
| AMD Strix Halo · Vulkan | `llama.cpp` · portable GGUF (51.66 GB) | 47.6 plain / 52.7 with MTP-1 | Verified by the project |
| DGX Spark · CUDA | `llama.cpp` · portable GGUF (`GGML_CUDA_MMQ_PREC=q8`) | 45.9 (1 stream) · 103 (4) · 138 (8) | Verified by the project |
| Desktop RTX 5070 Ti + RAM spillover | `llama.cpp` · portable GGUF | 35.0 (`tg128`) / 33.2 (8K server) | Verified by the project |
| Dual RTX 5070 Ti + 5060 Ti + spillover | `llama.cpp` · portable GGUF | 38.5 (`tg128`) / 37.1 (8K server) | Verified by the project |
| AMD Strix Halo · ROCm | Crucible `v0.50.0` · `C4` + calibrated Depth-5 (`1.25×`) | **73.1–80.8** real tasks at `T=1.0` · **122.0 / 36.1** at 4 streams · **146.7 / 19.7** at 8 streams · **2,360** prefill at 8K · **0.20 s** to first token with 12K cached · 83K needle test passed (69.6) · 100.07 on the 59-prompt panel and 108.74 on `orig_prose` (`v0.49.0`) | **Recommended** |
| AMD Strix Halo · ROCm | Crucible `v0.49.0` · `Wave 4` + calibrated Depth-5 (`1.35×`) | 97.52 on the 59-prompt panel (+14.5 % against the unoptimised 85.17) · 156.92 total at 8 streams, decode only (58.19 / 12.48 in the 8K window, `r3b`) | Experimental |
| AMD Strix Halo · ROCm | Upstream `faf` `v2.1.0+` · Cheblan `speedy_ht4` + our Depth-5 MTP `.faf` | **75.60** on the 59-prompt panel · **142.12 / 19.52** at 8 streams, short prompts (154.11 overlap) · 52.40 / 15.23 at 8 streams, cold 8K (`r3d`) · `2.1.0` adds 9.1 % to 13.3 % Mistral 5 prefill (4K–128K) | Upstream |

## How fast does it write?

One request at a time on a 128 GB AMD Strix Halo with the project Crucible v0.50.0 fork, the C4 overlay and the calibrated Depth-5 drafter. Sampling used temperature 1.0, top_p 1.0 and min_p 0.005, with max_tokens 2,048. The source gives one figure for each task and no spread.

![One request at a time wrote 73.1 to 80.8 tokens per second on four kinds of task: 75.4 for Python, 77.4 for JSON, 73.1 for technical prose and 80.8 for maths and logic.](./docs/abliter8/decode.png)

| Task | Decode (tokens per second) | First token | Drafts accepted |
| --- | --- | --- | --- |
| Python coding | 75.4 | 0.21 s | 77.6 % |
| Structured JSON | 77.4 | 0.23 s | 77.6 % |
| Technical prose | 73.1 | 0.19 s | 74.4 % |
| Maths and logic | 80.8 | 0.22 s | 74.8 % |

With sampling on, single requests wrote 73 to 81 tokens per second and the first token arrived in about 0.2 s. These are decode rates. Prompt reading is measured separately. [Real-world checks](https://github.com/abliter8-ai/abliter8-ai-Mistral-NanoChonk-95B-A7B-GSQ-RCO/blob/4d7e90965d12fcc95d14d98da0c796872d56fc5c/benchmarks/README.md#L29-L42)

Three of the four tasks spent the full 2,048-token cap inside thinking tags. If you serve thinking routes, set `max_tokens` to at least 4K–8K.

The same setup read an 8K prompt at 2,360 tok/s. A second turn on a 12K conversation started in 0.20 s, with 12,206 of 12,235 tokens taken from the cache. An 83,280-token prompt was read at 1,871 tok/s and the needle test returned the exact match. [All Crucible results](https://github.com/abliter8-ai/abliter8-ai-Mistral-NanoChonk-95B-A7B-GSQ-RCO/blob/4d7e90965d12fcc95d14d98da0c796872d56fc5c/benchmarks/README.md#L16-L42)

## What happens with several requests at once?

Total output tokens per second across all streams on an AMD Strix Halo with the faf engine: 24 short prompts, 512 output tokens each, no errors, loops or active evictions. The red series is the project batched-decode branch with the r3d drafter. The other series is upstream before that work. The work is now merged upstream.

![With one request the two builds match at about 72 tokens per second in total. With 8 requests the batched-decode build reaches 141.78 and the earlier upstream build stays at 65.79.](./docs/abliter8/load.png)

| Concurrent requests | Batched decode total (tokens/s) | Upstream before total (tokens/s) |
| --- | --- | --- |
| 1 | 71.90 | 71.89 |
| 2 | 95.49 | 57.38 |
| 4 | 122.39 | 69.27 |
| 8 | 141.78 | 65.79 |

Before the change, more requests did not raise the total. With batched decode the total rises to 141.78 tokens per second at 8 requests. Each request is then slower than a single one: 19.63 tokens per second per stream. [Short-prompt decode scaling](https://github.com/abliter8-ai/abliter8-ai-Mistral-NanoChonk-95B-A7B-GSQ-RCO/blob/4d7e90965d12fcc95d14d98da0c796872d56fc5c/benchmarks/README.md#L117-L126)

A higher total does not mean each request is faster. The same run gives the per-stream medians:

| Requests | Before: total / per stream | Batched decode: total / per stream |
| ---: | ---: | ---: |
| 1 | 71.89 / 70.79 | 71.90 / 70.94 |
| 2 | 57.38 / 40.46 | 95.49 / 52.61 |
| 4 | 69.27 / 18.21 | 122.39 / 33.60 |
| 8 | 65.79 / 8.66 | 141.78 / 19.63 |

When two 8K prompts arrived together, the pause in output fell from 4.29 s to 0.87 s with the fair scheduler. [faf results](https://github.com/abliter8-ai/abliter8-ai-Mistral-NanoChonk-95B-A7B-GSQ-RCO/blob/4d7e90965d12fcc95d14d98da0c796872d56fc5c/benchmarks/README.md#L106-L137)

## How does it compare with a DGX Spark?

This comparison is for information only. The two columns for DGX Spark (`GB10`, about 273 GB/s unified memory, Blackwell `sm_121`) are public figures from [`davidkinnes/NemoChonk-Nano-95B-DGX-Spark`](https://github.com/davidkinnes/NemoChonk-Nano-95B-DGX-Spark) (`TensorFold NVFP4` and `vLLM`). They were not measured by this project. The last column is our AMD Strix Halo (about 210 GB/s, Crucible `v0.50.0` + `C4` + calibrated Depth-5 MTP).

| Workload | DGX Spark (TensorFold NVFP4) | DGX Spark (vLLM) | Strix Halo (Crucible `v0.50.0` + C4) |
| --- | ---: | ---: | ---: |
| Sampled code (`T=1.0`) | 34.5–37.3 | 20.4 | **75.4** |
| Sampled prose (`T=1.0`) | 34.3 | 13.6 | **73.1** |
| Greedy code (`T=0`) | 40.2 | 23.6 | **95.4–108.7** |
| 4-stream burst | 94.4 total greedy / 85.2 sampled | 66.7–74.0 total | **122.0 total / 36.1 per stream** (sampled) |
| 6–8 stream burst | 117.5 total (6 streams, greedy) | Not reported | **146.7 total / 19.7 per stream** (8 streams, sampled) |
| Cold prefill (2K–32K) | **2,483–2,773** | **2,689–4,085** | 1,920–2,360 |
| Cold prefill (64K–128K) | **2,428–2,600** | Not reported | 1,871 (83K, exact needle recall) |
| Warm follow-up, time to first token | 0.22–0.27 s (9.5K cached) | 0.90 s | **0.20 s** (12.2K cached) |
| RAM used / free | 114 GiB / 9 GiB free (6–8 × 1M) | 108 GiB / 13 GiB free | **59.9 GB / 66.0 GiB free** (16 × 131K setting; 1M native) |

Our calibrated Depth-5 drafter stays active on sampled (`T=1.0`) and concurrent requests, with 74–78 % of drafts accepted and 2.7–3.0 tokens per round. TensorFold's MTP-3 fired only on single-stream greedy requests when these figures were taken. Blackwell's native FP4 Tensor Cores still lead cold prefill on large uncached prompts.

## Start

### 1. Run the portable GGUF with llama.cpp

You need a `llama.cpp` build with `llama-server` that supports this model, and 48.11 GiB of disk. Download `Mistral-NanoChonk-95B-A7B-GSQ-RCO-mix-d200.gguf` (51,661,810,784 bytes) from [Hugging Face](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO). On NVIDIA Blackwell GPUs, put `GGML_CUDA_MMQ_PREC=q8` before the command so that the quantised matrix products accumulate accurately. The repository does not record the `llama.cpp` version it used.

```sh
llama-server \
  -m ./Mistral-NanoChonk-95B-A7B-GSQ-RCO-mix-d200.gguf \
  -c 32768 -fa 1 --port 8080
```

The server loads the file and answers on port 8080. On a 128 GB AMD Strix Halo with Vulkan the project measured 47.6 tok/s without drafts. [Check the source](https://github.com/abliter8-ai/abliter8-ai-Mistral-NanoChonk-95B-A7B-GSQ-RCO/blob/4d7e90965d12fcc95d14d98da0c796872d56fc5c/recipes/README.md#L5-L17)

### 2. Choose a Strix Halo engine

- **`faf` (`v2.1.0+`, formerly `fastasfuck`):** all our multi-stream batched-decode work ([PR #111](https://github.com/Cheblan/faf-archive/pull/111)) is merged upstream. From `2.1.0` the project lives at **[`Cheblan/faf`](https://github.com/Cheblan/faf)** (`faf-server`, `faf-webui`, `ghcr.io/cheblan/faf:2.1.0`), and the old repository is archived. That release shipped a 9.1 % to 13.3 % Mistral 5 Nano prefill speed-up (4K–128K), WebUI improvements and explicit `ngram-in-ram`. **Track upstream directly. No fork is needed.**
- **Crucible (`v0.51.2+`):** our Apache-2.0 generic BF16 MTP draft-overlay loader ([`jaedync/crucible-strix-halo#177`](https://github.com/jaedync/crucible-strix-halo/pull/177), `--draft-overlay` and `--draft-overlay-sha256`) is **merged upstream** and available from `v0.51.2`, with routed thinking MTP speculation and cold KV prefix retention. Track upstream directly for stock weights with our calibrated `s125` MTP drafter. Our `abliter8/gsq-rco-v050` fork is needed **only** for the **C4 GSQ-RCO dense overlay** and the experimental `Wave 4` low-bit hot-expert kernels.

```sh
# faf (formerly fastasfuck): track upstream directly (v2.1.0+, PR #111 merged)
git clone https://github.com/Cheblan/faf.git

# Crucible: track upstream directly for stock weights and --draft-overlay (v0.51.2+, PR #177 merged)
git clone https://github.com/jaedync/crucible-strix-halo.git

# Crucible GSQ-RCO fork: only needed for the C4 dense overlay or the experimental Wave 4 experts
git clone -b abliter8/gsq-rco-v050 https://github.com/abliter8-ai/crucible-strix-halo.git
```

For Strix Halo serving on the fork, use **`C4`**: `overlays/c4` with `c4-mtp-d5-s125.safetensors` at `1.25×`. [Serving notes](./recipes/README.md)

### 3. Train a Crucible-matched Depth-5 MTP drafter

This needs Python 3.11 or later with PyTorch, a GPU and rollout data. It was checked against the script's options for this review and was not run.

```sh
python3 scripts/mtp_train_v2.py \
  --data ./rollout-data \
  --out ./out-d5 \
  --fq crucible --depths 5 --dw crucible \
  --vocab full --topk 64 \
  --h-noise 0.02 --rollout-prob 0.35 --top2-weight 0.25 \
  --train-router-bias --save-router-bias \
  --epochs 5 --batch 4 --lr 4e-5 \
  --sets "" --gen train --gen-hold-mod 10
```

See **[recipes/README.md](./recipes/README.md)** for the full build and serving parameters.

## Why it works

- **Bandwidth first.** On unified-memory APUs and spillover rigs, decode latency tracks the DRAM bytes read per step far more closely than the nominal model size. Compressing the dense layers and matching the speculative drafter to the served quantisation cuts wasted memory traffic without changing the outputs of greedy verification.
- **Exact packer parity.** `scripts/mtp_train_v2.py` mirrors Crucible's exact `Q4/G32` (9-trial signed-peak BF16 refit) and `Q8/G64` quantisation during training. That closes the gap between the training loss and the live draft acceptance.
- **A drafter needs its norm scaled to survive pruning.** The raw Depth-5 drafter scored 98.89 tok/s on the 59-prompt panel, because Crucible's `PlanTree2` pruned its drafts early. Scaling only `mtp_norm.weight` by `1.25×` keeps the predictions and router biases identical and scored 100.07. [Panel](https://github.com/abliter8-ai/abliter8-ai-Mistral-NanoChonk-95B-A7B-GSQ-RCO/blob/4d7e90965d12fcc95d14d98da0c796872d56fc5c/benchmarks/README.md#L69-L78)
- **Fewer bits were not faster.** The `Wave 4` overlay stores hot experts at 3 and 2 bits. After a kernel fix worth 13.54 % it still trails `C4`: 97.52 against 100.07 on the panel and 79 against 109 on `orig_prose`.

### Limits to know

- The base `NemoChonk-Nano-95B-A7B-Preview` model is multilingual (about 50 languages), and the native routed experts remain untouched in the portable GGUF and the `C4` tier. Our **calibration data and speculative drafter are predominantly English and code**. Prose quality in other languages has not been benchmarked.
- The underlying base model is a Preview release.

## Help, credits and licence

[Report a problem](https://github.com/abliter8-ai/abliter8-ai-Mistral-NanoChonk-95B-A7B-GSQ-RCO/issues) with the machine, the engine and its version, the file, the command and the full error. For an engine fault, use that engine's own repository.

- **Scripts, recipes and documentation in this repository:** [MIT Licence](./LICENSE).
- **Model weights (on Hugging Face):** derived from `mistralai/NemoChonk-Nano-95B-A7B-Preview` and governed by the **Mistral 5 Ecosystem Open-Weight Licence**. Attribution: `2026 - Mistral`.
- **Engine forks:** each follows its upstream repository's licence (`AGPL-3.0` for `faf`, the upstream licence for `crucible-strix-halo`).

Thanks to:

- **Mistral AI** and the Nemotron Coalition for `NemoChonk-Nano-95B-A7B-Preview`.
- **ISTA-DASLab** for GSQ ([arXiv:2604.18556](https://arxiv.org/abs/2604.18556)) and RCO ([arXiv:2605.00649](https://arxiv.org/abs/2605.00649)).
- **[jaedync/crucible-strix-halo](https://github.com/jaedync/crucible-strix-halo)** and **[Cheblan/faf](https://github.com/Cheblan/faf)** (formerly `Cheblan/fastasfuck`) for high-throughput Strix Halo (`gfx1151`) inference engines, and Cheblan's **[`weights_speedy_ht4.faf`](https://huggingface.co/Cheblan/NemoChonk-Nano-95B-A7B-Preview-faf)** pack, used as the untouched 913-tensor base in our `.faf` release.
- **ggml-org / `llama.cpp`** for portable Vulkan and CUDA execution.

Reviewed 2026-12-26
