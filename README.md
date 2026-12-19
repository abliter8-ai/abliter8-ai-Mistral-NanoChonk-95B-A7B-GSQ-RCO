<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://abliter8-ai.b-cdn.net/a8-github/1EEC3A6D-EF97-4A65-97F3-7E474E5345F0.jpeg">
  <source media="(prefers-color-scheme: light)" srcset="https://abliter8-ai.b-cdn.net/a8-github/58C029B1-DE6A-4D2F-A417-14FD0C229004.png">
  <img alt="GSQ-RCO" src="https://abliter8-ai.b-cdn.net/a8-github/1EEC3A6D-EF97-4A65-97F3-7E474E5345F0.jpeg" width="700">
</picture>

# Mistral-NanoChonk-95B-A7B-GSQ-RCO

**Patches, kernels, recipes, trainer scripts, and cross-hardware benchmarks for our GSQ-RCO releases of Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`).**

<sub>Companion engineering repository for the weights on Hugging Face. Scripts are MIT-licensed; model weights follow the Mistral 5 Ecosystem Open-Weight Licence.</sub>

<br/>

<a href="https://huggingface.co/collections/abliter8-ai/abliter8-ai-nanochonk-95b-a7b-gsq-rco"><img src="https://img.shields.io/badge/Hugging_Face-Collection-FF093A?style=for-the-badge&logo=huggingface&logoColor=white" alt="Hugging Face Collection"></a>
<a href="https://github.com/abliter8-ai/crucible-strix-halo/tree/abliter8/gsq-rco-v049"><img src="https://img.shields.io/badge/Fork-Crucible_Strix_Halo-0D0D0D?style=for-the-badge&logo=github&logoColor=white" alt="Crucible Fork"></a>
<a href="https://github.com/abliter8-ai/fastasfuck/tree/perf/mistral5-batched-decode"><img src="https://img.shields.io/badge/Fork-FastAsFuck-0D0D0D?style=for-the-badge&logo=github&logoColor=white" alt="FastAsFuck Fork"></a>
<a href="https://github.com/Cheblan/fastasfuck/pull/111"><img src="https://img.shields.io/badge/PR-FastAsFuck_%23111-0D0D0D?style=for-the-badge&logo=github&logoColor=white" alt="FastAsFuck PR 111"></a>
![Python](https://img.shields.io/badge/Python-3.11+-FF093A?style=for-the-badge&logo=python&logoColor=white)
![Target](https://img.shields.io/badge/Strix_Halo-gfx1151-FF093A?style=for-the-badge&labelColor=0D0D0D)
![Licence](https://img.shields.io/badge/Licence-MIT_scripts-FF093A?style=for-the-badge)

</div>

---

<a name="overview"></a>
## <img src="https://get.abliter8.ai/doc-assets/overview-intro.png" alt="Overview" height="58">

`Mistral-NanoChonk-95B-A7B-GSQ-RCO` applies **Gumbel-Softmax Quantization (GSQ)** ([arXiv:2604.18556](https://arxiv.org/abs/2604.18556)) and **Riemannian Constrained Optimization (RCO)** ([arXiv:2605.00649](https://arxiv.org/abs/2605.00649)) to the dense layers of `mistralai/NemoChonk-Nano-95B-A7B-Preview`.

The goal is not aggressive compression to shrink a frontier model onto a tiny card. It is reducing **bytes read per generated token** on memory-bandwidth-bound devices such as AMD Strix Halo (`gfx1151`), DGX Spark, and desktop GPUs with RAM spillover, while keeping the routed `MXFP4` experts untouched in the portable build. As a side benefit, the published `51.66 GB` GGUF also leaves a little more headroom for 64 GB unified-memory systems than larger dense builds.

> [!TIP]
> Download weights from the **[NanoChonk 95B-A7B GSQ-RCO Collection](https://huggingface.co/collections/abliter8-ai/abliter8-ai-nanochonk-95b-a7b-gsq-rco)**: **[Portable GGUF + MTP drafter](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO)** · **[Crucible Strix Halo overlays](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO-cruc)** · **[FastAsFuck packed build](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO-faf)**.

<a name="what-it-does"></a>
## <img src="https://get.abliter8.ai/doc-assets/features-whatitdoes.png" alt="What it does" height="58">

<table>
<tr>
<td align="center" width="72"><img src="https://get.abliter8.ai/doc-assets/other_icons/binary.png" width="40" alt=""/></td>
<td width="220"><b>Portable GGUF packer</b><br/><sub><code>scripts/pack_gguf.py</code></sub></td>
<td>Packs GSQ dense checkpoints into standard <code>Q3_K</code> / <code>Q4_0</code> / <code>Q5_0</code> / <code>Q8_0</code> tensors while preserving native <code>MXFP4</code> routed experts for <code>llama.cpp</code>.</td>
</tr>
<tr>
<td align="center"><img src="https://get.abliter8.ai/doc-assets/other_icons/code.png" width="40" alt=""/></td>
<td><b>GSQ calibration wrapper</b><br/><sub><code>scripts/nemochonk_gsq.py</code></sub></td>
<td>Drives block-wise Gumbel-Softmax calibration with regex exclusions for sensitive attention outputs and latent projections.</td>
</tr>
<tr>
<td align="center"><img src="https://get.abliter8.ai/doc-assets/other_icons/wrench.png" width="40" alt=""/></td>
<td><b>Depth-5 MTP trainer</b><br/><sub><code>scripts/mtp_train_v2.py</code></sub></td>
<td>Trains Crucible-matched Depth-5 speculative drafters with exact <code>Q4/G32</code> and <code>Q8/G64</code> fake-quantisation, full 262K vocabulary top-K distillation, and chunked checkpointed loss.</td>
</tr>
<tr>
<td align="center"><img src="https://get.abliter8.ai/doc-assets/other_icons/amd-ryzen.png" width="40" alt=""/></td>
<td><b>Strix Halo engine forks</b><br/><sub><code>crucible-strix-halo</code> · <code>fastasfuck</code></sub></td>
<td>Hosts our GSQ-RCO overlay loader, rollout harness, low-bit expert kernels, and Mistral 5 multi-stream batched-decode patch.</td>
</tr>
<tr>
<td align="center"><img src="https://get.abliter8.ai/doc-assets/other_icons/benchmark.svg" width="40" alt=""/></td>
<td><b>Recipes and benchmarks</b><br/><sub><code>recipes/</code> · <code>benchmarks/</code></sub></td>
<td>Reproducible build flags, serving configs, and verified single-stream, concurrency (aggregate and per-stream), and prefill measurements.</td>
</tr>
</table>

<a name="how-it-works"></a>
## <img src="https://get.abliter8.ai/doc-assets/howitworks-function.png" alt="How it works" height="58">

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#FF093A','primaryTextColor':'#ffffff','primaryBorderColor':'#7a0620','lineColor':'#FF093A','secondaryColor':'#1b1b1b','secondaryTextColor':'#ffffff','tertiaryColor':'#1b1b1b','tertiaryTextColor':'#ffffff','clusterBkg':'#0d0d0d','clusterBorder':'#FF093A','fontFamily':'monospace'}}}%%
flowchart LR
    A([ NemoChonk-Nano MXFP4 ]) --> B[GSQ Dense Calibration]
    B --> C[RCO Layer Allocation]
    C --> D[Portable GGUF]
    C --> E[Strix Halo Overlays]
    E --> F[Depth-5 MTP Trainer]
    D & F --> G([ Verified Engine Packs ])
```

The portable build leaves all routed `MXFP4` experts intact and compresses the dense body (`132 Q3_K`, `71 Q4_0`, `17 Q5_0`, `174 Q8_0`, `598 F32`, `56 MXFP4`). For Strix Halo serving, **`C4` (native routed experts + calibrated Depth-5 drafter) is the recommended winner** — faster and higher quality than every alternative we tested. We also publish an experimental `Wave 4` 3-bit/2-bit hot-expert overlay for kernel/quant research (slower than `C4` on Strix Halo due to remaining sub-4-bit dequant cost).

<a name="where-it-works"></a>
## <img src="https://get.abliter8.ai/doc-assets/compatible-architecture.png" alt="Where it works" height="58">

All figures below are output tokens per second (`tok/s`). Multi-stream rows report **aggregate / per-stream median** where both were measured.

| Platform | Engine / Build | Measured Performance | Status |
|---|---|---|---|
| <img src="https://get.abliter8.ai/doc-assets/other_icons/amd-vulkan.png" width="18"> AMD Strix Halo · Vulkan | `llama.cpp` · portable GGUF (`51.66 GB`) | `47.6` (plain) / `52.7` (MTP-1) | ![](https://img.shields.io/badge/verified-FF093A?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/nvidia-cuda.png" width="18"> DGX Spark · CUDA | `llama.cpp` · portable GGUF (`GGML_CUDA_MMQ_PREC=q8`) | `45.9` (C=1) · `103` (C=4) · `138` (C=8) | ![](https://img.shields.io/badge/verified-FF093A?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/nvidia-cuda.png" width="18"> Desktop RTX 5070 Ti + RAM spillover | `llama.cpp` · portable GGUF | `35.0` / `33.2` | ![](https://img.shields.io/badge/verified-FF093A?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/nvidia-cuda.png" width="18"> Dual RTX 5070 Ti + 5060 Ti + spillover | `llama.cpp` · portable GGUF | `38.5` / `37.1` | ![](https://img.shields.io/badge/verified-FF093A?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/amd-ryzen.png" width="18"> AMD Strix Halo · ROCm | Crucible `v0.49.0` · `C4` + calibrated Depth-5 (`1.25×`, **recommended**) | **`100.07`** 59p · **`108.74`** `orig_prose` · `162.02` C=8 all-decode (`61.60 / 13.11` 8K window, `r3b`) | ![](https://img.shields.io/badge/recommended-FF093A?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/amd-ryzen.png" width="18"> AMD Strix Halo · ROCm | Crucible `v0.49.0` · `Wave 4` + calibrated Depth-5 (`1.35×`, **experimental**) | `97.52` 59p (`+14.5%` vs unopt `85.17`) · `156.92` C=8 all-decode (`58.19 / 12.48` 8K window, `r3b`) | ![](https://img.shields.io/badge/experimental-666?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/amd-ryzen.png" width="18"> AMD Strix Halo · ROCm | FastAsFuck `perf/mistral5-batched-decode` · Depth-5 `.faf` | **`75.60`** 59p · **`142.12 / 19.52`** C=8 short (`154.11` overlap) · `52.40 / 15.23` C=8 cold 8K (`r3d`) | ![](https://img.shields.io/badge/verified-FF093A?style=flat-square) |

Full breakdowns live in **[benchmarks/README.md](benchmarks/README.md)**.

<a name="how-to-start"></a>
## <img src="https://get.abliter8.ai/doc-assets/quickstart.png" alt="How to start" height="58">

### 1. Run the portable GGUF with `llama.cpp`

Download `Mistral-NanoChonk-95B-A7B-GSQ-RCO-mix-d200.gguf` from [Hugging Face](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO), then run:

```sh
# On NVIDIA Blackwell GPUs, set GGML_CUDA_MMQ_PREC=q8 (see recipes/README.md)
GGML_CUDA_MMQ_PREC=q8 llama-server \
  -m ./Mistral-NanoChonk-95B-A7B-GSQ-RCO-mix-d200.gguf \
  -c 32768 -fa 1 --port 8080
```

### 2. Inspect our Strix Halo engine forks

```sh
# FastAsFuck Mistral 5 batched-decode patch branch
git clone -b perf/mistral5-batched-decode https://github.com/abliter8-ai/fastasfuck.git

# Crucible Strix Halo GSQ-RCO fork
git clone -b abliter8/gsq-rco-v049 https://github.com/abliter8-ai/crucible-strix-halo.git
```

### 3. Train a Crucible-matched Depth-5 MTP drafter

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

See **[recipes/README.md](recipes/README.md)** for full build and serving parameters.

<a name="why-it-works"></a>
## <img src="https://get.abliter8.ai/doc-assets/whyitworks.png" alt="Why it works" height="58">

- **Bandwidth first:** On unified-memory APUs and spillover rigs, decode latency tracks DRAM bytes read per step far more closely than nominal model size. Compressing dense layers and matching speculative drafters to the served quant cuts wasted memory traffic without altering greedy verification outputs.
- **Exact packer parity:** `scripts/mtp_train_v2.py` mirrors Crucible's exact `Q4/G32` (9-trial signed-peak BF16-refit) and `Q8/G64` quantisation during training, closing the gap between training loss and live speculative acceptance.
- **Honest limitations:**
  - The base `NemoChonk-Nano-95B-A7B-Preview` model is multilingual (~50 languages), and native routed experts remain untouched in the portable GGUF and `C4` tier. However, our **calibration data and speculative drafter are predominantly English and code** — non-English prose quality has not yet been benchmarked.
  - The underlying base model is a Preview release.

<a name="licence"></a>
## <img src="https://get.abliter8.ai/doc-assets/licence.png" alt="Licence" height="58">

- **Scripts, recipes, and documentation in this repository:** [MIT Licence](LICENSE).
- **Model weights (on Hugging Face):** Derivative of `mistralai/NemoChonk-Nano-95B-A7B-Preview`, governed by the **Mistral 5 Ecosystem Open-Weight Licence**. Attribution: `2026 - Mistral`.
- **Engine forks:** Follow each upstream repository's licence (`AGPL-3.0` for `fastasfuck`, upstream licence for `crucible-strix-halo`).

<a name="acknowledgements"></a>
## <img src="https://get.abliter8.ai/doc-assets/acknowledgements.png" alt="Acknowledgements" height="58">

- **Mistral AI** and the Nemotron Coalition for `NemoChonk-Nano-95B-A7B-Preview`.
- **ISTA-DASLab** for GSQ ([arXiv:2604.18556](https://arxiv.org/abs/2604.18556)) and RCO ([arXiv:2605.00649](https://arxiv.org/abs/2605.00649)).
- **[jaedync/crucible-strix-halo](https://github.com/jaedync/crucible-strix-halo)** and **[Cheblan/fastasfuck](https://github.com/Cheblan/fastasfuck)** for high-throughput Strix Halo (`gfx1151`) inference engines.
- **ggml-org / `llama.cpp`** for portable Vulkan and CUDA execution.

---

<div align="center">
<img src="https://get.abliter8.ai/doc-assets/a8-icon.png" alt="" width="44"><br/>
<sub>abliter8-ai · <a href="https://github.com/abliter8-ai/abliter8-ai-Mistral-NanoChonk-95B-A7B-GSQ-RCO">abliter8-ai-Mistral-NanoChonk-95B-A7B-GSQ-RCO</a></sub>
</div>
