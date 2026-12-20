# Recipes

Reproducible build, conversion, and serving recipes for `Mistral-NanoChonk-95B-A7B-GSQ-RCO`.

## Portable `llama.cpp` GGUF

File: `Mistral-NanoChonk-95B-A7B-GSQ-RCO-mix-d200.gguf` (`51,661,810,784` bytes / `48.11 GiB`).

Tensor distribution: `598 F32`, `174 Q8_0`, `132 Q3_K`, `71 Q4_0`, `56 MXFP4`, `17 Q5_0`.

```sh
# Linux / AMD Strix Halo (Vulkan)
llama-server -m ./Mistral-NanoChonk-95B-A7B-GSQ-RCO-mix-d200.gguf -c 32768 -fa 1 --port 8080

# NVIDIA Blackwell (CUDA) — set GGML_CUDA_MMQ_PREC=q8 for accurate MMQ accumulation
GGML_CUDA_MMQ_PREC=q8 llama-server -m ./Mistral-NanoChonk-95B-A7B-GSQ-RCO-mix-d200.gguf -c 32768 -fa 1 --port 8080
```

## FastAsFuck (`v2.0.0` / `v2.0.1+`, merged upstream in [`Cheblan/fastasfuck#111`](https://github.com/Cheblan/fastasfuck/pull/111))

Build upstream [`Cheblan/fastasfuck`](https://github.com/Cheblan/fastasfuck) (`main`) directly — no fork needed. Weights: [`abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO-faf`](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO-faf) — Cheblan's upstream [`weights_speedy_ht4.faf`](https://huggingface.co/Cheblan/NemoChonk-Nano-95B-A7B-Preview-faf) base pack untouched (all 913 base tensors verbatim), with our Depth-5 `c4-d5-r3b` MTP drafter merged into the 15 packed MTP tensors (fork synced to upstream `main` on `abliter8/gsq-rco`).

- Includes multi-stream packed decoding for Mistral 5 (`16`-row decode budget, exact `0.0` max logit diff vs solo execution on both BF16 and Q8 KV) merged in `2.0.0`.
- `2.0.1` adds `min-p` with Mistral 5 defaults (`temperature=0.6`, `top_p=1.0`, `top_k=0`, `min_p=0.005`) and Leviathan speculative sampling for `top_k=0` (`+13.4%` decode uplift upstream), followed by the Q4 preview shortlist guard (`PR #123`).

## Crucible Strix Halo (`abliter8/gsq-rco-v050` fork branch)

Branch: [`abliter8-ai/crucible-strix-halo@abliter8/gsq-rco-v050`](https://github.com/abliter8-ai/crucible-strix-halo/tree/abliter8/gsq-rco-v050) (rebased onto `v0.50.0`; prior `v0.49.0` branch retained at `abliter8/gsq-rco-v049`). Overlays and calibrated Depth-5 drafters: [`abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO-cruc`](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO-cruc). Live benchmark report: [`artifacts.abliter8.ai`](https://artifacts.abliter8.ai/reports/nemochonk-c4-vs-qwen38-flash-next-strix-halo.html).

- Adds GSQ-RCO overlay loading (`IP575_GSQ_DIR`, `IP575_HOT_DIR`, `IP575_DRAFT_OVERLAY`), static per-expert low-bit hot-dispatch (`+13.54%`, lossless), and rollout capture hooks. Upstream `v0.50.0` now includes the multi-turn prefix-caching fix ([`jaedync/crucible-strix-halo#173`](https://github.com/jaedync/crucible-strix-halo/pull/173)), decode-path sysfs probe removal, and windowed prompt indexing.
- Stock-weight generic BF16 MTP overlay loading is submitted upstream as Apache-2.0 [`jaedync/crucible-strix-halo#177`](https://github.com/jaedync/crucible-strix-halo/pull/177).
- **Important:** For serving on Strix Halo, use **`C4` (`overlays/c4` + `c4-mtp-d5-s125.safetensors` at `1.25×`)** — it wins on both speed and quality. `Wave 4` (`overlays/w4-full` + `w4-mtp-d5-s135.safetensors` at `1.35×`) is experimental (research only; slightly slower than `C4` due to sub-4-bit dequant cost). Scaling only `mtp_norm.weight` preserves predictions and router biases identically while preventing early `PlanTree2` pruning.

## Depth-5 MTP Drafter Training (`scripts/mtp_train_v2.py`)

Exact Crucible `v0.49.0` `Q4/G32` and `Q8/G64` fake-quantisation with chunked, gradient-checkpointed full-vocabulary (`262,144`) top-K=64 distillation:

```sh
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 scripts/mtp_train_v2.py \
  --data ./rollout-data \
  --out ./out-d5 \
  --fq crucible --depths 5 --dw crucible \
  --vocab full --topk 64 \
  --h-noise 0.02 --rollout-prob 0.35 --top2-weight 0.25 \
  --train-router-bias --save-router-bias \
  --epochs 5 --batch 4 --lr 4e-5 \
  --sets "" --gen train --gen-hold-mod 10
```

Add `--init ./r3b-overlay.safetensors` to warm-start from an existing overlay.
