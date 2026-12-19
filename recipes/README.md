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

## FastAsFuck (merged upstream in [`Cheblan/fastasfuck#111`](https://github.com/Cheblan/fastasfuck/pull/111))

Build upstream [`Cheblan/fastasfuck`](https://github.com/Cheblan/fastasfuck) (`main`) directly — no fork needed. Weights: [`abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO-faf`](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO-faf) (fork archive: [`abliter8-ai/fastasfuck@perf/mistral5-batched-decode`](https://github.com/abliter8-ai/fastasfuck/tree/perf/mistral5-batched-decode)).

- Adds multi-stream packed decoding for Mistral 5 (`16`-row decode budget, exact `0.0` max logit diff vs solo execution on both BF16 and Q8 KV).
- Optional fair prefill scheduling patch included separately (`BUILD-ABLITER8.md` in the fork documents both variants and exact `cmake` commands).

## Crucible Strix Halo (`abliter8/gsq-rco-v049` fork branch)

Branch: [`abliter8-ai/crucible-strix-halo@abliter8/gsq-rco-v049`](https://github.com/abliter8-ai/crucible-strix-halo/tree/abliter8/gsq-rco-v049) (based on `v0.49.0`; overlays & calibrated Depth-5 drafters at [`abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO-cruc`](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO-cruc)).

- Adds GSQ-RCO overlay loading (`IP575_GSQ_DIR`, `IP575_HOT_DIR`, `IP575_DRAFT_OVERLAY`), static per-expert low-bit hot-dispatch (`+13.54%`, lossless), rollout capture hooks, and Cheblan's upstream prefix-caching fix ([`jaedync/crucible-strix-halo#173`](https://github.com/jaedync/crucible-strix-halo/pull/173)).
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
