# Benchmarks

All throughput figures are output tokens per second (`tok/s`). Concurrency tables report **aggregate** and **per-stream median** separately.

> **Live Interactive Report:** **[NemoChonk-Nano-95B C4 vs Qwen3.8-Flash-Next HT43 on Strix Halo (`artifacts.abliter8.ai`)](https://artifacts.abliter8.ai/reports/nemochonk-c4-vs-qwen38-flash-next-strix-halo.html)** — full 20-cell concurrency matrix (`512–32K × C=1–16`), LiveCodeBench (`8/10` vs `9/10`, exact `4/5` Hard parity, `+6.3%` sustained `tok/s`), audited `tool-eval-bench` core (`30/30` tie at recommended `T=1.0`, `+20%` token efficiency), and literary prose (`4.1×` faster, `5.1×` fewer tokens).

## Portable `llama.cpp` GGUF (`Mistral-NanoChonk-95B-A7B-GSQ-RCO-mix-d200.gguf`)

| Hardware | Backend | Result |
|---|---|---|
| AMD Strix Halo (128 GB unified) | Vulkan | `47.6` (plain) / `52.7` (MTP-1) |
| NVIDIA DGX Spark (GB10) | CUDA (`GGML_CUDA_MMQ_PREC=q8`) | `45.9` (C=1) · `103` (C=4) · `138` (C=8) |
| Desktop RTX 5070 Ti + RAM spillover | CUDA | `35.0` (`tg128`) / `33.2` (`8K` server) |
| Dual RTX 5070 Ti + 5060 Ti + spillover | CUDA | `38.5` (`tg128`) / `37.1` (`8K` server) |

## Crucible `v0.50.0` Upgrade & Real-World Benchmarks (AMD Strix Halo `gfx1151`)

Rebased fork branch: [`abliter8-ai/crucible-strix-halo@abliter8/gsq-rco-v050`](https://github.com/abliter8-ai/crucible-strix-halo/tree/abliter8/gsq-rco-v050) serving `C4` + calibrated Depth-5 MTP (`s125`) + per-request rank-3 OpenUncensored abliteration sidecar from one `59.9 GB` resident load (`66.0 GiB` free RAM at `16 × 131K`).

### Matched `v0.49.0` vs `v0.50.0` uncached `llama-benchy` (`C=1`, `tg=128`, 2 runs/cell)

| Prompt | `v0.49.0` Prefill | `v0.50.0` Prefill | Gain | `v0.49.0` Decode | `v0.50.0` Decode |
|---:|---:|---:|---:|---:|---:|
| `512` | `1,155.7` | **`1,186.5`** | **`+2.7%`** | `73.3` | `70.0` |
| `2K` | `1,868.8` | **`1,919.5`** | **`+2.7%`** | `68.6` | **`71.5`** |
| `8K` | `2,235.1` | **`2,359.9`** | **`+5.6%`** | `67.6` | `67.7` |
| `32K` | `2,238.8` | **`2,315.7`** | **`+3.4%`** | `72.2` | `71.0` |

### Realistic real-world checks (`v0.50.0`, recommended `T=1.0, top_p=1.0, min_p=0.005`)

| Workload | Result | Notes |
|---|---|---|
| Python coding (`max_tokens=2048`) | **`75.4 tok/s`** | `0.21 s` TTFT · `77.6%` draft accept (`2.94 tok/round`) |
| Structured JSON (`max_tokens=2048`) | **`77.4 tok/s`** | `0.23 s` TTFT · `77.6%` draft accept (`3.03 tok/round`, clean stop) |
| Technical prose (`max_tokens=2048`) | **`73.1 tok/s`** | `0.19 s` TTFT · `74.4%` draft accept (`2.69 tok/round`) |
| Math / logic (`max_tokens=2048`) | **`80.8 tok/s`** | `0.22 s` TTFT · `74.8%` draft accept (`2.79 tok/round`) |
| `12K` multi-turn prefix reuse | **`0.20 s`** warm TTFT (**`26×`**) | Turn 1 cold `2,341 tok/s` (`5.27 s`) → Turn 2 `12,206/12,235` cached, `69.4 tok/s` decode |
| `83K` long-context needle recall | **`1,871 tok/s`** PF · **`69.6 tok/s`** TG | `83,280` prompt tokens · `44.6 s` TTFT · **exact match PASS** |
| Concurrent burst, `C=4` (`512` tok each) | **`122.0 agg / 36.1 per stream`** | Shared system prompt, distinct coding tasks · `1.07 s` median TTFT |
| Concurrent burst, `C=8` (`512` tok each) | **`146.7 agg / 19.7 per stream`** | Shared system prompt, distinct coding tasks · `0.59 s` median TTFT |

*Note: three of the four `2,048`-token single-stream tasks spent the full cap inside thinking tags — callers serving thinking routes should set `max_tokens` to at least `4K–8K`.*

## Informational Comparison: Strix Halo (`Crucible v0.50.0`) vs NVIDIA DGX Spark

Public DGX Spark (`GB10`, `sm_121`, `~273 GB/s` unified RAM) figures from [`davidkinnes/NemoChonk-Nano-95B-DGX-Spark`](https://github.com/davidkinnes/NemoChonk-Nano-95B-DGX-Spark) (`TensorFold NVFP4` and `vLLM`), shown beside our AMD Strix Halo (`~210 GB/s`) results:

| Workload | DGX Spark (TensorFold NVFP4) | DGX Spark (vLLM) | Strix Halo (`Crucible v0.50.0` + C4) |
|---|---:|---:|---:|
| Sampled code (`T=1.0`) | `34.5–37.3` | `20.4` | **`75.4`** |
| Sampled prose (`T=1.0`) | `34.3` | `13.6` | **`73.1`** |
| Greedy code (`T=0`) | `40.2` | `23.6` | **`95.4–108.7`** |
| 4-stream burst | `94.4` agg greedy / `85.2` sampled | `66.7–74.0` agg | **`122.0` agg / `36.1` per stream** (sampled) |
| 6–8 stream burst | `117.5` agg (6 streams greedy) | — | **`146.7` agg / `19.7` per stream** (8 streams sampled) |
| Cold prefill (`2K–32K`) | **`2,483–2,773`** | **`2,689–4,085`** | `1,920–2,360` |
| Cold prefill (`64K–128K`) | **`2,428–2,600`** | — | `1,871` (`83K`, exact recall) |
| Warm follow-up TTFT | `0.22–0.27 s` (`9.5K` cached) | `0.90 s` | **`0.20 s`** (`12.2K` cached) |
| RAM used / free | `114 GiB` / `9 GiB` free (`6–8` × `1M`) | `108 GiB` / `13 GiB` free | **`59.9 GB` / `66.0 GiB` free** (`16` × `131K` knob; `1M` native) |

Our calibrated Depth-5 MTP drafter remains active on sampled (`T=1.0`) and concurrent streams, lifting decode to `2×+` DGX Spark TensorFold despite `~23%` lower DRAM bandwidth. TensorFold's MTP-3 fires only on single-stream greedy requests. Blackwell's native FP4 Tensor Cores still lead cold prefill on large uncached prompts.

## Upstream Engine Notes

- **FastAsFuck `v2.0.0` / `v2.0.1`:** [`Cheblan/fastasfuck`](https://github.com/Cheblan/fastasfuck) merged our batched-decode work ([`PR #111`](https://github.com/Cheblan/fastasfuck/pull/111)) in `2.0.0`, and `2.0.1` added `min-p` defaults for Mistral 5 plus Leviathan speculative sampling for `top_k=0` (`+13.4%`, `65.5 → 74.25 tok/s` upstream) and shortlist cutoff guarding (`PR #123`).
- **Crucible `v0.50.0` + `PR #177`:** [`jaedync/crucible-strix-halo`](https://github.com/jaedync/crucible-strix-halo) released `v0.50.0` with unified paged KV pools, multi-turn prefix caching (`PR #173`), decode-path sysfs probe removal, and windowed prompt indexing. Our Apache-2.0 generic BF16 MTP loader is open at [`PR #177`](https://github.com/jaedync/crucible-strix-halo/pull/177).

## Crucible `v0.49.0` Fork on AMD Strix Halo (`gfx1151`)

### 59-Prompt Evaluation Panel (`spec=5` + lookup, `T=0`, 100% lossless greedy match)

| Tier & Drafter | tok/s | tok/pass | ms/pass | Host GB/token | Parity / Notes |
|---|---:|---:|---:|---:|---|
| **`C4` + `c4-mtp-d5-s125` (1.25× norm, recommended)** | **`100.07`** | **`2.831`** | `28.29` | **`1.898`** | **`472/472` exact match** (fastest and highest quality; beat `r3b` on every depth) |
| `C4` + `r3b` (prior best) | `99.99` | `2.811` | `28.11` | `1.900` | Reference |
| `C4` + `c4-mtp-d5-raw` (1.00×) | `98.89` | `2.632` | `26.62` | `1.929` | Pruned by `PlanTree2` before norm scaling |
| `W4-opt` + `w4-mtp-d5-s135` (1.35×, experimental) | `97.52` | `2.859` | `29.32` | — | Research only; `59/59` exact SHA parity, `+14.5%` vs unopt, still behind `C4` |
| `W4-opt` + `r3b` | `96.69` | — | `28.66` | — | **`+13.54%` vs unopt**, faster on `59/59` prompts (`15,104/15,104` SHA-identical) |
| `W4` (unoptimised) + `r3b` | `85.17` | — | `32.54` | — | Before static per-expert dispatch fix |

### Upstream-style `orig_prose` (`n=256`, `C=1`, `T=0`, `spec=5`, 3-run mean)

| Arm | Lookup off | `--lookup 7` | GB/token | tok/pass |
|---|---:|---:|---:|---:|
| Stock weights + stock drafter | `99.41` | `102.71` | — | — |
| **`C4` + `c4-mtp-d5-s125` (1.25×)** | `106.00` | **`108.74`** | **`1.781`** | **`3.110`** |
| `C4` + `r3b` | **`106.80`** | `108.69` | `1.782` | `3.036` |
| `C4` + `r3d` | `102.65` | `104.33` | — | — |
| `W4-opt` + `r3b` | `79.33` | `79.21` | — | — |
| `W4-opt` + `w4-mtp-d5-s135` (1.35×) | `78.78` | `78.72` | — | — |
| `W4` (before kernel fix) + `r3b` | `71.62` | `71.65` | — | `2.008` |

### Cold 8K / 512-output concurrency (`r3b` drafter, `0` errors / evictions)

| Tier | C | Per-stream median | Full-window aggregate | All-decode aggregate | TTFT p50 / p95 (s) |
|---|---:|---:|---:|---:|---:|
| `C4` + `r3b` | 1 | `77.28` | `77.28` | `77.28` | `3.35 / 3.41` |
| `C4` + `r3b` | 2 | `42.17` | `65.66` | `104.31` | `6.39 / 9.80` |
| `C4` + `r3b` | 4 | `23.90` | `62.88` | `135.60` | `12.83 / 23.31` |
| `C4` + `r3b` | 8 | `13.11` | `61.60` | **`162.02`** | `26.18 / 51.25` |
| `C4` + `r3b` | 16 (`14`-way peak) | `7.52` | `61.98` | — | `53.67 / 108.62` |
| `W4-opt` + `r3b` | 1 | `76.97` | `76.97` | `76.97` | — |
| `W4-opt` + `r3b` | 2 | `41.40` | `62.60` | `102.15` | — |
| `W4-opt` + `r3b` | 4 | `22.83` | `59.67` | `132.19` | — |
| `W4-opt` + `r3b` | 8 | `12.48` | `58.19` | **`156.92`** | — |

## FastAsFuck `perf/mistral5-batched-decode` on AMD Strix Halo (`gfx1151`)

*Pack provenance: our `.faf` release preserves all 913 base model tensors of Cheblan's upstream [`weights_speedy_ht4.faf`](https://huggingface.co/Cheblan/NemoChonk-Nano-95B-A7B-Preview-faf) untouched and swaps only the 15 packed MTP drafter tensors (`c4-d5-r3b`).*

### Matched 59-Prompt Server Panel (MTP depth 2, `T=0`, `0` errors / active evictions)

| Drafter | Aggregate tok/s | Per-stream median | Full 256 | Tool calls | Decode tokens | Repeat flags |
|---|---:|---:|---:|---:|---:|---:|
| **Merged Depth-5 (`c4-d5-r3b`)** | **`75.60`** | **`75.98`** | `54` | `5` | `14,441` | `1` |
| Prior `r3d` reference | `75.11` | `74.84` | `54` | `5` | `14,441` | `0` |

### Short-prompt decode scaling (`24` prompts, `512` output tokens, `0` errors / loops / active evictions)

| C | Upstream agg / stream | Proposed fair `r3d` agg / stream | Merged Depth-5 `.faf` agg / stream | Depth-5 steady overlap |
|---:|---:|---:|---:|---:|
| 1 | `71.89 / 70.79` | `71.90 / 70.94` | **`71.92 / 71.88`** | `71.91` |
| 2 | `57.38 / 40.46` | `95.49 / 52.61` | — | — |
| 4 | `69.27 / 18.21` | `122.39 / 33.60` | — | — |
| 8 | `65.79 / 8.66` | `141.78 / 19.63` | **`142.12 / 19.52`** | **`154.11`** |

*`r3d` steady overlap at `C=8`: `153.41 tok/s`. Batching-only reached `142.18` aggregate `tok/s` at `C=8` on the short panel.*

### Cold 8K / 512-output (`96/96` complete, `0` errors / loops / active evictions, `r3d`)

| C | Upstream agg / stream | Batching-only agg | Proposed fair agg / stream | Proposed TTFT p50 / p95 (s) |
|---:|---:|---:|---:|---:|
| 1 | `67.10 / 67.00` | `67.02` | **`67.05 / 66.75`** | `4.24 / 4.26` |
| 2 | `42.85 / 33.41` | `63.84` | **`59.06 / 44.33`** | `8.55 / 11.19` |
| 4 | `41.06 / 16.96` | `63.11` | **`53.19 / 27.38`** | `23.96 / 25.41` |
| 8 | `41.46 / 7.17` | **`67.96`** | **`52.40 / 15.23`** | `49.37 / 53.87` |

Simultaneous paired 8K prefill pause dropped from `4.29 s` (upstream and batching-only) to **`0.87 s`** (proposed fair scheduler).
