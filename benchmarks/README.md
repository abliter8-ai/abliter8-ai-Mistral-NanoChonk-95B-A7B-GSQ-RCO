# Benchmarks

All throughput figures are output tokens per second (`tok/s`). Concurrency tables report **aggregate** and **per-stream median** separately.

## Portable `llama.cpp` GGUF (`Mistral-NanoChonk-95B-A7B-GSQ-RCO-mix-d200.gguf`)

| Hardware | Backend | Result |
|---|---|---|
| AMD Strix Halo (128 GB unified) | Vulkan | `47.6` (plain) / `52.7` (MTP-1) |
| NVIDIA DGX Spark (GB10) | CUDA (`GGML_CUDA_MMQ_PREC=q8`) | `45.9` (C=1) · `103` (C=4) · `138` (C=8) |
| Desktop RTX 5070 Ti + RAM spillover | CUDA | `35.0` (`tg128`) / `33.2` (`8K` server) |
| Dual RTX 5070 Ti + 5060 Ti + spillover | CUDA | `38.5` (`tg128`) / `37.1` (`8K` server) |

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
