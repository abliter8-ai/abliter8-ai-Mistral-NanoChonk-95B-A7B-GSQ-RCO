# Benchmarks

All throughput figures are output tokens per second (`tok/s`). Concurrency tables report **aggregate** and **per-stream median** separately.

## Portable `llama.cpp` GGUF (`Mistral-NanoChonk-95B-A7B-GSQ-RCO-mix-d200.gguf`)

| Hardware | Backend | Result |
|---|---|---|
| AMD Strix Halo (128 GB unified) | Vulkan | `47.6` pp512 / `52.7` tg128 |
| NVIDIA DGX Spark (GB10) | CUDA (`GGML_CUDA_MMQ_PREC=q8`) | `45.9` (C=1) · `103` (C=4) · `138` (C=8) |
| Desktop RTX 5070 Ti + RAM spillover | CUDA | `35.0` / `33.2` |
| Dual RTX 5070 Ti + 5060 Ti + spillover | CUDA | `38.5` / `37.1` |

## Crucible `v0.49.0` on AMD Strix Halo (`gfx1151`)

### Upstream-style `orig_prose` (`n=256`, `C=1`, `T=0`, `spec=5`, 3-run mean)

| Arm | Lookup off | `--lookup 7` | GB/token | tok/pass |
|---|---:|---:|---:|---:|
| Stock weights + stock drafter | `99.41` | `102.71` | — | — |
| `C4` + `r3b` (pre-Depth-5) | **`106.79`** | **`108.67`** | `1.781` | `3.036` |
| `C4` + `r3d` | `102.65` | `104.33` | — | — |
| Wave 4 full + `r3b` (before kernel fix) | `71.62` | `71.65` | — | `2.008` |

### `C4` + `r3b` cold 8K / 512-output concurrency (`120/120` complete, `0` errors / evictions)

| C | Per-stream median | Full-window aggregate | All-decode aggregate | TTFT p50 / p95 (s) |
|---:|---:|---:|---:|---:|
| 1 | `77.28` | `77.28` | `77.28` | `3.35 / 3.41` |
| 2 | `42.17` | `65.66` | `104.31` | `6.39 / 9.80` |
| 4 | `23.90` | `62.88` | `135.60` | `12.83 / 23.31` |
| 8 | `13.11` | `61.60` | **`162.02`** | `26.18 / 51.25` |
| 16 (`14`-way peak) | `7.52` | `61.98` | — | `53.67 / 108.62` |

## FastAsFuck `perf/mistral5-batched-decode` on AMD Strix Halo (`gfx1151`)

### Cold 8K / 512-output (`96/96` complete, `0` errors / loops / active evictions)

| C | Upstream agg / stream | Batching-only agg | Proposed fair agg / stream | Proposed TTFT p50 / p95 (s) |
|---:|---:|---:|---:|---:|
| 1 | `67.10 / 67.00` | `67.02` | **`67.05 / 66.75`** | `4.24 / 4.26` |
| 2 | `42.85 / 33.41` | `63.84` | **`59.06 / 44.33`** | `8.55 / 11.19` |
| 4 | `41.06 / 16.96` | `63.11` | **`53.19 / 27.38`** | `23.96 / 25.41` |
| 8 | `41.46 / 7.17` | **`67.96`** | **`52.40 / 15.23`** | `49.37 / 53.87` |

Simultaneous paired 8K prefill pause dropped from `4.29 s` (upstream and batching-only) to **`0.87 s`** (proposed fair scheduler).

### Short-prompt decode scaling (`96/96` exact match to upstream solo references)

| C | Upstream agg / stream | Proposed fair agg / stream | Proposed steady overlap | Mean verify runs / fwd |
|---:|---:|---:|---:|---:|
| 1 | `71.89 / 70.79` | **`71.90 / 70.94`** | `71.89` | `1.00` |
| 2 | `57.38 / 40.46` | **`95.49 / 52.61`** | `103.16` | `1.78` |
| 4 | `69.27 / 18.21` | **`122.39 / 33.60`** | `133.82` | `3.48` |
| 8 | `65.79 / 8.66` | **`141.78 / 19.63`** | **`153.41`** | `7.01` |

*Batching-only reached `142.18` aggregate `tok/s` at `C=8` on the short panel.*

## Pending Updates

- Crucible Depth-5 MTP Super-Drafter (`C4` and Wave 4 full) live benchmarks — training in progress.
- Crucible Wave 4 low-bit packed-lookup kernel timing — parity passed, GPU timing queued.
