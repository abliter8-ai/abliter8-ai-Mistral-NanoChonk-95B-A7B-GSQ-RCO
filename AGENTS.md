# Working on NemoChonk Nano GSQ-RCO

Read [the README](./README.md), [the recipes](./recipes/README.md), [the benchmarks](./benchmarks/README.md) and [the project record](./docs/abliter8/repo.json). The evidence applies to revision 4d7e90965d12fcc95d14d98da0c796872d56fc5c. Check the current revision and the working tree before you edit.

## What this repository holds

Three scripts (a GGUF packer, a GSQ calibration wrapper and an MTP drafter trainer), the recipes and the benchmark tables. The weights are on Hugging Face. The engine changes live in the upstream engines and in the project's Crucible fork.

## First step

You need a `llama.cpp` build with `llama-server` that supports this model, and 48.11 GiB of disk. Download `Mistral-NanoChonk-95B-A7B-GSQ-RCO-mix-d200.gguf` (51,661,810,784 bytes) from [Hugging Face](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO). On NVIDIA Blackwell GPUs, put `GGML_CUDA_MMQ_PREC=q8` before the command so that the quantised matrix products accumulate accurately. The repository does not record the `llama.cpp` version it used.

```sh
llama-server \
  -m ./Mistral-NanoChonk-95B-A7B-GSQ-RCO-mix-d200.gguf \
  -c 32768 -fa 1 --port 8080
```

The server loads the file and answers on port 8080. On a 128 GB AMD Strix Halo with Vulkan the project measured 47.6 tok/s without drafts. [Check the source](https://github.com/abliter8-ai/abliter8-ai-Mistral-NanoChonk-95B-A7B-GSQ-RCO/blob/4d7e90965d12fcc95d14d98da0c796872d56fc5c/recipes/README.md#L5-L17)

## Choose the engine before the file

- AMD Strix Halo: use Crucible with the `C4` overlay and the `s125` Depth-5 drafter at `1.25×`. `Wave 4` is for research and is slower.
- Stock weights on Crucible, or the faf engine: track upstream. The fork is needed only for the `C4` dense overlay and the `Wave 4` kernels.
- Other machines: use the portable GGUF with `llama.cpp`. On NVIDIA Blackwell GPUs set `GGML_CUDA_MMQ_PREC=q8`.
- Thinking routes need `max_tokens` of at least 4K–8K. Three of four test tasks spent 2,048 tokens on thinking alone.

## Rules for the scripts

- `scripts/pack_gguf.py` keeps the routed `MXFP4` experts and copies every tensor it does not pack from the base GGUF. It stops on a 2-bit group unless `--two-bit 3` is set. Use `--dry-run` first: it reads and checks everything and writes nothing.
- `scripts/nemochonk_gsq.py` quantises the dense trunk only. The routed experts, the indexer and the GDP a/b projections stay as published. Keep that scope unless the user asks for an experiment.
- `scripts/mtp_train_v2.py` must use the quantisation rule of the engine that will serve the drafter (`--fq crucible` for Crucible). A drafter trained against a different rule loses accepted drafts.
- A drafter for Crucible needs its `mtp_norm.weight` scaled (`1.25×` for `C4`), or the draft tree prunes it early.

## Rules for the evidence

- Keep total and per-stream rates separate. A higher total at 8 requests comes with a lower rate for each request.
- Keep decode, prefill and time to first token separate, and state the sampling settings. Greedy and sampled rates differ.
- The DGX Spark columns in the comparison are another author's public figures. Do not present them as this project's measurements.
- Calibration and the drafter are mostly English and code. Do not claim quality in other languages without a new test.
- Before you repeat a statement about an upstream engine, check its current release and pull request state. They change within days.
- Do not add raw model output, host names, addresses or private paths.

## Model and runtime work

A successful load is the baseline. Match the exact device, workload, required features, input length, reply reserve and concurrency to the engine and weight format. Count shared memory once. Check revisions, hashes, tokenizer, draft heads and licence terms before downloading.

- Reproduce benchmark controls for comparisons. For normal use, verify the release card’s sampling, stopping rules, chat template and actual server behaviour. Keep supported tools, reasoning, audio and vision available. Test each through the intended interface.
- Evaluate credible hardware-specific engines alongside general runtimes. Separate engine gains from changes in quantisation. If a kernel is missing, identify the operation, shape, type, dispatch and build target. Check flags, drivers and upstream patches. When in scope, build or tune it, verify dispatch and compare correctness and speed to a reference.
- Inspect cache and recurrent state layout. Reserve working buffers, other requests and headroom. Test Q8 or FP8 cache against a reference where viable. Separate allocated capacity, actual input and tested recall. A short launch test sets no context ceiling.
- For mixtures of experts, measure routing during prompt processing and generation before fixing placement. Check how many fit, transfers, hit rates, stalls and contention. Consider CPU, GPU and NPU splits including their transfer costs.
- Compare plain decoding with supported multi-token prediction (MTP) and compatible draft heads such as DFlash or DSpark. Inspect the checkpoint, conversion and tokenizer first. Record acceptance, output agreement, memory and end-to-end speed.
- Repeat close results. Retest the best combination with required features together. Report time to first token, prompt and generation rates separately, peak memory, useful context and quality. For concurrent users, include queueing and latency per user alongside aggregate throughput.

## Report the result

Give the machine, the engine and its commit or release, the file, the settings, what you observed and what you skipped. If a change costs output quality, state the gain and the loss and let the user decide.

**What useful capability or performance did we leave on the table, and what evidence justifies that choice?**
