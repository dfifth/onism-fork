# Reading the advisor's memory and price estimates

## Snapshot of 2026-12-14

The [offline table](../../onism/advisor_hardware.py) has sixteen hosted text routes and six open-weight builds. We checked prices, context, maximum output, tool flags and modalities against the [OpenRouter model listing](https://openrouter.ai/api/v1/models) on the retrieval date. The exact upstream keys are the hosted IDs prefixed with `openai/`, `google/` or `qwen/`. Version names reflect the upstream canonical slugs where available. Aliases can move. Rates are USD per million prompt, cache-read and completion tokens. Use these as API equivalents only. Contracts, taxes, platform fees, tool charges, subscription quotas and provider-specific discounts can change the bill. Verify access and provider terms before migrating.

The explicit refresh reads only the public catalog over HTTPS. It checks all sixteen hosted rows, rejects missing, repeated and out-of-range data, and lists price changes under `conflicts`. The update covers prices alone. Review the file before using it. The bundled snapshot and the historical transfer table stay unchanged. No benchmark quality is implied by listing a model.

## Local text models

Each row links to the Ollama build and upstream architecture. The estimate assumes Q4_K_M weights, a single 8,192-token stream and FP16 attention cache. Treat these as size options. No quality ordering or measured throughput is available.

| Tag | Build prefix | Download GB | Layers × KV heads | Estimated GiB |
| --- | --- | ---: | ---: | ---: |
| [qwen3:0.6b](https://ollama.com/library/qwen3:0.6b) | `7df6b6e09427` | 0.523 | [28 × 8](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json) | 2.37 |
| [qwen3:1.7b](https://ollama.com/library/qwen3:1.7b) | `8f68893c685c` | 1.4 | [28 × 8](https://huggingface.co/Qwen/Qwen3-1.7B/blob/main/config.json) | 3.18 |
| [qwen3:4b](https://ollama.com/library/qwen3:4b) | `359d7dd4bcda` | 2.5 | [36 × 8](https://huggingface.co/Qwen/Qwen3-4B/blob/main/config.json) | 4.46 |
| [qwen3:8b](https://ollama.com/library/qwen3:8b) | `500a1f067a9f` | 5.2 | [36 × 8](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json) | 6.97 |
| [qwen3:14b](https://ollama.com/library/qwen3:14b) | `bdbd181c33f2` | 9.3 | [40 × 8](https://huggingface.co/Qwen/Qwen3-14B/blob/main/config.json) | 10.92 |
| [qwen3:30b](https://ollama.com/library/qwen3:30b) | `ad815644918f` | 19 | [48 × 4](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json) | 19.45 |

The [30B model card](https://huggingface.co/Qwen/Qwen3-30B-A3B) lists 30.5 billion total parameters, with 3.3 billion active per token. Its eight active experts out of 128 still require loading the entire set of weights. The [0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) and [1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) cards disagree with Ollama's reported 752 million and 2.03 billion parameter counts. The catalog retains both counts and estimates memory from download sizes.

## Checking the default candidate

1. Compare [Ollama qwen3:4b](https://ollama.com/library/qwen3:4b) with the recorded build prefix `359d7dd4bcda`. The dense 4.02 billion parameter build uses Q4_K_M weights and a 2.5 GB download. Check Apache 2.0 notices before distribution.
2. Allow space for both prompt and generated answer. The [upstream configuration](https://huggingface.co/Qwen/Qwen3-4B/blob/main/config.json) gives 36 layers, eight key/value heads per layer and 128 values per head. The screen budgets two bytes per value for each of keys and values, so every token adds 147,456 bytes. At 8,192 tokens that adds 1.125 GiB. With 2.5 decimal GB of weights and a 1 GiB runtime allowance the estimate rounds up to 4.46 GiB. We cap the screen at 32,768 tokens. Concurrent streams each require their own cache.
3. Check storage and other active programs. We allow 110% of the download rounded up to whole GiB (3 GiB here), reserve 2 GiB of host RAM, and use at most 65% of RAM if availability is unknown. A single GPU needs 15% spare memory and 1 GiB of host headroom. A CPU fit can still be slow. Driver support, actual memory use, latency, throughput and task quality require separate checks.

## What is detected, and what the memory model does with it

Detection reads local files and fixed system programs only. It makes no network call, never runs anything found in your data or downloads, and changes no setting.

| Platform | Memory | GPUs |
| --- | --- | --- |
| Linux | `/proc/meminfo`, cgroup v2 limits | `nvidia-smi` (fixed path); AMD and Intel from `/sys/class/drm` (vendor, `mem_info_vram_*`, `lmem_total_bytes`, `mem_info_gtt_total`); optional `rocm-smi --json` (or `amd-smi static --json` where ROCm no longer ships rocm-smi) and `xpu-smi discovery -j` at fixed paths fill gaps without duplicating a card |
| macOS | `sysctl hw.memsize`, `vm_stat` (free plus inactive pages) | Apple chip from `sysctl`, GPU core count from `system_profiler SPDisplaysDataType`, wired limit from `sysctl iogpu.wired_limit_mb` |
| Windows | system memory API | `nvidia-smi.exe` in the system directory; other adapters from the display-class registry key (`DriverDesc`, `HardwareInformation.qwMemorySize`), read only |

The `nvidia-smi`, `rocm-smi`, `amd-smi`, `xpu-smi` and `clinfo` parsers are tested on real outputs that people posted in public issues: Instinct MI100, Radeon RX 6900 XT, 7800 XT, 7900 XT and XTX, 9070 XT, AI PRO R9700, Strix Halo, Arc Pro B60 and B70, an Intel Gen9 iGPU and two GeForce cards (tests/fixtures/hardware/SOURCES.md lists each source). Those outputs found four bugs, now fixed: Strix Halo reports its name as "N/A"; clinfo reports an integrated chip's share of system RAM as if it were its own memory; new Intel cards are listed as `Intel(R) Graphics [0xe211]`; and recent ROCm releases drop rocm-smi for amd-smi. The parsers have still not run on a machine we control, and the Windows registry reader has no real sample. Treat the first result on your machine as something to confirm.

An AMD APU (Strix Halo, Radeon 680M or 890M) is read with the memory its BIOS sets aside for graphics: 512 MiB to 96 GiB. Memory the chip borrows from system RAM as it runs (GTT) is counted as RAM, not as GPU memory.

Rules in `place()` (shared by the bundled builds, the catalog and the encoder screen):

- Several GPUs are pooled only when every discrete card reports its memory, all are from one vendor, and no card is below a quarter of the largest card's memory. Weights and cache are split in proportion to each card's free memory (layer or row split). Each extra card in use costs 0.5 GiB for its compute buffers (an assumption). Otherwise only the largest card counts. The report says `gpu_split` when it pooled.
- Apple Silicon counts unified memory once. The default GPU working set is 67% of memory up to 32 GiB and 75% above, the rule published by the localLLMrig open data (CC BY 4.0) and consistent with one public measurement (21.8 GB on a 32 GB M2 Max). It is not Apple documentation. A configured `iogpu.wired_limit_mb` replaces it. A model that fits memory but not the working set is THEORETICAL.
- Memory other programs keep is the `machine.apps_reserved_gib` option, subtracted from system and unified memory. Without it the free memory reading is used.
- If weights and cache exceed the GPU but fit GPU plus system memory, the result is THEORETICAL with an `offload` object: the share of the model on the GPU, the layers on the GPU when the layer count is known, and a qualitative speed class. It is never `feasible` and no speed number is given.
- Speed (`onism/advisor_speed.py`) is estimated only for a model wholly on GPUs Onism can name. The card's name is matched against the public llama.cpp boards after vendor words, memory sizes and the SXM form are dropped (`NVIDIA A100-SXM4-80GB` reads as `A100`); laptop parts and PCIe boards keep their own names. NVIDIA cards use the CUDA board unless `machine.runtime` says Vulkan; AMD and Intel cards the Vulkan board; Apple chips the Metal board at the listed GPU core count at or below theirs. Split across cards, the slowest card sets the pace. Name a card the detector misses in `machine.gpus`.
- Cache size scales with context and streams. `machine.kv_cache` chooses f16 (2 bytes per value), q8_0 (34 bytes per 32 values) or q4_0 (18 bytes per 32 values), the ggml block layouts. Runtime overhead stays an allowance of 1 GiB per run.
- A rented or remote machine is described by the user in `machine.remote` (name, RAM, GPUs with memory and count, optional hourly price). It replaces local hardware for the analysis. Nothing is contacted.

Missing readings mean unknown. Disk space refers to the home volume. Runtime names indicate executables on the search path only; none is run, and no inference server is queried or started.

The JSON field `manifest_tags` checks only the six catalog tags under the default Ollama manifest directory in the current user's home. A manifest can be stale and does not prove that the weights are usable. A missing tag can also mean the server stores models elsewhere. The download allowance applies even when a manifest is present.

Existing downloads are listed by `detect()["inventory"]` from documented folders only: Ollama manifests (`~/.ollama/models`, or `OLLAMA_MODELS`), LM Studio (`~/.lmstudio/models`), the llama.cpp cache (`LLAMA_CACHE`, or the platform cache folder), and the Hugging Face hub cache. Files are listed and sized. Only Ollama manifests are read (as capped JSON); links are never followed and nothing is executed. The report shares those names if you share the report.

## Catalog evidence

The bundled catalog (`onism/data/catalog-2026-12-14.json`, with GGUF listings in `catalog-gguf-2026-12-14.json`) is rebuilt by `bench/catalog/build_catalog.py`. See the counts and the disagreement list in the file itself.

- **Roles** come from Hugging Face metadata: `pipeline_tag`, tags and `config.json` (for example a `vision_config`). A name hint such as "coder" counts only when the card also cites two benchmarks of that family; otherwise it is kept as `role_hints_unconfirmed`. Each role stores its evidence. The benchmark names a card cites are stored too, as claims by the card.
- **License** is the declared identifier, a pointer to the license text, and a coarse kind (`spdx-permissive`, `copyleft-or-restricted`, `custom-or-unspecified`). The restrictions themselves are not paraphrased: read the linked text.
- **Tool use** shows both the hosted listing flag and whether the chat template mentions tools. **Runtimes** list llama.cpp (a GGUF repository exists), MLX, ONNX and vLLM (safetensors plus an architecture named on the vLLM supported-models page), each with its evidence.
- **Quantized sizes** use the real file size of a GGUF conversion repository where one lists the model as its base (the three most downloaded are stored). Otherwise the size is an estimate from nominal bits per weight and the row says `estimate`.
- **Encoders**: embedding, reranking, classification, token classification and fill-mask models selected by a written rule (30-day downloads, permissive SPDX license, 8B parameters or fewer, not gated, English-targeted). Selection is by popularity, not quality. The screen counts weights at their stored precision plus 0.5 GiB; batch and sequence activations are not modeled.

## Price coverage

The snapshot includes GPT-5.1 through GPT-5.3 Codex routes, GPT-5.4, GPT-5.5, Gemini 3.1 Pro Preview and hosted Qwen3 Coder. Only base token pricing is used. At 272,000 input tokens for GPT-5.4 or GPT-5.5 and 200,000 for Gemini 3.1 Pro Preview, a higher price tier begins. These calls have unknown prices here unless you supply applicable contract rates. Refresh rejects changed tier boundaries. Some sources may apply other volume or geographic adjustments. Hosted Qwen listing terms describe access through the provider, separate from rights to download or redistribute weights.
