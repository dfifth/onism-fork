# Onism data credits

The MIT license covers the Onism code. The bundled task classifier contains learned statistics. Its training inputs and the benchmark sources have separate terms.

## Task classifier

- [Mostly Basic Python Problems (MBPP)](https://huggingface.co/datasets/google-research-datasets/mbpp/tree/4bb6404fdc6cacfda99d4ac4205087b89d32030c), Jacob Austin and colleagues, Google Research, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The training pipeline labels problem descriptions as coding requests.
- [CLINC150](https://huggingface.co/datasets/clinc/clinc_oos/tree/155b9c710419136e17307b80d0a13e68cd46b4ec), Stefan Larson and colleagues, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). The training pipeline selects small-talk intents and maps them to the conversation label.

The pipeline extracts features, fits a classifier and stores quantized weights. See the [classifier notes](docs/guides/TASKS.md#license-of-the-weights), [dataset revisions](bench/advisor/fetch.py) and the source license metadata in the bundled model. This release distributes only the default weights.

## Benchmark scores

[Epoch AI, Capabilities & benchmarking](https://epoch.ai/benchmarks), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Onism selects scores, matches model identifiers, normalizes values and pairs comparable results. The snapshot also uses results from Vectara, Berkeley Function Calling Leaderboard, tau-bench, Stanford HELM and NVIDIA RULER. The [benchmark source notes](bench/advisor_bench/README.md) identify each source, the recorded license and limitations of the license review. No endorsement is implied.

## People's votes

[LMArena, Arena leaderboard dataset](https://huggingface.co/datasets/lmarena-ai/leaderboard-dataset) (text, style control, latest split), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Onism keeps the rating, its 95% interval and the vote count of catalog models in a few categories of prompts, matches model names exactly and stores them in `onism/data/preference-votes-*.json`. The ratings are used only to cross-check an answer, never as a score. No endorsement is implied.

## Speed reference

The speeds in `onism/data/speed-reference-2026-12-18.json` and `bench/speed_check/cases.json` are results that contributors posted to three public discussions of the [llama.cpp](https://github.com/ggml-org/llama.cpp) project (MIT): [Apple Silicon](https://github.com/ggml-org/llama.cpp/discussions/4167), [CUDA](https://github.com/ggml-org/llama.cpp/discussions/15013) and [Vulkan](https://github.com/ggml-org/llama.cpp/discussions/10879), retrieved 2026-12-18. Onism keeps the device, the llama-bench pp512 and tg128 results and the commit each was run at, and leaves out who posted them.
