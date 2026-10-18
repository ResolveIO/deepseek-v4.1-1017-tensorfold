# DeepSeek V4.1 Flash 1017 + TensorFold on 2× NVIDIA DGX Spark

**Run `deepseek-v4.1-1017` locally on two DGX Sparks: EXL3 2.9 bpw,
TensorFold, CX7 tensor parallelism, four request slots, native images and an
OpenAI-compatible API.**

ResolveIO's working setup, measured on a real **2× DGX Spark / GB10** pair.
We use the **1017 checkpoint**, not the older V4.1 release. The 3.5-bpw pack
did not fit our two-node serving configuration; **2.9 bpw is the tested path**.
This is a deployment recipe and integration contribution, not a new model or engine.

## Measured speed

Same pair and existing 1017 2.9-bpw weights, short synthetic prompts,
temperature 0, thinking disabled for the benchmark:

| Workload | vLLM baseline, DSpark k=3 | TensorFold, retained live profile |
|---|---:|---:|
| Prose, single-stream decode | 21.51 tok/s | **44.85 tok/s** |
| TypeScript, single-stream decode | 36.57 tok/s | **79.67 tok/s** |
| Four mixed streams, aggregate including TTFT | 29.67 tok/s | **104.76 tok/s** |

**The 105 tok/s figure is aggregate throughput, not one user's decode rate.**
These are short runs, not an independent model-quality evaluation or a speed
guarantee. TensorFold used adaptive DSpark capped at five; the baseline used
fixed k=3. Warm qualification also measured 45.10 / 79.96 tok/s.
[Prompts, raw sanitized receipts and methodology →](benchmarks/README.md)

## What is included

- Pinned upstream Python TensorFold recipe and source/model provenance.
- Explicit download/build helpers; existing local assets can be reused.
- A shared-pool memory-accounting patch used by the working deployment.
- Rank-specific Engram packing, verification and dry-run-first launch scripts.
- A setup guide, troubleshooting notes and instructions for an AI setup agent.

This repository does **not** contain model weights, a prebuilt image, private
ResolveIO services or credentials. Fresh image creation can download a large
NVIDIA base image and Python dependencies. No script silently installs them.

## Start here

You need **two 128-GB NVIDIA DGX Sparks**, an operational CX7/RoCE link,
NVIDIA Container Toolkit/Docker, Git, Python 3 and sufficient local NVMe on both
nodes. Allow roughly **1 TB free per node** for a straightforward installation
that retains raw model, Engram source, packed tables, prepared caches, images
and sessions. Inspect the actual allocation before copying.

```bash
git clone https://github.com/ResolveIO/deepseek-v4.1-1017-tensorfold.git
cd deepseek-v4.1-1017-tensorfold
cp config/pair.example.json config/pair.json
# Edit actual local paths, CX7 NIC/HCA names and pair addresses.
```

Then follow **[SETUP.md](docs/SETUP.md)**: obtain/reuse assets → build/reuse image →
copy over CX7 → pack/check the correct Engram rank → preview launch → start worker
then head → verify. Each download step requires an explicit `--allow-downloads`.
For an AI assistant, use **[this copy/paste setup prompt](docs/AI_SETUP_PROMPT.md)**.

Once assets are ready, on the **worker Spark**:

```bash
./start.sh --rank 1          # inspect command first
./start.sh --rank 1 --apply
```

Then on the **head Spark**:

```bash
./start.sh --rank 0
./start.sh --rank 0 --apply
curl --fail http://127.0.0.1:8888/v1/models
```

Default API bind is loopback. Use a private network or an authenticated proxy
for remote clients; the engine endpoint itself is not a public authenticated service.

## Context and image support

The deployed profile configures a **1,048,576-token shared pool** and **four slots**.
Our client reserves **262,144 tokens per thread**; four threads share that pool.
The engine's configured maximum request context is 1,048,576, not four independent
1M-token allocations. Boot/health and four simultaneous short requests were verified;
**a full 1M-token prefill stress test was not performed**. Decode timings above were
recorded before the pool increase; they are not long-context throughput measurements.

Native image input, streamed text, a JSON response and a streamed tool call were
smoke-tested. This is not a comprehensive tool/vision quality score. There is no
native video-input claim in this kit.

## Credits — this stands on other people's work

- **[DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)** — the base model and 1017 checkpoint.
- **[Ash Hart / TensorFold](https://github.com/ashhart/TensorFold)** — the inference engine. [tensorfold.dev](https://tensorfold.dev/)
- **[Jay Leaton](https://github.com/jayleaton/deepseek-v41-tensorfold-spark)** — the DeepSeek TensorFold two-Spark integration, patches and preparation recipe used here. Our source pin deliberately retains its Python 0.6.0 path, not the newer Zig engine.
- **[Mia / MiaAI-Lab](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-EXL3-2x-DGX-Sparks)** — two-Spark serving groundwork, EXL3 layout and the separately fetched chat template.
- **[LibertAI / LibertAIDAI](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw)** — the **2.9-bpw weights actually used**.
- **[LakyFx](https://huggingface.co/LakyFx/DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw-TensorFold)** — related 1017 TensorFold quantization work. Its linked 3.5-bpw release targets TP3 and was marked incomplete when checked; those weights are **not** the source of our measured 2.9-bpw run.
- **[turboderp / ExLlamaV3](https://github.com/turboderp-org/exllamav3)** — EXL3, and NVIDIA for DGX Spark/CX7.

ResolveIO contributes this reproducible operations wrapper, shared-pool accounting
fix and local qualification receipts. See [NOTICE](NOTICE) for license boundaries.

## Validation and contributions

The live pair has been exercised; the downloadable clean-install path is documented
and locally checked but has **not** been rerun from empty disks. We reused existing
weights and a cached image, avoiding hundreds of GB of repeat downloads. A newly
built image must pass its own canaries and timing checks before claiming the same results.

Run the service-free wrapper checks with `python3 -m unittest discover -s tests -v`.
See [OPERATIONS.md](docs/OPERATIONS.md) for diagnosis and cleanup.
If reporting a problem, include hardware, source revisions, rank, sanitized error
and memory data; never attach tokens, private prompts or model files.

Sharing the local AI infrastructure we are building toward AICoder. Follow
**[ResolveIO](https://github.com/ResolveIO)** for measured improvements and usable recipes.
