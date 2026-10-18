# Operations and troubleshooting

## Known profile

Python TensorFold 0.6.0 + the two pinned DeepSeek patches, EXL3 2.9-bpw 1017,
TP=2 over CX7, four slots, fp8 KV, native images, thinking on for serving.
Full prefill and fp32 mHC are retained. Expert pruning and cooperative MoE are
off. DSpark depth is adaptive, capped at five by the tested engine/checkpoint.
Do not use speculative depths six/seven on this profile or substitute DFlash.

The shared KV pool is 1,048,576 token positions, not four times that. Client
reservations of 262,144 tokens per thread leave physical capacity shared across
active work; tokenized prompt, tool schemas, chat formatting, reasoning and
requested output all count against a request's model budget.

## Cached image with a qualified source overlay

Our measured setup reused a local cached TensorFold image with the existing
patched source mounted at `/candidate`, rather than rebuilding all dependencies.
To reuse **your own matching, qualified source tree**, add an optional
`"engine_source": "/absolute/path/to/src"` to each node in pair.json; that
directory must contain `tensorfold/__init__.py`. The wrapper mounts it read-only
and sets `PYTHONPATH=/candidate`.

Set `image` to your already local image tag/ID. Verify both nodes have the same
image identity and patched source identity, including the shared-pool patch.
Cached prepared caches must match this source/model/rank. A missing extension
must be built from locally present sources/dependencies, not silently fetched.
The repo does not provide the cached image, source tree or kernel binaries.

## Useful checks

```bash
docker logs --tail 100 deepseek-1017-tf-r0
docker logs --tail 100 deepseek-1017-tf-r1  # on worker
docker inspect --format '{{.RestartCount}} {{.State.Status}}' deepseek-1017-tf-r0
nvidia-smi
free -h
df -h
curl --fail http://127.0.0.1:8888/health
```

| Symptom | First check |
|---|---|
| KeyError `chat_template` | Install the pinned Mia template beside tokenizer_config.json; the quantized model omits it. Preserve its license. |
| Worker waits forever / NCCL failure | Check both actual CX7 interface/HCA names, rendezvous address, link state and matching rank launch settings. |
| Different image/source per rank | Compare image IDs and source manifests before launching. Avoid mutable-tag assumptions. |
| Budget says 4 × 1M allocations cannot fit | Confirm the shared-pool patch is in the engine actually imported, including stack.py and memory.py. Do not bypass admission. |
| First start takes much longer | Prepared rank cache and CUDA/Triton extension compilation may be cold. Check logs and free disk; do not repeatedly restart. |
| Engram header/row mismatch | Verify 1017 source SHA-256, rank and TP=2; never use old-checkpoint tables or the opposite rank. |
| Out of memory / low host margin | GB10 RAM is GPU memory. Identify other consumers, inspect actual pool and prepared caches. Lower capacity if needed, preserving admission. |
| Slower than the table | Compare the same prompt, thinking setting, stream count, warm/cold state, engine/source and decode-vs-TTFT metric. Shared load and long context differ. |
| Tool text instead of a tool call | Preserve sanitized response/request shape; verify model, native encoding and declared tool schema. Do not paper over failures with string parsing. |

## Stop only this deployment

First drain clients and get permission to interrupt their work. On each node:

```bash
./start.sh --rank 0 --stop        # preview
./start.sh --rank 0 --stop --apply
# On worker: --rank 1 instead
```

The wrapper checks its recipe label before stopping/removing that exact container.
It leaves weights, prepared/Engram caches, sessions and unrelated containers alone.
No `docker prune`, broad `pkill`, automatic model fallback or stop-on-error relay.

## Evidence limits

The short benchmark is a throughput observation. Text, tool, JSON and image
canaries establish the exercised paths only. Neither proves all tools, full
model quality, exact equivalence with vLLM, or a million-token prompt.
The cooperative overlay variants were not retained: they were slower in our
test and did not establish bit-exact equivalence. Current upstream engines may
improve on this pinned profile; test them separately and keep provenance.
