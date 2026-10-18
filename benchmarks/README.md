# Measurements: local 1017 / 2× DGX Spark qualification

Observed October 17–18, 2026, on one CX7-connected TP=2 pair. Existing
LibertAIDAI 1017 2.9-bpw weights were reused for all variants. The benchmark
script and sanitized receipts are included; no private prompts or credentials.

| File | Purpose |
|---|---|
| vllm-stock-1017-k3.json | Stock baseline, fixed DSpark k=3 |
| tensorfold-full-unpruned.json | First full-prefill/unpruned TensorFold observation |
| tensorfold-full-unpruned-warm.json | Warm TensorFold repeat |
| tensorfold-live-native.json | Retained TensorFold profile, native images enabled |
| capacity.json | Later 1M shared-pool boot/health + short concurrent request evidence |

`scripts/benchmark.py` sends one prose and one TypeScript prompt sequentially,
then prose/code/prose/code concurrently. Each solo request is capped at 400
output tokens; concurrent requests at 256 each. Temperature 0, thinking disabled.
It requires SSE [DONE], first/last content and provider usage.

- Solo decode = `(completion_tokens - 1) / (last_content_time - first_content_time)`.
- TTFT = first visible content minus request start.
- Aggregate = total four-stream completion tokens / total concurrent wall time,
  **including TTFT**. This is not steady-state per-stream decode.

The first TensorFold four-stream observation was 79.96 tok/s aggregate; the
warm repeat 103.99; retained native-image profile 104.76. The README reports
the retained profile and includes the earlier receipts rather than only a peak.
Caching/boot warmth can affect the short runs. Prompts are identical between
variants, but outputs differ; this is not a controlled quality comparison.

Baseline TTFT was 9.436 s prose / 4.241 s code; retained profile 0.326 / 0.328 s.
Do not extrapolate those short-prompt timings to long prompts. DSpark policies
also differ: fixed three drafts in vLLM versus adaptive up to five in TensorFold.

These speed measurements used the earlier capacity configuration. The later
configuration is a 1,048,576-token shared pool and four slots with 262,144-token
client reservations; capacity.json records boot/health and peak four short
requests. It does **not** contain a full million-token prefill run.

The download pin in provenance.json was resolved when this guide was published.
The pre-existing measured weight tree was checked by model/shard inventory,
matching metadata and byte sizes across ranks, without rehashing all 211 GB or
comparing every file with the publication-time Hub revision. Do not claim a
whole-file-verified clean download benchmark from these records.

To reproduce on an idle pair (six inference requests):

```bash
python3 scripts/benchmark.py http://127.0.0.1:8888 DeepSeek-v4.1-Flash-EXL3 my-run
```

It writes `results/benchmark-my-run.json`. Repeat warm/cold conditions explicitly.
The original benchmark SHA-256 was
`7486e7982e938b2c4b6a69f67e94c6d659975bb635904f70aa6186d61ffa6d1d`;
the public copy changes only output placement/label validation, not prompts,
timing or request counts. No benchmark was rerun just to create this repository.
