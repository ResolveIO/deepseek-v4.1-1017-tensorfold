# AI-assisted setup contract

Read README.md, docs/SETUP.md, docs/OPERATIONS.md and provenance.json before operating.
Use the pinned Python TensorFold recipe, 1017 2.9-bpw weights, and 1017 Engram
sources. Do not substitute the older V4.1 checkpoint, a 3.5-bpw/TP3 pack, the newer
Zig/q28 engine, stock vLLM, or a cooperative overlay without a separate experiment.

1. Inventory both Sparks, CX7 interfaces, GPU owners, disk capacity and existing
   model/image/source caches read-only. Report what can be reused.
2. Ask the human before **any** source, dependency, image or weight download.
   Do not pass --allow-downloads on inferred permission. Show planned repos,
   revisions and sizes first. Local copies are preferred.
3. Work in new task-owned paths. Never stop a foreign model/service or erase an
   existing model, Engram pack, prepared rank cache, or Docker volume.
4. Use scripts/setup.py, pack.py and launch.py. Launch defaults to dry-run and
   docker --pull=never; starting a service requires --apply. Use rank-specific
   Engram and prepared directories. Verify packs before serving.
5. Keep the default HTTP bind local; remote access needs an authorized private
   interface or authenticated proxy. Never publish tokens or local/private logs.
6. Do not turn off memory admission, prune experts, use replay prefill, invent
   benchmark rates or claim 1M-long-prompt proof from boot capacity. Keep shared
   pool capacity distinct from per-request limits and client reservations.
7. Verify /health and /v1/models, then run a small text/tool/image check with the
   operator's approval. Benchmarks consume local inference capacity; schedule
   them only when the pair is free. Save receipts and report limitations.

Stop after the requested setup/verification stage. This public hardware recipe
does not inherit ResolveIO application QA, npm pinning or DSH release tasks.

<!-- resolveio-fixture-flags:v1 -->
## Environment flags and Mongo fixture flags

- Do not introduce environment-variable flags to toggle behavior unless the user specifically requests them. Standard runtime configuration, credentials, and deployment identity still belong in their existing configuration sources.
- Every persisted data fixture, including seeds, migrations, backfills, and corrections, must automatically run through the normal fixture loader in its intended environment and create its own uniquely keyed Mongo fixture flag once. Use an atomic upsert with `$setOnInsert` and a unique key, and skip completed work on later startups. Commit the flag and the repair in the same transaction when possible. For batched work, keep progress resumable and mark the flag complete only after verifying success. Failed work must remain retryable. An explicitly requested environment flag never replaces the Mongo fixture flag.
<!-- /resolveio-fixture-flags -->
