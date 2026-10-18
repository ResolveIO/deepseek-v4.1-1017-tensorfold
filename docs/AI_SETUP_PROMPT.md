# Paste this into your coding/SSH assistant

> Set up https://github.com/ResolveIO/deepseek-v4.1-1017-tensorfold on my
> **2× NVIDIA DGX Spark** pair. Use DeepSeek V4.1 Flash **1017 EXL3 2.9 bpw**,
> the pinned Python TensorFold recipe, and the 1017 Engram source. Read the
> repository's AGENTS.md, README, SETUP and OPERATIONS guides and provenance.json.
>
> Start with read-only inventory on both nodes. Determine the real CX7 NIC/HCA
> names and addresses, GPU ownership, free NVMe/RAM, Docker support and cached
> weights/images/sources. Reuse local assets and copy over CX7 where possible.
> Tell me the plan, node-specific paths and all proposed downloads with sizes
> before running any download/build step. Ask for explicit download approval;
> do not assume permission from this prompt. Do not stop existing workloads.
>
> Use the repository scripts instead of inventing another model/launch path.
> Prepare the pinned sources, verify hashes, create my private pair.json,
> prepare/check rank-specific Engram, inspect both dry-run Docker commands,
> then launch worker before head once both GPUs are free and I authorize it.
> Keep the API private. Preserve licenses and never print credentials.
>
> After startup verify model identity, health, all four slots and configured
> shared-pool capacity. With approval, run small text/tool/image canaries and
> the documented timing script on an idle pair. Save sanitized results and
> clearly distinguish solo decode, aggregate throughput and TTFT. Do not claim
> a 1M-token stress test unless you actually perform it with authorization.
> Report how to connect, stop and restart only this deployment, and any
> differences from the measured image/source profile.
