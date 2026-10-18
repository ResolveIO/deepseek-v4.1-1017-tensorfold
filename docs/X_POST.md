# Launch post

DeepSeek V4.1 Flash 1017 on 2× NVIDIA DGX Spark 🚀

TensorFold + 2.9-bpw EXL3, measured locally:
~80 tok/s code
~45 tok/s prose
~105 tok/s aggregate across 4 streams

Setup guide + receipts:
https://github.com/ResolveIO/deepseek-v4.1-1017-tensorfold

#DeepSeek #DGXSpark #TensorFold

---

## Suggested first reply: credit the builders

Credit to DeepSeek, Ash Hart / TensorFold, Jay Leaton, MiaAI-Lab, LibertAI and LakyFx for the work this builds on.

Our measured setup uses LibertAI's 1017 2.9-bpw weights. LakyFx's related 3.5-bpw TensorFold project is credited separately in the repo.

## Suggested second reply: measurement scope and why follow

These are short-prompt measurements with thinking off—not long-context speed claims. Solo decode and four-stream aggregate are separate metrics.

We're sharing working local-AI recipes as we build toward AICoder. More tests and setup improvements to come.

The draft is intentionally not posted automatically. Check figures/credits when
posting; avoid tagging unverified X handles. Main post fits a standard X post
under URL-shortening counting; Unicode display rules can differ by client.
