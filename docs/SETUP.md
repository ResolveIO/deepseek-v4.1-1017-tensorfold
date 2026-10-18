# Setup: 2× DGX Spark, DeepSeek V4.1 Flash 1017, TensorFold

Run operating commands on the Sparks, not a Mac. A Mac can be an SSH/API client.
Both GPUs must be free before launching this pair. Do not stop somebody else's
model to make room. The scripts never download weights or images at startup.

## 1. Inventory first

On both nodes check `uname -m` (aarch64), `nvidia-smi`, `docker info`,
`ibdev2netdev`, `ip -br addr`, `df -h`, `free -h` and `docker image ls`.
Identify the actual CX7 netdev and RoCE HCA per node. They can differ between
head and worker; do not copy head interface names blindly.

The example rendezvous address `10.0.0.1` is a placeholder for the **head's CX7
address**. Use the worker's CX7 address for copies. Docker uses host networking.
Keep rendezvous port 29571, its associated link ports and HTTP 8888 available on
this dedicated pair. The API is loopback-only by default.

Copy `config/pair.example.json` to `config/pair.json` and set both nodes' absolute
paths, NIC/HCA, head CX7 address and image. This private config is gitignored.
Keep a copy on both Sparks. Paths are local to each rank, not shared NFS paths.

## 2. Prepare the pinned source (small compared with weights)

Only after approving source downloads:

```bash
python3 scripts/setup.py sources --allow-downloads
```

This checks out the exact Jay Leaton recipe/submodule in `provenance.json`,
verifies its two engine patch hashes and adds `0003-resolveio-shared-pool.patch`.
It also fetches MiaAI-Lab's pinned Jinja template with its license. The quantized
1017 pack has no template; leaving it out breaks generic tokenizer initialization.
The engine retains its native DeepSeek request encoding.

An offline installation can copy a previously prepared `upstream/` directory
instead. Preserve upstream LICENSE/NOTICE files. Do not silently use upstream
`main`: it now also contains a different Zig/q28 serving path.

## 3. Reuse or obtain the right weights

Use the existing local **LibertAIDAI 1017 EXL3 2.9-bpw** tree if available.
There must be **43 safetensors shards**, tokenizer/config/index and the model's
vision/DSpark components. Raw quantized weights total about 211 GB decimal.
Engram needs the **1017 base** shards 47 and 48, another approximately 203 GB.
Do not use the older V4.1 Engram files; they changed in 1017.

Fresh download, only after approving roughly **414 GB plus metadata** and any
Hugging Face CLI installation separately:

```bash
python3 scripts/setup.py download --destination /srv/deepseek-1017 --allow-downloads
python3 scripts/setup.py verify-engram --destination /srv/deepseek-1017/engram-src-1017
```

The script requires an already installed `hf` CLI. It pins Hub revisions and
downloads only the two required base shards plus config/index. It does not fetch
the entire unquantized model. Verify-engram streams whole-file SHA-256 locally;
it can take time and disk bandwidth. Keep both source and download receipts.

For reused local weights, install only the already fetched template:

```bash
python3 scripts/setup.py template --destination /srv/deepseek-1017/model
```

No quantization, old-weight mixing or 3.5→2.9 conversion is performed. Our
benchmark files predate the publication-time Hub download pin; see provenance.json.

## 4. Image: reuse first, build if needed

The measured deployment reused a local TensorFold 0.6.0 image and mounted the
patched engine source. Its ID is recorded in provenance.json; the historical
local tag is **not a public image registry**. Do not try to pull that tag.

A ready local image must contain the pinned Python engine plus both upstream
patches and the shared-pool patch. For a fresh build, this command uses the pinned
upstream Dockerfile (NVIDIA PyTorch 26.07, xgrammar, transformers, etc.):

```bash
python3 scripts/setup.py build --image deepseek-1017-tensorfold:local --allow-downloads
```

This may download a **large base image and dependencies**; it is not an offline
command. We did not re-run a clean fresh build for this release. A build from
unpinned package ranges in the upstream Dockerfile may differ from the cached
measured image; check and qualify its actual package versions.

For an offline cached-image/source deployment matching our original method, see
[the operations guide](OPERATIONS.md#cached-image-with-a-qualified-source-overlay).

## 5. Copy to the worker over CX7

On the head, substitute your SSH user and worker CX7 address. Existing Docker
access/SSH configuration is required. These are **local network transfers**:

```bash
rsync -a --partial --append-verify /srv/deepseek-1017/model/ user@WORKER_CX7_IP:/srv/deepseek-1017/model/
rsync -a --partial --append-verify /srv/deepseek-1017/engram-src-1017/ user@WORKER_CX7_IP:/srv/deepseek-1017/engram-src-1017/
# Transfer this checkout, upstream/ and private pair.json too, or prepare matching copies.
docker save deepseek-1017-tensorfold:local | ssh user@WORKER_CX7_IP docker load
```

The image pipe restarts if interrupted; for resumable transfers, save to a local
tar, rsync it, then docker load on the worker. Allow extra disk space for that tar.
Compare image IDs, config hashes and the full indexed shard inventory on both
nodes. Whole-file weight hashes give stronger assurance than file sizes alone.

## 6. Pack each node's Engram rank, then verify

On the head use rank 0; on the worker use rank 1. The pinned TensorFold packer
copies the original FP8 rows/scales into rank-owned tables, without quantizing:

```bash
python3 scripts/pack.py --rank 0 --source /srv/deepseek-1017/engram-src-1017
python3 scripts/pack.py --rank 0 --source /srv/deepseek-1017/engram-src-1017 --apply
# On worker: same commands with --rank 1
```

Packing uses the already local image, `--pull=never` and `--network none`.
The script follows packing with the upstream header/sample-row check. Existing
nonempty output is preserved; verify it with `--check-only --apply`, or select
a fresh output directory for a damaged/incomplete pack. Verification is sampled
rows, not a whole packed-output cryptographic comparison.

Each node writes about 95 GiB of packed Engram. **Never use rank 0 tables for
rank 1.** Prepared model caches are also rank-specific. First launch writes
roughly another 95 GiB per node; allow time and space for it.

## 7. Preview, launch worker then head

```bash
# Worker
./start.sh --rank 1
./start.sh --rank 1 --apply
# Head
./start.sh --rank 0
./start.sh --rank 0 --apply
```

Launch validates local metadata/shard presence, checks for an occupied GPU and
requires a local image. Existing named containers are not replaced. Inspect
`docker logs --tail 80 deepseek-1017-tf-r1` / `-r0` while first-load preparation
runs. This does not drop host caches, edit network settings or kill other work.
It retains the upstream memory/admission guard.

## 8. Verify and connect

```bash
curl --fail http://127.0.0.1:8888/health
curl --fail http://127.0.0.1:8888/v1/models
curl --fail http://127.0.0.1:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-v4.1-Flash-EXL3","messages":[{"role":"user","content":"What is 17 + 25?"}],"max_tokens":64,"chat_template_kwargs":{"enable_thinking":false}}'
```

Point an OpenAI-compatible client at `http://HEAD:8888/v1` only after deliberately
configuring a private bind/proxy. No paid provider is involved. For clients on a
Mac, SSH forwarding is a simple option: `ssh -L 8888:127.0.0.1:8888 user@HEAD`.

For timing on an idle pair, run `python3 scripts/benchmark.py
http://127.0.0.1:8888 DeepSeek-v4.1-Flash-EXL3 my-run`. It sends six synthetic
requests and writes a JSON receipt under results/. Do not run it over active work.
