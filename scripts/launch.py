#!/usr/bin/env python3
"""One node/rank of the measured Python TensorFold profile. Dry-run by default."""
import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess

ROOT = Path(__file__).resolve().parents[1]
LABEL = 'io.resolveio.deepseek1017.recipe'


def runtime_env(defaults, rank, config):
    # Read only scalar environment assignments; never source/eval upstream shell.
    env = {}
    for line in defaults.splitlines():
        m = re.match(r'^((?:TF_DSV41_|GLM53_TF_|MALLOC_|MIMALLOC_)[A-Z0-9_]+)=(.*)', line)
        if m:
            v = shlex.split(m[2], comments=True)
            if v:
                env[m[1]] = v[0]
    for k in ['TF_DSV41_EXPERT_TOPP', 'TF_DSV41_EXPERT_MIN_K', 'TF_DSV41_EXPERT_RENORM', 'TF_DSV41_PF_DENSE_TABLE']:
        env.pop(k, None)
    node = config['nodes'][rank]
    env.update(TF_DSV41_PREFILL='full', TF_DSV41_MHC_FN='fp32', TF_DSV41_IMAGES='native',
               TF_DSV41_BIAS_VL='/model', TF_DSV41_THINKING='1',
               TF_DSV41_POOL_TOKENS=str(config['pool_tokens']),
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
               TENSORFOLD_NO_UPDATE_CHECK='1', TORCH_EXTENSIONS_DIR='/cache/torch_extensions',
               TRITON_CACHE_DIR='/cache/triton', CUDA_CACHE_PATH='/cache/nv/ComputeCache',
               MAX_JOBS='2', PYTHONDONTWRITEBYTECODE='1',
               NCCL_SOCKET_IFNAME=node['interface'], GLOO_SOCKET_IFNAME=node['interface'],
               NCCL_IB_HCA=node['hca'], NCCL_IB_GID_INDEX='3', NCCL_BUFFSIZE='1048576',
               NCCL_LL128_BUFFSIZE='262144', NCCL_PROTO='^LL128', NCCL_MAX_NCHANNELS='8',
               NCCL_IB_DISABLE='0', NCCL_IB_ROCE_VERSION_NUM='2', NCCL_NET='IB',
               NCCL_NET_PLUGIN='none', NCCL_NVLS_ENABLE='0', NCCL_CUMEM_ENABLE='0',
               NCCL_IB_MERGE_NICS='0', NCCL_DEBUG='INFO', NCCL_CROSS_NIC='0')
    return env


def validate(c):
    if len(c['nodes']) != 2 or not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]*', c['name']):
        raise ValueError('Expected exactly two nodes and a simple Docker container name')
    for k in ['context', 'pool_tokens', 'parallel', 'max_tokens', 'port', 'master_port']:
        if type(c[k]) is not int or c[k] < 1:
            raise ValueError(k + ' must be a positive integer')
    for n in c['nodes']:
        for k in ['model', 'engram', 'prepared', 'state', 'cache']:
            if not Path(n[k]).is_absolute() or ':' in n[k] or ',' in n[k] or '\n' in n[k]:
                raise ValueError(k + ' must be an absolute local Docker-bind path without colon/comma/newline')
        for k in ['interface', 'hca']:
            if not n[k] or 'REPLACE' in n[k]:
                raise ValueError('Set the actual CX7 ' + k + ' for each node')


def command(c, rank, defaults):
    validate(c)
    n = c['nodes'][rank]
    args = ['docker', 'run', '--pull=never', '--name', f"{c['name']}-r{rank}",
            '--label', LABEL + '=' + c['name'], '-d', '--restart', 'unless-stopped',
            '--gpus', 'all', '--ipc=host', '--network', 'host', '--device', '/dev/infiniband',
            '--ulimit', 'memlock=-1', '--cap-add', 'IPC_LOCK',
            '--log-opt', 'max-size=30m', '--log-opt', 'max-file=2']
    for key, dst in [('model', '/model:ro'), ('engram', '/engram:ro'), ('prepared', '/prepared'),
                     ('state', '/state'), ('cache', '/cache')]:
        args += ['-v', n[key] + ':' + dst]
    args += ['-v', str(Path(n['state']) / 'sessions') + ':/sessions']
    env = runtime_env(defaults, rank, c)
    if n.get('engine_source'):
        source = Path(n['engine_source'])
        if not source.is_absolute() or ':' in str(source):
            raise ValueError('engine_source must be an absolute local source directory')
        args += ['-v', str(source) + ':/candidate:ro']
        env['PYTHONPATH'] = '/candidate'
    for k, v in sorted(env.items()):
        args += ['-e', k + '=' + v]
    args += ['--entrypoint', 'python', c['image'], '-m', 'tensorfold', 'serve', '/model',
             '--tp', '2', '--rank', str(rank), '--master', c['master'], '--master-port', str(c['master_port']),
             '--context', str(c['context']), '--parallel', str(c['parallel']), '--kv-dtype', 'fp8', '--no-update-check']
    if rank == 0:
        args += ['--host', c['host'], '--port', str(c['port']), '--name', c['model_name'], '--max-tokens', str(c['max_tokens'])]
    return args


def preflight(c, rank):
    n = c['nodes'][rank]
    if n.get('engine_source') and not (Path(n['engine_source']) / 'tensorfold/__init__.py').is_file():
        raise ValueError('engine_source must contain the qualified tensorfold package')
    subprocess.run(['docker', 'image', 'inspect', c['image']], check=True, stdout=subprocess.DEVNULL)
    for file in ['config.json', 'model.safetensors.index.json', 'tokenizer.json', 'chat_template.jinja']:
        if not (Path(n['model']) / file).is_file():
            raise ValueError('Model metadata missing: ' + file + '; see docs/SETUP.md')
    # Reject partial copies using the authoritative weight map before allocating GPU memory.
    model = Path(n['model'])
    index = json.loads((model / 'model.safetensors.index.json').read_text())
    shards = set(index['weight_map'].values())
    if len(shards) != 43 or any(Path(s).name != s or not (model / s).is_file() for s in shards):
        raise ValueError('Expected all 43 indexed 1017 2.9-bpw safetensors shards')
    for layer in [1, 14]:
        if not (Path(n['engram']) / f'engram-l{layer}-r{rank}of2.bin').is_file():
            raise ValueError('Missing rank-specific Engram shard; run pack + check first')
    # Never stop another GPU workload to make this launch succeed.
    busy = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True)
    if any(line.strip().isdigit() for line in busy.splitlines()):
        raise ValueError('GPU already has compute processes. Drain its owner before starting a model.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=ROOT / 'config/pair.json')
    p.add_argument('--rank', type=int, choices=[0, 1], required=True)
    p.add_argument('--apply', action='store_true', help='Actually launch; otherwise only print the Docker command')
    p.add_argument('--stop', action='store_true', help='Stop/remove only this recipe-labeled rank; also requires --apply')
    a = p.parse_args()
    c = json.loads(a.config.read_text())
    validate(c)
    name = f"{c['name']}-r{a.rank}"
    if a.stop:
        if not a.apply:
            print('Would stop recipe-owned container:', name)
            return
        out = subprocess.check_output(['docker', 'inspect', '--format', '{{json .Config.Labels}}', name], text=True)
        if json.loads(out).get(LABEL) != c['name']:
            raise ValueError('Container does not belong to this recipe; preserved')
        subprocess.run(['docker', 'stop', '--time', '60', name], check=True)
        subprocess.run(['docker', 'rm', name], check=True)
        return
    defaults = (ROOT / 'upstream/config/prod.env.example').read_text()
    args = command(c, a.rank, defaults)
    if not a.apply:
        print(shlex.join(args))
        return
    preflight(c, a.rank)
    n = c['nodes'][a.rank]
    for key in ['prepared', 'state', 'cache']:
        Path(n[key]).mkdir(parents=True, exist_ok=True)
    (Path(n['state']) / 'sessions').mkdir(exist_ok=True)
    subprocess.run(args, check=True)


if __name__ == '__main__':
    main()
