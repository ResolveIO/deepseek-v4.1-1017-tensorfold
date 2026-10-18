#!/usr/bin/env python3
"""Run the pinned TensorFold Engram packer, then verify its rank-specific output."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rank', type=int, choices=[0, 1], required=True)
    p.add_argument('--config', type=Path, default=ROOT / 'config/pair.json')
    p.add_argument('--source', type=Path, required=True, help='Local 1017 source shards + index + config')
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--apply', action='store_true', help='Actually pack/check; otherwise show commands')
    a = p.parse_args()
    c = json.loads(a.config.read_text())
    node = c['nodes'][a.rank]
    recipe = ROOT / 'upstream/scripts/pack_engram.py'
    if not recipe.is_file():
        p.error('Run setup.py sources first')
    args = ['docker', 'run', '--rm', '--pull=never', '--network', 'none',
            '-v', str(a.source.resolve()) + ':/src:ro',
            '-v', str(Path(node['model']).resolve()) + ':/model:ro',
            '-v', str(recipe.parent) + ':/recipe:ro',
            '-v', str(Path(node['engram']).resolve()) + ':/engram',
            '--entrypoint', 'python', c['image'], '/recipe/pack_engram.py',
            '--src', '/src', '--config', '/model/config.json', '--rank', str(a.rank), '--world', '2']
    commands = ([args + ['--out', '/engram']] if not a.check_only else []) + [args + ['--check', '/engram']]
    if a.apply:
        # Never overwrite existing output on an implicit retry: verify it instead.
        existing = Path(node['engram'])
        if not a.check_only and existing.exists() and any(existing.iterdir()):
            p.error('Engram output is not empty; use --check-only, or choose a fresh output directory')
        existing.mkdir(parents=True, exist_ok=True)
        for cmd in commands:
            subprocess.run(cmd, check=True)
    else:
        for cmd in commands:
            print(shlex.join(cmd))


if __name__ == '__main__':
    main()
