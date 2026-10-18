#!/usr/bin/env python3
"""Explicit source/model acquisition. Nothing downloads on import or launch."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
PINS = json.loads((ROOT / 'provenance.json').read_text())


def run(*args, **kw):
    subprocess.run([str(x) for x in args], check=True, **kw)


def sources():
    target = ROOT / 'upstream'
    if target.exists():
        raise SystemExit('upstream/ already exists. Reuse it or choose a new checkout; no automatic reset.')
    run('git', 'init', target)
    run('git', '-C', target, 'remote', 'add', 'origin', PINS['recipe']['url'])
    run('git', '-C', target, 'fetch', '--depth', '1', 'origin', PINS['recipe']['commit'])
    run('git', '-C', target, 'checkout', '--detach', PINS['recipe']['commit'])
    run('git', '-C', target, 'submodule', 'update', '--init', '--depth', '1', 'vendor/TensorFold')
    actual = subprocess.check_output(['git', '-C', str(target / 'vendor/TensorFold'), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != PINS['recipe']['tensorfold_submodule']:
        raise SystemExit('TensorFold submodule identity mismatch')
    for name, digest in PINS['recipe']['patches'].items():
        if hashlib.sha256((target / 'patches' / name).read_bytes()).hexdigest() != digest:
            raise SystemExit('Recipe patch checksum mismatch: ' + name)
    shutil.copy2(ROOT / 'patches/0003-resolveio-shared-pool.patch', target / 'patches')
    # The quantized checkpoint omits a Jinja template; use the same credited
    # template as the measured deployment, pinned independently from the engine.
    assets = target / 'resolveio-assets'
    assets.mkdir()
    pin = PINS['template']
    for source, dest in [(pin['path'], 'chat_template.jinja'), ('LICENSE', 'LICENSE.MiaAI-Lab')]:
        url = f"https://raw.githubusercontent.com/{pin['repo']}/{pin['commit']}/{source}"
        with urllib.request.urlopen(url, timeout=60) as response:
            (assets / dest).write_bytes(response.read())
    if hashlib.sha256((assets / 'chat_template.jinja').read_bytes()).hexdigest() != pin['sha256']:
        raise SystemExit('Pinned chat template checksum mismatch')
    print('Pinned recipe prepared, including the shared-pool accounting patch.')


def download(destination):
    if not shutil.which('hf'):
        raise SystemExit('Install the Hugging Face CLI first, with your own download approval.')
    destination = Path(destination).expanduser().resolve()
    run('hf', 'download', PINS['weights']['repo'], '--revision', PINS['weights']['download_revision'],
        '--local-dir', destination / 'model')
    run('hf', 'download', PINS['engram']['repo'], '--revision', PINS['engram']['revision'],
        '--include', *PINS['engram']['sha256'], 'config.json', 'model.safetensors.index.json',
        '--local-dir', destination / 'engram-src-1017')
    install_template(destination / 'model')
    print('Downloaded model and 1017 Engram sources. Run verify-engram before packing.')


def install_template(destination):
    destination = Path(destination).expanduser().resolve()
    if not destination.is_dir():
        raise SystemExit('Model destination must already exist')
    for name in ['chat_template.jinja', 'LICENSE.MiaAI-Lab']:
        source = ROOT / 'upstream/resolveio-assets' / name
        if not source.is_file():
            raise SystemExit('Run sources first (template is a separate, credited upstream download)')
        dest = destination / name
        if dest.exists() and dest.read_bytes() != source.read_bytes():
            raise SystemExit('Existing differing template/license preserved: ' + str(dest))
        shutil.copy2(source, dest)


def verify_engram(destination):
    for name, expected in PINS['engram']['sha256'].items():
        path = Path(destination).expanduser() / name
        digest = hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda: f.read(16 * 1024 * 1024), b''):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise SystemExit('1017 Engram hash mismatch: ' + name)
        print('SHA-256 OK:', name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['sources', 'download', 'build', 'verify-engram', 'template'])
    p.add_argument('--allow-downloads', action='store_true', help='Explicit approval for this invocation only')
    p.add_argument('--destination', default=str(ROOT / 'assets'))
    p.add_argument('--image', default='deepseek-1017-tensorfold:local')
    a = p.parse_args()
    if a.action not in ['verify-engram', 'template'] and not a.allow_downloads:
        p.error('This operation may download source, weights, images or dependencies. Add --allow-downloads only after approval.')
    if a.action == 'sources':
        sources()
    elif a.action == 'download':
        download(a.destination)
    elif a.action == 'verify-engram':
        verify_engram(a.destination)
    elif a.action == 'template':
        install_template(a.destination)
    else:
        if not (ROOT / 'upstream/patches/0003-resolveio-shared-pool.patch').is_file():
            p.error('Run sources first; patched upstream build context is absent')
        run('docker', 'build', '-f', 'docker/Dockerfile', '-t', a.image, '.', cwd=ROOT / 'upstream')


if __name__ == '__main__':
    main()
