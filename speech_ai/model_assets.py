"""Pinned PersonaPlex and Audio2Emotion releases and local byte verification."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat


PERSONAPLEX_RELEASE = ('nvidia/personaplex-7b-v1', 'fdaf4090a61cb315c138a1faee287ffd6c716309')
PERSONAPLEX_LM = {'model.safetensors': (16742874000, 'sha256',
                                     'db1290db583cdaa6cb4de444ed279e0b586ca2a372b41434b07a7461c8c0e2f4')}
A2E_RELEASE = ('nvidia/Audio2Emotion-v3.0', '1d970c078fe59bb9a6794883e7e3b6ed163b51c0')
A2E_RUNTIME_ASSETS = {
    'network_info.json': (133, 'git_blob_sha1', 'a26881d9dc59436d011ad9a980e4122e2a0623a2'),
    'model_config.json': (626, 'git_blob_sha1', '9d928e4a82a293a97bc477c967ce91e3154f0b7c'),
    'network.onnx': (1271612360, 'sha256', '2bd0ca8daa55d247b362d7faa09e077d40099fbd9c9987e4fb8e4c958a6741b4'),
}
A2E_LICENSE = {'LICENSE': (9936, 'git_blob_sha1', 'b39522f9c66ab93fa325eebfdc7d82158f366e3c')}


def _identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _digest(path, identity, algorithm):
    with path.open('rb') as stream:
        if _identity(os.fstat(stream.fileno())) != identity:
            raise ValueError(f'{path}: file changed before verification')
        if algorithm == 'git_blob_sha1':
            hash_fn = hashlib.sha1(f'blob {identity[2]}\0'.encode(), usedforsecurity=False)
        elif algorithm == 'sha256':
            hash_fn = hashlib.sha256()
        else:
            raise ValueError(f'Unsupported release digest algorithm {algorithm}')
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            hash_fn.update(block)
        if _identity(os.fstat(stream.fileno())) != identity:
            raise ValueError(f'{path}: file changed during verification')
    return hash_fn.hexdigest()


def verify_asset(path, pin):
    """Check release size and identity before handing the artifact to a model runtime."""
    path = Path(path).resolve(strict=True)
    info = path.stat()
    size, algorithm, expected = pin
    if not stat.S_ISREG(info.st_mode) or info.st_size != size:
        raise ValueError(f'{path}: expected a regular release file of {size} bytes')
    if _digest(path, _identity(info), algorithm) != expected:
        raise ValueError(f'{path}: {algorithm} differs from the pinned release')
    return {'bytes': size, algorithm: expected}


def verify_a2e(directory, *, include_license=False):
    path = Path(directory)
    pins = {**A2E_RUNTIME_ASSETS, **(A2E_LICENSE if include_license else {})}
    missing = [name for name in pins if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(f'Audio2Emotion v3.0: missing {", ".join(missing)} in {path}')
    return {'repo': A2E_RELEASE[0], 'revision': A2E_RELEASE[1],
            'files': {name: verify_asset(path / name, pin) for name, pin in pins.items()}}


def main():
    from argparse import ArgumentParser

    p = ArgumentParser(description=__doc__)
    p.add_argument('model', choices=('personaplex', 'a2e'))
    p.add_argument('path', type=Path, help='Authorized local LM weight file or A2E model directory')
    a = p.parse_args()
    if a.model == 'personaplex':
        metadata = {'repo': PERSONAPLEX_RELEASE[0], 'revision': PERSONAPLEX_RELEASE[1],
                    'files': {'model.safetensors': verify_asset(a.path, PERSONAPLEX_LM['model.safetensors'])}}
    else:
        metadata = verify_a2e(a.path, include_license=True)
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
