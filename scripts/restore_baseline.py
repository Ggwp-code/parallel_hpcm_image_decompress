"""Restore or verify exact real-photo fixtures from the local evidence archive.

Uses only the standard library. Never restores source over a newer revision and
never overwrites an existing file with different bytes.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def restore(root, bundle, verify_only):
    inventory = json.loads((ROOT / 'docs/baselines/2026-11-06-foundation.json').read_text())['evidence_archive']
    archive = bundle / Path(inventory['path']).name
    if digest(archive) != inventory['sha256']:
        raise ValueError('Evidence archive checksum differs from the tracked inventory')
    root = root.resolve()
    expected = {item['path']: item for item in inventory['members']}
    missing = set()
    for name, item in expected.items():
        path = root / name
        if not path.resolve().is_relative_to(root):
            raise ValueError(f'Restore destination points outside root: {name}')
        if path.is_symlink():
            raise ValueError(f'Restore destination is a symlink: {name}')
        if path.exists():
            if not path.is_file() or path.stat().st_size != item['bytes'] or digest(path) != item['sha256']:
                raise ValueError(f'Existing file differs from the baseline: {name}')
        else:
            missing.add(name)
    if verify_only:
        if missing:
            raise ValueError(f'{len(missing)} required baseline files are missing; run without --verify-only to restore')
        return {'files': len(expected), 'restored': 0, 'verified': True}
    with tarfile.open(archive, 'r:gz') as source:
        members = source.getmembers()
        if len(members) != len(expected) or {item.name for item in members} != set(expected):
            raise ValueError('Archive members differ from the tracked inventory')
        for item in members:
            if not item.isfile() or item.size != expected[item.name]['bytes']:
                raise ValueError('Unexpected archive member type or size')
        for item in members:
            if item.name not in missing:
                continue
            path = root / item.name
            path.parent.mkdir(parents=True, exist_ok=True)
            # Exclusive creation also protects against a newly created user file.
            output = path.open('xb')
            try:
                with output, source.extractfile(item) as stream:
                    shutil.copyfileobj(stream, output)
                if digest(path) != expected[item.name]['sha256']:
                    raise ValueError(f'Restored bytes differ from the inventory: {item.name}')
            except BaseException:
                path.unlink(missing_ok=True)
                raise
    return {'files': len(expected), 'restored': len(missing), 'verified': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--bundle', type=Path, default=ROOT / 'artifacts/baselines/hpcm-foundation-2026-11-06')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    try:
        print(json.dumps(restore(args.root, args.bundle, args.verify_only)))
    except (OSError, ValueError, tarfile.TarError) as error:
        parser.exit(2, f'restore-baseline: {error}\n')


if __name__ == '__main__':
    main()
