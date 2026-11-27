"""Measurement and provenance rules shared by HPCM experiments."""

import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess

UPSTREAM_COMMIT = 'd37e2b3dc06f0400f5b0b0527578ef4d78bf5b36'


def native_provenance(paths: dict[str, Path], build_info: Path) -> dict:
    extensions = {name: {'path': str(path.resolve()), 'sha256': sha256_file(path)}
                  for name, path in paths.items()}
    build = json.loads(build_info.read_text()) if build_info.is_file() else None
    if build is not None:
        actual = {name: value['sha256'] for name, value in extensions.items()}
        if build.get('extension_sha256') != actual:
            raise RuntimeError('Native binaries do not match their build metadata')
    return {'extensions': extensions, 'build': build}


def summarize_ms(samples: list[float]) -> dict:
    if not samples or any(not math.isfinite(x) or x < 0 for x in samples):
        raise ValueError('Timing samples must be nonempty, finite, and nonnegative')
    ordered = sorted(samples)
    position = 0.95 * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    p95 = ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)
    return {'repeats': len(samples), 'median_ms': statistics.median(samples), 'p95_ms': p95}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_upstream(path: Path, expected_commit: str = UPSTREAM_COMMIT) -> str:
    def git(*args):
        return subprocess.check_output(['git', '-C', str(path), *args], text=True, stderr=subprocess.PIPE).strip()
    try:
        actual = git('rev-parse', 'HEAD')
        dirty = git('status', '--porcelain', '--untracked-files=all')
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(f'Cannot read upstream Git provenance at {path}') from error
    if actual != expected_commit:
        raise RuntimeError(f'Upstream revision is {actual}; expected {expected_commit}')
    if dirty:
        raise RuntimeError(f'Upstream source is modified: {dirty}')
    return actual
