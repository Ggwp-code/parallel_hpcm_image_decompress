"""Acquire and verify separate research assets; never modify baseline assets.

Run with .venv/bin/python scripts/prepare_research_assets.py --download.
All new hashes are computed locally, not claimed as publisher checksums.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import zipfile

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = ROOT / 'docs/research-assets.json'
EVIDENCE = ROOT / 'results/research-assets-20261111'
README_URL = 'https://raw.githubusercontent.com/lyq133/LIC-HPCM/master/README.md'
TECNICK_URL = 'https://downloads.sourceforge.net/project/testimages/OLD/OLD_SAMPLING/testimages.zip'
TECNICK_PUBLISHED_SHA256 = '2f536fb8f892ce57f5c138adf52ec441c3fd388a1247d5f77349bd07bf89298a'
TECNICK_DIR = ROOT / 'data/tecnick-research'


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def checkpoint_records(readme):
    records = []
    architecture = None
    for line in readme.splitlines():
        if line == 'HPCM-Base models:':
            architecture = 'HPCM_Base'
        elif line == 'HPCM-Large models:':
            architecture = 'HPCM_Large'
        if line.startswith('|') and architecture:
            matches = re.findall(r'\|\s*([0-9.]+)\s*\|\s*(MSE|MS-SSIM)\s*\|\s*\[Link\]\(([^)]+)\)', line)
            for rate, metric, url in matches:
                records.append(make_record(architecture, metric.lower(), rate, url, 'core'))
    for architecture, rate, file_id in [
        ('HPCM_Phi_Context', '0.013', '1DgH0GQwt4OGQI8EZBxYyucC25yHQv69Q'),
        ('HPCM_1B', '0.0483', '1dTtSoIMgyuZ2SYXZz9BrMfN-9m-NH6wM'),
    ]:
        if file_id not in readme:
            raise RuntimeError(f'Ancillary release not found in official README: {architecture}')
        records.append(make_record(architecture, 'mse', rate, f'https://drive.google.com/file/d/{file_id}/view', 'ancillary'))
    if len([r for r in records if r['scope'] == 'core']) != 24:
        raise RuntimeError('Expected exactly 24 core official release links')
    return records


def make_record(architecture, metric, rate, url, scope):
    name = f'{architecture.lower().replace("_", "-")}-{metric}-{rate}'
    path = f'checkpoints/research-hpcm/{name}.pth.tar'
    if name == 'hpcm-base-mse-0.0067':
        path = 'checkpoints/hpcm-base-mse-0.0067.pth.tar'
    return dict(id=name, family='hpcm', architecture=architecture, metric=metric,
                **{'lambda': rate}, path=path, sha256=None, source_url=url,
                status='missing', scope=scope)


def verify_checkpoint(record, previous=None):
    path = ROOT / record['path']
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open('rb') as stream:
        magic = stream.read(16)
    if path.stat().st_size < 1_000_000 or not (magic.startswith(b'PK\x03\x04') or magic.startswith(b'\x80')):
        raise RuntimeError(f'Invalid checkpoint payload (HTML/short/non-PyTorch): {path}')
    if magic.startswith(b'PK\x03\x04'):
        with zipfile.ZipFile(path) as zipped:
            if not any(name.endswith('/data.pkl') for name in zipped.namelist()):
                raise RuntimeError(f'ZIP lacks PyTorch state metadata: {path}')
            bad = zipped.testzip()
            if bad is not None:
                raise RuntimeError(f'Checkpoint ZIP checksum failed: {bad}')
    else:
        import torch
        torch.load(path, map_location='cpu', weights_only=True)
    digest = sha256(path)
    if previous and previous.get('sha256') and digest != previous['sha256']:
        raise RuntimeError(f'Previously recorded checkpoint digest changed: {path}')
    if record['id'] == 'hpcm-base-mse-0.0067':
        baseline_ref = json.loads((ROOT / 'docs/baseline-reference.json').read_text())
        artifact_path = ROOT / 'docs/artifact-manifest.json'
        if sha256(artifact_path) != baseline_ref['sha256']['docs/artifact-manifest.json']:
            raise RuntimeError('Preserved baseline artifact manifest changed')
        pinned = next(a for a in json.loads(artifact_path.read_text())['artifacts'] if a['path'] == record['path'])
        if digest != pinned['sha256']:
            raise RuntimeError('Preserved baseline checkpoint digest mismatch')
        record['reused_preserved_baseline'] = True
    record.update(status='ready', sha256=digest, bytes=path.stat().st_size,
                  hash_provenance='locally computed SHA-256',
                  validation='PyTorch archive structure and CRC (legacy: weights_only CPU load), SHA-256; model compatibility requires evaluation')
    record.pop('error', None)
    return record


def acquire_checkpoint(record, previous, download):
    try:
        path = ROOT / record['path']
        if not path.exists() and download:
            if record['id'] == 'hpcm-base-mse-0.0067':
                raise RuntimeError('Baseline missing: refusing to replace it')
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(path.suffix + '.part')
            command = [sys.executable, '-m', 'gdown', '--continue', '--no-cookies', '--quiet', '--fuzzy', record['source_url'], '-O', str(partial)]
            subprocess.run(command, check=True, timeout=7200)
            probe = dict(record, path=str(partial.relative_to(ROOT)))
            verify_checkpoint(probe, previous)
            partial.rename(path)
        return verify_checkpoint(record, previous)
    except Exception as exc:
        # Keep the frozen digest: a failed run must not let a changed file pass next time.
        record.update(status='failed' if download or (ROOT / record['path']).exists() else 'missing', error=str(exc),
                      sha256=(previous or {}).get('sha256'))
        return record


def existing_dataset(manifest_path, count):
    source = ROOT / manifest_path
    manifest = json.loads(source.read_text())
    records = manifest['images']
    if len(records) != count or len({r['path'] for r in records}) != count:
        raise RuntimeError(f'Incomplete dataset manifest: {manifest_path}')
    for record in records:
        path = ROOT / record['path']
        if sha256(path) != record['sha256']:
            raise RuntimeError(f'Dataset hash mismatch: {path}')
        with Image.open(path) as image:
            image.load()
            if list(reversed(image.size)) != record['hw']:
                raise RuntimeError(f'Dataset dimensions mismatch: {path}')
    return dict(status='ready', manifest_path=manifest_path, manifest_sha256=sha256(source),
                image_count=count, selection='all manifest entries, original supplied resolution; no crop or subset')


def tecnick_dataset(download):
    TECNICK_DIR.mkdir(parents=True, exist_ok=True)
    archive = TECNICK_DIR / 'testimages.zip'
    partial = TECNICK_DIR / 'testimages.zip.part'
    if not archive.exists():
        if not download:
            raise FileNotFoundError(archive)
        if not partial.exists() or not zipfile.is_zipfile(partial):
            subprocess.run(['curl', '-fL', '-C', '-', '--max-time', '3600', '--silent', '--show-error', TECNICK_URL, '-o', str(partial)], check=True)
        if not zipfile.is_zipfile(partial):
            raise RuntimeError('Tecnick download is not a ZIP archive; refusing HTML/error payload')
        if sha256(partial) != TECNICK_PUBLISHED_SHA256:
            raise RuntimeError('Tecnick download differs from published SHA-256; not promoted')
        partial.rename(archive)
    manifest_path = TECNICK_DIR / 'manifest.json'
    old = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    digest = sha256(archive)
    if digest != TECNICK_PUBLISHED_SHA256:
        raise RuntimeError('Tecnick archive differs from SHA-256 published on SourceForge download page')
    if old and digest != old['archive_sha256']:
        raise RuntimeError('Previously recorded Tecnick archive hash changed')
    records = []
    with zipfile.ZipFile(archive) as zipped:
        members = sorted(m for m in zipped.namelist() if re.fullmatch(r'RGB_OR_1200x1200_\d{3}\.png', Path(m).name))
        expected = {f'RGB_OR_1200x1200_{i:03d}.png' for i in range(1, 101)}
        if len(members) != 100 or {Path(m).name for m in members} != expected:
            raise RuntimeError(f'Tecnick original benchmark must contain all 100 named images, found {len(members)}')
        for member in members:
            content = zipped.read(member)
            path = TECNICK_DIR / 'RGB_OR_1200x1200' / Path(member).name
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists() and path.read_bytes() != content:
                raise RuntimeError(f'Existing Tecnick image differs from archive: {path}')
            if not path.exists():
                path.write_bytes(content)
            with Image.open(path) as image:
                image.load()
                if image.size != (1200, 1200) or image.mode != 'RGB':
                    raise RuntimeError(f'Unexpected Tecnick dimensions or mode: {path}')
            records.append(dict(path=str(path.relative_to(ROOT)), member=member,
                                sha256=hashlib.sha256(content).hexdigest(), bytes=len(content), hw=[1200, 1200], mode='RGB'))
        license_members = [m for m in zipped.namelist() if any(x in Path(m).name.lower() for x in ['license', 'readme', 'copying'])]
        for member in license_members:
            path = TECNICK_DIR / 'archive-documents' / Path(member).name
            path.parent.mkdir(parents=True, exist_ok=True)
            content = zipped.read(member)
            if path.exists() and path.read_bytes() != content:
                raise RuntimeError(f'Existing archive documentation differs: {path}')
            path.write_bytes(content)
    manifest = dict(dataset='Tecnick TESTIMAGES original RGB_OR_1200x1200 benchmark',
                    source_url=TECNICK_URL, source_page='https://sourceforge.net/projects/testimages/files/OLD/OLD_SAMPLING/',
                    archive_path=str(archive.relative_to(ROOT)), archive_sha256=digest,
                    archive_bytes=archive.stat().st_size, hash_provenance='locally computed SHA-256',
                    published_archive_sha256=TECNICK_PUBLISHED_SHA256,
                    published_hash_source='https://sourceforge.net/projects/testimages/files/OLD/OLD_SAMPLING/testimages.zip/download',
                    selection='complete 100-image RGB_OR_1200x1200 original benchmark; no crop or resize',
                    license_source='https://testimages.org/license/',
                    current_website_license='CC BY-NC-SA 4.0; consult preserved archive documentation for historical terms',
                    archive_document_members=license_members, images=records)
    if old and old != manifest:
        raise RuntimeError('Frozen Tecnick manifest differs; refusing to overwrite')
    write_json(manifest_path, manifest)
    return dict(status='ready', manifest_path=str(manifest_path.relative_to(ROOT)), manifest_sha256=sha256(manifest_path), image_count=100, resolution=[1200,1200], source_url=TECNICK_URL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--include-ancillary', action='store_true')
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--checkpoints-only', action='store_true')
    parser.add_argument('--exclude-checkpoint', action='append', default=[], help='Temporarily avoid downloading a checkpoint handled by another active transfer')
    args = parser.parse_args()
    previous = json.loads(INVENTORY.read_text()) if INVENTORY.exists() else {}
    previous_records = {r['id']: r for r in previous.get('checkpoints', [])}
    readme_path = EVIDENCE / 'official-README.md'
    records = checkpoint_records(readme_path.read_text())
    # Publish verified existing checkpoints immediately, before slow transfers.
    records = [acquire_checkpoint(r, previous_records.get(r['id']), False) for r in records]
    inventory = dict(schema_version=1, release_source_url=README_URL, release_source_snapshot=str(readme_path.relative_to(ROOT)),
                     release_source_sha256=sha256(readme_path), hash_provenance='locally computed SHA-256; upstream does not publish checkpoint SHA-256 values in its README',
                     checkpoints=records, datasets=previous.get('datasets', {
                         'tecnick': dict(status='missing', manifest_path='data/tecnick-research/manifest.json', source_url=TECNICK_URL)}))
    write_json(INVENTORY, inventory)
    for name, manifest, count in [('kodak', 'docs/kodak-manifest.json', 24), ('clic', 'docs/clic2020-native-manifest.json', 41)]:
        try:
            inventory['datasets'][name] = existing_dataset(manifest, count)
        except Exception as exc:
            inventory['datasets'][name] = dict(status='failed', manifest_path=manifest, error=str(exc))
    if not args.checkpoints_only:
        try:
            inventory['datasets']['tecnick'] = tecnick_dataset(args.download)
        except Exception as exc:
            inventory['datasets']['tecnick'] = dict(status='failed' if args.download else 'missing', manifest_path='data/tecnick-research/manifest.json', source_url=TECNICK_URL, error=str(exc))
    write_json(INVENTORY, inventory)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(acquire_checkpoint, dict(r), previous_records.get(r['id']), args.download and r['id'] not in args.exclude_checkpoint and (r['scope'] == 'core' or args.include_ancillary)): i for i, r in enumerate(records)}
        for future in as_completed(futures):
            record = future.result()
            records[futures[future]] = record
            write_json(INVENTORY, inventory)
            print(record['id'], record['status'], record.get('bytes', ''), flush=True)
    core_ready = sum(r['status'] == 'ready' for r in records if r['scope'] == 'core')
    print(f'Core checkpoints ready: {core_ready}/24', flush=True)
    if core_ready != 24 or any(v['status'] != 'ready' for v in inventory['datasets'].values()):
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
