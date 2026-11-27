"""Assemble the cross-device bundle for a second GPU host (Colab T4) from committed code at HEAD.

The zip holds one top directory, hpcm-cross-device/: `git archive HEAD` (not the working tree), the pinned
third_party/lic-hpcm checkout with its .git (sessions verify its revision and cleanliness; it carries the native
coder sources, built on the host), the preserved baseline records the sessions verify, only the checkpoints the
encoded directory uses (plus the fixed Base checkpoint every HPCM session verifies), the Kodak photographs, the
laptop-encoded directory as laptop-encode/, BUNDLE_REVISION and SHA256SUMS of every file. Nothing is uploaded.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hpcm_bench.protocol import sha256_file, verify_upstream
from hpcm_bench.validation import verify_checkpoint
from hpcm_codec.session import CodecPaths

TOP = 'hpcm-cross-device'
LIMIT = 1.5e9


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--encoded', type=Path, required=True, help='directory written by cross_device_exactness.py encode')
    parser.add_argument('--output', type=Path, required=True, help='new directory for the zip and the notebook')
    args = parser.parse_args()
    encoded = args.encoded.resolve()
    manifest = json.loads((encoded / 'manifest.json').read_text())
    if not manifest['full_kodak']:
        raise RuntimeError('The bundle carries full-Kodak encodings only')
    upstream = CodecPaths().upstream
    verify_upstream(upstream)
    verify_checkpoint(ROOT, CodecPaths().checkpoint)
    revision = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()

    members = {}  # name in bundle -> (bytes or Path, mode)
    archive = subprocess.check_output(['git', '-C', str(ROOT), 'archive', '--format=tar', revision])
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for member in tar:
            if member.isfile():
                members[member.name] = (tar.extractfile(member).read(), member.mode)
    directories = []
    for path in sorted(upstream.rglob('*')):
        name = str(path.relative_to(ROOT))
        if path.is_dir():
            directories.append(name)  # keep empty .git directories, or git does not recognize the checkout
        else:
            members[name] = (path, path.stat().st_mode)
    paths = [*(name for name in json.loads((ROOT / 'docs/baseline-reference.json').read_text())['sha256']
               if name.startswith('results/')), str(CodecPaths().checkpoint.relative_to(ROOT))]
    for entry in manifest['checkpoints']:
        if sha256_file(ROOT / entry['checkpoint_path']) != entry['checkpoint_sha256']:
            raise RuntimeError(f"Checkpoint differs from the encoder of record: {entry['checkpoint_path']}")
        paths.append(entry['checkpoint_path'])
        paths += [row['image'] for row in entry['images']]
    for name in paths:
        members[name] = (ROOT / name, 0o644)
    for path in sorted(encoded.rglob('*')):
        if path.is_file():
            members[f'laptop-encode/{path.relative_to(encoded)}'] = (path, 0o644)
    members['BUNDLE_REVISION'] = (revision + '\n').encode(), 0o644

    def digest(content):
        return hashlib.sha256(content).hexdigest() if isinstance(content, bytes) else sha256_file(content)

    sums = ''.join(f'{digest(content)}  {name}\n' for name, (content, _) in sorted(members.items()))
    members['SHA256SUMS'] = sums.encode(), 0o644

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    target = output / f'{TOP}.zip'
    with zipfile.ZipFile(target, 'x', zipfile.ZIP_DEFLATED) as bundle:
        for name in directories:
            info = zipfile.ZipInfo(f'{TOP}/{name}/')
            info.external_attr = (0o40755 << 16) | 0x10
            bundle.writestr(info, b'')
        for name, (content, mode) in sorted(members.items()):
            info = zipfile.ZipInfo(f'{TOP}/{name}', date_time=(2026, 11, 20, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (0o100000 | (mode & 0o777)) << 16
            with bundle.open(info, 'w', force_zip64=True) as stream:
                if isinstance(content, bytes):
                    stream.write(content)
                else:
                    with content.open('rb') as source:
                        shutil.copyfileobj(source, stream, 1 << 20)
    shutil.copy(ROOT / 'colab/cross_device_exactness.ipynb', output)
    size = target.stat().st_size
    record = {'zip': str(target), 'zip_bytes': size, 'zip_sha256': sha256_file(target), 'revision': revision,
              'files': len(members), 'checkpoints': manifest['checkpoint_ids'], 'encoded': str(encoded)}
    (output / 'bundle.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record, indent=2))
    if size > LIMIT:
        raise RuntimeError(f'Bundle is {size / 1e9:.2f} GB, over the 1.5 GB limit')


if __name__ == '__main__':
    main()
