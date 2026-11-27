"""Verify the official CLIC archive and preselect native-resolution photographs."""

import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://data.vision.ee.ethz.ch/cvl/clic/professional_valid_2020.zip'
SHA256 = '00be38092ade2ab5163b65f7f6523d46c7bca147007f559adbb02c0afc236b7d'
archive = ROOT / 'data/clic2020/professional_valid_2020.zip'
archive.parent.mkdir(parents=True, exist_ok=True)
if not archive.exists():
    partial = archive.with_suffix('.zip.part')
    subprocess.run(['curl', '--fail', '--location', '--retry', '2', '--max-time', '600',
                    '--silent', '--show-error', URL, '--output', str(partial)], check=True)
    if hashlib.sha256(partial.read_bytes()).hexdigest() != SHA256:
        raise RuntimeError('Official CLIC archive checksum mismatch')
    partial.rename(archive)
if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
    raise RuntimeError('Official CLIC archive checksum mismatch')
output = ROOT / 'data/clic2020/professional'
output.mkdir(parents=True, exist_ok=True)
records = []
with zipfile.ZipFile(archive) as zipped:
    for name in sorted(zipped.namelist()):
        member = Path(name)
        # AppleDouble/Finder entries can end in .png but are not photographs.
        if member.suffix.lower() != '.png' or '__MACOSX' in member.parts or member.name.startswith('._'):
            continue
        path = (output / member).resolve()
        path.relative_to(output.resolve())
        path.parent.mkdir(parents=True, exist_ok=True)
        content = zipped.read(name)
        if path.exists() and path.read_bytes() != content:
            raise RuntimeError(f'Existing CLIC image differs from official archive: {path}')
        if not path.exists():
            path.write_bytes(content)
        with Image.open(path) as image:
            w, h = image.size
            mode = image.mode
            image.verify()
        records.append({'path': str(path.relative_to(ROOT)), 'member': name,
                        'sha256': hashlib.sha256(content).hexdigest(), 'hw': [h, w], 'mode': mode,
                        'selection_key': hashlib.sha256(('hpcm-native-report-v1\n' + name).encode()).hexdigest()})
ordered = sorted(records, key=lambda x: x['selection_key'])
for index, item in enumerate(ordered):
    item['split'] = 'reporting' if index < 6 else 'development' if index < 8 else 'reserved'
manifest = {'dataset': 'CLIC 2020 professional validation, supplied native resolutions', 'url': URL,
            'archive_sha256': SHA256, 'archive_bytes': archive.stat().st_size,
            'selection': 'SHA256(hpcm-native-report-v1 newline member name), ascending; first 6 reporting, next 2 development; no resizing or replacement after failures',
            'images': ordered}
target = ROOT / 'docs/clic2020-native-manifest.json'
if target.exists() and json.loads(target.read_text()) != manifest:
    raise RuntimeError('Existing native reporting manifest differs; investigate instead of overwriting')
target.write_text(json.dumps(manifest, indent=2) + '\n')
print(f'Verified {len(records)} actual photographs; ignored archive metadata')
for item in ordered[:8]:
    print(item['split'], item['member'], item['hw'])
