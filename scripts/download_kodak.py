"""Acquire the real Kodak photographs and freeze a reproducible split manifest."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def download(index):
    name = f'kodim{index:02d}.png'
    path = ROOT / 'data/kodak' / name
    url = f'https://r0k.us/graphics/kodak/kodak/{name}'
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        partial = path.with_suffix('.png.part')
        subprocess.run(['curl', '--fail', '--location', '--retry', '2', '--connect-timeout', '15',
                        '--max-time', '120', '--silent', '--show-error', url, '--output', str(partial)], check=True)
        with Image.open(partial) as image:
            image.verify()
        partial.replace(path)
    with Image.open(path) as image:
        width, height = image.size
        if image.format != 'PNG' or (width, height) not in [(768, 512), (512, 768)]:
            raise RuntimeError(f'Unexpected Kodak image: {path}')
        image.verify()
    return {'id': index, 'path': str(path.relative_to(ROOT)), 'source_url': url,
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'hw': [height, width],
            'split': 'development' if index <= 6 else 'reporting'}


if __name__ == '__main__':
    with ThreadPoolExecutor(max_workers=4) as pool:
        images = list(pool.map(download, range(1, 25)))
    manifest = {'dataset': 'Kodak Lossless True Color Image Suite',
                'source': 'https://r0k.us/graphics/kodak/', 'images': images}
    target = ROOT / 'docs/kodak-manifest.json'
    if target.exists() and json.loads(target.read_text()) != manifest:
        raise RuntimeError('Existing Kodak manifest differs; investigate rather than overwrite it')
    target.write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Verified {len(images)} real photographs; manifest: {target}')
