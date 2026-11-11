"""Freeze official scale-hyperprior MSE checkpoints without changing the baseline."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def main():
    from compressai.zoo.image import model_urls
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--qualities', type=int, nargs='+', default=list(range(1, 9)))
    args = parser.parse_args()
    target = ROOT / 'docs/compressai-research-checkpoints.json'
    old = json.loads(target.read_text()) if target.exists() else {'schema_version': 1, 'checkpoints': []}
    entries = {entry['id']: entry for entry in old['checkpoints']}
    directory = ROOT / 'checkpoints/research-compressai'
    directory.mkdir(parents=True, exist_ok=True)
    for quality in args.qualities:
        url = model_urls['bmshj2018-hyperprior']['mse'][quality]
        path = directory / url.rsplit('/', 1)[1]
        model_id = f'compressai-hyperprior-mse-{quality}'
        if not path.exists():
            partial = path.with_suffix(path.suffix + '.part')
            if partial.exists():
                raise FileExistsError(f'Inspect incomplete acquisition before retrying: {partial}')
            with urllib.request.urlopen(url, timeout=120) as response, partial.open('xb') as stream:
                while block := response.read(1024 * 1024):
                    stream.write(block)
            if not hashlib.sha256(partial.read_bytes()).hexdigest().startswith(path.name.split('-')[-1].split('.')[0]):
                raise ValueError('Downloaded checkpoint differs from official filename hash')
            partial.rename(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if not digest.startswith(path.name.split('-')[-1].split('.')[0]):
            raise ValueError('Checkpoint differs from official filename hash')
        if model_id in entries and entries[model_id]['sha256'] != digest:
            raise ValueError('Previously frozen CompressAI checkpoint changed')
        entries[model_id] = {'id': model_id, 'family': 'compressai', 'architecture': 'bmshj2018-hyperprior',
                             'metric': 'mse', 'quality': quality, 'path': str(path.relative_to(ROOT)),
                             'sha256': digest, 'source_url': url, 'status': 'ready',
                             'hash_provenance': 'official filename prefix verified; full SHA-256 frozen locally'}
        report = {'schema_version': 1, 'source': 'CompressAI v1.2.8 official model zoo',
                  'checkpoints': list(entries.values())}
        temporary = target.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(report, indent=2) + '\n')
        temporary.replace(target)
        print(model_id, digest, flush=True)


if __name__ == '__main__':
    main()
