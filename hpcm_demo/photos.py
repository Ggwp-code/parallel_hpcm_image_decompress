"""Photo catalogue for the ladder demo: manifests, digest checks and CPU thumbnails."""
import hashlib
import json
import os
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
MANIFESTS = {"clic": ROOT / "docs/clic2020-native-manifest.json",
             "tecnick": ROOT / "data/tecnick-research/manifest.json",
             "kodak": ROOT / "docs/kodak-manifest.json"}
THUMB_PX = 160


def catalog(dataset: str) -> list:
    images = json.loads(MANIFESTS[dataset].read_text())["images"]
    return [{"stem": Path(i["path"]).stem, "path": i["path"], "hw": i["hw"],
             "sha256": i["sha256"], "split": i.get("split")} for i in images]


def _abs(item) -> Path:
    return ROOT / item["path"]  # an absolute path wins


def check(item) -> Path:
    p = _abs(item)
    if not p.is_file():
        raise ValueError(f"photo file missing: {p}")
    if hashlib.sha256(p.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError(f"photo digest mismatch: {p}")
    return p


def thumbnail(item, cache_dir: Path) -> Path:
    out = Path(cache_dir) / f"{item['stem']}.jpg"
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(check(item)) as im:
        im = im.convert("RGB")
        im.thumbnail((THUMB_PX, THUMB_PX))
        tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
        im.save(tmp, "JPEG", quality=85)
    os.replace(tmp, out)
    return out
