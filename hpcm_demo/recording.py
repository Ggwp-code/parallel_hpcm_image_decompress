"""Recording store (format version 1) and one-file offline export for the live demo."""
import base64
import json
import re
from datetime import datetime
from pathlib import Path

VERSION = 1
ACTS = ("race", "tiles")
IMAGE_KEYS = {"thumb", "diff", "img", "whole", "tiled"}
MIME = {".png": "image/png", ".jpg": "image/jpeg"}
CSS_TAG = '<link rel="stylesheet" href="style.css">'
JS_TAG = '<script src="app.js"></script>'


def new_session_dir(results_root: Path) -> Path:
    d = Path(results_root) / f"demo-live-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    d.mkdir(parents=True, exist_ok=False)
    return d


def write_run(session_dir: Path, act: str, data: dict, files: dict, meta: dict) -> Path:
    if act not in ACTS:
        raise ValueError(f"unknown act {act!r}")
    session_dir = Path(session_dir)
    n = sum(1 for p in session_dir.glob("run-*") if p.is_dir()) + 1
    run = session_dir / f"run-{n:02d}-{act}"
    run.mkdir()
    for rel, blob in files.items():
        target = run / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(blob)
    rec = {"version": VERSION, "act": act, "meta": meta, act: data}
    (run / "recording.json").write_text(json.dumps(rec, indent=1))
    return run


def _map_images(node, fn):
    if isinstance(node, dict):
        return {k: fn(v) if k in IMAGE_KEYS and isinstance(v, str) else _map_images(v, fn)
                for k, v in node.items()}
    if isinstance(node, list):
        return [_map_images(v, fn) for v in node]
    return node


def _confine(session_dir: Path, run: str, rel: str) -> str:
    """Return run/rel if it resolves (symlinks, absolute paths included) inside session_dir."""
    if not (session_dir / run / rel).resolve().is_relative_to(session_dir.resolve()):
        raise ValueError(f"image path escapes the session directory: {rel!r}")
    return f"{run}/{rel}"


def load_session(session_dir: Path) -> dict:
    session_dir = Path(session_dir)
    latest = {}  # act -> (NN, run dir name)
    for p in session_dir.glob("run-*-*"):
        m = re.fullmatch(r"run-(\d+)-(race|tiles)", p.name)
        if m and p.is_dir() and (m[2] not in latest or int(m[1]) > latest[m[2]][0]):
            latest[m[2]] = (int(m[1]), p.name)
    out = {"version": VERSION}
    newest = -1
    for act, (nn, name) in latest.items():
        try:
            rec = json.loads((session_dir / name / "recording.json").read_text())
        except (OSError, ValueError) as e:
            raise ValueError(f"unreadable recording in {name}: {e}") from e
        if not isinstance(rec, dict) or rec.get("version") != VERSION:
            raise ValueError(f"{name}: unsupported recording version")
        if act not in rec:
            continue
        out[act] = _map_images(rec[act], lambda v, name=name: _confine(session_dir, name, v))
        if nn > newest:
            newest, out["meta"] = nn, rec.get("meta", {})
    out.setdefault("meta", {})
    return out


def _data_uri(path: Path) -> str:
    return f"data:{MIME[path.suffix.lower()]};base64," + base64.b64encode(path.read_bytes()).decode()


def export_html(session_dir: Path, evidence: dict, page_dir: Path, out_file: Path) -> Path:
    out_file, page_dir, session_dir = Path(out_file), Path(page_dir), Path(session_dir)
    if out_file.exists():
        raise FileExistsError(out_file)
    html = (page_dir / "index.html").read_text()
    for tag in (CSS_TAG, JS_TAG):
        if tag not in html:
            raise ValueError(f"index.html lacks the exact tag {tag}")
    css = (page_dir / "style.css").read_text()
    js = (page_dir / "app.js").read_text()
    session = _map_images(load_session(session_dir), lambda v: _data_uri(session_dir / _confine(session_dir, ".", v)))
    demo = json.dumps({"mode": "export", "session": session, "evidence": evidence}).replace("<", "\\u003c")
    html = html.replace(CSS_TAG, f"<style>\n{css}\n</style>")
    html = html.replace(JS_TAG, f"<script>\nwindow.DEMO = {demo};\n{js}\n</script>")
    out_file.write_text(html)
    return out_file
