"""Local HTTP server for the live demo: serves the page, the recorded session and (live mode) runs measurements."""
import fcntl
import json
import mimetypes
import tempfile
import threading
import uuid
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from hpcm_demo import photos
from hpcm_demo.recording import load_session, write_run

PAGE_DIR = Path(__file__).resolve().parent / "page"
STATIC = {"/": "index.html", "/index.html": "index.html", "/app.js": "app.js", "/style.css": "style.css"}


class GpuBusy(Exception):
    pass


@contextmanager
def gpu_lock(path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise GpuBusy(str(path)) from e
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def evidence_paths(typed, defaults, root: Path) -> list:
    """Typed paths must exist (relative to cwd); default paths (relative to root) may be missing."""
    if typed is None:
        return [Path(root) / d for d in defaults]
    missing = [t for t in typed if not Path(t).is_file()]
    if missing:
        raise ValueError(f"--evidence file not found: {', '.join(missing)}")
    return [Path(t) for t in typed]


def load_evidence(paths) -> dict:
    """Classify aggregate JSON files by content: `splits` = Kodak, `datasets` = tiles. Missing files are skipped."""
    out = {"kodak": None, "tiles": None}
    for p in map(Path, paths):
        if not p.is_file():
            continue
        agg = json.loads(p.read_text())
        if not isinstance(agg, dict):
            raise ValueError(f"{p}: aggregate must be a JSON object")
        kind = "kodak" if "splits" in agg else "tiles" if "datasets" in agg else None
        if kind is None:
            raise ValueError(f"{p}: not a recognised aggregate (no top-level 'splits' or 'datasets')")
        if out[kind] is not None:
            raise ValueError(f"{p}: second {kind} aggregate")
        out[kind] = agg
    return out


DATASETS = ("clic", "tecnick")
RUNG_IDS = ("stock", "native", "overlap", "tiles512-1", "tiles512-4", "tiles256-4", "fp16")  # same ids as ladder.RUNGS
WORKER_COUNTS = (1, 2, 3, 4)
MAX_BODY = 64 * 1024


@dataclass
class DemoState:
    session_dir: Path
    jobs: dict | None  # kind -> fn(params, progress, emit) -> (kind, data, files, meta) | None; None in replay mode
    evidence: dict
    lock_path: Path
    page_dir: Path = PAGE_DIR
    run_lock: threading.Lock = field(default_factory=threading.Lock)
    store: dict = field(default_factory=dict)  # job id -> status, in memory only
    current: str | None = None  # id of the running job
    thumb_cache: Path | None = None  # replay only: thumbnails made outside the saved session


def _session_body(state):
    return {"mode": "live" if state.jobs is not None else "replay", "session": load_session(state.session_dir)}


def _item(dataset, stem):
    return next((i for i in photos.catalog(dataset) if i["stem"] == stem), None) if dataset in DATASETS else None


def _check_params(p):
    """Raise ValueError for a job request the catalogue or rung list does not know."""
    if not isinstance(p, dict):
        raise ValueError("body must be a JSON object")
    kind = p.get("kind")
    if kind in ("prepare", "race"):
        if _item(p.get("dataset"), p.get("stem")) is None:
            raise ValueError("unknown dataset or photo")
    if kind == "race":
        r = p.get("rungs")
        if not isinstance(r, list) or not r or any(x not in RUNG_IDS for x in r):
            raise ValueError("unknown rung")
    elif kind == "kodak":
        w = p.get("workers")
        if not isinstance(w, list) or not w or any(type(x) is not int or x not in WORKER_COUNTS for x in w):
            raise ValueError("unknown worker count")
    elif kind != "prepare":
        raise ValueError("unknown kind")


def _run_job(state, job, params, stack):
    steps = job["steps"]

    def progress(label, st, ms):
        row = next((r for r in steps if r["label"] == label), None)
        if row is None:
            steps.append(row := {"label": label, "state": "pending", "ms": None})
        row["state"], row["ms"] = st, ms

    def emit(part):
        job["partial"].setdefault("rungs" if params["kind"] == "race" else "runs", []).append(part)

    final = "done"
    try:
        with stack:
            out = state.jobs[params["kind"]](params, progress, emit)
            if out is not None:
                write_run(state.session_dir, *out)
    except Exception as e:
        job["error"], final = f"{type(e).__name__}: {e}", "failed"
    state.run_lock.release()
    job["state"] = final  # after the release, so a client chaining on `done` never meets a 409


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, status, body, ctype="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _file(self, root: Path, rel: str):
        try:
            root = root.resolve()
            p = (root / rel).resolve()
            ok = p.is_relative_to(root) and p.is_file()
            body = p.read_bytes() if ok else None
        except (ValueError, OSError):
            ok = False
        if not ok:
            return self._send(404, {"error": "not found"})
        self._send(200, body, mimetypes.guess_type(p.name)[0] or "application/octet-stream")

    def do_GET(self):
        state, path = self.server.state, unquote(urlsplit(self.path).path)
        if path in STATIC:
            self._file(state.page_dir, STATIC[path])
        elif path == "/api/session":
            try:
                self._send(200, _session_body(state))
            except Exception as e:
                self._send(500, {"error": f"{type(e).__name__}: {e}"})
        elif path == "/api/photos":
            ds = parse_qs(urlsplit(self.path).query).get("dataset", [""])[0]
            if ds not in DATASETS:
                return self._send(404, {"error": "not found"})
            done = {p.stem for p in (state.session_dir / "files" / ds).glob("*.json")}
            self._send(200, [{"stem": i["stem"], "path": i["path"], "hw": i["hw"],
                              "thumb": f"/thumbs/{ds}/{i['stem']}.jpg", "prepared": i["stem"] in done}
                             for i in photos.catalog(ds)])
        elif path.startswith("/thumbs/") and path.endswith(".jpg") and path.count("/") == 3:
            _, _, ds, name = path.split("/")
            item = _item(ds, name[:-4])
            if item is None:
                return self._send(404, {"error": "not found"})
            try:
                if state.jobs is None:  # replay: never write into the saved session
                    saved = state.session_dir / "thumbs" / ds / name
                    if saved.is_file():
                        return self._file(saved.parent, name)
                    out = photos.thumbnail(item, state.thumb_cache / ds)
                else:
                    out = photos.thumbnail(item, state.session_dir / "thumbs" / ds)
                self._file(out.parent, out.name)
            except (ValueError, OSError) as e:
                self._send(404, {"error": str(e)})
        elif path.startswith("/api/jobs/"):
            job = state.store.get(path[len("/api/jobs/"):])
            self._send(200, job) if job else self._send(404, {"error": "not found"})
        elif path == "/api/evidence":
            self._send(200, state.evidence)
        elif path.startswith("/files/"):
            self._file(state.session_dir, path[len("/files/"):])  # trust boundary: must stay inside session_dir
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        state, path = self.server.state, unquote(urlsplit(self.path).path)
        if state.jobs is None or path != "/api/jobs":
            return self._send(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n < 0:
                raise ValueError("bad Content-Length")
            if n > MAX_BODY:
                return self._send(413, {"error": "body too large"})
            params = json.loads(self.rfile.read(n))
            _check_params(params)
        except (ValueError, RecursionError) as e:  # includes bad JSON
            return self._send(400, {"error": str(e) or "bad request"})
        if not state.run_lock.acquire(blocking=False):
            return self._send(409, {"error": "busy", "id": state.current})
        stack = ExitStack()
        try:
            stack.enter_context(gpu_lock(state.lock_path))  # held by the job thread until the job ends
            job_id = uuid.uuid4().hex
            job = {"id": job_id, "kind": params["kind"], "state": "running", "steps": [], "partial": {}, "error": None}
            state.store[job_id], state.current = job, job_id
            threading.Thread(target=_run_job, args=(state, job, params, stack), daemon=True).start()
        except Exception as e:  # nothing started: free both locks so the API is not wedged
            stack.close()
            state.run_lock.release()
            state.store.pop(locals().get("job_id"), None)
            if isinstance(e, GpuBusy):
                return self._send(503, {"error": "gpu busy", "replay": True})
            return self._send(500, {"error": f"{type(e).__name__}: {e}"})
        self._send(202, {"id": job_id})


class DemoServer(ThreadingHTTPServer):
    def __init__(self, state: DemoState, port: int):
        self.state = state
        self._replay_cache = None
        super().__init__(("127.0.0.1", port), Handler)
        if state.jobs is None and state.thumb_cache is None:
            self._replay_cache = tempfile.TemporaryDirectory(prefix="hpcm-thumbs-")
            state.thumb_cache = Path(self._replay_cache.name)

    def server_close(self):
        super().server_close()
        if self._replay_cache is not None:
            self._replay_cache.cleanup()
            self._replay_cache = None
            self.state.thumb_cache = None


def make_server(state: DemoState, port: int = 0) -> ThreadingHTTPServer:
    return DemoServer(state, port)
