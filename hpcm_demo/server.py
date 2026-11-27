"""Local HTTP server for the live demo: serves the page, the recorded session and (live mode) runs measurements."""
import fcntl
import json
import mimetypes
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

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


def load_evidence(paths) -> dict:
    """Classify aggregate JSON files by content: `splits` = Kodak, `datasets` = tiles. Missing files are skipped."""
    out = {"kodak": None, "tiles": None}
    for p in map(Path, paths):
        if not p.is_file():
            continue
        agg = json.loads(p.read_text())
        kind = "kodak" if "splits" in agg else "tiles" if "datasets" in agg else None
        if kind is None:
            raise ValueError(f"{p}: not a recognised aggregate (no top-level 'splits' or 'datasets')")
        if out[kind] is not None:
            raise ValueError(f"{p}: second {kind} aggregate")
        out[kind] = agg
    return out


@dataclass
class DemoState:
    session_dir: Path
    runners: dict | None  # act -> () -> (data, files, meta); None in replay mode
    evidence: dict
    lock_path: Path
    page_dir: Path = PAGE_DIR
    run_lock: threading.Lock = field(default_factory=threading.Lock)


def _session_body(state):
    return {"mode": "live" if state.runners is not None else "replay", "session": load_session(state.session_dir)}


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
        root = root.resolve()
        p = (root / rel).resolve()
        if not p.is_relative_to(root) or not p.is_file():
            return self._send(404, {"error": "not found"})
        self._send(200, p.read_bytes(), mimetypes.guess_type(p.name)[0] or "application/octet-stream")

    def do_GET(self):
        state, path = self.server.state, unquote(urlsplit(self.path).path)
        if path in STATIC:
            self._file(state.page_dir, STATIC[path])
        elif path == "/api/session":
            self._send(200, _session_body(state))
        elif path == "/api/evidence":
            self._send(200, state.evidence)
        elif path.startswith("/files/"):
            self._file(state.session_dir, path[len("/files/"):])  # trust boundary: must stay inside session_dir
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        state, path = self.server.state, unquote(urlsplit(self.path).path)
        act = path[len("/api/run/"):] if path.startswith("/api/run/") else None
        if state.runners is None or act not in state.runners:
            return self._send(404, {"error": "not found"})
        if not state.run_lock.acquire(blocking=False):
            return self._send(409, {"error": "busy"})
        try:
            with gpu_lock(state.lock_path):
                data, files, meta = state.runners[act]()
            write_run(state.session_dir, act, data, files, meta)
        except GpuBusy:
            return self._send(503, {"error": "gpu busy", "replay": True})
        except Exception as e:
            return self._send(500, {"error": f"{type(e).__name__}: {e}"})
        finally:
            state.run_lock.release()
        self._send(200, _session_body(state))


def make_server(state: DemoState, port: int = 0) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    srv.state = state
    return srv
