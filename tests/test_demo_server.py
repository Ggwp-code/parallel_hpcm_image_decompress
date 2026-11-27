import http.client
import json
import tempfile
import threading
import unittest
from pathlib import Path

from hpcm_demo.recording import load_session
from hpcm_demo.server import DemoState, evidence_paths, gpu_lock, load_evidence, make_server

PNG = b"\x89PNG\r\n\x1a\n"  # HTTP-boundary fixture bytes only, never decoder output


def race_runner():
    data = {"workers": 4, "serial_wall_ms": 2.0, "parallel_wall_ms": 1.0, "identical": 1,
            "photos": [{"id": 1, "thumb": "race/thumb-01.png"}], "phases": []}
    return data, {"race/thumb-01.png": PNG}, {"gpu": "fixture"}


class ServerCase(unittest.TestCase):
    def start(self, runners):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(__import__("shutil").rmtree, tmp, True)
        (tmp / "session").mkdir()
        (tmp / "secret.txt").write_text("secret")
        state = DemoState(tmp / "session", runners, {"e": None}, tmp / "lock" / "gpu.lock")
        srv = make_server(state)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        self.state, self.port = state, srv.server_address[1]
        return state

    def req(self, method, path):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request(method, path)
        r = c.getresponse()
        body = r.read()
        c.close()
        return r.status, body

    def test_run_refused_while_gpu_lock_held(self):
        calls = []
        self.start({"race": lambda: calls.append(1) or race_runner()})
        with gpu_lock(self.state.lock_path):
            status, body = self.req("POST", "/api/run/race")
        self.assertEqual(status, 503)
        self.assertEqual(json.loads(body), {"error": "gpu busy", "replay": True})
        self.assertEqual(calls, [])
        self.assertEqual(self.req("GET", "/api/evidence")[0], 200)  # still responsive

    def test_second_run_while_busy_is_409(self):
        started, release, calls = threading.Event(), threading.Event(), []

        def runner():
            calls.append(1)
            started.set()
            release.wait(10)
            return race_runner()

        self.start({"race": runner})
        first = []
        t = threading.Thread(target=lambda: first.append(self.req("POST", "/api/run/race")))
        t.start()
        self.assertTrue(started.wait(10))
        status, body = self.req("POST", "/api/run/race")
        release.set()
        t.join(10)
        self.assertEqual((status, json.loads(body)), (409, {"error": "busy"}))
        self.assertEqual(first[0][0], 200)
        self.assertEqual(len(calls), 1)

    def test_replay_mode_cannot_run(self):
        self.start(None)
        self.assertEqual(json.loads(self.req("GET", "/api/evidence")[1]), {"e": None})
        self.assertEqual(self.req("POST", "/api/run/race")[0], 404)
        self.assertEqual(json.loads(self.req("GET", "/api/session")[1])["mode"], "replay")

    def test_files_route_blocks_traversal(self):
        self.start(None)
        (self.state.session_dir / "ok.txt").write_text("fine")
        self.assertEqual(self.req("GET", "/files/ok.txt"), (200, b"fine"))
        for p in ("/files/../../etc/passwd", "/files/../secret.txt", "/files/%2e%2e/secret.txt",
                  "/files/%2e%2e/%2e%2e/etc/passwd"):
            self.assertEqual(self.req("GET", p)[0], 404, p)

    def test_session_reflects_latest_run(self):
        self.start({"race": race_runner})
        self.req("POST", "/api/run/race")
        status, body = self.req("POST", "/api/run/race")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["session"], load_session(self.state.session_dir))
        _, body = self.req("GET", "/api/session")
        got = json.loads(body)
        self.assertEqual(got["mode"], "live")
        self.assertEqual(got["session"]["race"]["photos"][0]["thumb"], "run-02-race/race/thumb-01.png")


    def test_nul_in_files_path_is_404(self):
        self.start(None)
        self.assertEqual(self.req("GET", "/files/%00")[0], 404)

    def test_broken_run_dir_gives_500_json(self):
        self.start(None)
        (self.state.session_dir / "run-01-race").mkdir()
        status, body = self.req("GET", "/api/session")
        self.assertEqual(status, 500)
        self.assertIn("error", json.loads(body))


class EvidenceCase(unittest.TestCase):
    def test_classified_by_content_and_errors(self):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(__import__("shutil").rmtree, d, True)
        a, b, c = d / "x.json", d / "y.json", d / "z.json"
        a.write_text('{"splits": {}}')
        b.write_text('{"datasets": {}}')
        c.write_text('{"other": 1}')
        self.assertEqual(load_evidence([b, a, d / "missing.json"]), {"kodak": {"splits": {}}, "tiles": {"datasets": {}}})
        self.assertEqual(load_evidence([d / "missing.json"]), {"kodak": None, "tiles": None})
        with self.assertRaises(ValueError):
            load_evidence([c])
        with self.assertRaises(ValueError):
            load_evidence([a, a])
        c.write_text("[1]")
        with self.assertRaises(ValueError):
            load_evidence([c])
        with self.assertRaises(ValueError):
            evidence_paths([str(d / "nope.json")], ["x.json"], d)
        self.assertEqual(evidence_paths([str(a)], ["x.json"], d), [a])
        self.assertEqual(evidence_paths(None, ["x.json"], d), [d / "x.json"])


if __name__ == "__main__":
    unittest.main()
