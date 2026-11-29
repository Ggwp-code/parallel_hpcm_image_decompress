import http.client
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

from hpcm_demo.photos import catalog
from hpcm_demo.recording import load_session
from hpcm_demo.server import RUNG_IDS, DemoState, evidence_paths, gpu_lock, load_evidence, make_server

JPG = b"\xff\xd8\xff\xd9"  # HTTP-boundary fixture bytes only, never decoder output


def fixture_job(params, progress, emit):
    progress("step one", "running", None)
    progress("step one", "done", 1.5)
    emit({"id": "overlap", "ms": 1.5})
    return "race", {"photo": {"stem": "x"}, "rungs": [], "anatomy": {}, "seams": []}, {"rungs/overlap.jpg": JPG}, {"gpu": "fixture"}


RACE = {"kind": "race", "dataset": "clic", "stem": "", "rungs": ["overlap"]}


class ServerCase(unittest.TestCase):
    def start(self, jobs):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(__import__("shutil").rmtree, tmp, True)
        (tmp / "session").mkdir()
        (tmp / "secret.txt").write_text("secret")
        state = DemoState(tmp / "session", jobs, {"e": None}, tmp / "lock" / "gpu.lock", thumb_cache=tmp / "thumbs")
        srv = make_server(state)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        self.state, self.port = state, srv.server_address[1]
        return state

    def req(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request(method, path, body if isinstance(body, (bytes, type(None))) else json.dumps(body), headers or {})
        r = c.getresponse()
        data = r.read()
        self.ctype = r.getheader("Content-Type")
        c.close()
        return r.status, data

    def post(self, **over):
        return self.req("POST", "/api/jobs", {**RACE, "stem": catalog("clic")[0]["stem"], **over})

    def wait(self, jid):
        for _ in range(500):
            got = json.loads(self.req("GET", f"/api/jobs/{jid}")[1])
            if got["state"] != "running":
                return got
            time.sleep(0.01)
        self.fail("job did not finish")

    def test_job_lifecycle(self):
        release = threading.Event()

        def job(params, progress, emit):
            progress("step one", "running", None)
            emit({"id": "overlap"})
            release.wait(10)
            return fixture_job(params, progress, emit)

        self.start({"race": job})
        status, body = self.post()
        self.assertEqual(status, 202)
        jid = json.loads(body)["id"]
        for _ in range(500):
            mid = json.loads(self.req("GET", f"/api/jobs/{jid}")[1])
            if mid["partial"]:
                break
            time.sleep(0.01)
        self.assertEqual((mid["state"], mid["steps"], mid["partial"]),
                         ("running", [{"label": "step one", "state": "running", "ms": None}], {"rungs": [{"id": "overlap"}]}))
        release.set()
        done = self.wait(jid)
        self.assertEqual((done["state"], done["error"], done["steps"][0]["state"]), ("done", None, "done"))
        self.assertEqual(json.loads(self.req("GET", "/api/session")[1])["session"]["races"][0]["rungs"], [])
        self.assertEqual(self.req("GET", "/api/jobs/nope")[0], 404)

    def test_failed_job_reports_error(self):
        def job(*a):
            raise RuntimeError("out of memory")

        self.start({"race": job})
        got = self.wait(json.loads(self.post()[1])["id"])
        self.assertEqual((got["state"], got["error"]), ("failed", "RuntimeError: out of memory"))
        self.assertEqual(self.post()[0], 202)  # lock released

    def test_second_job_while_running_is_409(self):
        started, release, calls = threading.Event(), threading.Event(), []

        def job(params, progress, emit):
            calls.append(1)
            started.set()
            release.wait(10)

        self.start({"race": job})
        jid = json.loads(self.post()[1])["id"]
        self.assertTrue(started.wait(10))
        status, body = self.post(rungs=["fp16"])
        release.set()
        self.wait(jid)
        self.assertEqual((status, json.loads(body)), (409, {"error": "busy", "id": jid}))
        self.assertEqual(len(calls), 1)

    def test_gpu_lock_held_is_503_and_no_job(self):
        calls = []
        self.start({"race": lambda *a: calls.append(1)})
        with gpu_lock(self.state.lock_path):
            status, body = self.post()
        self.assertEqual(status, 503)
        self.assertEqual(json.loads(body), {"error": "gpu busy", "replay": True})
        self.assertEqual((calls, self.state.store), ([], {}))
        self.assertEqual(self.req("GET", "/api/evidence")[0], 200)
        self.assertEqual(self.post()[0], 202)  # run lock was released

    def test_bad_rung_or_photo_is_400(self):
        self.start({"race": fixture_job, "prepare": fixture_job, "kodak": fixture_job})
        for over in ({"rungs": ["nope"]}, {"rungs": []}, {"stem": "nope"}, {"dataset": "kodak"}, {"kind": "zzz"}):
            self.assertEqual(self.post(**over)[0], 400, over)
        self.assertEqual(self.req("POST", "/api/jobs", {"kind": "kodak", "workers": [5]})[0], 400)
        self.assertEqual(self.req("POST", "/api/jobs", [1])[0], 400)
        self.assertEqual(self.state.store, {})

    def test_done_is_published_after_run_lock_release(self):
        self.start({"race": lambda *a: None})
        self.wait(json.loads(self.post()[1])["id"])
        self.assertEqual(self.post()[0], 202)  # never a spurious 409 right after `done`

    def test_lock_failure_does_not_wedge_api(self):
        self.start({"race": lambda *a: None})
        good = self.state.lock_path
        good.parent.mkdir(parents=True)
        self.state.lock_path = good.parent  # a directory: open() raises IsADirectoryError
        status, body = self.post()
        self.assertEqual(status, 500)
        self.assertIn("error", json.loads(body))
        self.state.lock_path = good
        self.assertEqual(self.post()[0], 202)

    def test_body_hardening(self):
        self.start({"race": fixture_job})
        self.assertEqual(self.req("POST", "/api/jobs", b"x" * 70000)[0], 413)
        self.assertEqual(self.req("POST", "/api/jobs", b"{}", {"Content-Length": "-5"})[0], 400)
        self.assertEqual(self.req("POST", "/api/jobs", b"{}", {"Content-Length": "abc"})[0], 400)
        self.assertEqual(self.req("POST", "/api/jobs", b"[" * 20000 + b"]" * 20000)[0], 400)
        for w in ([True], [1.0], ["1"]):
            self.assertEqual(self.req("POST", "/api/jobs", {"kind": "kodak", "workers": w})[0], 400, w)
        self.assertEqual(self.state.store, {})

    def test_replay_never_writes_into_session(self):
        self.start(None)
        stem = catalog("clic")[0]["stem"]
        tree = lambda: sorted(p.relative_to(self.state.session_dir) for p in self.state.session_dir.rglob("*"))
        before = tree()
        status, jpg = self.req("GET", f"/thumbs/clic/{stem}.jpg")
        self.assertEqual((status, jpg[:2], tree()), (200, b"\xff\xd8", before))
        self.assertEqual((self.state.thumb_cache / "clic" / f"{stem}.jpg").read_bytes(), jpg)
        saved = self.state.session_dir / "thumbs" / "clic"
        saved.mkdir(parents=True)
        (saved / f"{stem}.jpg").write_bytes(JPG)  # an existing session thumbnail wins
        self.assertEqual(self.req("GET", f"/thumbs/clic/{stem}.jpg"), (200, JPG))

    def test_rung_ids_match_ladder(self):
        from hpcm_demo import ladder
        self.assertEqual(RUNG_IDS, tuple(r[0] for r in ladder.RUNGS))

    def test_replay_mode_jobs_404(self):
        self.start(None)
        self.assertEqual(json.loads(self.req("GET", "/api/evidence")[1]), {"e": None})
        self.assertEqual(self.post()[0], 404)
        self.assertEqual(json.loads(self.req("GET", "/api/session")[1])["mode"], "replay")

    def test_photos_and_thumbs(self):
        self.start(None)
        status, body = self.req("GET", "/api/photos?dataset=clic")
        photos = json.loads(body)
        self.assertEqual((status, len(photos)), (200, 41))
        self.assertEqual(photos[0]["thumb"], f"/thumbs/clic/{photos[0]['stem']}.jpg")
        self.assertFalse(photos[0]["prepared"])
        status, jpg = self.req("GET", photos[0]["thumb"])
        self.assertEqual((status, jpg[:2], self.ctype), (200, b"\xff\xd8", "image/jpeg"))
        self.assertEqual(self.req("GET", "/thumbs/clic/nope.jpg")[0], 404)
        self.assertEqual(self.req("GET", "/api/photos?dataset=zzz")[0], 404)

    def test_files_route_blocks_traversal(self):
        self.start(None)
        (self.state.session_dir / "ok.txt").write_text("fine")
        self.assertEqual(self.req("GET", "/files/ok.txt"), (200, b"fine"))
        for p in ("/files/../../etc/passwd", "/files/../secret.txt", "/files/%2e%2e/secret.txt",
                  "/files/%2e%2e/%2e%2e/etc/passwd"):
            self.assertEqual(self.req("GET", p)[0], 404, p)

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
