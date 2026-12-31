import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

import app


def make(root, *names):
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")


class ScanFolderTest(unittest.TestCase):
    def test_subfolder_is_one_specimen(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make(root, "A_a/1.jpg", "A_a/2.png", "A_a/ant3/side.jpg", "A_a/ant3/head.jpg")
            make(root, "B_b/1.jpg", "B_b/2.jpg", "B_b/3.webp", "B_b/notes.txt", "A_a/ant3/._side.jpg")
            make(root, "A_a/ant3/.thumbnails/side.jpg")
            rows = app.scan_folder(root)
            self.assertEqual(len(rows), 7)
            self.assertEqual({r["species"] for r in rows}, {"A a", "B b"})
            self.assertEqual(sum(r["specimen_id"] == "A_a/ant3" for r in rows), 2)
            found = app.summary({"data": f'"{root}"'})
            self.assertEqual(found["species"], [["A a", 4, 3], ["B b", 3, 3]])
            self.assertEqual(found["skipped"], {".txt": 1})

    def test_too_few_specimens_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make(root, "A/1.jpg", "A/2.jpg", "B/1.jpg", "B/2.jpg", "B/3.jpg")
            with self.assertRaises(ValueError):
                app.scan_folder(root)

    def test_run_names_cannot_leave_runs_folder(self):
        for bad in ("", "..", "../x", "a/b", "a\\b"):
            with self.assertRaises(ValueError):
                app.run_dir(bad)

    def test_manifest_problems_are_named(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "photos.csv"
            path.write_text("path,species\na.jpg,A\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "specimen_id"):
                app.read_manifest(path)
        self.assertFalse(app.has_splits([{"split": ""}, {"split": None}]))
        self.assertTrue(app.has_splits([{"split": "train"}, {"split": "test"}]))
        with self.assertRaises(ValueError):
            app.has_splits([{"split": "train"}, {"split": ""}])

    def test_numbers(self):
        self.assertEqual(app.number({"seed": "0"}, "seed", 42, int, 0, 9), 0)
        for bad in ("1.5", "x", "10", "-1"):
            with self.assertRaisesRegex(ValueError, "seed"):
                app.number({"seed": bad}, "seed", 42, int, 0, 9)
        with self.assertRaises(ValueError):
            app.number({"rate": "nan"}, "rate", 1.0, float, 0.0, 1.0)


class JobTest(unittest.TestCase):
    def test_progress_is_read_from_the_log(self):
        job = app.Job()
        job.write("cached 10/400")
        self.assertEqual((job.done, job.total), (10, 400))
        job.write("epoch=3 train_loss=0.50000 val_loss=0.75000 macro_f1=0.90000")
        self.assertEqual(job.epochs, [[3, 0.5, 0.75, 0.9]])

    def test_cancel_also_stops_grandchildren(self):
        # The grandchild keeps the output pipe open, like rustc under cargo.
        code = (
            "import subprocess, sys;"
            "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']);"
            "print('ready', flush=True); c.wait()"
        )
        job = app.Job()
        job.start("Test", lambda j: j.step("Waiting", [sys.executable, "-c", code]))
        limit = time.monotonic() + 20
        while "ready" not in job.log and time.monotonic() < limit:
            time.sleep(0.05)
        began = time.monotonic()
        job.stop()
        self.assertFalse(job.running)
        self.assertEqual(job.error, "Cancelled")
        self.assertLess(time.monotonic() - began, 14)

    def test_failure_reports_the_last_line(self):
        job = app.Job()
        code = "import sys; print('disk is full'); sys.exit(1)"
        job.start("Test", lambda j: j.step("Saving", [sys.executable, "-c", code]))
        job.thread.join(20)
        self.assertEqual(job.error, "Saving failed. disk is full")

    def test_failure_names_the_file_and_the_cause(self):
        job = app.Job()
        code = "import sys; sys.exit('Error: Image missing: a.jpg\\n\\nCaused by:\\n    No such file')"
        job.start("Test", lambda j: j.step("Checking", [sys.executable, "-c", code]))
        job.thread.join(20)
        self.assertEqual(job.error, "Checking failed. Image missing: a.jpg (No such file)")


class TrainTest(unittest.TestCase):
    # Stands in for ant-cv: saves a model after the first epoch, like the real one.
    PROGRAM = (
        "import pathlib, sys, time\n"
        "if 'train' in sys.argv:\n"
        "    out = pathlib.Path(sys.argv[sys.argv.index('--output') + 1])\n"
        "    out.mkdir()\n"
        "    (out / 'model.json').write_text('{}')\n"
        "    print('epoch=1 train_loss=1 val_loss=1 macro_f1=0.1', flush=True)\n"
        "    if WAIT: time.sleep(60)\n"
        "if 'evaluate' in sys.argv: sys.exit('no test')\n"
    )

    def train(self, root, wait):
        make(root, "encoder", *(f"ants/{s}/{i}.jpg" for s in "AB" for i in range(3)))
        program = root / "program.py"
        program.write_text(self.PROGRAM.replace("WAIT", str(wait)), encoding="utf-8")
        step = app.Job.step

        def fake(job, stage, args, **options):
            return step(job, stage, [sys.executable, program, *args[1:]], **options)

        for name, value in {
            "ROOT": root,
            "RUNS": root / "runs",
            "DEFAULT_ENCODER": root / "encoder",
            "need_binary": lambda: "ant-cv",
            "JOB": app.Job(),
        }.items():
            patch = mock.patch.object(app, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        patch = mock.patch.object(app.Job, "step", fake)
        patch.start()
        self.addCleanup(patch.stop)
        app.start_train({"name": "r", "data": str(root / "ants")})

    def test_cancelled_training_leaves_no_model(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            self.train(root, wait=True)
            limit = time.monotonic() + 20
            while not app.JOB.epochs and time.monotonic() < limit:
                time.sleep(0.05)
            self.assertTrue((root / "runs" / "r" / "model" / "model.json").is_file())
            self.assertEqual(app.model_dirs(), [])
            app.JOB.stop()
            self.assertEqual(app.JOB.error, "Cancelled")
            self.assertFalse((root / "runs" / "r").exists())

    def test_trained_model_survives_a_failed_test(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            self.train(root, wait=False)
            app.JOB.thread.join(30)
            self.assertEqual(app.JOB.error, "Testing failed. no test")
            self.assertEqual(app.model_dirs(), ["runs/r/model"])


class ServerTest(unittest.TestCase):
    def setUp(self):
        self.server = app.Server(("127.0.0.1", 0), app.Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def ask(self, path, data=None, **headers):
        try:
            request = urllib.request.Request(self.base + path, data, headers)
            with self.opener.open(request) as reply:
                return reply.status, reply.read(), reply.headers
        except urllib.error.HTTPError as error:
            with error:
                return error.code, error.read(), error.headers

    def test_other_sites_are_refused(self):
        self.assertEqual(self.ask("/status", Host="evil.example")[0], 403)
        self.assertEqual(self.ask("/train", b"{}")[0], 403)
        self.assertEqual(self.ask("/train", b"{}", **{"X-Token": "wrong"})[0], 403)

    def test_page_and_status(self):
        status, page, headers = self.ask("/")
        self.assertEqual(status, 200)
        self.assertNotIn(b"__NONCE__", page)
        self.assertNotIn(b"__TOKEN__", page)
        self.assertIn("default-src 'none'", headers["Content-Security-Policy"])
        state = json.loads(self.ask("/status")[1])
        self.assertEqual(len(state["models"][0]["classes"]), 10)

    def test_only_listed_samples_are_served(self):
        samples = json.loads(self.ask("/samples")[1])
        self.assertEqual(len(samples), 50)
        self.assertTrue(all(s["credit"] and s["page"].startswith("https://") for s in samples))
        self.assertEqual(self.ask("/samples/ant_001.png")[1][:4], b"\x89PNG")
        for bad in ("labels.csv", "../README.md", "%2e%2e/README.md", ""):
            self.assertEqual(self.ask("/samples/" + bad)[0], 404)

    def test_bad_requests_get_a_message(self):
        token = {"X-Token": app.Handler.token}
        for path in ("/predict?file=a.gif&model=models/first", "/predict?file=a.png&model=../x"):
            status, body, _ = self.ask(path, b"x", **token)
            self.assertEqual(status, 400)
            self.assertTrue(json.loads(body)["error"])


if __name__ == "__main__":
    unittest.main()
