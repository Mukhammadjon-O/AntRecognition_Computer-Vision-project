#!/usr/bin/env python3
"""Local web interface for ant-cv. Uses only the Python standard library."""

import argparse
import csv
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
DEFAULT_ENCODER = ROOT / "models" / "first" / "encoder.safetensors"
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp"}
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,60}")
MAX_UPLOAD = 30 * 1024 * 1024


def binary():
    return ROOT / "target" / "release" / ("ant-cv.exe" if os.name == "nt" else "ant-cv")


def scan_folder(folder):
    """Turn folder/<species>/... into manifest rows.

    A photo directly inside a species folder is one specimen. All photos inside a
    subfolder of a species folder belong to the same specimen, so they can never
    be split between training and testing.
    """
    folder = Path(folder).expanduser().resolve()
    if not folder.is_dir():
        raise ValueError(f"Not a folder: {folder}")
    rows = []
    for species in sorted(p for p in folder.iterdir() if p.is_dir() and not p.name.startswith(".")):
        for entry in sorted(species.iterdir()):
            if entry.name.startswith("."):
                continue
            photos = sorted(entry.rglob("*")) if entry.is_dir() else [entry]
            for photo in photos:
                if photo.is_file() and photo.suffix.lower() in IMAGE_TYPES:
                    rows.append(
                        {
                            "path": str(photo),
                            "species": species.name.replace("_", " "),
                            "specimen_id": f"{species.name}/{entry.name}",
                        }
                    )
    counts = {}
    for row in rows:
        counts.setdefault(row["species"], set()).add(row["specimen_id"])
    if len(counts) < 2:
        raise ValueError("Need at least two species folders that contain images")
    small = [name for name, ids in counts.items() if len(ids) < 3]
    if small:
        raise ValueError("Each species needs at least 3 specimens. Too few: " + ", ".join(small))
    return rows


def has_splits(manifest):
    with open(manifest, newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    return bool(rows) and all((row.get("split") or "").strip() for row in rows)


def number(form, key, default, kind, low, high):
    value = kind(form.get(key) or default)
    if not low <= value <= high:
        raise ValueError(f"{key} must be between {low} and {high}")
    return value


def device_of(form):
    device = form.get("device", "cpu")
    if device not in ("cpu", "cuda"):
        raise ValueError("Device must be cpu or cuda")
    return device


def run_dir(name):
    if not NAME.fullmatch(name or ""):
        raise ValueError("Run name: letters, digits, dot, dash and underscore only")
    return RUNS / name


def model_dirs():
    found = [ROOT / "models" / "first"]
    if RUNS.is_dir():
        found += sorted(p / "model" for p in RUNS.iterdir())
    return [p.relative_to(ROOT).as_posix() for p in found if (p / "model.json").is_file()]


def model_path(name):
    if name not in model_dirs():
        raise ValueError("Unknown model")
    return ROOT / name


class Job:
    """Runs one command sequence at a time and keeps its log."""

    def __init__(self):
        self.lock = threading.Lock()
        self.running = False
        self.title = ""
        self.log = []
        self.result = None
        self.process = None
        self.cancelled = False

    def start(self, title, work):
        with self.lock:
            if self.running:
                raise ValueError("Another job is still running")
            self.running, self.title, self.log = True, title, []
            self.result, self.cancelled = None, False
        threading.Thread(target=self._run, args=(work,), daemon=True).start()

    def _run(self, work):
        try:
            self.result = work(self)
            self.write("Finished.")
        except Exception as error:  # shown to the user in the log
            self.write(f"FAILED: {error}")
        finally:
            self.running = False

    def write(self, line):
        self.log.append(line)
        del self.log[:-500]

    def command(self, args, capture=False):
        """Run a program. Progress goes to the log; stdout is returned if capture."""
        if self.cancelled:
            raise RuntimeError("Cancelled")
        self.write("$ " + " ".join(str(a) for a in args))
        with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as out:
            self.process = subprocess.Popen(
                [str(a) for a in args],
                cwd=ROOT,
                stdout=out if capture else subprocess.PIPE,
                stderr=subprocess.PIPE if capture else subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            stream = self.process.stderr if capture else self.process.stdout
            for line in stream:
                self.write(line.rstrip())
            code = self.process.wait()
            if self.cancelled:
                raise RuntimeError("Cancelled")
            if code:
                raise RuntimeError(f"Command exited with code {code}")
            out.seek(0)
            return out.read() if capture else ""

    def cancel(self):
        self.cancelled = True
        if self.process and self.process.poll() is None:
            self.process.kill()


JOB = Job()


def need_binary():
    if not binary().is_file():
        raise ValueError("Build the program first (step 1)")
    return binary()


def start_build(form):
    args = ["cargo", "build", "--release", "--locked"]
    if form.get("cuda"):
        args += ["--features", "cuda"]
    JOB.start("Build", lambda job: job.command(args) and None)


def start_setup(_form):
    program = need_binary()
    JOB.start("Download encoder", lambda job: job.command([program, "setup"]) and None)


def start_train(form):
    program = need_binary()
    target = run_dir(form.get("name"))
    if target.exists():
        raise ValueError("That run name is already used. Choose a new one.")
    encoder = Path(form.get("encoder") or DEFAULT_ENCODER).expanduser().resolve()
    if not encoder.is_file():
        raise ValueError(f"Encoder weights not found: {encoder} (step 2)")
    source = Path(form.get("data", "").strip()).expanduser()
    if not form.get("data", "").strip() or not source.exists():
        raise ValueError("Enter an image folder or a manifest CSV that exists")
    source = source.resolve()
    rows = scan_folder(source) if source.is_dir() else None
    device = device_of(form)
    threads = number(form, "threads", 4, int, 1, 64)
    encoder_batch = number(form, "encoder_batch", 2, int, 1, 8)
    batch = number(form, "batch", 32, int, 1, 1024)
    epochs = number(form, "epochs", 40, int, 1, 10000)
    patience = number(form, "patience", 7, int, 1, 10000)
    rate = number(form, "learning_rate", 0.001, float, 1e-7, 10.0)
    seed = number(form, "seed", 42, int, 0, 2**63)

    def work(job):
        target.mkdir(parents=True)
        try:
            return train_in(job)
        except Exception:
            # Keep a run that already saved a model; remove anything else half-made.
            if not (target / "model" / "model.json").is_file():
                shutil.rmtree(target, ignore_errors=True)
            raise

    def train_in(job):
        base = [program, "--threads", threads]
        manifest = source
        if rows is not None:
            raw = target / "raw.csv"
            with open(raw, "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, ["path", "species", "specimen_id"])
                writer.writeheader()
                writer.writerows(rows)
            job.write(f"Found {len(rows)} images in {source}")
            manifest = raw
        if not has_splits(manifest):
            split = target / "manifest.csv"
            job.command(base + ["prepare", "--input", manifest, "--output", split, "--seed", seed])
            manifest = split
        cache, model = target / "cache", target / "model"
        job.command(
            base
            + ["cache", "--manifest", manifest, "--weights", encoder, "--output", cache]
            + ["--device", device, "--batch", encoder_batch]
        )
        job.command(
            base
            + ["train", "--cache", cache, "--output", model, "--epochs", epochs]
            + ["--patience", patience, "--learning-rate", rate, "--batch", batch, "--seed", seed]
        )
        metrics = json.loads(
            job.command(base + ["evaluate", "--cache", cache, "--model", model], capture=True)
        )
        (target / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        classes = json.loads((model / "model.json").read_text(encoding="utf-8"))["classes"]
        return {"type": "training", "classes": classes, "metrics": metrics}

    JOB.start(f"Training {target.name}", work)


def predict(model, device, threshold, data, suffix):
    program = need_binary()
    folder = model_path(model)
    with tempfile.TemporaryDirectory() as temp:
        image = Path(temp) / f"upload{suffix}"
        image.write_bytes(data)
        done = subprocess.run(
            [str(program), "predict", "--model", str(folder), "--image", str(image)]
            + ["--device", device, "--threshold", str(threshold)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
        )
    if done.returncode:
        raise ValueError(done.stderr.strip() or "Prediction failed")
    return json.loads(done.stdout)


class Handler(BaseHTTPRequestHandler):
    token = secrets.token_urlsafe(24)

    def log_message(self, *args):
        pass

    def allowed_host(self):
        port = self.server.server_address[1]
        return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def reply(self, status, body, kind="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self.allowed_host():
            return self.reply(403, {"error": "Forbidden"})
        path = urlparse(self.path).path
        if path == "/":
            page = (Path(__file__).parent / "index.html").read_text(encoding="utf-8")
            return self.reply(200, page.replace("__TOKEN__", self.token).encode(), "text/html; charset=utf-8")
        if path == "/status":
            return self.reply(
                200,
                {
                    "built": binary().is_file(),
                    "encoder": DEFAULT_ENCODER.is_file(),
                    "models": model_dirs(),
                    "running": JOB.running,
                    "title": JOB.title,
                    "log": "\n".join(JOB.log),
                    "result": JOB.result,
                },
            )
        self.reply(404, {"error": "Not found"})

    def do_POST(self):
        # The token is only readable by the page served above, which blocks
        # other websites open in the same browser from starting jobs.
        if not self.allowed_host() or self.headers.get("X-Token") != self.token:
            return self.reply(403, {"error": "Forbidden. Reload the page."})
        url = urlparse(self.path)
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 <= length <= MAX_UPLOAD:
                raise ValueError("Upload is too large")
            body = self.rfile.read(length)
            if url.path == "/predict":
                query = {k: v[0] for k, v in parse_qs(url.query).items()}
                suffix = Path(query.get("file", "")).suffix.lower()
                if suffix not in IMAGE_TYPES:
                    raise ValueError("Choose a JPEG, PNG or WebP image")
                threshold = number(query, "threshold", 0.6, float, 0.0, 1.0)
                return self.reply(
                    200, predict(query.get("model"), device_of(query), threshold, body, suffix)
                )
            actions = {"/build": start_build, "/setup": start_setup, "/train": start_train}
            if url.path == "/cancel":
                JOB.cancel()
            elif url.path in actions:
                actions[url.path](json.loads(body or b"{}"))
            else:
                return self.reply(404, {"error": "Not found"})
            self.reply(200, {"ok": True})
        except Exception as error:  # message is shown in the page
            self.reply(400, {"error": str(error)})


def main():
    parser = argparse.ArgumentParser(description="Local web interface for ant-cv")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Open http://127.0.0.1:{args.port} in your browser. Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        JOB.cancel()
        sys.exit(0)


if __name__ == "__main__":
    main()
