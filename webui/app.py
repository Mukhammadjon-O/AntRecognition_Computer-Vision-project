#!/usr/bin/env python3
"""Local web interface for ant-cv. Uses only the Python standard library."""

import argparse
import csv
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
DEFAULT_ENCODER = ROOT / "models" / "first" / "encoder.safetensors"
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp"}
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,60}")
MAX_UPLOAD = 30 * 1024 * 1024
SAMPLES = ROOT / "test-images"
CACHED = re.compile(r"cached (\d+)/(\d+)")
EPOCH = re.compile(r"epoch=(\d+) train_loss=(\S+) val_loss=(\S+) macro_f1=(\S+)")


def binary():
    return ROOT / "target" / "release" / ("ant-cv.exe" if os.name == "nt" else "ant-cv")


def outdated():
    """True if the Rust source changed after the program was built."""
    built = binary().stat().st_mtime
    return any(p.stat().st_mtime > built for p in [*(ROOT / "src").glob("*.rs"), ROOT / "data" / "english_names.csv"])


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
                if any(part.startswith(".") for part in photo.relative_to(species).parts):
                    continue  # Hidden files, and thumbnails in hidden folders.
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
        raise ValueError(
            "Need at least two species folders that contain JPEG, PNG or WebP photos, "
            "for example ants/Lasius_niger/photo.jpg"
        )
    small = [name for name, ids in counts.items() if len(ids) < 3]
    if small:
        raise ValueError("Each species needs at least 3 specimens. Too few: " + ", ".join(small))
    return rows


def read_manifest(manifest):
    with open(manifest, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = {"path", "species", "specimen_id"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError("The CSV has no column named: " + ", ".join(sorted(missing)))
        rows = list(reader)
    if not rows:
        raise ValueError("The CSV has no photos")
    for row in rows:  # The program ignores stray spaces too.
        for key in ("species", "specimen_id"):
            row[key] = (row[key] or "").strip()
    return rows


def has_splits(rows):
    filled = sum(bool((row.get("split") or "").strip()) for row in rows)
    if 0 < filled < len(rows):
        raise ValueError("Fill in the split column for every photo, or leave it empty for all")
    return filled > 0


def read_source(text):
    """Return the folder or CSV the user typed in, and its rows."""
    # Windows "Copy as path" puts quotes around the path.
    text = (text or "").strip().strip('"')
    source = Path(text).expanduser()
    if not text or not source.exists():
        raise ValueError("Enter a photo folder or a manifest CSV that exists")
    source = source.resolve()
    return source, scan_folder(source) if source.is_dir() else read_manifest(source)


def summary(form):
    """Count photos and specimens per species, without starting anything."""
    source, rows = read_source(form.get("data"))
    species = {}
    for row in rows:
        entry = species.setdefault(row["species"], [0, set()])
        entry[0] += 1
        entry[1].add(row["specimen_id"])
    skipped = {}
    if source.is_dir():
        for path in source.rglob("*"):
            kind = path.suffix.lower()
            if path.is_file() and not path.name.startswith(".") and kind not in IMAGE_TYPES:
                skipped[kind or "no extension"] = skipped.get(kind or "no extension", 0) + 1
    return {
        "species": [[name, photos, len(ids)] for name, (photos, ids) in sorted(species.items())],
        "skipped": skipped,
        "has_splits": has_splits(rows),
    }


def number(form, key, default, kind, low, high):
    try:
        value = kind(form.get(key) or default)
    except ValueError:
        raise ValueError(f"{key} must be a number" if kind is float else f"{key} must be a whole number")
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


def next_run_name():
    number = 1
    while (RUNS / f"run-{number}").exists():
        number += 1
    return f"run-{number}"


def model_dirs():
    found = [ROOT / "models" / "first"]
    if RUNS.is_dir():
        found += sorted(p / "model" for p in RUNS.iterdir())
    # Training saves a model after each better epoch; offer it only once training ends.
    return [
        p.relative_to(ROOT).as_posix()
        for p in found
        if p != JOB.unfinished and (p / "model.json").is_file()
    ]


def model_path(name):
    if name not in model_dirs():
        raise ValueError("Unknown model")
    return ROOT / name


def model_info(name):
    data = json.loads((ROOT / name / "model.json").read_text(encoding="utf-8"))
    return {
        "name": name,
        "classes": data["classes"],
        "validation": {k: data["validation"][k] for k in ("samples", "accuracy")},
        "ready": (ROOT / name / "encoder.safetensors").is_file(),
    }


def list_models():
    models = []
    for name in model_dirs():
        try:
            models.append(model_info(name))
        except (OSError, ValueError, KeyError):
            pass  # A run that is being written or was damaged by hand.
    return models


def list_samples():
    """Held-out test photos the user can try, with the credit their licence requires."""
    with open(SAMPLES / "labels.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return [
        {"file": r["path"], "species": r["species"], "credit": r["credit"], "page": r["specimen_url"]}
        for r in rows
    ]


class Job:
    """Runs one command sequence at a time and keeps its log."""

    def __init__(self):
        self.lock = threading.Lock()
        self.running = False
        self.title = ""
        self.log = []
        self.result = None
        self.error = None
        self.process = None
        self.thread = None
        self.cancelled = False
        self.stage = ""
        self.done = self.total = 0
        self.epochs = []
        self.unfinished = None  # Model folder that is still being trained.

    def start(self, title, work):
        with self.lock:
            if self.running:
                raise ValueError("Another job is still running")
            self.running, self.title, self.log = True, title, []
            self.result, self.error, self.cancelled = None, None, False
            self.stage, self.done, self.total, self.epochs = "", 0, 0, []
            self.unfinished = None
            self.thread = threading.Thread(target=self._run, args=(work,), daemon=True)
            self.thread.start()

    def _run(self, work):
        try:
            self.result = work(self)
            self.write("Finished.")
        except Exception as error:  # shown to the user in the page
            self.error = str(error)
            self.write(f"FAILED: {error}")
        finally:
            self.running = False

    def write(self, line):
        self.log.append(line)
        del self.log[:-500]
        cached, epoch = CACHED.search(line), EPOCH.search(line)
        if cached:
            self.done, self.total = int(cached[1]), int(cached[2])
        elif epoch:
            self.done = int(epoch[1])
            self.epochs.append([self.done] + [float(epoch[i]) for i in (2, 3, 4)])

    def step(self, stage, args, capture=False, total=0):
        """Run a program. Progress goes to the log; stdout is returned if capture."""
        self.stage, self.done, self.total = stage, 0, total
        self.write("$ " + " ".join(str(a) for a in args))
        began = time.monotonic()
        # A separate process group lets cancel() also stop compilers started by cargo.
        group = (
            {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
            if os.name == "nt"
            else {"start_new_session": True}
        )
        with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as out:
            with self.lock:
                if self.cancelled:
                    raise RuntimeError("Cancelled")
                self.process = subprocess.Popen(
                    [str(a) for a in args],
                    cwd=ROOT,
                    stdin=subprocess.DEVNULL,
                    stdout=out if capture else subprocess.PIPE,
                    stderr=subprocess.PIPE if capture else subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    **group,
                )
            last = problem = ""
            with self.process.stderr if capture else self.process.stdout as stream:
                for line in stream:
                    last = line.strip() or last
                    if line.startswith("Error: "):
                        problem = line[len("Error: ") :].strip()
                    self.write(line.rstrip())
            code = self.process.wait()
            if self.cancelled:
                raise RuntimeError("Cancelled")
            if code:
                # ant-cv names the file first and gives the cause on the last line.
                if problem:
                    last = problem if last == f"Error: {problem}" else f"{problem} ({last})"
                raise RuntimeError(f"{stage} failed. {last}")
            self.write(f"{stage}: {time.monotonic() - began:.1f} s")
            out.seek(0)
            return out.read() if capture else ""

    def cancel(self):
        with self.lock:
            self.cancelled = True
            process = self.process
        if not self.running or process is None or process.poll() is not None:
            return
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True)
        else:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def stop(self):
        """Cancel and wait, so an unfinished run folder is cleaned up before exit."""
        if self.running:
            self.cancel()
            self.thread.join(15)


JOB = Job()


def need_binary():
    if not binary().is_file():
        raise ValueError("The program is not built yet. Use the Set up button first.")
    return binary()


def find_cargo():
    # A terminal opened before Rust was installed does not have cargo on its PATH.
    home = Path.home() / ".cargo" / "bin" / ("cargo.exe" if os.name == "nt" else "cargo")
    cargo = shutil.which("cargo") or (str(home) if home.is_file() else None)
    if not cargo:
        raise ValueError("Rust is not installed. Install it from https://rustup.rs, then try again.")
    return cargo


def start_setup(form):
    """Build the program, then download the encoder if it is missing."""
    build = [find_cargo(), "build", "--release", "--locked"]
    if form.get("cuda"):
        build += ["--features", "cuda"]

    def work(job):
        job.step("Building the program", build)
        job.step("Downloading the encoder", [binary(), "setup"])

    JOB.start("Set up", work)


def start_train(form):
    program = need_binary()
    target = run_dir(form.get("name"))
    if target.exists():
        raise ValueError("That run name is already used. Choose a new one.")
    if not DEFAULT_ENCODER.is_file():
        raise ValueError("The encoder is not downloaded yet. Use the Set up button first.")
    source, rows = read_source(form.get("data"))
    split_already = has_splits(rows)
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
        job.unfinished = target / "model"
        try:
            return train_in(job)
        except Exception:
            # Keep a fully trained model if only testing failed; remove anything half-made.
            if job.unfinished:
                shutil.rmtree(target, ignore_errors=True)
            raise

    def train_in(job):
        base = [program, "--threads", threads]
        manifest = source
        if source.is_dir():
            raw = target / "raw.csv"
            with open(raw, "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, ["path", "species", "specimen_id"])
                writer.writeheader()
                writer.writerows(rows)
            job.write(f"Found {len(rows)} photos in {source}")
            manifest = raw
        if not split_already:
            split = target / "manifest.csv"
            job.step(
                "Checking and splitting the photos",
                base + ["prepare", "--input", manifest, "--output", split, "--seed", seed],
            )
            manifest = split
        cache, model = target / "cache", target / "model"
        job.step(
            "Reading the photos",
            base
            + ["cache", "--manifest", manifest, "--weights", DEFAULT_ENCODER, "--output", cache]
            + ["--device", device, "--batch", encoder_batch],
        )
        job.step(
            "Training",
            base
            + ["train", "--cache", cache, "--output", model, "--epochs", epochs]
            + ["--patience", patience, "--learning-rate", rate, "--batch", batch, "--seed", seed],
            total=epochs,
        )
        job.unfinished = None
        metrics = json.loads(
            job.step(
                "Testing",
                base + ["evaluate", "--cache", cache, "--model", model],
                capture=True,
            )
        )
        (target / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        trained = json.loads((model / "model.json").read_text(encoding="utf-8"))
        return {
            "model": model.relative_to(ROOT).as_posix(),
            "classes": trained["classes"],
            "epoch": trained["selected_epoch"],
            "validation": trained["validation"],
            "test": metrics,
        }

    JOB.start(f"Training {target.name}", work)


def predict(model, device, threshold, data, suffix):
    program = need_binary()
    folder = model_path(model)
    if not (folder / "encoder.safetensors").is_file():
        raise ValueError("The encoder is not downloaded yet. Use the Set up button first.")
    with tempfile.TemporaryDirectory() as temp:
        image = Path(temp) / f"upload{suffix}"
        image.write_bytes(data)
        done = subprocess.run(
            [str(program), "predict", "--model", str(folder), "--image", str(image)]
            + ["--device", device, "--threshold", str(threshold)]
            + ["--top-k", "10"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
        )
    if done.returncode:
        message = done.stderr.strip().replace(str(image), "the photo")
        raise ValueError(message or "Prediction failed")
    return json.loads(done.stdout)


class Handler(BaseHTTPRequestHandler):
    token = secrets.token_urlsafe(24)

    def log_message(self, *args):
        pass

    def allowed_host(self):
        port = self.server.server_address[1]
        return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def reply(self, status, body, kind="application/json", nonce=None):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if nonce:
            self.send_header(
                "Content-Security-Policy",
                f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'; "
                "img-src 'self' blob:; connect-src 'self'; base-uri 'none'; "
                "form-action 'none'; frame-ancestors 'none'",
            )
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self.allowed_host():
            return self.reply(403, {"error": "Forbidden"})
        path = urlparse(self.path).path
        if path == "/":
            page = (Path(__file__).parent / "index.html").read_text(encoding="utf-8")
            nonce = secrets.token_urlsafe(16)
            page = page.replace("__TOKEN__", self.token).replace("__NONCE__", nonce)
            return self.reply(200, page.encode(), "text/html; charset=utf-8", nonce)
        if path == "/samples":
            return self.reply(200, list_samples())
        if path.startswith("/samples/"):
            name = path[len("/samples/") :]
            if name in {sample["file"] for sample in list_samples()}:
                return self.reply(200, (SAMPLES / name).read_bytes(), "image/png")
        if path == "/status":
            built = binary().is_file()
            return self.reply(
                200,
                {
                    "built": built,
                    "outdated": built and outdated(),
                    "encoder": DEFAULT_ENCODER.is_file(),
                    "models": list_models(),
                    "next_run": next_run_name(),
                    "job": {
                        "running": JOB.running,
                        "title": JOB.title,
                        "stage": JOB.stage,
                        "done": JOB.done,
                        "total": JOB.total,
                        "epochs": list(JOB.epochs),
                        "log": "\n".join(list(JOB.log)),
                        "error": JOB.error,
                        "result": JOB.result,
                    },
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
                raise ValueError("The photo is larger than 30 MB")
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
            actions = {"/setup": start_setup, "/train": start_train}
            if url.path == "/check":
                return self.reply(200, summary(json.loads(body or b"{}")))
            if url.path == "/cancel":
                JOB.cancel()
            elif url.path in actions:
                actions[url.path](json.loads(body or b"{}"))
            else:
                return self.reply(404, {"error": "Not found"})
            self.reply(200, {"ok": True})
        except Exception as error:  # message is shown in the page
            self.reply(400, {"error": str(error)})


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows this option would let two copies share one port.
    allow_reuse_address = os.name != "nt"


def interrupt(*_):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description="Local web interface for ant-cv")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    args = parser.parse_args()
    try:
        server = Server(("127.0.0.1", args.port), Handler)
    except OSError as error:
        sys.exit(f"Cannot use port {args.port}: {error}. Try --port {args.port + 1}")
    address = f"http://127.0.0.1:{args.port}"
    print(f"Open {address} in your browser. Press Ctrl+C to stop.", flush=True)
    # Closing the terminal should also stop a running job and clean up after it.
    for name in ("SIGTERM", "SIGHUP"):
        number = getattr(signal, name, None)
        # nohup ignores SIGHUP so that a long run survives closing the terminal.
        if number and signal.getsignal(number) != signal.SIG_IGN:
            signal.signal(number, interrupt)
    if not args.no_browser:
        threading.Thread(target=webbrowser.open, args=(address,), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        JOB.stop()


if __name__ == "__main__":
    main()
