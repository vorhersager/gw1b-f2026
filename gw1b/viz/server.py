"""Serve the 3D visualizer: the static page plus a small JSON API over the run directories.

    python -m gw1b.viz.server --runs $GW1B_SCRATCH/users/$USER/runs [more dirs...] --port 6007

    GET /                                   the page (gw1b/viz/static/index.html)
    GET /api/runs                           runs under the roots: name, dir, checkpoint steps, frames, last metrics
    GET /api/timeline?run=<name>            the run as a film (gw1b/viz/timeline.py): layout of the tiles, one summary
                                            per frame, checkpoint steps on disk, steps still without a frame
    GET /api/frame?run=&step=&part=png|json one frame: the atlas image / its header (value ranges, statistics, probe
                                            completions). Written on first request if the checkpoint is still on disk;
                                            &shrink=2|4|8 (here and on /api/timeline) pools the tiles for slow
                                            connections: open the page as  /?shrink=2
    GET /api/metrics?run=                   loss, learning rate, gradient norm and validation loss over the steps
    GET /api/generate?run=&step=&prompt=&max_new=32&temperature=0&seed=0
                                            a traced autoregressive completion (gw1b/viz/trace.py): per generated
                                            token the residual stream per layer, attention over the context and
                                            the next-token distribution; the run's tokenizer (config data.tokenizer)
    GET /api/export?run=<name>&step=<N>     one checkpoint as JSON tiles (the format before the timeline; kept for
                                            notebooks that read it); &compare=previous|none|<M>

While a page follows a run, the server also captures a frame of every new checkpoint in the background, so the
timeline stays complete although the trainer deletes old checkpoints. Nobody watching = nothing captured: for an
unattended run start `python -m gw1b.viz.timeline --run <dir> --watch` as a CPU job (docs/VISUALIZER.md).

`gw1b viz` runs this inside your Jupyter job on port 6007 so the `gw1b jupyter` tunnel reaches it. Runs on CPU
(JAX_PLATFORMS=cpu) so it never competes with training for the GPU; a 1.15B checkpoint takes ~1 minute to reduce.
"""
from __future__ import annotations

import argparse
import gzip
import json
import logging
import mimetypes
import os
import threading
import time
import urllib.parse
from collections import OrderedDict
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

from . import export as ex
from . import timeline as tl
from . import trace as tr

STATIC = ex.STATIC_DIR


def _has_frames(d: str) -> bool:
    return any(os.path.exists(os.path.join(f, "layout.json")) for f in tl.frame_dirs(d))


def scan_runs(roots: list[str]) -> list[dict]:
    """Every directory with checkpoints/ (or captured frames) directly under a root, or the root itself; the run
    written to last comes first."""
    runs = []
    seen = set()
    for root in roots:
        root = os.path.abspath(root)
        candidates = [root] + sorted(os.path.join(root, d) for d in os.listdir(root)) if os.path.isdir(root) else []
        for d in candidates:
            if d in seen or not (os.path.isdir(os.path.join(d, "checkpoints")) or _has_frames(d)):
                continue
            seen.add(d)
            try:
                steps = ex.checkpoint_steps(d)
            except Exception:  # noqa: BLE001 - a run being written right now
                steps = []
            frames = tl.frame_steps(d)
            if not steps and not frames:
                continue
            latest = max(steps + frames)
            info = {"name": os.path.relpath(d, root) if d != root else os.path.basename(d), "dir": d,
                    "steps": steps, "frames": frames, "latest": latest, "metrics": ex.metrics_at(d, latest)}
            cfg_path = os.path.join(d, "config.yaml")
            if os.path.exists(cfg_path):
                try:
                    m = ex.load_config(cfg_path).model
                    info["model"] = {"n_layers": m.n_layers, "d_model": m.d_model, "n_params": m.n_params}
                except Exception:  # noqa: BLE001
                    pass
            runs.append(info)

    def touched(r: dict) -> float:   # when training last wrote a checkpoint (looking at a run must not move it up)
        for p in (os.path.join(r["dir"], "checkpoints"), *tl.frame_dirs(r["dir"])):
            if os.path.exists(p):
                return os.path.getmtime(p)
        return 0.0

    runs.sort(key=touched, reverse=True)
    return runs


class Exports:
    """Export cache: memory + <run>/viz/*.json on disk; one export at a time (they are CPU/RAM heavy)."""

    def __init__(self, tile: int):
        self.tile = tile
        self.mem: dict[tuple, dict] = {}
        self.lock = threading.Lock()

    def get(self, run_dir: str, step: int | None, compare) -> dict:
        steps = ex.checkpoint_steps(run_dir)
        if not steps:
            raise FileNotFoundError(f"no checkpoints in {run_dir}")
        step = steps[-1] if step is None else step
        if compare == "previous":
            earlier = [s for s in steps if s < step]
            compare = earlier[-1] if earlier else None
        key = (run_dir, step, compare, self.tile)
        if key in self.mem:
            return self.mem[key]
        with self.lock:
            if key in self.mem:
                return self.mem[key]
            path = os.path.join(run_dir, "viz", f"step-{step}" + (f"-vs-{compare}" if compare is not None else "") + ".json")
            data = None
            if os.path.exists(path):
                try:
                    with open(path) as f:
                        data = json.load(f)
                    if data.get("tile") != self.tile:
                        data = None
                except ValueError:
                    data = None
            if data is None:
                data = ex.export_run(run_dir, step, compare, self.tile)
                try:
                    ex.write_json(data, path)
                except OSError:
                    pass   # read-only run directory (someone else's): memory cache only
            self.mem[key] = data
            if len(self.mem) > 12:   # bound the memory: drop the oldest
                self.mem.pop(next(iter(self.mem)))
            return data


class Timelines:
    """Frames of the runs: written on demand and, for the runs a page is following, as their checkpoints appear."""

    def __init__(self, tile: int = 56, prompts: list[str] | None = None, max_new: int = 16, init: bool = False,
                 follow_seconds: float = 3600.0):
        self.kw = dict(tile=tile, prompts=prompts or None, max_new=max_new, init=init or None)   # None: as the run's capture.json
        self.work = threading.Lock()                      # one checkpoint is reduced at a time
        self.followed: dict[str, float] = {}              # run dir -> when a page last asked for its timeline
        self.follow_seconds = follow_seconds
        self.index_cache: dict[str, tuple[tuple, dict]] = {}
        self.small: OrderedDict[tuple, tuple[bytes, bytes]] = OrderedDict()   # pooled frames (shrink > 1)
        self.stop = threading.Event()
        self.background = False                           # is run_forever running (new checkpoints get frames)?

    # -- what exists --------------------------------------------------------------
    def index(self, run_dir: str, follow: bool = True) -> dict:
        if follow:
            self.followed[run_dir] = time.time()
        try:
            on_disk = ex.checkpoint_steps(run_dir)
        except Exception:  # noqa: BLE001
            on_disk = []
        frames = tl.frame_steps(run_dir)
        if not frames and on_disk:                        # first look at this run: its latest checkpoint
            with self.work:
                if not tl.frame_steps(run_dir):
                    tl.capture(run_dir, steps=[on_disk[-1]], **self.kw)
            frames = tl.frame_steps(run_dir)
        sig = tuple((s, os.path.getmtime(tl.frame_paths(run_dir, s)[1])) for s in frames)
        cached = self.index_cache.get(run_dir)
        if cached is None or cached[0] != sig:
            idx = tl.load_index(run_dir)
            if idx is None:
                raise FileNotFoundError(f"no checkpoints and no frames in {run_dir}")
            cached = (sig, idx)
            self.index_cache[run_dir] = cached
        have = set(frames)
        out = dict(cached[1])
        out.update({"on_disk": on_disk, "pending": [s for s in on_disk if s not in have],
                    "can_generate": bool(on_disk) and self._has_tokenizer(run_dir),
                    "capturing": self.background or tl.watcher_alive(run_dir)})
        return out

    @staticmethod
    def _has_tokenizer(run_dir: str) -> bool:
        try:
            return os.path.exists(ex.load_config(os.path.join(run_dir, "config.yaml")).data.tokenizer)
        except Exception:  # noqa: BLE001
            return False

    # -- one frame ----------------------------------------------------------------
    def frame(self, run_dir: str, step: int, shrink: int = 1) -> tuple[bytes, bytes]:
        """(PNG bytes, header JSON bytes) of a step; reduces the checkpoint first if it has no frame yet."""
        png_path, json_path = tl.frame_paths(run_dir, step)
        if not os.path.exists(json_path):
            with self.work:
                if not os.path.exists(json_path):
                    tl.capture(run_dir, steps=[step], **self.kw)
            if not os.path.exists(json_path):
                raise FileNotFoundError(f"step {step} has no frame and its checkpoint is not on disk any more")
        if shrink <= 1:
            with open(png_path, "rb") as f1, open(json_path, "rb") as f2:
                return f1.read(), f2.read()
        key = (run_dir, step, shrink, os.path.getmtime(json_path))
        if key not in self.small:
            png, header = tl.read_frame(run_dir, step)
            layout = tl.read_layout(run_dir)
            small = tl.shrink_layout(layout, shrink)
            atlas, header = tl.shrink_frame(layout, small, tl.read_png(png), header, shrink)
            self.small[key] = (tl.write_png(atlas), ex.dumps(header).encode())
            while len(self.small) > 64:
                self.small.popitem(last=False)
        return self.small[key]

    # -- background ---------------------------------------------------------------
    def capture_followed(self) -> int:
        """One round: the missing frames of every run a page asked about within the last hour — except the runs a
        `gw1b viz --watch` job is capturing (it has the memory for the recorded prompts; this may be a login node)."""
        n = 0
        now = time.time()
        for run_dir, seen in list(self.followed.items()):
            if now - seen > self.follow_seconds:
                self.followed.pop(run_dir, None)
                continue
            if tl.watcher_alive(run_dir):
                continue
            try:
                with self.work:
                    n += len(tl.capture(run_dir, **self.kw))
            except Exception as e:  # noqa: BLE001 - a checkpoint appearing or disappearing right now
                print(f"[viz] background capture of {run_dir}: {type(e).__name__}: {e}", flush=True)
        return n

    def run_forever(self, interval: float) -> None:
        self.background = True
        while not self.stop.wait(interval):
            self.capture_followed()


class Models:
    """Numpy models (+ tokenizer) per (run, step) for /api/generate; a few are kept, one generation at a time."""

    def __init__(self):
        self.mem: dict[tuple, tuple] = {}
        self.lock = threading.Lock()

    def get(self, run_dir: str, step: int | None):
        from ..tokenizer import Tokenizer
        steps = ex.checkpoint_steps(run_dir)
        if not steps:
            raise FileNotFoundError(f"no checkpoints in {run_dir}")
        step = steps[-1] if step is None else step
        if step not in steps:
            raise FileNotFoundError(f"the checkpoint of step {step} is not on disk any more (the trainer keeps the last "
                                    f"few); a prompt can run on: {', '.join(map(str, steps))}")
        key = (run_dir, step)
        if key not in self.mem:
            cfg = ex.load_config(os.path.join(run_dir, "config.yaml"))
            tok_path = cfg.data.tokenizer
            if not os.path.exists(tok_path):
                raise FileNotFoundError(f"this run has no tokenizer to encode a prompt with (config data.tokenizer = {tok_path})")
            model = tr.NumpyModel(ex.load_params(run_dir, step), cfg.model)
            self.mem[key] = (model, Tokenizer(tok_path))
            while len(self.mem) > 2:
                self.mem.pop(next(iter(self.mem)))
        return self.mem[key]

    def generate(self, run_dir: str, step: int | None, prompt: str, max_new: int, temperature: float, seed: int) -> dict:
        with self.lock:
            model, tok = self.get(run_dir, step)
            out = tr.trace_generate(model, tok, prompt, max_new=max_new, temperature=temperature, seed=seed)
            out["run"] = os.path.basename(run_dir.rstrip("/"))
            out["step"] = ex.checkpoint_steps(run_dir)[-1] if step is None else step
            return out


class Handler(SimpleHTTPRequestHandler):
    roots: list[str] = []
    exports: Exports
    timelines: Timelines
    models: Models
    runs_cache: tuple[float, list[dict]] = (0.0, [])
    runs_ttl = 5.0

    def log_message(self, fmt, *args):  # quieter log
        if "/api/" in fmt % args or " 200 " not in fmt % args:
            super().log_message(fmt, *args)

    def _send(self, body: bytes, ctype: str, status=HTTPStatus.OK, compress: bool = False):
        if compress and len(body) > 2048 and "gzip" in self.headers.get("Accept-Encoding", ""):
            body = gzip.compress(body, 5)
            encoding = "gzip"
        else:
            encoding = None
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if encoding:
            self.send_header("Content-Encoding", encoding)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, status=HTTPStatus.OK):
        self._send(obj if isinstance(obj, bytes) else ex.dumps(obj).encode(), "application/json", status, compress=True)

    def _file(self, rel: str):
        path = os.path.normpath(os.path.join(STATIC, rel.lstrip("/")))
        if not path.startswith(STATIC) or not os.path.isfile(path):
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
        if path.endswith(".js"):
            ctype = "text/javascript"
        with open(path, "rb") as f:
            body = f.read()
        self._send(body, ctype, compress=ctype.startswith("text/"))

    @classmethod
    def _runs(cls, fresh: bool = False) -> list[dict]:
        t, runs = cls.runs_cache
        if fresh or time.time() - t > cls.runs_ttl:
            runs = scan_runs(cls.roots)
            cls.runs_cache = (time.time(), runs)
        return runs

    def _run_dir(self, name: str) -> str | None:
        for fresh in (False, True):                          # a run that appeared since the last scan
            for r in self._runs(fresh):
                if r["name"] == name or r["dir"] == os.path.abspath(name):
                    return r["dir"]
        return None

    def do_GET(self):  # noqa: N802
        url = urllib.parse.urlsplit(self.path)
        q = urllib.parse.parse_qs(url.query)
        arg = lambda k, default="": q.get(k, [default])[0]   # noqa: E731
        try:
            if url.path in ("/", "/index.html"):
                return self._file("index.html")
            if url.path == "/favicon.ico":
                self.send_response(HTTPStatus.NO_CONTENT); self.end_headers(); return None
            if url.path == "/api/runs":
                return self._json({"roots": self.roots, "runs": self._runs(fresh=True)})
            if not url.path.startswith("/api/"):
                return self._file(url.path)
            run_dir = self._run_dir(arg("run"))
            if run_dir is None:
                return self._json({"error": f"unknown run {arg('run')!r}; see /api/runs"}, HTTPStatus.NOT_FOUND)
            step = int(arg("step")) if arg("step").isdigit() else None
            shrink = int(arg("shrink", "1")) if arg("shrink", "1") in ("1", "2", "4", "8") else 1
            if url.path == "/api/timeline":
                idx = self.timelines.index(run_dir, follow=arg("follow", "1") != "0")
                if shrink > 1:
                    idx = {**idx, "layout": tl.shrink_layout(idx["layout"], shrink)}
                return self._json(idx)
            if url.path == "/api/metrics":
                return self._json(tl.metrics_series(run_dir))
            if url.path == "/api/frame":
                if step is None:
                    return self._json({"error": "frame needs &step="}, HTTPStatus.BAD_REQUEST)
                png, header = self.timelines.frame(run_dir, step, shrink)
                if arg("part", "json") == "png":
                    return self._send(png, "image/png")
                return self._json(header)
            if url.path == "/api/export":
                cmp_ = arg("compare", "previous")
                compare = None if cmp_ in ("none", "") else int(cmp_) if cmp_.isdigit() else "previous"
                return self._json(self.exports.get(run_dir, step, compare))
            if url.path == "/api/generate":
                max_new = max(1, min(256, int(arg("max_new", "32") or 32)))
                temperature = max(0.0, float(arg("temperature", "0") or 0))
                return self._json(self.models.generate(run_dir, step, arg("prompt"), max_new, temperature,
                                                       int(arg("seed", "0") or 0)))
            return self._json({"error": f"no such endpoint {url.path}"}, HTTPStatus.NOT_FOUND)
        except FileNotFoundError as e:
            return self._json({"error": str(e)}, HTTPStatus.NOT_FOUND)
        except (BrokenPipeError, ConnectionResetError):
            return None
        except Exception as e:  # noqa: BLE001
            return self._json({"error": f"{type(e).__name__}: {e}"}, HTTPStatus.INTERNAL_SERVER_ERROR)


def serve(roots: list[str], host: str = "0.0.0.0", port: int = 6007, tile: int = 56, legacy_tile: int = 48,
          prompts: list[str] | None = None, max_new: int = 16, init: bool = False,
          capture_interval: float | None = 60.0) -> ThreadingHTTPServer:
    """The server (not started). capture_interval: seconds between background capture rounds for the runs a page
    follows; None = frames are only written when a page asks for them."""
    Handler.roots = [os.path.abspath(r) for r in roots]
    Handler.exports = Exports(legacy_tile)
    Handler.timelines = Timelines(tile, prompts, max_new, init)
    Handler.models = Models()
    Handler.runs_cache = (0.0, [])
    httpd = ThreadingHTTPServer((host, port), Handler)
    httpd.daemon_threads = True
    if capture_interval:
        threading.Thread(target=Handler.timelines.run_forever, args=(capture_interval,), daemon=True).start()
    return httpd


def main(argv=None) -> None:
    os.environ.setdefault("JAX_PLATFORMS", "cpu")   # never take GPU memory from the training/notebook next to us
    logging.getLogger("absl").setLevel(logging.ERROR)   # Orbax warns "directory is read only" on every look
    ap = argparse.ArgumentParser(description="GW1B 3D model visualizer server")
    ap.add_argument("--runs", nargs="+", default=[os.path.join(os.environ.get("GW1B_SCRATCH", "."), "users",
                                                                os.environ.get("USER", "student"), "runs")],
                    help="directories whose sub-directories are runs (default: your runs folder)")
    ap.add_argument("--port", type=int, default=6007)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--tile", type=int, default=56, help="cells along d_model in a new run's frames (default 56)")
    ap.add_argument("--prompt", action="append", default=[], help="record a completion of this prompt in every frame "
                    "the server writes (repeatable; loads the whole model for each checkpoint)")
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--init", action="store_true", help="add step 0 (weights rebuilt from the run's seed) to runs "
                    "that are captured from their first checkpoint")
    ap.add_argument("--no-capture", action="store_true", help="do not capture new checkpoints in the background")
    ap.add_argument("--interval", type=float, default=60.0, help="seconds between background capture rounds")
    a = ap.parse_args(argv)
    httpd = serve(a.runs, a.host, a.port, a.tile, prompts=a.prompt, max_new=a.max_new, init=a.init,
                  capture_interval=None if a.no_capture else a.interval)
    n = len(scan_runs(Handler.roots))
    print(f"[viz] {n} run(s) under {', '.join(Handler.roots)}", flush=True)
    print(f"[viz] serving on http://{a.host}:{a.port}  (through the gw1b jupyter tunnel: http://localhost:{a.port})", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
