"""A training run as a film: one compact frame per checkpoint, for the timeline of the 3D visualizer.

    python -m gw1b.viz.timeline --run <run dir>                 # a frame for every checkpoint on disk that has none
    python -m gw1b.viz.timeline --run <run dir> --watch         # ... and keep capturing while the run trains
    python -m gw1b.viz.timeline --run <run dir> --watch --prompt "The capital of France is"   # + a completion per frame

Why frames. The trainer keeps the last `run.ckpt_keep` checkpoints (plus every `ckpt_keep_every`-th), so the history
of a run's weights is gone unless something looks at each checkpoint while it exists. A frame is everything the page
shows of one checkpoint, small enough to keep for the whole run (GW-1B: 4.6 GB of weights -> about 4 MB):

    <run>/viz/frames/layout.json          the tensors, their tiles, and where each tile sits in the atlas (once per run)
    <run>/viz/frames/step-000009500.png   the atlas: all tiles in one RGBA image, 8 bits per channel
    <run>/viz/frames/step-000009500.json  per tensor: the value range behind each 8-bit channel, statistics, histogram;
                                          the run's metrics at that step; recorded probe completions (--prompt)

Tiles. Every cell of a tile summarises a block of `by x bx` weights; the block edge is the same for all tensors of
a run (GW-1B: 32 x 32 = 1024 weights per cell, so a column pair of a Q/K/V tile is one attention head). The four
channels of a cell are

    R  block RMS of the weights            (magnitude)       G  block mean of the weights            (sign)
    B  block RMS of w - w_previous         (update size)     A  block mean of w - w_previous         (update sign)

Tiles are stored with the residual-stream axis (d_model) along y and the other axis (heads x head_dim, d_ff,
vocabulary) along x, whatever the orientation of the array, so the page can draw every tensor the same way.

Memory. A checkpoint is read one module at a time (embedding, block 0, block 1, ...) with Orbax's partial restore,
this step and the step it is compared with, so the 1.15B model needs ~1.5 GB instead of 9.2 GB. Recording probe
completions needs the whole model once (4.6 GB as float32).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import socket
import struct
import time
import zlib
from typing import Any, Callable, Iterable

import numpy as np

from ..config import ModelConfig, TrainConfig, load_config
from . import export as ex

FORMAT = 2
MAX_CELLS = 1024            # longest side of a tile, in cells (the vocabulary axis is the one that gets there)
MAX_ATLAS_WIDTH = 2048
CHANNELS = ("rms", "mean", "drms", "dmean")

ORIENT = {  # parameter (name inside its module) -> which array axis is the residual stream (d_model)
    "embed.embedding": 1, "wpe.embedding": 1, "lm_head.kernel": 0,
    "attn.q_proj.kernel": 0, "attn.k_proj.kernel": 0, "attn.v_proj.kernel": 0, "attn.o_proj.kernel": 1,
    "mlp.gate_proj.kernel": 0, "mlp.up_proj.kernel": 0, "mlp.down_proj.kernel": 1,
}


# ---------------------------------------------------------------------------
# files
# ---------------------------------------------------------------------------
def _writable(path: str) -> bool:
    """Can this directory be written to, or created (its nearest existing ancestor is writable)?"""
    while not os.path.exists(path):
        parent = os.path.dirname(path)
        if parent == path:
            return False
        path = parent
    return os.path.isdir(path) and os.access(path, os.W_OK | os.X_OK)


def frames_dir(run_dir: str) -> str:
    """Where this process writes the frames of a run: <run>/viz/frames, or — for a run directory that belongs to
    someone else — a folder of its own ($GW1B_VIZ_CACHE, default $GW1B_SCRATCH/users/$USER/viz-cache)."""
    run_dir = os.path.abspath(run_dir)
    own = os.path.join(run_dir, "viz", "frames")
    if _writable(own):
        return own
    root = os.environ.get("GW1B_VIZ_CACHE") or (
        os.path.join(os.environ["GW1B_SCRATCH"], "users", os.environ.get("USER", "student"), "viz-cache")
        if os.environ.get("GW1B_SCRATCH") else os.path.join(os.path.expanduser("~"), ".cache", "gw1b-viz"))
    tag = hashlib.sha1(run_dir.encode()).hexdigest()[:12]
    return os.path.join(root, f"{os.path.basename(run_dir)}-{tag}", "frames")


def frame_dirs(run_dir: str) -> list[str]:
    """Where frames of a run are read from: the run's own folder first (its owner's capture), then ours."""
    own = os.path.join(os.path.abspath(run_dir), "viz", "frames")
    mine = frames_dir(run_dir)
    return [own] if mine == own else [own, mine]


def _step_base(step: int) -> str:
    return f"step-{int(step):09d}"


def frame_paths(run_dir: str, step: int) -> tuple[str, str]:
    """(atlas .png, header .json) of a step: where the frame is, or where this process would write it."""
    dirs = frame_dirs(run_dir)
    for d in dirs:
        base = os.path.join(d, _step_base(step))
        if os.path.exists(base + ".json"):
            return base + ".png", base + ".json"
    base = os.path.join(dirs[-1], _step_base(step))
    return base + ".png", base + ".json"


def frame_steps(run_dir: str) -> list[int]:
    """Steps that have a complete frame (the .json is written last)."""
    steps = set()
    for d in frame_dirs(run_dir):
        if not os.path.isdir(d):
            continue
        for name in os.listdir(d):
            if name.startswith("step-") and name.endswith(".json") and os.path.exists(os.path.join(d, name[:-5] + ".png")):
                try:
                    steps.add(int(name[5:-5]))
                except ValueError:
                    pass
    return sorted(steps)


def _write_atomic(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def write_png(rgba: np.ndarray) -> bytes:
    """[H, W, 4] uint8 -> PNG bytes (RGBA8, no row filters, zlib): exactly the bytes that went in come back out."""
    h, w, c = rgba.shape
    assert c == 4 and rgba.dtype == np.uint8
    rows = np.zeros((h, 1 + w * 4), np.uint8)          # every scanline starts with its filter type: 0 = none
    rows[:, 1:] = rgba.reshape(h, w * 4)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows.tobytes(), 4)) + chunk(b"IEND", b""))


def read_png(data: bytes) -> np.ndarray:
    """The inverse of write_png (RGBA8 without row filters — the only PNGs this module writes)."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG"
    pos, idat, w = 8, [], 0
    h = 0
    while pos < len(data):
        n, tag = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        if tag == b"IHDR":
            w, h, depth, ctype = struct.unpack(">IIBB", body[:10])
            assert depth == 8 and ctype == 6, "expected RGBA8"
        elif tag == b"IDAT":
            idat.append(body)
        pos += 12 + n
    rows = np.frombuffer(zlib.decompress(b"".join(idat)), np.uint8).reshape(h, 1 + w * 4)
    assert not rows[:, 0].any(), "row filters are not supported"
    return rows[:, 1:].reshape(h, w, 4).copy()


# ---------------------------------------------------------------------------
# tiles: geometry
# ---------------------------------------------------------------------------
def block_edge(d_model: int, tile: int) -> int:
    """Weights per cell edge: the smallest power of two that leaves at most `tile` cells along d_model."""
    b = 1
    while math.ceil(d_model / b) > max(1, tile):
        b *= 2
    return b


def _axis_block(dim: int, b: int) -> int:
    while math.ceil(dim / b) > MAX_CELLS:
        b *= 2
    return b


def residual_axis(name: str, shape: tuple[int, ...], d_model: int) -> int:
    parts = name.split(".")
    key = ".".join(parts[2:]) if parts[0] == "blocks" and len(parts) > 2 and parts[1].isdigit() else name
    if key in ORIENT:
        return ORIENT[key]
    return 1 if len(shape) == 2 and shape[0] != d_model and shape[1] == d_model else 0


def _pack(tensors: list[dict[str, Any]]) -> tuple[int, int]:
    """Shelf-pack the tiles (tallest and widest first) into an atlas; sets x, y on every tensor."""
    area = sum(t["h"] * t["w"] for t in tensors)
    widest = max(t["w"] for t in tensors)
    width = max(widest, min(MAX_ATLAS_WIDTH, 1 << math.ceil(math.log2(math.sqrt(area * 1.15) + 1))))
    x = y = shelf = 0
    for i in sorted(range(len(tensors)), key=lambda i: (-tensors[i]["h"], -tensors[i]["w"], i)):
        t = tensors[i]
        if x + t["w"] > width:
            x, y, shelf = 0, y + shelf, 0
        t["x"], t["y"] = x, y
        x += t["w"]
        shelf = max(shelf, t["h"])
    return width, y + shelf


def make_layout(shapes: dict[str, tuple[int, ...]], model: ModelConfig, tile: int = 56) -> dict[str, Any]:
    """Tile size and atlas position of every tensor. Depends on the shapes and `tile` only, so it is the same for
    every checkpoint of a run."""
    b = block_edge(model.d_model, tile)
    tensors = []
    for name in sorted(shapes, key=ex._sort_key):
        shape = tuple(int(s) for s in shapes[name])
        group, label, layer = ex.classify(name)
        n = int(np.prod(shape))
        if len(shape) == 1:
            ax, dy, dx = 0, shape[0], 1
        elif len(shape) == 2:
            ax = residual_axis(name, shape, model.d_model)
            dy, dx = shape[ax], shape[1 - ax]
        else:
            ax, dy, dx = 0, shape[0], n // shape[0]
        by = _axis_block(dy, b)
        bx = _axis_block(dx, b) if dx > 1 else 1
        tensors.append({"id": name, "label": label, "group": group, "layer": layer, "shape": list(shape), "n": n,
                        "t": bool(ax == 1), "h": math.ceil(dy / by), "w": math.ceil(dx / bx), "by": by, "bx": bx})
    width, height = _pack(tensors)
    return {"format": FORMAT, "tile": int(tile), "block": b, "atlas": [width, height], "tensors": tensors,
            "n_params": int(sum(t["n"] for t in tensors)),
            "model": {"vocab_size": model.vocab_size, "d_model": model.d_model, "n_layers": model.n_layers,
                      "n_heads": model.n_heads, "n_kv_heads": model.n_kv_heads, "head_dim": model.head_dim,
                      "d_ff": model.d_ff, "max_seq_len": model.max_seq_len, "activation": model.activation,
                      "norm": model.norm, "pos": model.pos, "tie_embeddings": model.tie_embeddings,
                      "dtype": model.dtype}}


# ---------------------------------------------------------------------------
# tiles: values
# ---------------------------------------------------------------------------
def _block_sums(a: np.ndarray, b0: int, b1: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """a [R, C] -> per (b0 x b1) block: sum of squares, sum, number of weights (float64 [r, c]; ragged edges counted
    as they are)."""
    rr, cc = a.shape
    r, c = math.ceil(rr / b0), math.ceil(cc / b1)
    if rr != r * b0 or cc != c * b1:
        a = np.pad(a, ((0, r * b0 - rr), (0, c * b1 - cc)))
    blk = a.reshape(r, b0, c, b1)
    ss = np.einsum("ijkl,ijkl->ik", blk, blk).astype(np.float64)
    sm = blk.sum(axis=(1, 3), dtype=np.float64)
    cnt = (np.minimum(b0, rr - np.arange(r) * b0)[:, None] * np.minimum(b1, cc - np.arange(c) * b1)[None, :])
    return ss, sm, cnt.astype(np.float64)


def _q_magnitude(v: np.ndarray) -> tuple[np.ndarray, float, float]:
    """>= 0 values -> uint8 on a square-root scale between the tile's min and max (finer steps near the minimum,
    where most cells of a heavy-tailed tile are). Decode: lo + (q / 255)^2 * (hi - lo)."""
    lo, hi = float(v.min()), float(v.max())
    if not hi > lo:
        return np.zeros(v.shape, np.uint8), lo, lo
    return np.round(255.0 * np.sqrt((v - lo) / (hi - lo))).astype(np.uint8), lo, hi


def _q_signed(v: np.ndarray) -> tuple[np.ndarray, float]:
    """Signed values -> uint8, linear and symmetric: 127 is zero. Decode: (q - 127) / 127 * m."""
    m = float(np.abs(v).max())
    if not m > 0:
        return np.full(v.shape, 127, np.uint8), 0.0
    return np.round(127.0 + 127.0 * v / m).astype(np.uint8), m


def decode_tile(tile: np.ndarray, q: list[float]) -> np.ndarray:
    """uint8 [h, w, 4] + the header's ranges -> float64 [h, w, 4] (rms, mean, drms, dmean)."""
    f = tile.astype(np.float64)
    out = np.empty(f.shape)
    out[..., 0] = q[0] + (f[..., 0] / 255.0) ** 2 * (q[1] - q[0])
    out[..., 1] = (f[..., 1] - 127.0) / 127.0 * q[2]
    out[..., 2] = q[3] + (f[..., 2] / 255.0) ** 2 * (q[4] - q[3])
    out[..., 3] = (f[..., 3] - 127.0) / 127.0 * q[5]
    return out


def _sig(x: float, digits: int = 6) -> float:
    return float(f"{float(x):.{digits}g}") if math.isfinite(float(x)) else 0.0


def _display(rms: np.ndarray, mean: np.ndarray, drms: np.ndarray | None, dmean: np.ndarray | None) -> list[float]:
    """Robust colour ranges of the four channels: 1st..99th percentile of the magnitudes, 99th of |signed|."""
    out = [np.percentile(rms, 1), np.percentile(rms, 99), np.percentile(np.abs(mean), 99)]
    if drms is None:
        out += [0.0, 0.0, 0.0]
    else:
        out += [np.percentile(drms, 1), np.percentile(drms, 99), np.percentile(np.abs(dmean), 99)]
    return [_sig(v) for v in out]


def _histogram(a: np.ndarray, bins: int) -> dict[str, Any]:
    f = a.reshape(-1)
    if f.size > 2_000_000:       # large tensors: a strided sample (stride coprime to the usual dimensions)
        k = f.size // 1_000_000
        k += 1 - k % 2
        while k % 3 == 0 or k % 5 == 0 or k % 7 == 0 or k % 19 == 0:
            k += 2
        f = f[::k]
    lim = float(np.percentile(np.abs(f), 99.9)) or 1e-6
    counts, _ = np.histogram(f, bins=bins, range=(-lim, lim))
    return {"lim": _sig(lim), "counts": counts.astype(int).tolist()}


def reduce_tensor(w: np.ndarray, prev: np.ndarray | None, t: dict[str, Any], hist_bins: int = 32
                  ) -> tuple[np.ndarray, dict[str, Any]]:
    """One tensor -> its tile (uint8 [h, w, 4]) and header entry (ranges, statistics, histogram)."""
    a = np.asarray(w, np.float32)
    a = a.reshape(-1, 1) if a.ndim == 1 else a.reshape(a.shape[0], -1)
    b0, b1 = (t["bx"], t["by"]) if t["t"] else (t["by"], t["bx"])
    canon = (lambda m: m.T) if t["t"] else (lambda m: m)
    ss, sm, cnt = _block_sums(a, b0, b1)
    rms, mean = canon(np.sqrt(ss / cnt)), canon(sm / cnt)
    n = float(a.size)
    mu, ms = float(sm.sum() / n), float(ss.sum() / n)
    lo, hi = float(a.min()), float(a.max())
    entry: dict[str, Any] = {"s": [_sig(mu), _sig(math.sqrt(max(0.0, ms - mu * mu))), _sig(math.sqrt(ms)),
                                   _sig(max(abs(lo), abs(hi))), _sig(lo), _sig(hi)],        # mean std rms absmax min max
                             "hist": _histogram(a, hist_bins)}
    tile = np.zeros((t["h"], t["w"], 4), np.uint8)
    tile[..., 0], r_lo, r_hi = _q_magnitude(rms)
    tile[..., 1], g_m = _q_signed(mean)
    drms = dmean = None
    q = [r_lo, r_hi, g_m, 0.0, 0.0, 0.0]
    tile[..., 3] = 127
    if prev is not None and prev.shape == w.shape:
        p = np.asarray(prev, np.float32)
        d = a - (p.reshape(-1, 1) if p.ndim == 1 else p.reshape(p.shape[0], -1))
        dss, dsm, _ = _block_sums(d, b0, b1)
        drms, dmean = canon(np.sqrt(dss / cnt)), canon(dsm / cnt)
        tile[..., 2], q[3], q[4] = _q_magnitude(drms)
        tile[..., 3], q[5] = _q_signed(dmean)
        d_rms = math.sqrt(float(dss.sum() / n))
        entry["ds"] = [_sig(d_rms), _sig(float(dsm.sum() / n)), _sig(max(abs(float(d.min())), abs(float(d.max())))),
                       _sig(d_rms / (math.sqrt(ms) or 1e-30))]                              # rms mean absmax relative
    entry["q"] = [_sig(v, 7) for v in q]
    entry["d"] = _display(rms, mean, drms, dmean)
    return tile, entry


# ---------------------------------------------------------------------------
# reading a checkpoint a module at a time
# ---------------------------------------------------------------------------
class CheckpointReader:
    """One checkpoint step as host numpy arrays, a few tensors at a time.

    The saved tree's structure comes from the checkpoint's own metadata (as in export.load_params) and every leaf
    is requested as a plain np.ndarray, so it does not matter how many devices wrote it. `load(names)` restores
    just those leaves (Orbax `partial_restore`); if this Orbax cannot, the whole model is read once instead.
    """

    def __init__(self, run_dir: str, step: int):
        import jax
        import orbax.checkpoint as ocp
        self.run_dir, self.step = os.path.abspath(run_dir), int(step)
        self.item_dir = os.path.join(self.run_dir, "checkpoints", str(step), "model")
        if not os.path.isdir(self.item_dir):
            raise FileNotFoundError(f"no model checkpoint at {self.item_dir}")
        self._ocp = ocp
        self._ckptr = ocp.PyTreeCheckpointer()
        meta = self._ckptr.metadata(self.item_dir)
        tree = getattr(meta, "item_metadata", None) or getattr(meta, "tree", meta)
        self._keys: dict[str, tuple[str, ...]] = {}
        self.shapes: dict[str, tuple[int, ...]] = {}
        for path, leaf in jax.tree_util.tree_flatten_with_path(tree)[0]:
            keys = tuple(str(getattr(k, "key", getattr(k, "name", getattr(k, "idx", k)))) for k in path)
            name = ".".join(keys[:-1] if keys and keys[-1] == "value" else keys)
            self._keys[name] = keys
            self.shapes[name] = tuple(int(s) for s in leaf.shape)
        self._all: dict[str, np.ndarray] | None = None
        self.partial = True

    def load(self, names: Iterable[str]) -> dict[str, np.ndarray]:
        names = list(names)
        if self._all is None and self.partial:
            try:
                return self._load_partial(names)
            except Exception as e:  # noqa: BLE001 - an Orbax without partial_restore, or a tree it cannot subset
                print(f"[viz] partial restore not available ({type(e).__name__}: {e}); reading the whole checkpoint")
                self.partial = False
        if self._all is None:
            self._all = ex.load_params(self.run_dir, self.step)
        return {n: self._all[n] for n in names}

    def _load_partial(self, names: list[str]) -> dict[str, np.ndarray]:
        ocp = self._ocp
        item: dict[str, Any] = {}
        args: dict[str, Any] = {}
        for n in names:
            keys = self._keys[n]
            a, b = item, args
            for k in keys[:-1]:
                a, b = a.setdefault(k, {}), b.setdefault(k, {})
            a[keys[-1]] = 0
            b[keys[-1]] = ocp.RestoreArgs(restore_type=np.ndarray)
        restored = self._ckptr.restore(self.item_dir, args=ocp.args.PyTreeRestore(item=item, restore_args=args,
                                                                                  partial_restore=True))
        out = {}
        for n in names:
            node = restored
            for k in self._keys[n]:
                node = node[k]
            out[n] = np.asarray(node, dtype=np.float32)
        return out

    def close(self) -> None:
        self._all = None
        try:
            self._ckptr.close()
        except Exception:  # noqa: BLE001
            pass


def module_of(name: str) -> str:
    """'blocks.3.attn.q_proj.kernel' -> 'blocks.3'; 'embed.embedding' -> 'embed' (what is read together)."""
    parts = name.split(".")
    return ".".join(parts[:2]) if parts[0] == "blocks" and len(parts) > 1 else parts[0]


# ---------------------------------------------------------------------------
# one frame
# ---------------------------------------------------------------------------
def read_layout(run_dir: str) -> dict[str, Any] | None:
    for d in frame_dirs(run_dir):
        path = os.path.join(d, "layout.json")
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
    return None


def _run_config(run_dir: str) -> TrainConfig:
    return load_config(os.path.join(run_dir, "config.yaml"))


def record_probes(params: dict[str, np.ndarray], cfg: TrainConfig, prompts: list[str], max_new: int = 16,
                  temperature: float = 0.0) -> list[dict[str, Any]]:
    """A traced completion of every prompt with these weights (gw1b/viz/trace.py, numpy on the CPU)."""
    from ..tokenizer import Tokenizer
    from .trace import NumpyModel, compact_trace, trace_generate
    tok = Tokenizer(cfg.data.tokenizer)
    model = NumpyModel(params, cfg.model)
    return [compact_trace(trace_generate(model, tok, p, max_new=max_new, temperature=temperature)) for p in prompts]


def export_frame(run_dir: str, step: int, compare: int | None | str = "previous", tile: int = 56,
                 prompts: list[str] | None = None, max_new: int = 16, temperature: float = 0.0,
                 init: dict[str, np.ndarray] | None = None, log: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Write the frame of one checkpoint step and return its header.

    compare: the step the update channels are measured against — 'previous' = the nearest earlier checkpoint that is
    still on disk, None = none (the update channels stay empty), 0 with `init` = the initial weights.
    """
    run_dir = os.path.abspath(run_dir)
    t0 = time.time()
    cfg = _run_config(run_dir)
    on_disk = ex.checkpoint_steps(run_dir)
    step = int(step)
    if step not in on_disk and not (step == 0 and init is not None):
        raise FileNotFoundError(f"step {step} is not among the checkpoints on disk {on_disk}")
    if compare == "previous":
        earlier = [s for s in on_disk if s < step]
        compare = earlier[-1] if earlier else (0 if init is not None and step > 0 else None)
    cur = None if step == 0 else CheckpointReader(run_dir, step)
    prev = CheckpointReader(run_dir, int(compare)) if compare not in (None, 0) else None
    shapes = cur.shapes if cur is not None else {k: v.shape for k, v in init.items()}
    out_dir = frames_dir(run_dir)
    layout = read_layout(run_dir)
    if layout is None:
        layout = make_layout(shapes, cfg.model, tile)
    if not os.path.exists(os.path.join(out_dir, "layout.json")):   # also when the owner's layout is read-only for us
        _write_atomic(os.path.join(out_dir, "layout.json"), json.dumps(layout, separators=(",", ":")).encode())
    full: dict[str, np.ndarray] | None = None
    probes = None
    if prompts and step > 0:
        full = cur.load(list(shapes))                         # the probe needs the whole model anyway
        try:
            probes = record_probes(full, cfg, prompts, max_new, temperature)
        except FileNotFoundError as e:                        # no tokenizer at config data.tokenizer
            (log or print)(f"[viz] no probe completions: {e}")
    width, height = layout["atlas"]
    atlas = np.zeros((height, width, 4), np.uint8)
    atlas[..., 1] = atlas[..., 3] = 127
    entries: list[dict[str, Any]] = []
    tensors = layout["tensors"]
    i = 0
    while i < len(tensors):                                   # one module (embedding, a block, ...) at a time
        j = i
        while j < len(tensors) and module_of(tensors[j]["id"]) == module_of(tensors[i]["id"]):
            j += 1
        names = [t["id"] for t in tensors[i:j]]
        if step == 0:
            w = {n: init[n] for n in names}
        else:
            w = {n: full[n] for n in names} if full is not None else cur.load(names)
        if compare == 0 and init is not None:
            p = {n: init[n] for n in names}
        else:
            p = prev.load([n for n in names if n in prev.shapes]) if prev is not None else {}
        for t in tensors[i:j]:
            if tuple(w[t["id"]].shape) != tuple(t["shape"]):
                raise ValueError(f"{t['id']}: shape {w[t['id']].shape} does not match the run's layout {t['shape']} "
                                 f"(delete {frames_dir(run_dir)} if the model changed)")
            tl, entry = reduce_tensor(w[t["id"]], p.get(t["id"]), t)
            atlas[t["y"]:t["y"] + t["h"], t["x"]:t["x"] + t["w"]] = tl
            entries.append(entry)
        i = j
    for r in (cur, prev):
        if r is not None:
            r.close()
    metrics = ex.metrics_at(run_dir, step)
    header = {"format": FORMAT, "run": os.path.basename(run_dir.rstrip("/")), "step": step,
              "compare_step": None if compare is None else int(compare),
              "tokens_seen": int(metrics.get("tokens_seen", step * cfg.tokens_per_step)),
              "metrics": {k: v for k, v in metrics.items() if isinstance(v, (int, float))},
              "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"), "tensors": entries}
    if probes:
        header["probes"] = probes
    header["seconds"] = round(time.time() - t0, 1)
    png_path, json_path = (os.path.join(out_dir, _step_base(step) + ext) for ext in (".png", ".json"))
    _write_atomic(png_path, write_png(atlas))
    _write_atomic(json_path, ex.dumps(header).encode())       # last: its presence marks the frame complete
    if log:
        rel = [e["ds"][3] for e in entries if "ds" in e]
        log(f"[viz] frame {header['run']} step {step}" + (f" (Δ vs {compare})" if compare is not None else "")
            + f": {len(entries)} tensors, {os.path.getsize(png_path) / 1e6:.2f} MB"
            + (f", median relative update {100 * float(np.median(rel)):.2f}%" if rel else "")
            + (f", {len(probes)} probe(s)" if probes else "") + f" [{header['seconds']}s]")
    return header


def init_params(run_dir: str) -> dict[str, np.ndarray]:
    """The weights the run started from: the model rebuilt from config.yaml with the run's seed (JAX's random
    numbers do not depend on the device, so this is what the training job drew). Needs the whole model in memory."""
    import jax
    from flax import nnx
    from ..model import GW1BModel
    from ..sharding import resolve_config
    cfg = resolve_config(_run_config(run_dir))
    model = GW1BModel(cfg.model, rngs=nnx.Rngs(cfg.run.seed))
    out = {}
    for path, leaf in jax.tree_util.tree_flatten_with_path(nnx.state(model, nnx.Param))[0]:
        keys = [str(getattr(k, "key", getattr(k, "name", getattr(k, "idx", k)))) for k in path]
        if keys and keys[-1] == "value":
            keys = keys[:-1]
        out[".".join(keys)] = np.asarray(leaf, dtype=np.float32)
    return out


# ---------------------------------------------------------------------------
# the run as a whole: index, metrics, smaller copies
# ---------------------------------------------------------------------------
def read_frame(run_dir: str, step: int) -> tuple[bytes, dict[str, Any]]:
    png_path, json_path = frame_paths(run_dir, step)
    with open(json_path) as f:
        header = json.load(f)
    with open(png_path, "rb") as f:
        return f.read(), header


def frame_summary(header: dict[str, Any]) -> dict[str, Any]:
    """What the page needs from a frame before it loads it: per tensor the RMS, the relative update and the colour
    ranges (so scales over the whole run, the update chart and the slab heights do not wait for 38 atlases)."""
    ts = header["tensors"]
    has_delta = header.get("compare_step") is not None
    m = header.get("metrics", {})
    return {"step": header["step"], "compare_step": header.get("compare_step"), "tokens_seen": header.get("tokens_seen"),
            "metrics": {k: m[k] for k in ("train/loss", "val/loss", "train/lr", "train/grad_norm", "perf/tokens_per_s",
                                          "cost/gpu_hours") if k in m},
            "exported_at": header.get("exported_at"),
            "rms": [t["s"][2] for t in ts],
            "rel": [_sig(t["ds"][3], 4) if "ds" in t else 0.0 for t in ts] if has_delta else None,
            "disp": [_sig(v, 4) for t in ts for v in t["d"]],     # 6 per tensor: the colour ranges of its tile
            "probes": [{"prompt": p["prompt"], "completion": p["completion"]} for p in header.get("probes", [])]}


def metrics_series(run_dir: str, max_points: int = 4000) -> dict[str, list[float]]:
    """The curves under the timeline, from metrics.jsonl: train loss, learning rate, gradient norm, validation loss."""
    out: dict[str, list[float]] = {"step": [], "loss": [], "lr": [], "gnorm": [], "val_step": [], "val_loss": []}
    path = os.path.join(run_dir, "metrics.jsonl")
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("train/loss") is not None:
                out["step"].append(r["step"]); out["loss"].append(_sig(r["train/loss"], 5))
                out["lr"].append(_sig(r.get("train/lr") or 0.0, 4)); out["gnorm"].append(_sig(r.get("train/grad_norm") or 0.0, 4))
            if r.get("val/loss") is not None:
                out["val_step"].append(r["step"]); out["val_loss"].append(_sig(r["val/loss"], 5))
    n = len(out["step"])
    if n > max_points:                                        # resumed runs log some steps twice: keep it bounded
        keep = np.unique(np.linspace(0, n - 1, max_points).astype(int))
        for k in ("step", "loss", "lr", "gnorm"):
            out[k] = [out[k][i] for i in keep]
    return out


def load_index(run_dir: str) -> dict[str, Any] | None:
    """Layout + one summary per frame + the run's schedule: everything the page asks for before any frame."""
    run_dir = os.path.abspath(run_dir)
    layout = read_layout(run_dir)
    if layout is None:
        return None
    frames = []
    for step in frame_steps(run_dir):
        try:
            with open(frame_paths(run_dir, step)[1]) as f:
                frames.append(frame_summary(json.load(f)))
        except (OSError, ValueError, KeyError):
            continue
    out = {"format": FORMAT, "run": os.path.basename(run_dir.rstrip("/")), "layout": layout, "frames": frames}
    try:
        cfg = _run_config(run_dir)
        out.update({"total_steps": cfg.resolved_total_steps(), "tokens_per_step": cfg.tokens_per_step,
                    "ckpt_every": cfg.run.ckpt_every, "ckpt_keep": cfg.run.ckpt_keep,
                    "ckpt_keep_every": cfg.run.ckpt_keep_every,
                    "optim": {"name": cfg.optim.name, "lr": cfg.optim.lr, "schedule": cfg.optim.schedule,
                              "warmup_steps": cfg.optim.warmup_steps, "weight_decay": cfg.optim.weight_decay}})
    except Exception:  # noqa: BLE001 - a frames folder without its run (a copied export)
        pass
    return out


def shrink_layout(layout: dict[str, Any], k: int) -> dict[str, Any]:
    """The layout of the same run with cells k times larger on both sides (k x k cells pooled into one)."""
    out = {**layout, "tile": max(1, layout["tile"] // k), "block": layout["block"] * k, "shrink": k * layout.get("shrink", 1)}
    out["tensors"] = [{**t, "h": math.ceil(t["h"] / k), "w": math.ceil(t["w"] / k) if t["w"] > 1 else 1,
                       "by": t["by"] * k, "bx": t["bx"] * k if t["w"] > 1 else t["bx"]} for t in layout["tensors"]]
    out["atlas"] = list(_pack(out["tensors"]))
    return out


def shrink_frame(layout: dict[str, Any], small: dict[str, Any], atlas: np.ndarray, header: dict[str, Any], k: int
                 ) -> tuple[np.ndarray, dict[str, Any]]:
    """Pool a frame to the `shrink_layout`: RMS channels by root-mean-square, mean channels by mean — what the
    exporter would have written with the larger block (up to the 8 bits of the stored tile)."""
    width, height = small["atlas"]
    out = np.zeros((height, width, 4), np.uint8)
    out[..., 1] = out[..., 3] = 127
    entries = []
    has_delta = header.get("compare_step") is not None
    for t, s, e in zip(layout["tensors"], small["tensors"], header["tensors"]):
        v = decode_tile(atlas[t["y"]:t["y"] + t["h"], t["x"]:t["x"] + t["w"]], e["q"])
        kx = k if t["w"] > 1 else 1
        pad = np.full((s["h"] * k, s["w"] * kx, 4), np.nan)
        pad[:t["h"], :t["w"]] = v
        blk = pad.reshape(s["h"], k, s["w"], kx, 4)
        rms = np.sqrt(np.nanmean(blk[..., 0] ** 2, axis=(1, 3)))
        mean = np.nanmean(blk[..., 1], axis=(1, 3))
        tile = np.zeros((s["h"], s["w"], 4), np.uint8)
        tile[..., 3] = 127
        q = [0.0] * 6
        tile[..., 0], q[0], q[1] = _q_magnitude(rms)
        tile[..., 1], q[2] = _q_signed(mean)
        drms = dmean = None
        if has_delta and "ds" in e:
            drms = np.sqrt(np.nanmean(blk[..., 2] ** 2, axis=(1, 3)))
            dmean = np.nanmean(blk[..., 3], axis=(1, 3))
            tile[..., 2], q[3], q[4] = _q_magnitude(drms)
            tile[..., 3], q[5] = _q_signed(dmean)
        out[s["y"]:s["y"] + s["h"], s["x"]:s["x"] + s["w"]] = tile
        entries.append({**e, "q": [_sig(x, 7) for x in q], "d": _display(rms, mean, drms, dmean)})
    return out, {**header, "tensors": entries}


# ---------------------------------------------------------------------------
# capturing a run
# ---------------------------------------------------------------------------
SETTINGS = "capture.json"    # what every frame of the run records
WATCHER = "watcher.json"     # heartbeat of a --watch job


def read_settings(run_dir: str) -> dict[str, Any]:
    """capture.json of a run: the prompts every frame records a completion of (with max_new and temperature) and
    whether the run starts with a step-0 frame. The capture that first names them writes it; captures that name
    none — the server's — use it, so the frames of a run record the same things whoever wrote them.

    Read from where this process writes frames: someone looking at another person's run keeps frames of their own
    (frames_dir) and does not take over the owner's prompts, which need the whole model in memory."""
    try:
        with open(os.path.join(frames_dir(run_dir), SETTINGS)) as f:
            s = json.load(f)
        return s if isinstance(s, dict) else {}
    except (OSError, ValueError):
        return {}


def _settle(run_dir: str, prompts: list[str] | None, max_new: int, temperature: float, init: bool | None
            ) -> tuple[list[str] | None, int, float, bool]:
    """This call's capture settings: what was asked for, else what the run's capture.json says; a call that asks
    for prompts or for step 0 writes them there. init=False means "not in this call" and stores nothing."""
    saved = read_settings(run_dir)
    now = dict(saved)
    if prompts:
        now.update(prompts=list(prompts), max_new=int(max_new), temperature=float(temperature))
    if init:
        now["init"] = True
    if now != saved:
        try:
            _write_atomic(os.path.join(frames_dir(run_dir), SETTINGS), json.dumps(now, indent=1).encode())
        except OSError:
            pass
    use_init = bool(now.get("init")) if init is None else bool(init)
    if not now.get("prompts"):
        return None, max_new, temperature, use_init
    return list(now["prompts"]), int(now.get("max_new", max_new)), float(now.get("temperature", temperature)), use_init


def _beat(run_dir: str, interval: float) -> None:
    try:
        _write_atomic(os.path.join(frames_dir(run_dir), WATCHER), json.dumps(
            {"host": socket.gethostname(), "pid": os.getpid(), "interval": interval, "time": time.time()}).encode())
    except OSError:
        pass


def watcher_alive(run_dir: str) -> bool:
    """Is a --watch job capturing this run (its heartbeat is fresh)? A server then leaves new checkpoints to it."""
    for d in frame_dirs(run_dir):
        path = os.path.join(d, WATCHER)
        try:
            with open(path) as f:
                interval = float(json.load(f).get("interval", 60.0))
            if time.time() - os.path.getmtime(path) < max(3.0 * interval, 180.0):
                return True
        except (OSError, ValueError, TypeError, AttributeError):
            continue
    return False


class _Lock:
    """<frame>.lock while a step is being reduced, so a server and a watcher job do not do the same minute of work."""

    def __init__(self, run_dir: str, step: int, stale_seconds: float = 1800.0):
        self.path = os.path.join(frames_dir(run_dir), _step_base(step) + ".lock")
        self.stale, self.held = stale_seconds, False

    def __enter__(self) -> "_Lock":
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        for _ in range(2):
            try:
                os.close(os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                self.held = True
                break
            except FileExistsError:
                try:
                    if time.time() - os.path.getmtime(self.path) > self.stale:
                        os.remove(self.path)        # left behind by a job that was killed
                        continue
                except OSError:
                    continue
                break
            except OSError:                         # read-only run directory: nothing to coordinate
                break
        return self

    def __exit__(self, *exc) -> None:
        if self.held:
            try:
                os.remove(self.path)
            except OSError:
                pass


def capture(run_dir: str, steps: Iterable[int] | None = None, tile: int = 56, prompts: list[str] | None = None,
            max_new: int = 16, temperature: float = 0.0, init: bool | None = None, force: bool = False,
            log: Callable[[str], None] | None = print, before: Callable[[], None] | None = None) -> list[int]:
    """Write the missing frames of a run, oldest checkpoint first (the one the trainer deletes next). Returns the
    steps written. A checkpoint that disappears while it is being read is skipped, not fatal.

    prompts and init left unset mean "as this run's frames have been captured so far" (capture.json, see
    read_settings); `before` is called ahead of every frame (the watcher's heartbeat)."""
    run_dir = os.path.abspath(run_dir)
    prompts, max_new, temperature, init = _settle(run_dir, prompts, max_new, temperature, init)
    on_disk = ex.checkpoint_steps(run_dir)
    have = set(frame_steps(run_dir))
    only = None if steps is None else set(int(s) for s in steps)
    todo = sorted(set(on_disk) if only is None else only & set(on_disk))
    todo = [s for s in todo if force or s not in have]
    start: dict[str, np.ndarray] | None = None
    written: list[int] = []
    layout = read_layout(run_dir)
    if layout is not None and layout["tile"] != tile and log:
        log(f"[viz] {frames_dir(run_dir)} was started with --tile {layout['tile']}; keeping that")
    # The initial weights stand in for "the checkpoint before the first one" — only for a run seen from its start
    # (no frame of an earlier step exists whose checkpoint is already gone).
    from_start = bool(on_disk) and not any(0 < s < on_disk[0] for s in have)
    step0 = 0 not in have or (force and (only is None or 0 in only))
    if init and from_start and (step0 or on_disk[0] in todo):
        if before:
            before()
        start = init_params(run_dir)
        if step0:
            with _Lock(run_dir, 0) as lock:
                if lock.held:
                    export_frame(run_dir, 0, None, tile, init=start, log=log)
                    written.append(0)
    for step in todo:
        if before:
            before()
        with _Lock(run_dir, step) as lock:
            if not lock.held or (not force and os.path.exists(frame_paths(run_dir, step)[1])):
                continue
            try:
                export_frame(run_dir, step, "previous", tile, prompts, max_new, temperature,
                             init=start if step == on_disk[0] else None, log=log)
                written.append(step)
            except (FileNotFoundError, OSError, ValueError, KeyError) as e:
                if log:
                    log(f"[viz] step {step} skipped: {type(e).__name__}: {e}")
    return written


def run_finished(run_dir: str) -> bool:
    try:
        with open(os.path.join(run_dir, "summary.json")) as f:
            s = json.load(f)
        return bool(s.get("finished")) and int(s.get("step", -1)) in set(frame_steps(run_dir))
    except (OSError, ValueError):
        return False


def watch(run_dir: str, interval: float = 60.0, stop: Callable[[], bool] | None = None, **kw) -> None:
    """Capture frames until the run is finished (summary.json) and its last checkpoint has one. While it runs, a
    heartbeat file tells the servers showing this run to leave its new checkpoints to this job."""
    log = kw.get("log", print)
    announced = False

    def beat() -> None:
        _beat(run_dir, interval)

    try:
        while not (stop and stop()):
            beat()
            try:
                capture(run_dir, before=beat, **kw)
            except Exception as e:  # noqa: BLE001 - a checkpoint being written right now; try again at the next round
                if log:
                    log(f"[viz] capture failed, retrying in {interval:.0f}s: {type(e).__name__}: {e}")
            if run_finished(run_dir):
                if log:
                    log(f"[viz] run finished; {len(frame_steps(run_dir))} frames in {frames_dir(run_dir)}")
                return
            if log and not announced:
                log(f"[viz] watching {run_dir} every {interval:.0f}s (Ctrl-C to stop; frames written so far are kept)")
                announced = True
            time.sleep(interval)
    finally:
        try:
            os.remove(os.path.join(frames_dir(run_dir), WATCHER))
        except OSError:
            pass


def main(argv=None) -> None:
    os.environ.setdefault("JAX_PLATFORMS", "cpu")   # never take GPU memory from the training job next to us
    logging.getLogger("absl").setLevel(logging.ERROR)   # Orbax warns "directory is read only" on every look
    ap = argparse.ArgumentParser(description="capture one visualizer frame per checkpoint of a run")
    ap.add_argument("--run", required=True, help="run directory (with checkpoints/ and config.yaml)")
    ap.add_argument("--watch", action="store_true", help="keep capturing new checkpoints until the run is finished")
    ap.add_argument("--interval", type=float, default=60.0, help="seconds between looks at the checkpoint folder")
    ap.add_argument("--tile", type=int, default=56, help="cells along d_model (default 56; GW-1B: 32 x 32 weights per cell)")
    ap.add_argument("--prompt", action="append", default=[], help="record a completion of this prompt in every frame "
                    "(repeatable; needs the run's tokenizer and the whole model in memory). Kept in the run's "
                    "capture.json, so later captures of the run record the same prompts")
    ap.add_argument("--max-new", type=int, default=16, help="tokens per recorded completion")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--init", action="store_true", help="also write step 0 (the initial weights, rebuilt from the "
                    "run's seed) so the first checkpoint shows its change from random initialisation")
    ap.add_argument("--steps", default=None, help="only these checkpoint steps (comma-separated)")
    ap.add_argument("--force", action="store_true", help="rewrite frames that exist")
    a = ap.parse_args(argv)
    kw = dict(tile=a.tile, prompts=a.prompt or None, max_new=a.max_new, temperature=a.temperature, init=a.init or None)
    steps = [int(s) for s in a.steps.split(",")] if a.steps else None
    if a.watch:
        try:
            watch(a.run, a.interval, steps=steps, **kw)
        except KeyboardInterrupt:
            pass
    else:
        done = capture(a.run, steps=steps, force=a.force, **kw)
        print(f"[viz] {len(done)} frame(s) written, {len(frame_steps(a.run))} in {frames_dir(a.run)}")


if __name__ == "__main__":
    main()
