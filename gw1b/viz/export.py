"""Exports for the 3D visualizer: pages to send around, and one checkpoint as JSON tiles.

    python -m gw1b.viz.export --run <run dir> --html run.html [--shrink 2] [--every 2]      # one self-contained file
    python -m gw1b.viz.export --run <run dir> --site folder/                                # index.html + data/ for a web server
    python -m gw1b.viz.export --run <run dir> [--step N] [--compare M] [--tile 48] [--out file.json]

--html and --site write the page with the run's timeline (the frames of gw1b/viz/timeline.py; checkpoints on disk
that have no frame yet are read first). The third form is the format before the timeline, kept for notebooks: every
2-D parameter of ONE checkpoint as an at most tile x tile grid of block RMS values (magnitude), block means (sign) and
block RMS of the change since the previous checkpoint, as JSON; vectors (norm scales) become one row. This module
also holds what the others share: reading a checkpoint as plain arrays (`load_params`), `checkpoint_steps`,
`metrics_at`. Runs on CPU (set JAX_PLATFORMS=cpu when a GPU is busy next to it).
"""
from __future__ import annotations

import argparse
import base64
import html
import json
import logging
import math
import os
import re
import shutil
import time
from typing import Any

import numpy as np

from ..config import load_config

ROLES = {  # parameter name -> (group, short label) for the layout
    "embed.embedding": ("embed", "token embedding"),
    "wpe.embedding": ("embed", "position embedding"),
    "input_norm.scale": ("norm", "norm (attn)"),
    "post_attn_norm.scale": ("norm", "norm (mlp)"),
    "attn.q_proj.kernel": ("attn", "Q"),
    "attn.k_proj.kernel": ("attn", "K"),
    "attn.v_proj.kernel": ("attn", "V"),
    "attn.o_proj.kernel": ("attn", "O"),
    "mlp.gate_proj.kernel": ("mlp", "gate"),
    "mlp.up_proj.kernel": ("mlp", "up"),
    "mlp.down_proj.kernel": ("mlp", "down"),
    "final_norm.scale": ("norm", "final norm"),
    "lm_head.kernel": ("head", "LM head"),
    "input_norm.bias": ("norm", "norm bias (attn)"),          # model.norm: layernorm
    "post_attn_norm.bias": ("norm", "norm bias (mlp)"),
    "final_norm.bias": ("norm", "final norm bias"),
}


# ---------------------------------------------------------------------------
# checkpoint access (no model object needed: the saved tree is read as plain arrays)
# ---------------------------------------------------------------------------
def checkpoint_steps(run_dir: str) -> list[int]:
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    if not os.path.isdir(ckpt_dir):
        return []
    import orbax.checkpoint as ocp
    mgr = ocp.CheckpointManager(os.path.abspath(ckpt_dir), options=ocp.CheckpointManagerOptions(read_only=True))
    try:
        return sorted(int(s) for s in mgr.all_steps())
    finally:
        mgr.close()


def load_params(run_dir: str, step: int) -> dict[str, np.ndarray]:
    """{'blocks.0.attn.q_proj.kernel': ndarray, ...} for one checkpoint step, as host numpy arrays.

    The checkpoint was written by a (possibly multi-GPU, FSDP-sharded) training job; restoring it without a target
    on another machine fails with Orbax's "Topology mismatch". So the parameter tree's structure is read from the
    checkpoint's own metadata and every leaf is requested as a plain np.ndarray — no devices, no sharding involved.
    """
    import jax
    import orbax.checkpoint as ocp
    item_dir = os.path.join(os.path.abspath(run_dir), "checkpoints", str(step), "model")
    if not os.path.isdir(item_dir):
        raise FileNotFoundError(f"no model checkpoint at {item_dir}")
    ckptr = ocp.PyTreeCheckpointer()
    try:
        meta = ckptr.metadata(item_dir)
        tree = getattr(meta, "item_metadata", None) or getattr(meta, "tree", meta)
        restore_args = jax.tree_util.tree_map(lambda m: ocp.RestoreArgs(restore_type=np.ndarray), tree)
        restored = ckptr.restore(item_dir, args=ocp.args.PyTreeRestore(restore_args=restore_args))
    finally:
        ckptr.close()
    out: dict[str, np.ndarray] = {}
    for path, leaf in jax.tree_util.tree_flatten_with_path(restored)[0]:
        keys = [str(getattr(k, "key", getattr(k, "name", getattr(k, "idx", k)))) for k in path]
        if keys and keys[-1] == "value":
            keys = keys[:-1]
        out[".".join(keys)] = np.asarray(leaf, dtype=np.float32)
    return out


# ---------------------------------------------------------------------------
# reduction
# ---------------------------------------------------------------------------
def _blocks(x: np.ndarray, n_rows: int, n_cols: int) -> tuple[np.ndarray, np.ndarray]:
    """View a 2-D array as (rows, bh, cols, bw) blocks with rows <= n_rows, cols <= n_cols (zero-padded),
    plus the matching block view of a ones-mask so padding does not count."""
    h, w = x.shape
    bh, bw = max(1, math.ceil(h / n_rows)), max(1, math.ceil(w / n_cols))
    rows, cols = math.ceil(h / bh), math.ceil(w / bw)
    ones = np.ones_like(x, dtype=np.float32)
    if rows * bh != h or cols * bw != w:
        pad = ((0, rows * bh - h), (0, cols * bw - w))
        x, ones = np.pad(x, pad), np.pad(ones, pad)
    return x.reshape(rows, bh, cols, bw), ones.reshape(rows, bh, cols, bw)


def tile_stats(x: np.ndarray, n: int) -> dict[str, Any]:
    """Block RMS and block mean as flat row-major lists: at most n x n cells for a matrix, 1 x n*n for a vector."""
    if x.ndim == 1:
        b, m = _blocks(x.reshape(1, -1), 1, n * n)
    else:
        b, m = _blocks(x.reshape(x.shape[0], -1), n, n)
    cnt = m.sum(axis=(1, 3)).clip(1)
    rms = np.sqrt((b.astype(np.float64) ** 2).sum(axis=(1, 3)) / cnt)
    mean = b.astype(np.float64).sum(axis=(1, 3)) / cnt
    return {"rows": int(b.shape[0]), "cols": int(b.shape[2]),
            "rms": np.round(rms, 7).astype(float).ravel().tolist(),
            "mean": np.round(mean, 7).astype(float).ravel().tolist()}


def array_stats(x: np.ndarray) -> dict[str, float]:
    f = x.astype(np.float64).ravel()
    return {"mean": float(f.mean()), "std": float(f.std()), "rms": float(np.sqrt((f ** 2).mean())),
            "absmax": float(np.abs(f).max()), "min": float(f.min()), "max": float(f.max())}


def histogram(x: np.ndarray, bins: int = 24) -> dict[str, list[float]]:
    f = x.ravel()
    if f.size > 2_000_000:   # sample for the big embeddings
        f = f[np.random.default_rng(0).choice(f.size, 2_000_000, replace=False)]
    lim = float(np.percentile(np.abs(f), 99.9)) or 1e-6
    counts, edges = np.histogram(f, bins=bins, range=(-lim, lim))
    return {"edges": np.round(edges, 7).astype(float).tolist(), "counts": counts.astype(int).tolist()}


def classify(name: str) -> tuple[str, str, int | None]:
    """'blocks.3.attn.q_proj.kernel' -> ('attn', 'Q', 3); 'embed.embedding' -> ('embed', 'token embedding', None)."""
    parts = name.split(".")
    layer = None
    if parts[0] == "blocks" and len(parts) > 2 and parts[1].isdigit():
        layer = int(parts[1])
        parts = parts[2:]
    key = ".".join(parts)
    group, label = ROLES.get(key, ("other", key))
    return group, label, layer


def metrics_at(run_dir: str, step: int) -> dict[str, Any]:
    """The last metrics.jsonl record at or before `step` (train loss, val loss, tokens, lr, throughput)."""
    path = os.path.join(run_dir, "metrics.jsonl")
    best: dict[str, Any] = {}
    if not os.path.exists(path):
        return best
    with open(path) as f:
        for line in f:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if rec.get("step", 0) <= step:
                best.update({k: v for k, v in rec.items() if v is not None})
            else:
                break
    return best


def export_run(run_dir: str, step: int | None = None, compare: int | None | str = "previous", tile: int = 48,
               hist_bins: int = 24) -> dict[str, Any]:
    """The visualizer's data for one checkpoint of a run (JSON-serialisable)."""
    run_dir = os.path.abspath(run_dir)
    steps = checkpoint_steps(run_dir)
    if not steps:
        raise FileNotFoundError(f"no checkpoints under {run_dir}/checkpoints")
    step = steps[-1] if step is None else int(step)
    if step not in steps:
        raise FileNotFoundError(f"step {step} not in {steps}")
    if compare == "previous":
        earlier = [s for s in steps if s < step]
        compare = earlier[-1] if earlier else None
    cfg = load_config(os.path.join(run_dir, "config.yaml"))
    t0 = time.time()
    params = load_params(run_dir, step)
    prev = load_params(run_dir, int(compare)) if compare is not None else {}
    tensors = []
    n_params = 0
    for name in sorted(params, key=_sort_key):
        w = params[name]
        n_params += int(w.size)
        group, label, layer = classify(name)
        entry: dict[str, Any] = {"id": name, "label": label, "group": group, "layer": layer,
                                 "shape": [int(s) for s in w.shape], "n": int(w.size),
                                 "stats": array_stats(w), "hist": histogram(w, hist_bins)}
        entry.update(tile_stats(w, tile))
        if name in prev and prev[name].shape == w.shape:
            d = w - prev[name]
            entry["delta"] = tile_stats(d, tile)["rms"]
            entry["delta_stats"] = array_stats(d)
            entry["delta_stats"]["rel"] = float(entry["delta_stats"]["rms"] / (entry["stats"]["rms"] or 1e-12))
        tensors.append(entry)
    m = cfg.model
    return {
        "run": os.path.basename(run_dir.rstrip("/")), "run_dir": run_dir, "step": step, "steps": steps,
        "compare_step": compare, "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "export_seconds": round(time.time() - t0, 1), "tile": tile, "n_params": n_params,
        "model": {"vocab_size": m.vocab_size, "d_model": m.d_model, "n_layers": m.n_layers, "n_heads": m.n_heads,
                  "n_kv_heads": m.n_kv_heads, "head_dim": m.head_dim, "d_ff": m.d_ff, "max_seq_len": m.max_seq_len,
                  "activation": m.activation, "norm": m.norm, "pos": m.pos, "tie_embeddings": m.tie_embeddings,
                  "dtype": m.dtype},
        "metrics": metrics_at(run_dir, step),
        "tensors": tensors,
    }


def _sort_key(name: str) -> tuple:
    parts = name.split(".")
    if parts[0] == "blocks" and parts[1].isdigit():
        return (1, int(parts[1]), name)
    return (0 if parts[0] in ("embed", "wpe") else 2, 0, name)


# ---------------------------------------------------------------------------
# outputs
# ---------------------------------------------------------------------------
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")


def clean(obj: Any) -> Any:
    """NaN/inf -> null (browsers reject them in JSON); numpy scalars -> Python."""
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def dumps(data: dict[str, Any]) -> str:
    return json.dumps(clean(data), separators=(",", ":"), allow_nan=False)


def write_json(data: dict[str, Any], path: str) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(dumps(data))
    os.replace(tmp, path)
    return path


# ---------------------------------------------------------------------------
# pages to send around: the timeline (gw1b/viz/timeline.py) as a folder or as one file
# ---------------------------------------------------------------------------
def _static(*parts: str) -> str:
    with open(os.path.join(STATIC_DIR, *parts), encoding="utf-8") as f:
        return f.read()


def inline_js() -> str:
    """three.js + OrbitControls + viz.js as one script without imports, for the pages that are sent around: they
    then load no script file, need no internet, and run where module files and blob: URLs are not allowed
    (file://, strict hosts)."""
    three, orbit, app = _static("vendor", "three.module.min.js"), _static("vendor", "OrbitControls.js"), _static("viz.js")
    m = re.search(r"export\s*\{([^}]*)\}\s*;?\s*$", three)
    assert m, "three.module.min.js has no trailing export list any more; update inline_js"
    pairs = []
    for item in m.group(1).split(","):
        local, _, public = item.strip().partition(" as ")
        if local:
            pairs.append(f"{(public or local).strip()}:{local.strip()}")
    three_js = "const THREE = (() => {\n" + three[:m.start()] + "\nreturn {" + ",".join(pairs) + "};\n})();\n"
    orbit, n1 = re.subn(r"import\s*\{([^}]*)\}\s*from\s*'three';", lambda mm: "const {" + mm.group(1) + "} = THREE;", orbit, count=1)
    orbit, n2 = re.subn(r"export\s*\{\s*OrbitControls\s*\}\s*;", "return { OrbitControls };", orbit, count=1)
    assert n1 == 1 and n2 == 1, "OrbitControls.js import/export changed; update inline_js"
    orbit_js = "const { OrbitControls } = (() => {\n" + orbit + "\n})();\n"
    assert app.startswith("// GW1B"), "viz.js header changed"
    lines = ("import * as THREE from 'three';", "import { OrbitControls } from './vendor/OrbitControls.js';")
    assert all(line in app for line in lines), "viz.js imports changed; update inline_js"
    for line in lines:
        app = app.replace(line, "", 1)
    return (three_js + orbit_js + app).replace("</script", "<\\/script")


def timeline_frames(run_dir: str, shrink: int = 1, every: int = 1, steps: list[int] | None = None,
                    extra_probes: dict[int, list[dict[str, Any]]] | None = None, note: str | None = None):
    """(index, metrics, frames) of a run for a page that is sent around. frames yields (step, png bytes, header) for
    the chosen checkpoints: `steps`, or every `every`-th counted back from the last one (the first is kept too);
    shrink = 2, 4, ... pools the tiles so the page is that much smaller on both sides; `note` is a line the page
    shows next to the run's name (what this export is)."""
    from . import timeline as tl
    run_dir = os.path.abspath(run_dir)
    index = tl.load_index(run_dir)
    if index is None or not index["frames"]:
        raise FileNotFoundError(f"no frames for {run_dir}: run  python -m gw1b.viz.timeline --run {run_dir}  first")
    have = [f["step"] for f in index["frames"]]
    if steps:
        chosen = [s for s in have if s in set(int(x) for x in steps)]
    else:
        n = len(have)
        chosen = [s for i, s in enumerate(have) if i == 0 or (n - 1 - i) % max(1, every) == 0]
    layout = index["layout"]
    small = tl.shrink_layout(layout, shrink) if shrink > 1 else layout
    loaded = []
    for step in chosen:
        png, header = tl.read_frame(run_dir, step)
        if shrink > 1:
            atlas, header = tl.shrink_frame(layout, small, tl.read_png(png), header, shrink)
            png = tl.write_png(atlas)
        if extra_probes and step in extra_probes:
            known = {p["prompt"] for p in header.get("probes", [])}
            header = {**header, "probes": header.get("probes", []) + [p for p in extra_probes[step] if p["prompt"] not in known]}
        loaded.append((step, png, header))
    index = {**index, "layout": small, "frames": [tl.frame_summary(h) for _, _, h in loaded], "on_disk": [], "pending": [],
             "can_generate": False, "exported_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    if note:
        index["note"] = note
    return index, tl.metrics_series(run_dir), loaded


def _page(index: dict[str, Any], scripts: list[str], title: str | None = None) -> str:
    """index.html for a page that is sent around: its module script replaced by `scripts` (where the data is) and the
    one bundled script, so the page loads no script file — it works from a laptop's disk and on hosts that only
    serve a page and its data. The <title> names the run."""
    page = _static("index.html")
    tag, importmap, old = '<script type="module" src="viz.js"></script>', '<script type="importmap">', "<title>GW1B model visualizer</title>"
    assert all(page.count(x) == 1 for x in (tag, importmap, old)), "index.html changed; update export._page"
    page = page.replace(importmap, '<script type="text/plain" data-was="importmap">', 1)
    page = page.replace(old, f"<title>{html.escape(title or index['run'] + ' — GW1B model visualizer')}</title>", 1)
    return page.replace(tag, "\n".join(scripts + [f'<script type="module">{inline_js()}</script>']), 1)


def write_site(run_dir: str, out_dir: str, title: str | None = None, **kw) -> str:
    """The page as a folder any static web server can serve: index.html (with its script inlined) and data/
    (index.json and one .png + .json per checkpoint). Frames are fetched as the film plays, so the whole run can be
    kept at full detail. Returns the path of index.html."""
    index, metrics, frames = timeline_frames(run_dir, **kw)
    data_dir = os.path.join(out_dir, "data")
    os.makedirs(data_dir, exist_ok=True)
    with open(os.path.join(out_dir, "index.html"), "w", encoding="utf-8") as f:
        f.write(_page(index, ['<script>window.GW1B_STATIC = "data/";</script>'], title))
    shutil.copyfile(os.path.join(STATIC_DIR, "vendor", "LICENSE.three.txt"), os.path.join(out_dir, "LICENSE.three.txt"))
    for step, png, header in frames:
        base = os.path.join(data_dir, f"step-{step:09d}")
        with open(base + ".png", "wb") as f:
            f.write(png)
        with open(base + ".json", "w") as f:
            f.write(dumps(header))
    with open(os.path.join(data_dir, "index.json"), "w") as f:
        f.write(dumps({"index": index, "metrics": metrics}))
    return os.path.join(out_dir, "index.html")


def write_html(run_dir: str, path: str, title: str | None = None, **kw) -> str:
    """The page as a single self-contained file: script, three.js and every frame inlined (the atlases as base64).
    Opens from a laptop's disk without a server. A whole GW-1B run at full detail is ~200 MB this way — pass
    shrink=2 and/or every=2, or use write_site."""
    index, metrics, frames = timeline_frames(run_dir, **kw)
    safe = lambda text: text.replace("</", "<\\/")          # cannot close the <script> element it sits in
    parts = [f'<script id="gw1b-data" type="application/json">{safe(dumps({"index": index, "metrics": metrics}))}</script>']
    for step, png, header in frames:
        parts.append(f'<script id="gw1b-hdr-{step}" type="application/json">{safe(dumps(header))}</script>')
        parts.append(f'<script id="gw1b-png-{step}" type="text/plain">{base64.b64encode(png).decode("ascii")}</script>')
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(_page(index, parts, title))
    return path


def main(argv=None) -> None:
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    logging.getLogger("absl").setLevel(logging.ERROR)       # Orbax says "directory is read only" on every look
    ap = argparse.ArgumentParser(description="export a run for the 3D visualizer: a page to send around (--html, "
                                             "--site), or one checkpoint as JSON tiles (the format before the timeline)")
    ap.add_argument("--run", required=True, help="run directory (with checkpoints/ and config.yaml)")
    ap.add_argument("--html", default=None, help="write one self-contained page with the run's timeline")
    ap.add_argument("--site", default=None, help="write a folder (index.html + data/) for a static web server")
    ap.add_argument("--shrink", type=int, default=1, choices=(1, 2, 4, 8), help="pool the tiles: 2 = a quarter of the bytes")
    ap.add_argument("--every", type=int, default=1, help="keep every N-th checkpoint (the first and the last always)")
    ap.add_argument("--steps", default=None, help="keep only these steps (comma-separated)")
    ap.add_argument("--note", default=None, help="--html/--site: a line shown next to the run's name, e.g. what this export is")
    ap.add_argument("--title", default=None, help="--html/--site: the page's title (default: '<run> — GW1B model visualizer')")
    ap.add_argument("--no-capture", action="store_true", help="--html/--site: use the frames that exist, do not read "
                    "checkpoints that have none yet")
    ap.add_argument("--init", action="store_true", help="--html/--site: also add step 0 (weights rebuilt from the seed) "
                    "when capturing a run from its first checkpoint")
    ap.add_argument("--prompt", action="append", default=[], help="add a completion of this prompt (repeatable) for the "
                    "latest checkpoint; a run whose frames record no prompt yet records it from now on")
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--step", type=int, default=None, help="JSON export: checkpoint step (default: latest)")
    ap.add_argument("--compare", default="previous", help="JSON export: step to diff against: a number, 'previous' or 'none'")
    ap.add_argument("--tile", type=int, default=None, help="cells per side: 56 along d_model for frames, 48 for the JSON export")
    ap.add_argument("--out", default=None, help="JSON export: output file (default: <run>/viz/step-<N>.json)")
    a = ap.parse_args(argv)
    if a.html or a.site:
        from . import timeline as tl
        if not a.no_capture:                                 # frames written now record what the run's frames record
            own = tl.read_settings(a.run).get("prompts")
            tl.capture(a.run, tile=a.tile or 56, prompts=None if own else (a.prompt or None), max_new=a.max_new,
                       temperature=a.temperature, init=a.init or None)
        extra = None
        on_disk, have = checkpoint_steps(a.run), tl.frame_steps(a.run)
        if a.prompt and have and have[-1] in on_disk:        # the latest checkpoint gets the prompts even if its frame is older
            known = {p["prompt"] for p in tl.read_frame(a.run, have[-1])[1].get("probes", [])}
            missing = [p for p in a.prompt if p not in known]
            if missing:
                cfg = load_config(os.path.join(a.run, "config.yaml"))
                extra = {have[-1]: tl.record_probes(load_params(a.run, have[-1]), cfg, missing, a.max_new, a.temperature)}
        kw = dict(shrink=a.shrink, every=a.every, steps=[int(x) for x in a.steps.split(",")] if a.steps else None, extra_probes=extra,
                  note=a.note, title=a.title)
        if a.site:
            page = write_site(a.run, a.site, **kw)
            size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(a.site) for f in fs)
            print(f"[viz] site -> {page}  ({size / 1e6:.1f} MB in {a.site}; serve the folder, e.g. python -m http.server -d {a.site})")
        if a.html:
            page = write_html(a.run, a.html, **kw)
            print(f"[viz] self-contained page -> {page}  ({os.path.getsize(page) / 1e6:.1f} MB)")
        return
    compare: int | None | str = a.compare
    if isinstance(compare, str) and compare.lower() in ("none", "no", ""):
        compare = None
    elif isinstance(compare, str) and compare.isdigit():
        compare = int(compare)
    data = export_run(a.run, a.step, compare, a.tile or 48)
    if a.prompt:
        from ..tokenizer import Tokenizer
        from .trace import NumpyModel, trace_generate
        cfg = load_config(os.path.join(a.run, "config.yaml"))
        model = NumpyModel(load_params(a.run, data["step"]), cfg.model)
        data["generation"] = trace_generate(model, Tokenizer(cfg.data.tokenizer), a.prompt[0], a.max_new, a.temperature)
        print(f"[viz] completion ({len(data['generation']['steps'])} tokens, {data['generation']['seconds']}s): "
              f"{a.prompt[0]!r} -> {data['generation']['completion']!r}")
    out = a.out or os.path.join(a.run, "viz", f"step-{data['step']}.json")
    write_json(data, out)
    print(f"[viz] {data['run']} step {data['step']} ({data['n_params']/1e6:.1f}M params, {len(data['tensors'])} tensors, "
          f"{os.path.getsize(out)/1e6:.1f} MB) -> {out}  [{data['export_seconds']}s]")


if __name__ == "__main__":
    main()
