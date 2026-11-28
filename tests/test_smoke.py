"""CPU smoke tests for the gw1b package.  Run:  python -m pytest tests -q   (about 3 minutes on a laptop)

They cover: model forward + KV cache, sharded (8 fake devices) FSDP training step, data loader
determinism, config loading, a 40-step training run with checkpoint + resume, the 3D visualizer (export,
timeline frames, server, pages), generation, and the HF export (numerical check only if transformers+torch
are installed).
"""
import os
import subprocess
import sys

import numpy as np
import pytest

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from flax import nnx  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gw1b.config import ModelConfig, load_config  # noqa: E402
from gw1b.data import BatchLoader, TokenDataset, write_synthetic_dataset  # noqa: E402
from gw1b.model import GW1BModel, count_params, cross_entropy  # noqa: E402

TINY = dict(vocab_size=512, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=16, d_ff=128,
            max_seq_len=64, dtype="float32")


def test_param_count_matches_formula():
    for kw in [{}, dict(activation="gelu"), dict(norm="layernorm"), dict(pos="learned"), dict(tie_embeddings=False),
               dict(n_kv_heads=4), dict(n_kv_heads=1)]:
        cfg = ModelConfig(**{**TINY, **kw})
        assert count_params(GW1BModel(cfg, rngs=nnx.Rngs(0))) == cfg.n_params


def test_design_doc_config_is_1p15b():
    cfg = load_config(os.path.join(ROOT, "configs", "gw1b_1p15b.yaml"))
    assert abs(cfg.model.n_params / 1e9 - 1.15) < 0.01


def test_config_found_from_any_directory(tmp_path, monkeypatch):
    """`gw1b train --config configs/50m.yaml` runs from $HOME: the path is resolved against the repo as well."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GW1B_HOME", raising=False)
    ref = load_config(os.path.join(ROOT, "configs", "50m.yaml"))
    for spec in ("configs/50m.yaml", "50m.yaml", "50m"):
        assert load_config(spec).model == ref.model, spec
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "50m.yaml").write_text("model: {n_layers: 3}\n")   # a student's own copy wins where it exists
    assert load_config("configs/50m.yaml").model.n_layers == 3
    with pytest.raises(FileNotFoundError, match="not found"):
        load_config("configs/nope.yaml")


def test_kv_cache_matches_full_forward():
    cfg = ModelConfig(**TINY)
    model = GW1BModel(cfg, rngs=nnx.Rngs(0))
    toks = jax.random.randint(jax.random.key(1), (2, 16), 0, cfg.vocab_size)
    full = model(toks)
    cache = model.init_cache(2, 32)
    lg, cache = model(toks[:, :10], cache=cache, pos=0)
    lg2, cache = model(toks[:, 10:], cache=cache, pos=10)
    assert jnp.allclose(jnp.concatenate([lg, lg2], 1), full, atol=1e-4)


def test_dtype_auto_and_v100_attention_fallback(monkeypatch):
    """`dtype: auto` is float32 on CPU; on a GPU without bf16 dots (V100) attention is computed in f32."""
    from gw1b import model as model_lib
    from gw1b.sharding import describe_dtype, resolve_config
    from gw1b.config import TrainConfig
    assert ModelConfig().dtype == "auto"
    cfg = ModelConfig(**{**TINY, "dtype": "auto"})
    assert model_lib.resolve_dtype(cfg).dtype == "float32"          # CPU: no bf16 hardware
    assert GW1BModel(cfg, rngs=nnx.Rngs(0)).cfg.dtype == "float32"  # the model stores the resolved config
    assert resolve_config(TrainConfig(model=cfg)).model.dtype == "float32"
    assert "auto -> float32" in describe_dtype(TrainConfig(model=cfg))
    with pytest.raises(AssertionError):
        load_config(None, ["model.dtype=fp8"])

    # bf16 model: the fallback (what a V100 gets) must give the same attention as the regular XLA path
    bf = ModelConfig(**{**TINY, "dtype": "bfloat16"})
    model = GW1BModel(bf, rngs=nnx.Rngs(0))
    toks = jax.random.randint(jax.random.key(2), (2, 16), 0, bf.vocab_size)
    regular = model(toks)
    lowered = nnx.jit(lambda m, t: m(t)).lower(model, toks).as_text()
    assert "lhs_precision_type = bf16" in lowered                   # the explicit BF16_BF16_F32 dot algorithm ...
    monkeypatch.setattr(model_lib, "xla_bf16_dot_supported", lambda: False)
    lowered = nnx.jit(lambda m, t: m(t)).lower(model, toks).as_text()
    assert "lhs_precision_type = bf16" not in lowered               # ... is gone on a V100 (it does not compile there)
    fallback = model(toks)
    cache = model.init_cache(2, 16)
    decoded, _ = model(toks, cache=cache, pos=0)
    assert regular.dtype == fallback.dtype == jnp.float32
    assert jnp.allclose(regular, fallback, atol=5e-2, rtol=5e-2)   # bf16 rounding differs slightly
    assert jnp.allclose(decoded, fallback, atol=5e-2, rtol=5e-2)


def test_chunked_loss_remat_and_micro_batch():
    """model.loss (chunked cross-entropy) and run.remat give the full computation's loss and gradients;
    choose_micro_batch fits the micro-batch to the GPU memory."""
    from gw1b.budget import activation_bytes_per_seq, choose_micro_batch
    from gw1b.config import TrainConfig, OptimConfig, RunConfig, DataConfig
    toks = jax.random.randint(jax.random.key(1), (3, 64), 0, 512)
    tg = jnp.roll(toks, -1, axis=1)
    model = GW1BModel(ModelConfig(**TINY), rngs=nnx.Rngs(0))
    lf, gf = nnx.value_and_grad(lambda m: cross_entropy(m(toks), tg))(model)
    lc, gc = nnx.value_and_grad(lambda m: m.loss(toks, tg, chunk=16))(model)
    assert abs(float(lf) - float(lc)) < 1e-5
    assert max(jax.tree.leaves(jax.tree.map(lambda a, b: float(jnp.max(jnp.abs(a - b))), gf, gc))) < 1e-6
    mask = (toks % 3 == 0)
    assert abs(float(model.loss(toks, tg, mask=mask, chunk=16)) - float(cross_entropy(model(toks), tg, mask))) < 1e-5
    rem = GW1BModel(ModelConfig(**TINY), rngs=nnx.Rngs(0), remat=True)
    lr, gr = nnx.value_and_grad(lambda m: m.loss(toks, tg, chunk=16))(rem)
    assert abs(float(lr) - float(lf)) < 1e-5
    assert max(jax.tree.leaves(jax.tree.map(lambda a, b: float(jnp.max(jnp.abs(a - b))), gf, gr))) < 1e-6

    class FakeV100:  # 16 GB, JAX reports the 75 % the allocator may use
        device_kind = "Tesla V100-SXM2-16GB"
        def memory_stats(self):
            return {"bytes_limit": int(0.75 * 16e9)}
    m50 = ModelConfig(vocab_size=32000, d_model=512, n_layers=12, n_heads=8, n_kv_heads=2, head_dim=64, d_ff=1408,
                      max_seq_len=2048, dtype="float32")
    cfg = TrainConfig(model=m50, data=DataConfig(seq_len=2048), optim=OptimConfig(), run=RunConfig(batch_size=128))
    micro, ga, why = choose_micro_batch(cfg, "xla", 1, 1, device=FakeV100())
    assert micro * ga == 128 and 1 <= micro <= 32, (micro, ga, why)
    assert activation_bytes_per_seq(m50, 2048, "float32", "xla", True, 512) < activation_bytes_per_seq(m50, 2048, "float32", "xla", False, 512)
    assert activation_bytes_per_seq(m50, 2048, "float32", "xla", False, 512) < activation_bytes_per_seq(m50, 2048, "float32", "xla", False, 0)
    cfg2 = TrainConfig(model=m50, data=DataConfig(seq_len=2048), optim=OptimConfig(grad_accum=4), run=RunConfig(batch_size=128))
    assert choose_micro_batch(cfg2, "xla", 2, 2, device=FakeV100())[:2] == (16, 4)   # explicit grad_accum, 2 devices
    assert load_config(None, ["optim.grad_accum=auto"]).optim.grad_accum is None
    assert load_config(None, ["model.dtype=auto"]).model.dtype == "auto"


def test_sharded_training_step_reduces_loss():
    from jax.sharding import AxisType, NamedSharding, PartitionSpec as P
    import optax
    cfg = ModelConfig(**TINY)
    mesh = jax.make_mesh((jax.device_count(),), ("data",), axis_types=(AxisType.Auto,))
    with jax.set_mesh(mesh):
        @nnx.jit
        def create():
            return GW1BModel(cfg, rngs=nnx.Rngs(0), n_shards=mesh.size)
        model = create()
        assert model.blocks[0].mlp.up_proj.kernel[...].sharding.spec != P(None, None) or mesh.size == 1
        opt = nnx.Optimizer(model, optax.adamw(1e-3), wrt=nnx.Param)

        @nnx.jit
        def step(model, opt, batch):
            def loss_fn(m):
                return cross_entropy(m(batch["inputs"]), batch["targets"])
            loss, grads = nnx.value_and_grad(loss_fn)(model)
            opt.update(model, grads)
            return loss
        toks = jax.device_put(jax.random.randint(jax.random.key(0), (16, 17), 0, cfg.vocab_size),
                              NamedSharding(mesh, P("data", None)))
        batch = {"inputs": toks[:, :-1], "targets": toks[:, 1:]}
        losses = [float(step(model, opt, batch)) for _ in range(20)]
    assert losses[-1] < losses[0] - 0.5


def test_loader_is_deterministic_and_resumable(tmp_path):
    write_synthetic_dataset(str(tmp_path / "train"), n_tokens=50_000, shard_size=20_000)
    ds = TokenDataset(str(tmp_path / "train"), 32)
    l1 = BatchLoader(ds, 8, seed=3); b0, b1 = next(l1), next(l1); l1.close()
    l2 = BatchLoader(ds, 8, seed=3, start_step=1); assert np.array_equal(next(l2)["inputs"], b1["inputs"]); l2.close()
    parts = []
    for r in range(4):
        l = BatchLoader(ds, 8, seed=3, rank=r, world=4); parts.append(next(l)["inputs"]); l.close()
    assert np.array_equal(np.concatenate(parts), b0["inputs"])
    assert np.array_equal(b0["inputs"][:, 1:], b0["targets"][:, :-1])


def test_train_checkpoint_resume(tmp_path):
    env = {**os.environ, "GW1B_SCRATCH": str(tmp_path), "GW1B_GROUP": str(tmp_path), "USER": "test"}
    write_synthetic_dataset(str(tmp_path / "data/synthetic/train"), n_tokens=60_000, shard_size=30_000)
    write_synthetic_dataset(str(tmp_path / "data/synthetic/val"), n_tokens=10_000, seed=1, prefix="val")
    base = [sys.executable, "-m", "gw1b.train", "--config", os.path.join(ROOT, "configs", "tiny_debug.yaml"),
            "--set", "run.log_every=10", "--set", "run.ckpt_every=20", "--set", "run.eval_every=20", "--set", "run.eval_batches=2"]
    out1 = subprocess.run(base + ["--set", "run.total_steps=20"], env=env, cwd=ROOT, capture_output=True, text=True)
    assert out1.returncode == 0, out1.stderr[-2000:]
    assert "checkpoint saved at step 20" in out1.stdout
    out2 = subprocess.run(base + ["--set", "run.total_steps=30"], env=env, cwd=ROOT, capture_output=True, text=True)
    assert out2.returncode == 0, out2.stderr[-2000:]
    assert "resumed from step 20" in out2.stdout and "step 30/30" in out2.stdout
    assert os.path.exists(tmp_path / "users/test/runs/tiny_debug/summary.json")


@pytest.fixture(scope="module")
def viz_run(tmp_path_factory):
    """A tiny run for the visualizer tests: checkpoints at steps 2, 4, 6, a tokenizer, metrics.jsonl, summary.json."""
    from gw1b.config import load_config
    from gw1b.train import train
    from gw1b.tokenizer import train_sentencepiece
    tmp = tmp_path_factory.mktemp("viz")
    rng = np.random.default_rng(0)
    words = ["".join(rng.choice(list("abcdefghijklmnopqrstuvwxyz"), rng.integers(2, 7))) for _ in range(300)]
    with open(tmp / "corpus.txt", "w") as f:
        for _ in range(3000):
            f.write(" ".join(rng.choice(words, rng.integers(3, 12))) + ".\n")
    tok_path = train_sentencepiece(str(tmp / "corpus.txt"), str(tmp / "tok"), vocab_size=400, input_sentence_size=3000)
    write_synthetic_dataset(str(tmp / "train"), vocab_size=400, n_tokens=20_000, shard_size=10_000)
    cfg = load_config(os.path.join(ROOT, "configs", "tiny_debug.yaml"),
                      [f"data.train_dir={tmp}/train", "data.val_dir=", f"data.tokenizer={tok_path}", "model.vocab_size=400",
                       f"run.out_dir={tmp}/runs", "run.name=viz", "run.ckpt_keep=10",
                       "run.total_steps=6", "run.ckpt_every=2", "run.log_every=2", "run.eval_every=1000", "run.tensorboard=false"])
    train(cfg, resume=False)
    return {"run_dir": str(tmp / "runs" / "viz"), "runs": str(tmp / "runs"), "tok": tok_path, "cfg": cfg}


def test_viz_export_and_server(viz_run, tmp_path):
    """gw1b.viz: a checkpoint reduces to tiles + stats; the numpy model agrees with the JAX one; the server lists
    runs and serves the page, one checkpoint as JSON and a traced completion."""
    import json
    import threading
    import urllib.request
    from gw1b.viz import export as vx, server as vs
    from gw1b.tokenizer import Tokenizer
    run_dir, tok_path, cfg = viz_run["run_dir"], viz_run["tok"], viz_run["cfg"]
    assert vx.checkpoint_steps(run_dir) == [2, 4, 6]
    data = vx.export_run(run_dir, tile=8)
    assert data["step"] == 6 and data["compare_step"] == 4 and data["n_params"] == cfg.model.n_params
    ids = {t["id"] for t in data["tensors"]}
    assert "embed.embedding" in ids and "blocks.0.attn.q_proj.kernel" in ids and "final_norm.scale" in ids
    q = next(t for t in data["tensors"] if t["id"] == "blocks.0.attn.q_proj.kernel")
    assert q["layer"] == 0 and q["group"] == "attn" and q["label"] == "Q" and q["rows"] <= 8 and q["cols"] <= 8
    assert len(q["rms"]) == q["rows"] * q["cols"] == len(q["mean"]) == len(q["delta"]) and q["delta_stats"]["rel"] > 0
    assert all(v >= 0 for v in q["rms"]) and abs(q["stats"]["rms"] - cfg.model.init_std) < 0.01
    emb = next(t for t in data["tensors"] if t["id"] == "embed.embedding")
    assert emb["shape"] == [cfg.model.vocab_size, cfg.model.d_model] and emb["rows"] == 8
    vec = next(t for t in data["tensors"] if t["id"] == "final_norm.scale")
    assert vec["rows"] == 1 and vec["cols"] == min(cfg.model.d_model, 8 * 8)   # vectors: at most tile*tile cells
    assert data["metrics"].get("train/loss") and data["metrics"]["step"] <= 6
    json.loads(vx.dumps(data))                                   # valid JSON (no NaN)
    # the checkpoint above is FSDP-sharded over 8 fake devices; a 1-device process (the viz server on CPU) must
    # still read it (Orbax "Topology mismatch" otherwise)
    env = {**os.environ, "XLA_FLAGS": "", "JAX_PLATFORMS": "cpu"}
    out = subprocess.run([sys.executable, "-m", "gw1b.viz.export", "--run", run_dir, "--tile", "4",
                          "--out", str(tmp_path / "one-device.json")], cwd=ROOT, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    assert json.load(open(tmp_path / "one-device.json"))["step"] == 6

    # the numpy re-implementation (gw1b/viz/trace.py) must agree with the JAX model, full and token by token
    from gw1b.evaluate import load_run
    from gw1b.viz.trace import NumpyModel, compact_trace, trace_generate
    jmodel, jcfg, _ = load_run(run_dir, step=6, shard_params=False)
    nm = NumpyModel(vx.load_params(run_dir, 6), jcfg.model)
    toks = np.random.default_rng(3).integers(0, 400, size=(1, 20))
    ref = np.asarray(jmodel(jnp.asarray(toks)))[0]
    lg, info = nm.forward(toks[0], trace=True)
    assert np.abs(lg - ref[-1]).max() < 1e-3 and len(info["resid"]) == jcfg.model.n_layers + 1
    nm.reset(); nm.forward(toks[0, :7])
    for t in range(7, 20):
        lg_t, _ = nm.forward([int(toks[0, t])])
        assert np.abs(lg_t - ref[t]).max() < 1e-3
    gen = trace_generate(nm, Tokenizer(tok_path), "abc def", max_new=3, temperature=0.0)
    assert 1 <= len(gen["steps"]) <= 3 and len(gen["prompt_tokens"]) >= 1
    st = gen["steps"][0]
    assert len(st["resid"]) == jcfg.model.n_layers + 1 and len(st["resid"][0]) == min(64, jcfg.model.d_model)
    assert len(st["attn"]) == jcfg.model.n_layers and len(st["attn"][0]) == len(gen["prompt_tokens"])
    assert abs(sum(st["attn"][0]) - 1.0) < 1e-3 and len(st["top"]) == 8 and st["token"]["id"] == st["top"][0]["id"]
    gen_t = trace_generate(nm, Tokenizer(tok_path), "abc def", max_new=3, temperature=0.8, seed=1)
    assert len(gen_t["steps"]) >= 1
    # the stored form of a trace: the same numbers as bytes (what viz.js decodes)
    import base64
    small = compact_trace(gen)
    c0 = small["steps"][0]
    resid = np.frombuffer(base64.b64decode(c0["resid_q"]), np.int8).reshape(c0["resid_shape"]) / 127 * c0["resid_hi"]
    assert np.abs(resid - np.asarray(st["resid"])).max() <= c0["resid_hi"] / 127 and small["completion"] == gen["completion"]
    attn = np.frombuffer(base64.b64decode(c0["attn_q"]), np.uint8).reshape(c0["attn_shape"]) / 255 * np.asarray(c0["attn_hi"])[:, None]
    assert np.abs(attn - np.asarray(st["attn"])).max() < 0.01 and len(json.dumps(small)) < len(json.dumps(gen)) / 4

    httpd = vs.serve([viz_run["runs"]], host="127.0.0.1", port=0, tile=8, legacy_tile=8, capture_interval=None)
    port = httpd.server_address[1]
    th = threading.Thread(target=httpd.serve_forever, daemon=True); th.start()
    try:
        get = lambda path: urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=30).read()
        runs = json.loads(get("/api/runs"))["runs"]
        assert [r["name"] for r in runs] == ["viz"] and runs[0]["latest"] == 6
        exp = json.loads(get("/api/export?run=viz&step=4"))
        assert exp["step"] == 4 and exp["compare_step"] == 2
        assert os.path.exists(os.path.join(run_dir, "viz", "step-4-vs-2.json"))   # disk cache
        assert json.loads(get("/api/export?run=viz&step=2&compare=none"))["compare_step"] is None
        assert b"GW1B model visualizer" in get("/") and b"OrbitControls" in get("/vendor/OrbitControls.js")
        assert b"decodePNG" in get("/viz.js")
        g = json.loads(get("/api/generate?run=viz&step=4&prompt=abc%20def&max_new=2"))
        assert g["run"] == "viz" and g["step"] == 4 and 1 <= len(g["steps"]) <= 2 and "completion" in g
        with pytest.raises(urllib.error.HTTPError):
            get("/api/export?run=nope")
    finally:
        httpd.shutdown(); httpd.server_close()


def test_viz_timeline(viz_run, tmp_path, monkeypatch):
    """gw1b.viz.timeline: one frame per checkpoint (atlas + header) that survives the checkpoint; the pages built
    from the frames; the server's timeline API."""
    import json
    import shutil
    import threading
    import time
    import urllib.request
    from gw1b.viz import export as vx, server as vs, timeline as tl
    run_dir, cfg = viz_run["run_dir"], viz_run["cfg"]
    written = tl.capture(run_dir, tile=8, prompts=["abc def"], max_new=2, init=True, log=None)
    assert written == [0, 2, 4, 6] and tl.frame_steps(run_dir) == [0, 2, 4, 6]
    assert tl.capture(run_dir, tile=8, log=None) == []                      # every checkpoint has its frame
    assert tl.read_settings(run_dir) == {"prompts": ["abc def"], "max_new": 2, "temperature": 0.0, "init": True}

    # layout: one tile per tensor, the residual-stream axis along y whatever the orientation of the array
    layout = tl.read_layout(run_dir)
    d, b = cfg.model.d_model, layout["block"]
    assert b == tl.block_edge(d, 8) == d // 8 and layout["n_params"] == cfg.model.n_params
    t = {x["id"]: x for x in layout["tensors"]}
    q, o, emb, vec = (t[k] for k in ("blocks.0.attn.q_proj.kernel", "blocks.0.attn.o_proj.kernel", "embed.embedding", "final_norm.scale"))
    assert (q["h"], q["w"], q["t"]) == (8, cfg.model.n_heads * cfg.model.head_dim // b, False) and o["t"] is True
    assert (emb["h"], emb["w"], emb["t"]) == (8, cfg.model.vocab_size // b, True) and (vec["h"], vec["w"]) == (8, 1)
    used = np.zeros((layout["atlas"][1], layout["atlas"][0]), int)
    for x in layout["tensors"]:
        used[x["y"]:x["y"] + x["h"], x["x"]:x["x"] + x["w"]] += 1
    assert used.max() == 1                                                  # no two tiles overlap

    # a frame decodes to what the checkpoints say, within the 8 bits of the atlas
    png, hdr = tl.read_frame(run_dir, 6)
    atlas = tl.read_png(png)
    assert atlas.shape == (layout["atlas"][1], layout["atlas"][0], 4) and np.array_equal(tl.read_png(tl.write_png(atlas)), atlas)
    assert hdr["compare_step"] == 4 and hdr["probes"][0]["prompt"] == "abc def" and len(hdr["tensors"]) == len(layout["tensors"])
    w, p = vx.load_params(run_dir, 6), vx.load_params(run_dir, 4)

    def direct(name, block):                                               # the four channels straight from the arrays
        x = t[name]
        a, dl = w[name], w[name] - p[name]
        a, dl = (a.reshape(-1, 1), dl.reshape(-1, 1)) if a.ndim == 1 else (a, dl)
        a, dl = (a.T, dl.T) if x["t"] else (a, dl)
        bx = block if x["w"] > 1 else 1
        blk = lambda m: m.reshape(m.shape[0] // block, block, m.shape[1] // bx, bx).astype(np.float64)
        return np.stack([np.sqrt((blk(a) ** 2).mean((1, 3))), blk(a).mean((1, 3)), np.sqrt((blk(dl) ** 2).mean((1, 3))), blk(dl).mean((1, 3))], -1)

    for i, x in enumerate(layout["tensors"]):
        if x["id"] not in ("blocks.0.attn.q_proj.kernel", "blocks.1.attn.o_proj.kernel", "blocks.2.mlp.down_proj.kernel", "embed.embedding", "final_norm.scale"):
            continue
        e = hdr["tensors"][i]
        got = tl.decode_tile(atlas[x["y"]:x["y"] + x["h"], x["x"]:x["x"] + x["w"]], e["q"])
        span = np.array([e["q"][1] - e["q"][0], e["q"][2], e["q"][4] - e["q"][3], e["q"][5]])
        assert (np.abs(got - direct(x["id"], b)).reshape(-1, 4).max(0) <= span / 250 + 1e-12).all(), x["id"]
        full = w[x["id"]].astype(np.float64)
        assert abs(e["s"][2] - np.sqrt((full ** 2).mean())) < 1e-6 and abs(e["ds"][3] - np.sqrt(((full - p[x["id"]]) ** 2).mean()) / np.sqrt((full ** 2).mean())) < 1e-4

    # step 0 is the initial weights (rebuilt from the seed); the first checkpoint is compared with it
    h0, h2 = tl.read_frame(run_dir, 0)[1], tl.read_frame(run_dir, 2)[1]
    qi = [x["id"] for x in layout["tensors"]].index("blocks.0.attn.q_proj.kernel")
    assert h0["compare_step"] is None and "ds" not in h0["tensors"][qi] and abs(h0["tensors"][qi]["s"][2] - cfg.model.init_std) < 2e-3
    assert h2["compare_step"] == 0 and 0 < h2["tensors"][qi]["ds"][3] < 1

    # a checkpoint read one module at a time gives the same arrays as read whole
    reader = tl.CheckpointReader(run_dir, 6)
    part = reader.load(["blocks.1.mlp.up_proj.kernel", "blocks.1.input_norm.scale"])
    assert reader.partial and reader.shapes["embed.embedding"] == (cfg.model.vocab_size, d)
    assert all(np.array_equal(part[k], w[k]) for k in part)
    reader.close()

    # what the page asks for first, and the pooled copy of a frame
    idx = tl.load_index(run_dir)
    n = len(layout["tensors"])
    assert [f["step"] for f in idx["frames"]] == [0, 2, 4, 6] and idx["total_steps"] == 6 and idx["ckpt_every"] == 2
    assert idx["frames"][0]["rel"] is None and len(idx["frames"][3]["rel"]) == n and len(idx["frames"][3]["disp"]) == 6 * n
    assert idx["frames"][3]["probes"][0]["prompt"] == "abc def" and "completion" in idx["frames"][3]["probes"][0]
    series = tl.metrics_series(run_dir)
    assert series["step"] and len(series["step"]) == len(series["loss"]) == len(series["lr"])
    small = tl.shrink_layout(layout, 2)
    atlas2, hdr2 = tl.shrink_frame(layout, small, atlas, hdr, 2)
    x2 = next(x for x in small["tensors"] if x["id"] == "blocks.0.attn.q_proj.kernel")
    assert (x2["h"], x2["by"], small["block"]) == (4, 2 * b, 2 * b) and atlas2.shape[:2] == (small["atlas"][1], small["atlas"][0])
    e2 = hdr2["tensors"][qi]
    got = tl.decode_tile(atlas2[x2["y"]:x2["y"] + x2["h"], x2["x"]:x2["x"] + x2["w"]], e2["q"])
    assert np.abs(got[..., 0] - direct("blocks.0.attn.q_proj.kernel", 2 * b)[..., 0]).max() < (e2["q"][1] - e2["q"][0]) / 50 + 1e-9

    # pages: one self-contained file, and a folder for a static web server
    html = vx.write_html(run_dir, str(tmp_path / "run.html"), shrink=2, every=2)
    text = open(html).read()
    assert 'id="gw1b-data"' in text and 'id="gw1b-png-6"' in text and 'id="gw1b-png-0"' in text and 'id="gw1b-png-4"' not in text
    assert "from 'three'" not in text and 'src="viz.js"' not in text and "const THREE = (() =>" in text and os.path.getsize(html) > 600_000
    assert "<title>viz — GW1B model visualizer</title>" in text
    site = vx.write_site(run_dir, str(tmp_path / "site"), title="a <test> page", note="what this is")
    page = open(site).read()
    assert "GW1B_STATIC" in page and "const THREE = (() =>" in page and 'src="viz.js"' not in page   # no script file to load
    assert "<title>a &lt;test&gt; page</title>" in page and sorted(os.listdir(tmp_path / "site")) == ["LICENSE.three.txt", "data", "index.html"]
    top = json.load(open(tmp_path / "site" / "data" / "index.json"))
    assert [f["step"] for f in top["index"]["frames"]] == [0, 2, 4, 6] and top["metrics"]["step"] and top["index"]["can_generate"] is False
    assert top["index"]["note"] == "what this is"
    assert tl.read_png(open(tmp_path / "site" / "data" / "step-000000006.png", "rb").read()).shape == atlas.shape
    out = subprocess.run([sys.executable, "-m", "gw1b.viz.export", "--run", run_dir, "--html", str(tmp_path / "cli.html"), "--shrink", "2"],
                         cwd=ROOT, env={**os.environ, "XLA_FLAGS": "", "JAX_PLATFORMS": "cpu"}, capture_output=True, text=True)
    assert out.returncode == 0 and "self-contained page" in out.stdout, out.stderr[-2000:]

    # a server showing the run leaves new checkpoints to a `--watch` job while that one is alive; when it writes a
    # frame itself, the frame records what the run's other frames record (capture.json), not what the server was told
    for path in tl.frame_paths(run_dir, 6):
        os.remove(path)
    lines = vs.Timelines(tile=8)
    lines.followed[run_dir] = time.time()
    tl._beat(run_dir, 60.0)
    assert tl.watcher_alive(run_dir) and lines.capture_followed() == 0 and tl.frame_steps(run_dir) == [0, 2, 4]
    assert lines.index(run_dir)["pending"] == [6] and lines.index(run_dir)["capturing"] is True
    os.remove(os.path.join(tl.frames_dir(run_dir), tl.WATCHER))
    assert not tl.watcher_alive(run_dir) and lines.capture_followed() == 1 and tl.frame_steps(run_dir) == [0, 2, 4, 6]
    again = tl.read_frame(run_dir, 6)[1]
    assert again["compare_step"] == 4 and [p["prompt"] for p in again["probes"]] == ["abc def"] and again["tensors"] == hdr["tensors"]
    assert tl.capture(run_dir, steps=[6], tile=8, force=True, log=None) == [6]   # --force rewrites what was asked for

    # the trainer deletes old checkpoints (run.ckpt_keep); their frames stay, and the server keeps serving them
    shutil.rmtree(os.path.join(run_dir, "checkpoints", "2"))
    assert vx.checkpoint_steps(run_dir) == [4, 6] and tl.capture(run_dir, tile=8, log=None) == []
    tl.watch(run_dir, interval=0.01, tile=8, log=None)                       # returns: the run is finished and captured
    assert not os.path.exists(os.path.join(tl.frames_dir(run_dir), tl.WATCHER))
    httpd = vs.serve([viz_run["runs"]], host="127.0.0.1", port=0, tile=8, capture_interval=None)
    port = httpd.server_address[1]
    th = threading.Thread(target=httpd.serve_forever, daemon=True); th.start()
    try:
        get = lambda path: urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=30).read()
        tline = json.loads(get("/api/timeline?run=viz"))
        assert [f["step"] for f in tline["frames"]] == [0, 2, 4, 6] and tline["on_disk"] == [4, 6] and tline["pending"] == []
        assert tline["can_generate"] is True and tline["layout"]["atlas"] == layout["atlas"]
        assert get("/api/frame?run=viz&step=2&part=png") == open(tl.frame_paths(run_dir, 2)[0], "rb").read()
        assert json.loads(get("/api/frame?run=viz&step=2&part=json"))["compare_step"] == 0
        assert json.loads(get("/api/timeline?run=viz&shrink=2"))["layout"]["atlas"] == small["atlas"]
        assert tl.read_png(get("/api/frame?run=viz&step=6&part=png&shrink=2")).shape == atlas2.shape
        assert json.loads(get("/api/metrics?run=viz"))["step"] == series["step"]
        assert [r["frames"] for r in json.loads(get("/api/runs"))["runs"]] == [[0, 2, 4, 6]]
        with pytest.raises(urllib.error.HTTPError) as err:                   # a prompt needs the checkpoint itself
            get("/api/generate?run=viz&step=2&prompt=abc&max_new=1")
        assert err.value.code == 404 and b"not on disk" in err.value.read()
        with pytest.raises(urllib.error.HTTPError):
            get("/api/frame?run=viz&step=3&part=json")
    finally:
        httpd.shutdown(); httpd.server_close()

    # a run directory that belongs to someone else: frames are written to a folder of our own, read from both
    monkeypatch.setenv("GW1B_VIZ_CACHE", str(tmp_path / "cache"))
    writable = tl._writable
    monkeypatch.setattr(tl, "_writable", lambda path: not path.startswith(run_dir) and writable(path))
    assert tl.frames_dir(run_dir).startswith(str(tmp_path / "cache")) and tl.frame_steps(run_dir) == [0, 2, 4, 6]
    assert tl.read_settings(run_dir) == {}                                   # the owner's prompts are not taken over
    assert tl.capture(run_dir, steps=[6], tile=8, force=True, log=None) == [6]
    mine = json.load(open(os.path.join(tl.frames_dir(run_dir), "step-000000006.json")))
    assert "probes" not in mine and mine["tensors"] == hdr["tensors"]
    assert os.path.exists(os.path.join(tl.frames_dir(run_dir), "step-000000006.json")) and os.path.exists(os.path.join(tl.frames_dir(run_dir), "layout.json"))
    assert tl.frame_paths(run_dir, 6)[1].startswith(run_dir)                 # the owner's frame wins


def test_viz_init_frame_is_where_training_starts(tmp_path):
    """timeline.init_params rebuilds the weights a (sharded, 8-device) training job starts from. The first optimizer
    step of a warmup has learning rate 0, so the step-1 checkpoint IS the initial weights."""
    from gw1b.config import load_config
    from gw1b.train import train
    from gw1b.viz import export as vx, timeline as tl
    write_synthetic_dataset(str(tmp_path / "train"), vocab_size=512, n_tokens=20_000, shard_size=10_000)
    cfg = load_config(os.path.join(ROOT, "configs", "tiny_debug.yaml"),
                      [f"data.train_dir={tmp_path}/train", "data.val_dir=", f"run.out_dir={tmp_path}/runs", "run.name=init", "run.seed=7",
                       "run.total_steps=3", "optim.warmup_steps=2", "run.ckpt_every=1", "run.ckpt_keep=10", "run.log_every=1",
                       "run.eval_every=1000", "run.tensorboard=false"])
    train(cfg, resume=False)
    run_dir = str(tmp_path / "runs" / "init")
    first, init = vx.load_params(run_dir, 1), tl.init_params(run_dir)
    assert set(first) == set(init) and all(np.abs(first[k] - init[k]).max() < 1e-6 for k in first)
    assert np.abs(vx.load_params(run_dir, 2)["embed.embedding"] - init["embed.embedding"]).max() > 1e-5   # then it moves
    # captured from its first checkpoint with init=True, a run starts at step 0 and step 1 shows no change
    assert tl.capture(run_dir, tile=8, init=True, log=None) == [0, 1, 2, 3]
    h1, h2 = tl.read_frame(run_dir, 1)[1], tl.read_frame(run_dir, 2)[1]
    assert h1["compare_step"] == 0 and max(e["ds"][3] for e in h1["tensors"]) < 1e-5 and max(e["ds"][3] for e in h2["tensors"]) > 1e-4


def test_generate_batched_equals_single(tmp_path):
    from gw1b.generate import generate
    from gw1b.tokenizer import Tokenizer, train_sentencepiece
    rng = np.random.default_rng(0)
    syll = [c + v for c in "bdfgklmnprstvz" for v in "aeiou"]
    words = ["".join(rng.choice(syll, rng.integers(1, 4))) for _ in range(800)]
    corpus = tmp_path / "corpus.txt"
    with open(corpus, "w") as f:
        for _ in range(3000):
            f.write(" ".join(rng.choice(words, rng.integers(3, 12))) + ".\n")
    tok = Tokenizer(train_sentencepiece(str(corpus), str(tmp_path / "tok"), vocab_size=400, input_sentence_size=3000))
    model = GW1BModel(ModelConfig(**{**TINY, "vocab_size": 400, "max_seq_len": 128}), rngs=nnx.Rngs(0))
    prompts = ["alpha beta", "students train pegasus jax model tokens"]
    batched = generate(model, tok, prompts, max_new_tokens=6)
    single = [generate(model, tok, p, max_new_tokens=6)[0] for p in prompts]
    assert batched == single


def test_hf_export(tmp_path):
    pytest.importorskip("safetensors")
    from gw1b.export_hf import export, to_hf_state_dict
    model = GW1BModel(ModelConfig(**TINY), rngs=nnx.Rngs(0))
    sd = to_hf_state_dict(model)
    assert sd["model.layers.0.self_attn.q_proj.weight"].shape == (64, 64)
    assert sd["model.layers.0.self_attn.k_proj.weight"].shape == (32, 64)
    export(model, str(tmp_path / "hf"), dtype="float32")
    assert (tmp_path / "hf" / "model.safetensors").exists()
    try:
        import torch, transformers  # noqa: F401
    except ImportError:
        pytest.skip("transformers/torch not installed: skipping numerical verification")
    from gw1b.export_hf import verify
    assert verify(model, str(tmp_path / "hf")) < 1e-3
