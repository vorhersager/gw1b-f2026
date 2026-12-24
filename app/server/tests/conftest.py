"""A model small enough for a test: a random 3-block Llama, a 200-piece tokenizer and a two-frame timeline, written
to a temporary folder in the layout the release guide publishes. No download, no GW-1B.

    cd app && python -m pytest server/tests
"""
from __future__ import annotations

import json
import os
import struct
import zlib

import pytest

pytest.importorskip("torch", reason="the app's tests need app/server/requirements-dev.txt")
pytest.importorskip("transformers")
pytest.importorskip("fastapi")

CORPUS = [
    "The students trained a language model on the cluster.",
    "A language model predicts the next token from the tokens before it.",
    "The model reads the prompt and writes one token at a time.",
    "Every block reads the residual stream and writes back to it.",
    "Attention looks back at earlier tokens; the MLP works on one position.",
] * 4
SHAPE = dict(hidden_size=48, intermediate_size=96, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
             max_position_embeddings=48)
STEPS = (0, 20)


def write_png(path: str, width: int, height: int, value: int) -> None:
    """An 8-bit RGBA image without interlacing, the form of a timeline atlas."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    raw = b"".join(b"\x00" + bytes([value, 127, value, 127]) * width for _ in range(height))
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def write_timeline(folder: str, d_model: int, vocab: int) -> None:
    os.makedirs(folder, exist_ok=True)
    tensors = [{"id": "embed.embedding", "label": "token embedding", "group": "embed", "layer": None,
                "shape": [vocab, d_model], "n": vocab * d_model, "t": True, "h": 12, "w": 50, "by": 4, "bx": 4, "x": 0, "y": 0}]
    layout = {"format": 2, "tile": 12, "block": 4, "atlas": [64, 16], "tensors": tensors, "n_params": vocab * d_model,
              "model": {"vocab_size": vocab, "d_model": d_model, "n_layers": 3, "n_heads": 4, "n_kv_heads": 2, "head_dim": 12,
                        "d_ff": 96, "max_seq_len": 48, "activation": "swiglu", "norm": "rmsnorm", "pos": "rope",
                        "tie_embeddings": True}}
    frames = []
    for k, step in enumerate(STEPS):
        header = {"format": 2, "run": "tiny", "step": step, "compare_step": STEPS[k - 1] if k else None,
                  "tensors": [{"q": [0, 1, 1, 0, 1, 1], "s": [0.0, 0.02, 0.02, 0.1], "d": [0, 1, 1, 0, 1, 1]}],
                  "probes": []}
        with open(os.path.join(folder, f"step-{step:09d}.json"), "w") as f:
            json.dump(header, f)
        write_png(os.path.join(folder, f"step-{step:09d}.png"), 64, 16, 40 + 100 * k)
        frames.append({"step": step, "compare_step": header["compare_step"], "rms": [0.02], "rel": [0.1] if k else None,
                       "disp": [0, 1, 1, 0, 1, 1], "probes": [], "metrics": {}})
    index = {"format": 2, "run": "tiny", "layout": layout, "frames": frames, "total_steps": 20, "tokens_per_step": 4096,
             "note": "A test timeline."}
    metrics = {"step": [0, 10, 20], "loss": [5.3, 4.9, 4.6], "lr": [0.0, 0.001, 0.0005], "gnorm": [1.0, 0.8, 0.7],
               "val_step": [0, 20], "val_loss": [5.3, 4.7]}
    with open(os.path.join(folder, "index.json"), "w") as f:
        json.dump({"index": index, "metrics": metrics}, f)


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory) -> str:
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    d = str(tmp_path_factory.mktemp("tiny-llama"))
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Metaspace()
    tok.decoder = decoders.Metaspace()
    tok.train_from_iterator(CORPUS, trainers.BpeTrainer(vocab_size=200, special_tokens=["<unk>", "<s>", "</s>", "<pad>"]))
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", bos_token="<s>", eos_token="</s>",
                                   pad_token="<pad>")
    fast.save_pretrained(d)
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=len(fast), tie_word_embeddings=True, bos_token_id=1, eos_token_id=2, pad_token_id=3, **SHAPE)
    LlamaForCausalLM(cfg).save_pretrained(d)
    write_timeline(os.path.join(d, "timeline"), SHAPE["hidden_size"], len(fast))
    os.makedirs(os.path.join(d, "gw1b"))
    with open(os.path.join(d, "gw1b", "summary.json"), "w") as f:
        json.dump({"finished": True, "step": 20, "tokens": 81920, "val_loss": 4.7, "wall_seconds": 12.0}, f)
    return d


@pytest.fixture(scope="session")
def registry_file(model_dir, tmp_path_factory) -> str:
    path = tmp_path_factory.mktemp("registry") / "registry.yaml"
    path.write_text(f"""
models:
  - id: tiny
    version: "1.0"
    name: Tiny, for tests
    default: true
    source: {{path: {model_dir}}}
    engine: llama
    metadata: {{term: test}}
  - id: tiny
    version: "0.9"
    name: Tiny, an earlier version
    source: {{path: {model_dir}}}
    engine: llama
""")
    return str(path)


@pytest.fixture(scope="session")
def web_dist(tmp_path_factory) -> str:
    d = tmp_path_factory.mktemp("dist")
    (d / "index.html").write_text("<!doctype html><title>test page</title>")
    return str(d)


@pytest.fixture(scope="session")
def app(registry_file, web_dist):
    from server.main import create_app
    return create_app(registry_path=registry_file, web_dist=web_dist, preload="none")


@pytest.fixture(scope="session")
def client(app):
    from fastapi.testclient import TestClient
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def loaded(app, client):
    """The client, with tiny@1.0 in memory."""
    models = app.state.models
    models.load(models.get("tiny", "1.0"), wait=True)
    assert models.get("tiny", "1.0").weights == "ready", models.get("tiny", "1.0").error
    return client
