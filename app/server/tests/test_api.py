"""The eight requests of /api/v1 against a tiny random model: shapes, limits, and the answers to wrong requests."""
import base64

import numpy as np
import pytest

from .conftest import SHAPE, STEPS

API = "/api/v1"
TINY = f"{API}/models/tiny/1.0"
L, H, D = SHAPE["num_hidden_layers"], SHAPE["num_attention_heads"], SHAPE["hidden_size"]
PROMPT = "The students trained a language model on"


@pytest.fixture(scope="module")
def trace(loaded):
    r = loaded.post(f"{TINY}/generate", json={"prompt": PROMPT, "max_new_tokens": 6})
    assert r.status_code == 200, r.text
    return r.json()


# -- registry, description, timeline ------------------------------------------------------------------------------------
def test_models_lists_the_registry(client):
    models = client.get(f"{API}/models").json()["models"]
    assert [(m["key"], m["default"]) for m in models] == [("tiny@1.0", True), ("tiny@0.9", False)]
    assert models[0]["name"] == "Tiny, for tests" and models[0]["engine"] == "llama"
    assert models[0]["source"] == {"local": True}              # where the files are on the server is not told


def test_description_before_the_weights_are_loaded(client):
    d = client.get(f"{API}/models/tiny/0.9").json()
    assert d["state"] == "idle" and d["error"] is None         # files there, weights not asked for
    a = d["architecture"]
    assert (a["n_layers"], a["d_model"], a["n_heads"], a["n_kv_heads"], a["head_dim"], a["d_ff"]) == (L, D, H, 2, D // H, 96)
    assert a["tie_embeddings"] is True and a["activation"] == "swiglu" and a["max_seq_len"] == 48
    assert d["capabilities"] == ["timeline", "generate", "attention", "activations"]
    assert d["limits"] == {"max_new_tokens": 64, "max_prompt_tokens": 256, "queue": 8}
    assert d["step"] == 20 and d["training"]["val_loss"] == 4.7 and "wall_seconds" not in d["training"]
    assert d["layout"]["atlas"] == [64, 16] and d["layout"]["tensors"][0]["id"] == "embed.embedding"
    assert d["tokenizer"] is None                              # known once the model is loaded


def test_description_of_a_loaded_model(loaded, app):
    d = loaded.get(TINY).json()
    assert d["state"] == "ready" and d["tokenizer"]["eos"] == "</s>" and d["tokenizer"]["vocab_size"] > 50
    engine = app.state.models.get("tiny", "1.0").engine
    assert d["architecture"]["n_params"] == engine.n_params    # counted from the config = counted from the weights


def test_timeline(client):
    t = client.get(f"{TINY}/timeline").json()
    assert t["steps"] == list(STEPS) and [f["step"] for f in t["frames"]] == list(STEPS)
    assert t["weights_step"] == 20 and t["total_steps"] == 20 and t["tokens_per_step"] == 4096
    assert t["metrics"]["val_loss"] == [5.3, 4.7] and t["note"] == "A test timeline."


def test_frame_header_and_image(client):
    r = client.get(f"{TINY}/timeline/20")
    assert r.status_code == 200 and r.headers["content-type"] == "application/json"
    assert r.json()["step"] == 20 and r.json()["compare_step"] == 0
    assert "max-age" in r.headers["cache-control"]
    png = client.get(f"{TINY}/timeline/20", params={"part": "png"})
    assert png.headers["content-type"] == "image/png" and png.content[:8] == b"\x89PNG\r\n\x1a\n"
    assert "content-encoding" not in png.headers               # an image is not compressed a second time


# -- generation ------------------------------------------------------------------------------------------------------------
def test_generate_keeps_the_fields_of_the_class_trace(trace):
    assert trace["model"] == {"id": "tiny", "version": "1.0"} and trace["step"] == 20 and trace["trace_id"]
    assert trace["prompt"] == PROMPT and trace["cells"] == 64 and trace["temperature"] == 0
    n_prompt = len(trace["prompt_tokens"])
    assert "".join(t["text"] for t in trace["prompt_tokens"]).strip() == PROMPT      # pieces carry their leading space
    assert len(trace["steps"]) == 6
    for k, s in enumerate(trace["steps"]):
        assert s["position"] == n_prompt + k
        assert len(s["top"]) == 8 and s["top"][0]["id"] == s["token"]["id"]             # temperature 0: the most likely
        assert [t["p"] for t in s["top"]] == sorted((t["p"] for t in s["top"]), reverse=True)
        assert 0 < s["token"]["p"] <= 1
        assert len(s["resid"]) == L + 1 and all(len(r) == D for r in s["resid"])        # d_model 48 < 64 cells: as it is
        assert len(s["resid_norm"]) == L + 1 and len(s["final"]) == D
        assert len(s["attn"]) == L and all(len(a) == n_prompt + k for a in s["attn"])   # over the whole context so far
        assert all(abs(sum(a) - 1) < 1e-3 for a in s["attn"])
    assert isinstance(trace["completion"], str) and trace["reached_eos"] is False


def test_temperature_zero_is_deterministic_and_seeds_matter_above_it(loaded, trace):
    again = loaded.post(f"{TINY}/generate", json={"prompt": PROMPT, "max_new_tokens": 6}).json()
    assert [s["token"]["id"] for s in again["steps"]] == [s["token"]["id"] for s in trace["steps"]]
    assert again["trace_id"] != trace["trace_id"]

    def ids(seed):
        r = loaded.post(f"{TINY}/generate", json={"prompt": PROMPT, "max_new_tokens": 12, "temperature": 1.5, "seed": seed,
                                                  "trace": "none"})
        return [s["token"]["id"] for s in r.json()["steps"]]
    assert ids(1) == ids(1)
    assert ids(1) != ids(2)


def test_trace_none_and_compact(loaded, trace):
    none = loaded.post(f"{TINY}/generate", json={"prompt": PROMPT, "max_new_tokens": 3, "trace": "none"}).json()
    assert none["trace_id"] is None and set(none["steps"][0]) == {"position", "token", "top"}
    c = loaded.post(f"{TINY}/generate", json={"prompt": PROMPT, "max_new_tokens": 6, "trace": "compact"}).json()
    assert c["compact"] == 1 and c["trace_id"]
    for s, full in zip(c["steps"], trace["steps"]):                                     # the same numbers, quantized
        resid = np.frombuffer(base64.b64decode(s["resid_q"]), np.int8).reshape(s["resid_shape"]) / 127 * s["resid_hi"]
        assert np.abs(resid - np.array(full["resid"])).max() <= s["resid_hi"] / 127
        attn = np.frombuffer(base64.b64decode(s["attn_q"]), np.uint8).reshape(s["attn_shape"]) / 255 * np.array(s["attn_hi"])[:, None]
        assert np.abs(attn - np.array(full["attn"])).max() < 0.01
        assert s["token"] == full["token"]


def test_an_empty_prompt_starts_from_the_start_token(loaded):
    r = loaded.post(f"{TINY}/generate", json={"prompt": "", "max_new_tokens": 2, "trace": "none"}).json()
    assert [t["text"] for t in r["prompt_tokens"]] == ["<s>"] and len(r["steps"]) == 2


def test_limits_and_wrong_requests(loaded):
    def post(**body):
        r = loaded.post(f"{TINY}/generate", json=body)
        return r.status_code, r.json()
    assert post(prompt=PROMPT, max_new_tokens=65) == (422, {
        "error": "max_new_tokens: this page gives at most 64 new tokens a request", "code": "limit"})
    status, j = post(prompt="model " * 60, max_new_tokens=2)            # the tiny model's context is 48 tokens
    assert status == 422 and j["code"] == "limit" and "at most 47" in j["error"]
    status, j = post(prompt=PROMPT, temperature=9)
    assert status == 422 and j["code"] == "invalid_request" and j["error"].startswith("temperature:")
    status, j = post(prompt=PROMPT, max_new_tokens=0)
    assert status == 422 and j["error"].startswith("max_new_tokens:")
    r = loaded.post(f"{API}/models/gw-9b/1.0/generate", json={"prompt": PROMPT})
    assert r.status_code == 404 and r.json()["code"] == "unknown_model"
    r = loaded.get(f"{API}/nothing-here")
    assert r.status_code == 404 and r.json()["code"] == "not_found"
    r = loaded.get(f"{TINY}/timeline/7")
    assert r.status_code == 404 and r.json() == {"error": "tiny@1.0 has no frame of step 7", "code": "no_frame"}


# -- attention maps and intermediate activations ---------------------------------------------------------------------------
def test_attention_per_head(loaded, trace):
    tid, n_prompt = trace["trace_id"], len(trace["prompt_tokens"])
    for token in (0, 5):
        for layer in range(L):
            a = loaded.get(f"{API}/traces/{tid}/attention", params={"layer": layer, "token": token}).json()
            w = np.array(a["weights"])
            assert w.shape == (H, n_prompt + token) == (a["heads"], a["positions"])
            assert len(a["context"]) == a["positions"] and a["layers"] == L and a["tokens"] == 6
            assert np.abs(w.sum(1) - 1).max() < 2e-3                                    # every head's row is a distribution
            assert np.abs(w.mean(0) - np.array(trace["steps"][token]["attn"][layer])).max() < 1e-3   # the summary's mean
            assert a["predicts"]["id"] == trace["steps"][token]["token"]["id"]
    a = loaded.get(f"{API}/traces/{tid}/attention", params={"layer": 0, "token": 5}).json()
    assert [t["id"] for t in a["context"][n_prompt:]] == [s["token"]["id"] for s in trace["steps"][:5]]


def test_activations_pooled_and_in_full(loaded, trace):
    tid = trace["trace_id"]
    step = trace["steps"][2]
    for level in range(L + 1):
        full = loaded.get(f"{API}/traces/{tid}/activations", params={"layer": level, "token": 2, "cells": "full"}).json()
        assert full["d_model"] == D == full["cells"] == len(full["values"]) and full["levels"] == L + 2
        assert abs(full["norm"] - step["resid_norm"][level]) < 1e-4
        assert np.allclose(full["values"], step["resid"][level], atol=1e-5)
    assert full["name"] == f"after block {L - 1}"
    pooled = loaded.get(f"{API}/traces/{tid}/activations", params={"layer": 1, "token": 2, "cells": 16}).json()
    one = loaded.get(f"{API}/traces/{tid}/activations", params={"layer": 1, "token": 2, "cells": "full"}).json()
    assert pooled["cells"] == 16 and np.allclose(pooled["values"], np.array(one["values"]).reshape(16, 3).mean(1), atol=1e-5)
    final = loaded.get(f"{API}/traces/{tid}/activations", params={"layer": "final", "token": 2}).json()
    assert final["name"] == "after the final norm" and np.allclose(final["values"], step["final"], atol=1e-5)


def test_wrong_detail_requests(loaded, trace):
    tid = trace["trace_id"]
    get = lambda path, **p: (lambda r: (r.status_code, r.json()["code"]))(loaded.get(f"{API}/traces/{path}", params=p))  # noqa: E731
    assert get(f"{tid}/attention", layer=L, token=0) == (422, "invalid_request")
    assert get(f"{tid}/attention", layer=0, token=6) == (422, "invalid_request")
    assert get(f"{tid}/activations", layer=L + 1, token=0) == (422, "invalid_request")
    assert get(f"{tid}/activations", layer=0, token=0, cells="many") == (422, "invalid_request")
    assert get("not-a-trace/attention", layer=0, token=0) == (404, "unknown_trace")


def test_an_old_trace_answers_gone(loaded, app):
    first = loaded.post(f"{TINY}/generate", json={"prompt": PROMPT, "max_new_tokens": 1}).json()["trace_id"]
    for _ in range(app.state.traces.max_traces):
        loaded.post(f"{TINY}/generate", json={"prompt": PROMPT, "max_new_tokens": 1})
    r = loaded.get(f"{API}/traces/{first}/attention")
    assert r.status_code == 410 and r.json() == {"error": "This trace is no longer kept. Run the prompt again.", "code": "trace_gone"}


# -- loading, health, the page ----------------------------------------------------------------------------------------------
def test_a_prompt_for_a_model_that_is_not_in_memory_loads_it(loaded, app):
    models = app.state.models
    other, first = models.get("tiny", "0.9"), models.get("tiny", "1.0")
    assert other.weights == "none" and first.weights == "ready"
    r = loaded.post(f"{API}/models/tiny/0.9/generate", json={"prompt": PROMPT, "max_new_tokens": 2})
    assert r.status_code == 503 and r.json()["code"] == "loading" and r.headers["retry-after"] == "5"
    for _ in range(600):
        r = loaded.post(f"{API}/models/tiny/0.9/generate", json={"prompt": PROMPT, "max_new_tokens": 2})
        if r.status_code == 200:
            break
        assert r.status_code == 503, r.text
        import time
        time.sleep(0.05)
    assert r.status_code == 200 and r.json()["model"] == {"id": "tiny", "version": "0.9"}
    assert first.weights == "none" and first.engine is None      # one model in memory: the other was let go
    health = loaded.get(f"{API}/health").json()
    assert health["ok"] and health["loaded"] == ["tiny@0.9"] and health["default"] == "tiny@1.0"
    models.load(first, wait=True)                                # for the tests after this one
    assert first.weights == "ready" and other.weights == "none"


def test_the_page_is_served_next_to_the_api(client):
    r = client.get("/")
    assert r.status_code == 200 and "test page" in r.text
    assert client.get(f"{API}/docs").status_code == 200
