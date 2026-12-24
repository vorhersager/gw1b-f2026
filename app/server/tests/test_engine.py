"""The Llama engine: what it reports is what the network computes."""
import numpy as np
import pytest

from server.engines import ENGINES, LlamaEngine
from server.trace import trace_generate

from .conftest import SHAPE

L, H, D = SHAPE["num_hidden_layers"], SHAPE["num_attention_heads"], SHAPE["hidden_size"]
PROMPT = "The model reads the prompt and writes"


@pytest.fixture(scope="module")
def engine(model_dir):
    e = LlamaEngine(model_dir)
    yield e
    e.close()


def test_registered_by_name():
    assert ENGINES["llama"] is LlamaEngine


def test_describe_reads_the_config_without_loading(model_dir, engine):
    a = LlamaEngine.describe(model_dir)
    assert a["n_params"] == engine.n_params and a["vocab_size"] == len(engine.tok)
    assert a["head_dim"] * a["n_heads"] == a["d_model"]


def test_tokens_round_trip(engine):
    ids = engine.encode(PROMPT)
    assert engine.decode(ids) == PROMPT
    assert "".join(engine.piece(i) for i in ids) == " " + PROMPT     # every word piece shows its leading space
    assert engine.piece(engine.eos_id) == "</s>"


def test_shapes_of_one_forward_pass(engine):
    ids = engine.encode(PROMPT)
    engine.reset()
    logits, act = engine.forward(ids)
    assert logits.shape == (len(engine.tok),) and logits.dtype == np.float64
    assert act.resid.shape == (L + 1, D) and act.final.shape == (D,) and act.attn.shape == (L, H, len(ids))
    assert np.allclose(act.attn.sum(-1), 1, atol=1e-5)


def test_feeding_token_by_token_equals_feeding_all_at_once(engine):
    ids = engine.encode(PROMPT)
    engine.reset()
    whole, act_whole = engine.forward(ids)
    engine.reset()
    engine.forward(ids[:3])
    for i in ids[3:-1]:
        engine.forward([i], trace=False)
    step, act_step = engine.forward(ids[-1:])
    assert np.allclose(whole, step, atol=1e-4)
    assert np.allclose(act_whole.resid, act_step.resid, atol=1e-4)
    assert np.allclose(act_whole.attn, act_step.attn, atol=1e-5)


def test_the_last_strip_is_the_last_block_not_the_final_norm(engine):
    """transformers lists the residual stream before each block and then AFTER the final norm; the engine reads the
    last block's own output from a hook. Without it the top strip of the tower would show the normed vector."""
    import torch
    engine.reset()
    _, act = engine.forward(engine.encode(PROMPT))
    with torch.inference_mode():
        normed = engine.model.model.norm(torch.tensor(act.resid[-1])).numpy()
    assert np.allclose(normed, act.final, atol=1e-5)
    assert not np.allclose(act.resid[-1], act.final, atol=1e-2)
    # and the head reads the normed vector: its logits are final @ embedding (tied)
    logits, act = engine.forward([engine.encode(" model")[0]])
    emb = engine.model.get_input_embeddings().weight.detach().numpy()
    assert np.allclose(act.final @ emb.T, logits, atol=1e-4)


def test_trace_stops_at_the_context_limit_and_resets_the_engine(engine):
    out, detail = trace_generate(engine, "model " * 44, max_new=10, model="tiny@1.0")
    n_prompt = len(out["prompt_tokens"])
    assert n_prompt + len(out["steps"]) == engine.max_seq_len        # 48 positions, then it stops
    assert len(detail.attn) == len(out["steps"]) and detail.attn[-1].shape == (L, H, engine.max_seq_len - 1)
    assert engine._past is None
    assert detail.nbytes > 0 and detail.context(2) == out["prompt_tokens"] + detail.tokens[:2]
