"""One traced completion: prompt -> new tokens, with what the page animates for every new token.

The same for every engine. The fields are the ones the class visualizer has always used (gw1b/viz/trace.py), so the
forward-pass animation reads them unchanged:

    prompt_tokens   [{id, text}]
    steps           one per new token:
        position    the position this token is predicted from
        token       {id, text, p}: the chosen token and its probability
        top         the eight most likely tokens, most likely first
        resid       the residual stream after the embedding and after every block, each pooled to 64 cells
        resid_norm  its length at each of those levels
        attn        per block, the attention of this position over the context, mean over heads
        final       the stream after the final norm, pooled to 64 cells
    completion      the new tokens as text

`compact` writes the three arrays of a step as base64 bytes instead of lists of numbers (what a timeline frame
stores, about 15 times smaller); the page reads both. What a summary leaves out, the attention of every head and the
full residual vectors, is kept in a TraceDetail for the attention and activation requests.
"""
from __future__ import annotations

import base64
import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .engines.base import Engine


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def cells(v: np.ndarray, n: int = 64) -> list[float]:
    """A d-vector as n block means (signed)."""
    d = v.shape[0]
    if d <= n:
        return np.round(v.astype(np.float64), 6).tolist()
    b = math.ceil(d / n)
    pad = np.pad(v.astype(np.float64), (0, b * math.ceil(d / b) - d))
    return np.round(pad.reshape(-1, b).mean(1), 6).tolist()


@dataclass
class TraceDetail:
    """What the attention and activation requests answer from. Arrays per generated token."""
    model: str                                   # id@version
    prompt_tokens: list[dict[str, Any]]
    tokens: list[dict[str, Any]] = field(default_factory=list)      # the generated tokens
    attn: list[np.ndarray] = field(default_factory=list)            # [L, H, S] float16; S grows by one per token
    resid: list[np.ndarray] = field(default_factory=list)           # [L + 1, d] float32
    final: list[np.ndarray] = field(default_factory=list)           # [d] float32

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for group in (self.attn, self.resid, self.final) for a in group)

    def context(self, token: int) -> list[dict[str, Any]]:
        """The tokens generated token number `token` could attend to: the prompt and the tokens before it."""
        return self.prompt_tokens + self.tokens[:token]


def trace_generate(engine: Engine, prompt: str, max_new: int = 32, temperature: float = 0.0, seed: int = 0,
                   top_k: int = 8, n_cells: int = 64, trace: str = "summary", model: str = ""
                   ) -> tuple[dict[str, Any], TraceDetail | None]:
    """trace: "summary" (arrays as numbers), "compact" (arrays as base64 bytes) or "none" (tokens only)."""
    t0 = time.time()
    traced = trace != "none"
    ids = engine.encode(prompt)
    if not ids:
        ids = [engine.bos_id if engine.bos_id is not None and engine.bos_id >= 0 else 0]
    max_ctx = engine.max_seq_len
    ids = ids[-(max_ctx - 1):]
    rng = np.random.default_rng(seed)
    engine.reset()
    prompt_tokens = [{"id": int(i), "text": engine.piece(i)} for i in ids]
    detail = TraceDetail(model=model, prompt_tokens=prompt_tokens) if traced else None
    steps: list[dict[str, Any]] = []
    all_ids = list(ids)
    reached_eos = False
    logits, act = engine.forward(ids, trace=traced)
    for n in range(max_new):
        probs = softmax(logits)
        if temperature <= 0:
            choice = int(np.argmax(probs))
        else:
            p = softmax(logits / temperature)
            choice = int(rng.choice(len(p), p=p / p.sum()))
        token = {"id": choice, "text": engine.piece(choice), "p": float(probs[choice])}
        step: dict[str, Any] = {
            "position": len(all_ids),
            "token": token,
            "top": [{"id": int(i), "text": engine.piece(i), "p": float(probs[i])} for i in np.argsort(-probs)[:top_k]],
        }
        if traced:
            step.update({
                "resid": [cells(r, n_cells) for r in act.resid],
                "resid_norm": [float(np.linalg.norm(r)) for r in act.resid],
                "attn": [np.round(w.mean(0), 5).tolist() for w in act.attn],
                "final": cells(act.final, n_cells),
            })
            detail.tokens.append({"id": choice, "text": token["text"]})
            detail.attn.append(act.attn.astype(np.float16))
            detail.resid.append(act.resid.astype(np.float32))
            detail.final.append(act.final.astype(np.float32))
        steps.append(step)
        all_ids.append(choice)
        if engine.eos_id is not None and choice == engine.eos_id:
            reached_eos = True
            break
        if len(all_ids) >= max_ctx or n + 1 >= max_new:
            break
        logits, act = engine.forward([choice], trace=traced)
    engine.reset()                                           # the cache of a finished completion is of no use
    out = {"prompt": prompt, "prompt_tokens": prompt_tokens, "steps": steps,
           "completion": engine.decode(all_ids[len(ids):]), "reached_eos": reached_eos, "temperature": temperature,
           "seed": seed, "cells": n_cells, "seconds": round(time.time() - t0, 2)}
    return (compact(out) if trace == "compact" else out), detail


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def compact(trace: dict[str, Any]) -> dict[str, Any]:
    """The trace with the per-token arrays as base64 bytes, as gw1b.viz.trace.compact_trace writes them:
    `resid_q` int8 [L + 1, cells] on one scale `resid_hi`, `final_q` int8 [cells] / `final_hi`, `attn_q` uint8 [L, S]
    with one scale per block in `attn_hi`."""
    out = {k: v for k, v in trace.items() if k != "steps"}
    out["compact"] = 1
    steps = []
    for s in trace["steps"]:
        resid = np.asarray(s["resid"], np.float64)
        hi = float(np.abs(resid).max()) or 1.0
        final = np.asarray(s["final"], np.float64)
        fhi = float(np.abs(final).max()) or 1.0
        attn = np.asarray(s["attn"], np.float64)
        ahi = np.maximum(attn.max(axis=1), 1e-12)
        steps.append({
            "position": s["position"], "token": s["token"], "top": s["top"],
            "resid_norm": [round(float(x), 4) for x in s["resid_norm"]],
            "resid_q": _b64(np.round(resid / hi * 127).astype(np.int8)), "resid_hi": hi, "resid_shape": list(resid.shape),
            "final_q": _b64(np.round(final / fhi * 127).astype(np.int8)), "final_hi": fhi,
            "attn_q": _b64(np.round(attn / ahi[:, None] * 255).astype(np.uint8)), "attn_shape": list(attn.shape),
            "attn_hi": [round(float(x), 5) for x in ahi],
        })
    out["steps"] = steps
    return out
