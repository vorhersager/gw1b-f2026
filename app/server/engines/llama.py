"""Llama-style decoders (RMSNorm pre-norm, RoPE, grouped-query attention, gated MLP) on the CPU, with PyTorch and
transformers. GW-1B is one: 32 blocks, width 1,792, 28 heads sharing 7 key/value heads.

The files are the ones `gw1b.export_hf` and the release guide publish: config.json, model.safetensors and the
tokenizer files. The weights are published as 16-bit floats and run here as 32-bit floats (4.6 GB for GW-1B).
"""
from __future__ import annotations

import gc
import json
import os
from typing import Any

import numpy as np

from .base import Activations, Engine

SPECIAL_SPACE = "\u2581"          # SentencePiece writes a leading space as this character


class LlamaEngine(Engine):
    name = "llama"

    @classmethod
    def describe(cls, folder: str) -> dict[str, Any]:
        with open(os.path.join(folder, "config.json"), encoding="utf-8") as f:
            c = json.load(f)
        d, heads, layers, ff, vocab = (c["hidden_size"], c["num_attention_heads"], c["num_hidden_layers"],
                                       c["intermediate_size"], c["vocab_size"])
        kv = c.get("num_key_value_heads") or heads
        hd = c.get("head_dim") or d // heads
        tied = bool(c.get("tie_word_embeddings", False))
        act = c.get("hidden_act", "silu")
        bias = bool(c.get("attention_bias", False))
        attn = 2 * d * heads * hd + 2 * d * kv * hd + (2 * heads * hd + 2 * kv * hd if bias else 0)   # Q, O, K, V
        block = attn + 3 * d * ff + 2 * d                                                            # + MLP + 2 norms
        n_params = vocab * d * (1 if tied else 2) + layers * block + d
        return {"family": "llama", "n_layers": layers, "d_model": d, "n_heads": heads, "n_kv_heads": kv, "head_dim": hd,
                "d_ff": ff, "vocab_size": vocab, "max_seq_len": c["max_position_embeddings"],
                "activation": "swiglu" if act == "silu" else f"gated {act}", "norm": "rmsnorm", "pos": "rope",
                "tie_embeddings": tied, "n_params": n_params}

    def __init__(self, folder: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(folder)
        # eager attention: the only implementation that returns the attention weights
        self.model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32, attn_implementation="eager",
                                                          low_cpu_mem_usage=True).eval()
        cfg = self.model.config
        self.max_seq_len = int(cfg.max_position_embeddings)
        self.eos_id = self.tok.eos_token_id
        self.bos_id = self.tok.bos_token_id
        self.n_params = sum(p.numel() for p in self.model.parameters())
        self._special = set(self.tok.all_special_tokens)
        # transformers returns the residual stream before each block and, last, AFTER the final norm. What the last
        # block itself writes is read here.
        self._last = None
        self._hook = self.model.model.layers[-1].register_forward_hook(self._keep_last)
        self._past = None

    def _keep_last(self, module, args, output) -> None:
        self._last = output[0] if isinstance(output, tuple) else output

    def tokenizer_facts(self) -> dict[str, Any]:
        t = self.tok
        return {"vocab_size": len(t), "bos": t.bos_token, "eos": t.eos_token, "unk": t.unk_token, "pad": t.pad_token}

    def encode(self, text: str) -> list[int]:
        return [int(i) for i in self.tok(text, add_special_tokens=False)["input_ids"]]

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode([int(i) for i in ids], skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def piece(self, token_id: int) -> str:
        s = self.tok.convert_ids_to_tokens(int(token_id))
        if s is None:
            return ""
        return s if s in self._special else s.replace(SPECIAL_SPACE, " ")

    def reset(self) -> None:
        self._past = None

    def forward(self, tokens: list[int], trace: bool = True) -> tuple[np.ndarray, Activations | None]:
        torch = self.torch
        with torch.inference_mode():
            out = self.model(input_ids=torch.tensor([list(tokens)], dtype=torch.long), past_key_values=self._past,
                             use_cache=True, output_attentions=trace, output_hidden_states=trace)
            self._past = out.past_key_values
            logits = out.logits[0, -1].double().numpy().copy()
            if not trace:
                return logits, None
            hs = out.hidden_states                                   # embedding, after blocks 0..L-2, after the final norm
            resid = torch.stack([h[0, -1] for h in hs[:-1]] + [self._last[0, -1]]).float().numpy().copy()
            final = hs[-1][0, -1].float().numpy().copy()
            attn = torch.stack([a[0, :, -1, :] for a in out.attentions]).float().numpy().copy()     # [L, H, S]
        return logits, Activations(resid=resid, final=final, attn=attn)

    def close(self) -> None:
        self._hook.remove()
        self._past = self._last = None
        self.model = None
        gc.collect()
