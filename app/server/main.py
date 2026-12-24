"""The standard API of the GW model visualizer, /api/v1, and the built page, from one process on one port.

    cd app && uvicorn server.main:app --port 7860          # http://localhost:7860, API docs at /api/v1/docs

    GET  /api/v1/models                                    every registry entry
    GET  /api/v1/models/{id}/{version}                     architecture, limits, what it can show, the tensor layout
    GET  /api/v1/models/{id}/{version}/timeline            the recorded training steps and the loss curves
    GET  /api/v1/models/{id}/{version}/timeline/{step}     one frame: its statistics (JSON), or ?part=png its image
    POST /api/v1/models/{id}/{version}/generate            token generation with a trace
    GET  /api/v1/traces/{trace}/attention?layer=&token=    attention maps: every head of one block, for one new token
    GET  /api/v1/traces/{trace}/activations?layer=&token=  intermediate activations: the residual stream at one level
    GET  /api/v1/health                                    whether a model is loaded

No request depends on which network answers: the path names a registry entry, and sizes travel with the data.
An error is always {"error": "<a sentence>", "code": "<a word>"}.

Settings, all optional environment variables:
    GW1B_REGISTRY           the registry file (default: app/registry.yaml)
    GW1B_WEB_DIST           the built page (default: app/web/dist)
    GW1B_PRELOAD            "default" loads the default model when the server starts (the default), "none" waits
    GW1B_MAX_NEW_TOKENS     most new tokens per request (64)        GW1B_MAX_PROMPT_TOKENS   longest prompt (256)
    GW1B_MAX_QUEUE          requests that may wait for the model (8) GW1B_MAX_LOADED         models in memory (1)
    GW1B_KEEP_TRACES        traces kept for detail requests (8)     GW1B_TRACE_MB            and their memory (512)
    HF_TOKEN                a read token, only while a model repository is private
"""
from __future__ import annotations

import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from .engines import ENGINES
from .models import Model, Models
from .registry import load_registry
from .trace import cells, trace_generate
from .traces import TraceGone, TraceStore

API = "/api/v1"
log = logging.getLogger("gw1b.app")


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, retry_after: int | None = None):
        self.status, self.code, self.message, self.retry_after = status, code, message, retry_after


class GenerateRequest(BaseModel):
    prompt: str = Field("", max_length=20000)
    max_new_tokens: int = Field(16, ge=1)
    temperature: float = Field(0.0, ge=0.0, le=2.0, description="0 picks the most likely token every time")
    seed: int = Field(0, ge=0, le=2**32 - 1)
    trace: Literal["summary", "compact", "none"] = Field(
        "summary", description="summary: arrays as numbers. compact: the same as base64 bytes. none: tokens only")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def create_app(registry_path: str | None = None, web_dist: str | None = None, preload: str | None = None) -> FastAPI:
    entries = load_registry(registry_path, set(ENGINES))
    models = Models(entries, max_loaded=_env_int("GW1B_MAX_LOADED", 1))
    traces = TraceStore(_env_int("GW1B_KEEP_TRACES", 8), _env_int("GW1B_TRACE_MB", 512) << 20)
    max_new, max_prompt, max_queue = (_env_int("GW1B_MAX_NEW_TOKENS", 64), _env_int("GW1B_MAX_PROMPT_TOKENS", 256),
                                      _env_int("GW1B_MAX_QUEUE", 8))
    limits = {"max_new_tokens": max_new, "max_prompt_tokens": max_prompt, "queue": max_queue}
    preload = preload or os.environ.get("GW1B_PRELOAD", "default")
    waiting = {"n": 0}
    waiting_lock = threading.Lock()
    started = time.time()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if preload == "default":                               # in the background: the port answers at once
            models.load(models.default)
        yield

    app = FastAPI(title="GW model visualizer API", version="1.0", lifespan=lifespan, docs_url=f"{API}/docs",
                  openapi_url=f"{API}/openapi.json", redoc_url=None,
                  description="Token generation, attention maps and intermediate activations of the models in the "
                              "registry, through one interface.")
    app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=5)
    app.state.models, app.state.traces, app.state.limits = models, traces, limits

    # -- errors: one shape -------------------------------------------------------------------------------------------
    def problem(status: int, code: str, message: str, retry_after: int | None = None) -> JSONResponse:
        headers = {"Retry-After": str(retry_after)} if retry_after else None
        return JSONResponse({"error": message, "code": code}, status_code=status, headers=headers)

    @app.exception_handler(ApiError)
    async def _api_error(request: Request, e: ApiError):
        return problem(e.status, e.code, e.message, e.retry_after)

    @app.exception_handler(RequestValidationError)
    async def _invalid(request: Request, e: RequestValidationError):
        first = e.errors()[0] if e.errors() else {}
        field = ".".join(str(x) for x in first.get("loc", ()) if x not in ("body", "query", "path"))
        return problem(422, "invalid_request", f"{field}: {first.get('msg', 'not valid')}" if field else "the request is not valid")

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, e: StarletteHTTPException):
        if request.url.path.startswith("/api/"):
            return problem(e.status_code, "not_found" if e.status_code == 404 else "http_error",
                           "no such request; the list is at /api/v1/docs" if e.status_code == 404 else str(e.detail))
        return PlainTextResponse(str(e.detail), status_code=e.status_code)

    # -- helpers -------------------------------------------------------------------------------------------------------
    def find(model_id: str, version: str) -> Model:
        try:
            return models.get(model_id, version)
        except KeyError:
            raise ApiError(404, "unknown_model", f"no model {model_id}@{version} in the registry; "
                                                 f"GET {API}/models lists them") from None

    def opened(model_id: str, version: str) -> Model:
        """The model with its small files there; otherwise the right "come back" answer."""
        m = find(model_id, version)
        models.open(m)
        if m.files == "ready":
            return m
        if m.files == "error":
            raise ApiError(502, "source_error", m.error or "the model's files cannot be read", retry_after=30)
        raise ApiError(503, "fetching", "The model's files are being downloaded. Ask again in a moment.", retry_after=2)

    def trace_of(trace_id: str):
        try:
            return traces.get(trace_id)
        except TraceGone:
            raise ApiError(410, "trace_gone", "This trace is no longer kept. Run the prompt again.") from None
        except KeyError:
            raise ApiError(404, "unknown_trace", "No such trace.") from None

    def token_of(detail, token: int) -> int:
        if not 0 <= token < len(detail.tokens):
            raise ApiError(422, "invalid_request", f"token: this trace has {len(detail.tokens)} new tokens, "
                                                   f"numbered 0 to {len(detail.tokens) - 1}")
        return token

    # -- the eight requests ---------------------------------------------------------------------------------------------
    @app.get(f"{API}/health", summary="Whether a model is loaded")
    def health() -> dict[str, Any]:
        items = list(models.items.values())
        return {"ok": True, "api": "v1", "default": models.default.entry.key,
                "loaded": [m.entry.key for m in items if m.weights == "ready"],
                "models": [{"key": m.entry.key, "state": m.state, "error": m.error} for m in items],
                "traces": len(traces), "uptime_seconds": round(time.time() - started)}

    @app.get(f"{API}/models", summary="Every registry entry")
    def list_models() -> dict[str, Any]:
        return {"models": [{**m.entry.summary(), "state": m.state} for m in models.items.values()]}

    @app.get(f"{API}/models/{{model_id}}/{{version}}", summary="One model version: architecture, limits, layout")
    def describe(model_id: str, version: str) -> dict[str, Any]:
        m = find(model_id, version)
        models.open(m)                                         # state "fetching" until the small files are there
        return models.describe(m, limits)

    @app.get(f"{API}/models/{{model_id}}/{{version}}/timeline", summary="The recorded training steps and the loss curves")
    def timeline(model_id: str, version: str) -> dict[str, Any]:
        m = opened(model_id, version)
        if m.timeline is None:
            raise ApiError(404, "no_timeline", f"{m.entry.key} was published without a training timeline")
        return {"model": {"id": m.entry.id, "version": m.entry.version}, "weights_step": m.step, **m.timeline.summary()}

    @app.get(f"{API}/models/{{model_id}}/{{version}}/timeline/{{step}}",
             summary="One frame: the statistics of that checkpoint, or its image with ?part=png")
    def frame(model_id: str, version: str, step: int, part: Literal["json", "png"] = "json"):
        m = opened(model_id, version)
        try:
            png, header = m.timeline.frame(step) if m.timeline else (None, None)
        except KeyError:
            png = None
        if png is None:
            raise ApiError(404, "no_frame", f"{m.entry.key} has no frame of step {step}")
        cache = {"Cache-Control": "public, max-age=3600"}      # a published version never changes
        if part == "png":
            return FileResponse(png, media_type="image/png", headers=cache)
        return FileResponse(header, media_type="application/json", headers=cache)

    @app.post(f"{API}/models/{{model_id}}/{{version}}/generate", summary="Token generation with a trace")
    def generate(model_id: str, version: str, body: GenerateRequest) -> dict[str, Any]:
        m = opened(model_id, version)
        if body.max_new_tokens > max_new:
            raise ApiError(422, "limit", f"max_new_tokens: this page gives at most {max_new} new tokens a request")
        loading = ApiError(503, "loading", "The model's weights are loading. The prompt can run in a moment.", retry_after=5)
        if m.weights != "ready":
            models.load(m)                                     # in the background
            if m.weights == "error":
                raise ApiError(502, "source_error", m.error or "the model could not be loaded", retry_after=30)
            raise loading
        with waiting_lock:
            if waiting["n"] >= max_queue:
                raise ApiError(503, "busy", "Many prompts are waiting for the model. Try again in a moment.", retry_after=10)
            waiting["n"] += 1
        try:
            with models.busy:                                  # one generation at a time
                engine = m.engine
                if engine is None:                             # let go of since the check above
                    models.load(m)
                    raise loading
                n_prompt = len(engine.encode(body.prompt))
                room = min(max_prompt, engine.max_seq_len - 1)
                if n_prompt > room:
                    raise ApiError(422, "limit", f"prompt: {n_prompt} tokens; this page reads at most {room}")
                m.last_used = time.time()
                out, detail = trace_generate(engine, body.prompt, max_new=body.max_new_tokens,
                                             temperature=body.temperature, seed=body.seed, trace=body.trace,
                                             model=m.entry.key)
        finally:
            with waiting_lock:
                waiting["n"] -= 1
        out["model"] = {"id": m.entry.id, "version": m.entry.version}
        out["step"] = m.step
        out["trace_id"] = traces.put(detail) if detail is not None else None
        return out

    @app.get(f"{API}/traces/{{trace_id}}/attention",
             summary="Attention maps: every head of one block, for one generated token")
    def attention(trace_id: str, layer: int = Query(0, ge=0, description="block, 0 = the first"),
                  token: int = Query(0, ge=0, description="generated token, 0 = the first new one")) -> dict[str, Any]:
        d = trace_of(trace_id)
        token = token_of(d, token)
        a = d.attn[token]                                      # [L, H, S]
        if layer >= a.shape[0]:
            raise ApiError(422, "invalid_request", f"layer: this model has {a.shape[0]} blocks, numbered 0 to {a.shape[0] - 1}")
        w = a[layer].astype(np.float64)
        return {"trace_id": trace_id, "model": d.model, "layer": layer, "layers": int(a.shape[0]), "token": token,
                "tokens": len(d.tokens), "predicts": d.tokens[token], "heads": int(w.shape[0]),
                "positions": int(w.shape[1]), "context": d.context(token),
                "weights": np.round(w, 5).tolist(),            # [heads][positions]; every row sums to 1
                "mean": np.round(w.mean(0), 5).tolist()}

    @app.get(f"{API}/traces/{{trace_id}}/activations",
             summary="Intermediate activations: the residual stream at one level, for one generated token")
    def activations(trace_id: str,
                    layer: str = Query("0", description="0 = after the embedding, k = after block k - 1, "
                                                        "or final = after the final norm"),
                    token: int = Query(0, ge=0, description="generated token, 0 = the first new one"),
                    cells_: str = Query("64", alias="cells", description="pool to this many cells, or full")) -> dict[str, Any]:
        d = trace_of(trace_id)
        token = token_of(d, token)
        resid = d.resid[token]                                 # [L + 1, d]
        levels = resid.shape[0]
        if layer == "final":
            v, name, level = d.final[token], "after the final norm", levels
        elif layer.isdigit() and int(layer) < levels:
            level = int(layer)
            v, name = resid[level], "after the embedding" if level == 0 else f"after block {level - 1}"
        else:
            raise ApiError(422, "invalid_request", f"layer: 0 to {levels - 1}, or final")
        if cells_ == "full":
            values, n = np.round(v.astype(np.float64), 6).tolist(), int(v.shape[0])
        elif cells_.isdigit() and 1 <= int(cells_) <= 4096:
            values = cells(v, int(cells_))
            n = len(values)
        else:
            raise ApiError(422, "invalid_request", "cells: a number from 1 to 4096, or full")
        return {"trace_id": trace_id, "model": d.model, "layer": level, "levels": levels + 1, "name": name, "token": token,
                "tokens": len(d.tokens), "predicts": d.tokens[token], "d_model": int(v.shape[0]), "cells": n,
                "values": values, "norm": float(np.linalg.norm(v))}

    # -- the page ---------------------------------------------------------------------------------------------------------
    dist = web_dist or os.environ.get("GW1B_WEB_DIST") or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web", "dist")
    if os.path.isfile(os.path.join(dist, "index.html")):
        app.mount("/", StaticFiles(directory=dist, html=True), name="web")     # after the API routes: they match first
    else:
        @app.get("/", include_in_schema=False)
        def no_page() -> PlainTextResponse:
            return PlainTextResponse("The API is up at /api/v1 (docs: /api/v1/docs). The page is not built yet: "
                                     "run `npm install` and `npm run build` in app/web, then start the server again.\n")
    return app


logging.basicConfig(level=os.environ.get("GW1B_LOG", "INFO"), format="%(asctime)s %(name)s %(message)s")
app = create_app()
