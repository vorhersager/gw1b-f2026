"""What the server holds of each registry entry, and which model is in memory.

A model version goes through two stages, both in the background so that no request waits for a download:

    files     the small files are there: configuration, training timeline, the run's summary. The page can draw.
    weights   the weights are downloaded and loaded into the engine. Prompts can run.

Only `max_loaded` models (default 1) keep their weights in memory; loading another one first lets go of the one
used longest ago. One generation runs at a time, because the CPU is shared.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any

from . import sources
from .engines import ENGINES, Engine
from .registry import Entry
from .timeline import Timeline, load_summary, load_timeline

log = logging.getLogger("gw1b.app")

RETRY_SECONDS = 30.0                   # after a failed download or load, the next try waits this long


class ModelError(RuntimeError):
    """A model version cannot be opened or loaded; the message may be shown on the page."""


class Model:
    def __init__(self, entry: Entry):
        self.entry = entry
        self.engine_cls: type[Engine] = ENGINES[entry.engine]
        self.files = "none"            # none | fetching | ready | error
        self.weights = "none"          # none | loading | ready | error
        self.error: str | None = None
        self.folder: str | None = None
        self.timeline: Timeline | None = None
        self.summary: dict[str, Any] = {}
        self.architecture: dict[str, Any] | None = None
        self.tokenizer: dict[str, Any] | None = None
        self.engine: Engine | None = None
        self.last_used = 0.0
        self.load_seconds: float | None = None
        self.retry_at = 0.0

    @property
    def state(self) -> str:
        """One word for the page: fetching (its small files are on their way), loading (its weights are), ready,
        idle (nothing in memory and nothing on its way), or error."""
        if self.files == "error" or self.weights == "error":
            return "error"
        if self.files == "fetching":
            return "fetching"
        return {"none": "idle", "loading": "loading", "ready": "ready"}[self.weights]

    @property
    def step(self) -> int | None:
        """The training step of the published weights."""
        if "step" in self.summary:
            return int(self.summary["step"])
        return self.timeline.steps[-1] if self.timeline and self.timeline.steps else None

    def capabilities(self) -> list[str]:
        return (["timeline"] if self.timeline else []) + list(self.engine_cls.capabilities)


class Models:
    def __init__(self, entries: list[Entry], max_loaded: int = 1):
        self.items = {e.key: Model(e) for e in entries}
        self.default = next(m for m in self.items.values() if m.entry.default)
        self.max_loaded = max(1, max_loaded)
        self.lock = threading.Lock()               # state changes
        self.busy = threading.Lock()               # one generation at a time; also taken to let go of a model

    def get(self, model_id: str, version: str) -> Model:
        return self.items[f"{model_id}@{version}"]             # KeyError: not in the registry

    # -- stage 1: the small files ---------------------------------------------------------------------------------
    def open(self, m: Model, wait: bool = False) -> None:
        """Make sure the small files are there, or on their way."""
        with self.lock:
            if m.files in ("ready", "fetching") or (m.files == "error" and time.time() < m.retry_at):
                return
            m.files, m.error = "fetching", None
        if wait or m.entry.source.path:                        # a local folder: nothing to download
            self._open(m)
        else:
            threading.Thread(target=self._open, args=(m,), name=f"open {m.entry.key}", daemon=True).start()

    def _open(self, m: Model) -> None:
        try:
            folder = sources.fetch(m.entry.source, sources.LIGHT)
            architecture = m.engine_cls.describe(folder)
            timeline = load_timeline(folder)
            summary = load_summary(folder)
        except Exception as e:  # noqa: BLE001 - reported to the page and the log
            log.warning("cannot open %s: %s", m.entry.key, e)
            with self.lock:
                m.files, m.error, m.retry_at = "error", _reason(e), time.time() + RETRY_SECONDS
            return
        with self.lock:
            m.folder, m.architecture, m.timeline, m.summary = folder, architecture, timeline, summary
            m.files = "ready"
        log.info("%s: files ready (%s)", m.entry.key,
                 f"{len(timeline.steps)} timeline frames" if timeline else "no timeline")

    # -- stage 2: the weights -------------------------------------------------------------------------------------
    def load(self, m: Model, wait: bool = False) -> None:
        """Make sure the weights are in memory, or on their way."""
        with self.lock:
            if m.weights in ("ready", "loading") or (m.weights == "error" and time.time() < m.retry_at):
                return
            m.weights = "loading"
        if wait:
            self._load(m)
        else:
            threading.Thread(target=self._load, args=(m,), name=f"load {m.entry.key}", daemon=True).start()

    def _load(self, m: Model) -> None:
        t0 = time.time()
        try:
            self.open(m, wait=True)
            while m.files == "fetching":                       # another request is already fetching them
                time.sleep(0.2)
            if m.files != "ready":
                raise ModelError(m.error or "the model's files could not be read")
            folder = sources.fetch(m.entry.source, sources.WEIGHTS)
            self._make_room(m)
            engine = m.engine_cls(folder)
            tokenizer = engine.tokenizer_facts()
        except Exception as e:  # noqa: BLE001
            log.warning("cannot load %s: %s", m.entry.key, e)
            with self.lock:
                m.weights, m.error, m.retry_at = "error", _reason(e), time.time() + RETRY_SECONDS
            return
        with self.lock:
            m.engine, m.tokenizer, m.weights, m.last_used, m.error = engine, tokenizer, "ready", time.time(), None
            m.load_seconds = round(time.time() - t0, 1)
        log.info("%s: weights loaded in %.0f s", m.entry.key, time.time() - t0)

    def _make_room(self, incoming: Model) -> None:
        with self.lock:
            loaded = sorted((x for x in self.items.values() if x.engine is not None and x is not incoming),
                            key=lambda x: x.last_used)
            drop = loaded[:max(0, len(loaded) - (self.max_loaded - 1))]
        for old in drop:
            with self.busy:                                    # never under a running generation
                with self.lock:
                    engine, old.engine, old.weights = old.engine, None, "none"
                if engine is not None:
                    engine.close()
            log.info("%s: weights released to make room for %s", old.entry.key, incoming.entry.key)

    # -- what the page is told ------------------------------------------------------------------------------------
    def describe(self, m: Model, limits: dict[str, int]) -> dict[str, Any]:
        with self.lock:
            out = m.entry.summary()
            out.update({
                "state": m.state, "error": m.error, "step": m.step, "training": m.summary,
                "architecture": m.architecture, "tokenizer": m.tokenizer, "limits": limits,
                "capabilities": m.capabilities(),              # "timeline" joins once the small files are there
                "layout": m.timeline.layout if m.timeline else None,
            })
        return out


def _reason(e: Exception) -> str:
    """An error as the page may show it: the message of our own errors, the kind of any other (the log has the rest)."""
    if isinstance(e, (sources.SourceError, ModelError)) and str(e):
        return str(e)[:300]
    return f"{type(e).__name__} while reading the model's files"
