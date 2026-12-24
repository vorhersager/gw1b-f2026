"""The last few traces, in memory. A generate answer carries a trace id; the attention and activation requests name
it. An older trace is forgotten: the request then answers "gone" and the page runs the prompt again.

At GW-1B's size one trace of 64 new tokens after a 256-token prompt holds about 35 MB of attention weights
(32 blocks x 28 heads x up to 320 positions as 16-bit floats) and 15 MB of residual vectors.
"""
from __future__ import annotations

import secrets
import threading
from collections import OrderedDict, deque

from .trace import TraceDetail


class TraceGone(KeyError):
    """The trace was kept once and has been dropped to make room."""


class TraceStore:
    def __init__(self, max_traces: int = 8, max_bytes: int = 512 << 20):
        self.max_traces, self.max_bytes = max(1, max_traces), max_bytes
        self._items: OrderedDict[str, TraceDetail] = OrderedDict()
        self._gone: deque[str] = deque(maxlen=512)
        self._lock = threading.Lock()

    def put(self, detail: TraceDetail) -> str:
        trace_id = secrets.token_urlsafe(9)
        with self._lock:
            self._items[trace_id] = detail
            while len(self._items) > 1 and (len(self._items) > self.max_traces or self.nbytes > self.max_bytes):
                old, _ = self._items.popitem(last=False)
                self._gone.append(old)
        return trace_id

    def get(self, trace_id: str) -> TraceDetail:
        with self._lock:
            if trace_id in self._items:
                return self._items[trace_id]
            if trace_id in self._gone:
                raise TraceGone(trace_id)
        raise KeyError(trace_id)

    @property
    def nbytes(self) -> int:
        return sum(d.nbytes for d in self._items.values())

    def __len__(self) -> int:
        return len(self._items)
