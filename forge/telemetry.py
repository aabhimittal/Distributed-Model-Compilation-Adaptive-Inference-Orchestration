"""Per-engine runtime telemetry.

The router's selection quality is only as good as its latency model, so each
engine keeps an exponentially weighted moving average of observed latency plus
an in-flight counter for load shedding. Cold engines (no observations yet)
report a conservative prior seeded from precision rank so the router will
still explore them.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field


@dataclass
class EngineStats:
    ewma_latency_ms: float | None = None
    observations: int = 0
    inflight: int = 0
    failures: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    ALPHA = 0.2  # EWMA smoothing factor

    def record(self, latency_ms: float, ok: bool = True) -> None:
        with self._lock:
            self.observations += 1
            if not ok:
                self.failures += 1
                return
            if self.ewma_latency_ms is None:
                self.ewma_latency_ms = latency_ms
            else:
                self.ewma_latency_ms = (
                    self.ALPHA * latency_ms + (1 - self.ALPHA) * self.ewma_latency_ms
                )

    def begin(self) -> None:
        with self._lock:
            self.inflight += 1

    def end(self) -> None:
        with self._lock:
            self.inflight = max(0, self.inflight - 1)

    def expected_latency_ms(self, prior_ms: float) -> float:
        """EWMA if warm, prior if cold — inflated by current queue depth."""
        base = self.ewma_latency_ms if self.ewma_latency_ms is not None else prior_ms
        return base * (1 + self.inflight)


class TelemetryStore:
    def __init__(self) -> None:
        self._stats: dict[str, EngineStats] = {}
        self._lock = threading.Lock()

    def for_engine(self, token: str) -> EngineStats:
        with self._lock:
            if token not in self._stats:
                self._stats[token] = EngineStats()
            return self._stats[token]

    def snapshot(self) -> dict[str, dict]:
        with self._lock:
            return {
                t: {
                    "ewma_latency_ms": s.ewma_latency_ms,
                    "observations": s.observations,
                    "inflight": s.inflight,
                    "failures": s.failures,
                }
                for t, s in self._stats.items()
            }
