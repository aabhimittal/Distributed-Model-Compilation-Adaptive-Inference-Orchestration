"""Adaptive inference router.

Serves a model through whichever compiled engine variant best satisfies each
request's constraints *right now*. Selection uses live telemetry (EWMA
latency, in-flight load), so the router shifts traffic between precisions as
load and SLAs change — no recompilation, no redeploys.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .backends.base import EngineHandle, resolve_backend
from .cache import EngineCache
from .config import Precision, TargetCatalog
from .policies import (
    EngineCandidate,
    LatencyBudgetPolicy,
    RequestContext,
    RoutingPolicy,
)
from .telemetry import TelemetryStore


@dataclass
class RoutedResult:
    outputs: dict[str, np.ndarray]
    token: str
    precision: Precision
    hardware: str
    latency_ms: float


class AdaptiveRouter:
    """Routes inference requests across the cached engine variants of one model.

    Engines are discovered from the shared cache by model SHA, loaded lazily,
    and kept warm. This class is deliberately plain Python — wrap it in a Ray
    actor (or Ray Serve deployment) for cluster serving; see ``as_ray_actor``.
    """

    def __init__(
        self,
        model_sha: str,
        cache: EngineCache,
        policy: RoutingPolicy | None = None,
        catalog: TargetCatalog | None = None,
        require_validation: bool = False,
    ):
        """``require_validation=True`` serves only engines with a *passed*
        accuracy verdict; the default serves unvalidated engines but always
        skips quarantined (validation-failed) ones."""
        self.model_sha = model_sha
        self.cache = cache
        self.policy = policy or LatencyBudgetPolicy()
        self.catalog = catalog or TargetCatalog()
        self.require_validation = require_validation
        self.telemetry = TelemetryStore()
        self._engines: dict[str, EngineHandle] = {}
        self._candidates: dict[str, EngineCandidate] = {}
        self.refresh()

    def refresh(self) -> int:
        """Re-scan the cache for engine variants of this model.

        Cheap and idempotent — call it on a timer so engines still being
        compiled by the cluster become routable the moment they land, and so
        engines quarantined by the accuracy gate (or corrupted on disk) drop
        out of rotation. Telemetry survives refreshes.
        """
        fresh: dict[str, EngineCandidate] = {}
        for token in self.cache.tokens():
            entry = self.cache.get(token)  # integrity-verified; heals corruption
            if entry is None or entry.metadata.get("model_sha") != self.model_sha:
                continue
            verdict = self.cache.read_validation(token)
            if verdict is not None and not verdict.get("passed", False):
                self._engines.pop(token, None)  # unload quarantined engine
                continue
            if self.require_validation and verdict is None:
                continue
            fresh[token] = self._candidates.get(token) or EngineCandidate(
                token=token,
                precision=Precision(entry.metadata["precision"]),
                hardware=entry.metadata["hardware"],
                stats=self.telemetry.for_engine(token),
            )
        self._candidates = fresh
        return len(self._candidates)

    def candidates(self) -> list[EngineCandidate]:
        return list(self._candidates.values())

    def _load(self, token: str) -> EngineHandle:
        if token not in self._engines:
            entry = self.cache.get(token)
            if entry is None:
                raise KeyError(f"engine {token} vanished from cache")
            hardware = entry.metadata["hardware"]
            precision = Precision(entry.metadata["precision"])
            profile = self.catalog.get(hardware)
            target = next(
                t
                for t in self.catalog.expand([hardware], [precision])
            )
            backend = resolve_backend(target)
            self._engines[token] = backend.load(entry.read_bytes(), entry.metadata)
        return self._engines[token]

    def select(self, ctx: RequestContext | None = None) -> EngineCandidate:
        ctx = ctx or RequestContext()
        choice = self.policy.select(self.candidates(), ctx)
        if choice is None:
            raise RuntimeError(
                f"no engine satisfies {ctx} for model {self.model_sha[:12]} "
                f"({len(self._candidates)} candidates)"
            )
        return choice

    def infer(
        self,
        feeds: dict[str, np.ndarray],
        latency_budget_ms: float | None = None,
        min_precision: Precision | None = None,
    ) -> RoutedResult:
        ctx = RequestContext(
            latency_budget_ms=latency_budget_ms, min_precision=min_precision
        )
        choice = self.select(ctx)
        engine = self._load(choice.token)
        stats = choice.stats

        stats.begin()
        started = time.perf_counter()
        try:
            outputs = engine.infer(feeds)
            latency_ms = (time.perf_counter() - started) * 1000
            stats.record(latency_ms, ok=True)
        except Exception:
            stats.record((time.perf_counter() - started) * 1000, ok=False)
            raise
        finally:
            stats.end()

        return RoutedResult(
            outputs=outputs,
            token=choice.token,
            precision=choice.precision,
            hardware=choice.hardware,
            latency_ms=latency_ms,
        )


def as_ray_actor(**actor_options):
    """Return AdaptiveRouter wrapped as a Ray actor class.

    Example::

        RouterActor = as_ray_actor(num_cpus=1)
        router = RouterActor.remote(model_sha, cache_root="/mnt/forge-cache")
        ray.get(router.infer.remote(feeds, latency_budget_ms=10))
    """
    import ray

    @ray.remote(**actor_options)
    class _RouterActor:
        def __init__(
            self,
            model_sha: str,
            cache_root: str,
            policy_name: str = "latency-budget",
            require_validation: bool = False,
        ):
            from .policies import POLICIES

            self._router = AdaptiveRouter(
                model_sha=model_sha,
                cache=EngineCache(cache_root),
                policy=POLICIES[policy_name](),
                require_validation=require_validation,
            )

        def refresh(self) -> int:
            return self._router.refresh()

        def infer(self, feeds, latency_budget_ms=None, min_precision=None):
            r = self._router.infer(feeds, latency_budget_ms, min_precision)
            return {
                "outputs": r.outputs,
                "token": r.token,
                "precision": r.precision.value,
                "hardware": r.hardware,
                "latency_ms": r.latency_ms,
            }

        def telemetry(self) -> dict:
            return self._router.telemetry.snapshot()

    return _RouterActor
