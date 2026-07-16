"""Routing policies: how to pick an engine variant at query time.

A policy scores candidate engines given the request's constraints and each
engine's live telemetry. Because every precision/hardware variant of a model
is already compiled and cached, "change the latency/accuracy tradeoff" is a
routing decision, not a recompile.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass

from .config import Precision
from .telemetry import EngineStats

# Cold-start latency priors by precision (ms). Deliberately pessimistic and
# spread apart so precision ordering holds until real observations arrive.
_PRIORS = {Precision.INT8: 5.0, Precision.FP16: 8.0, Precision.FP32: 15.0}


@dataclass(frozen=True)
class EngineCandidate:
    token: str
    precision: Precision
    hardware: str
    stats: EngineStats

    def expected_latency_ms(self) -> float:
        return self.stats.expected_latency_ms(_PRIORS[self.precision])


@dataclass(frozen=True)
class RequestContext:
    """Constraints a caller attaches to one inference request."""

    latency_budget_ms: float | None = None
    min_precision: Precision | None = None  # accuracy floor, e.g. FP16 => no INT8


class RoutingPolicy(abc.ABC):
    @abc.abstractmethod
    def select(
        self, candidates: list[EngineCandidate], ctx: RequestContext
    ) -> EngineCandidate | None: ...

    @staticmethod
    def _accuracy_ok(c: EngineCandidate, ctx: RequestContext) -> bool:
        if ctx.min_precision is None:
            return True
        return c.precision.accuracy_rank <= ctx.min_precision.accuracy_rank


class LatencyBudgetPolicy(RoutingPolicy):
    """Most accurate engine that still fits the latency budget.

    This is the default FORGE policy: accuracy is the objective, latency is
    the constraint. With no budget, it degenerates to accuracy-first with
    load-aware tie-breaking.
    """

    def select(self, candidates, ctx):
        eligible = [c for c in candidates if self._accuracy_ok(c, ctx)]
        if not eligible:
            return None

        if ctx.latency_budget_ms is not None:
            in_budget = [
                c for c in eligible if c.expected_latency_ms() <= ctx.latency_budget_ms
            ]
            if in_budget:
                return min(
                    in_budget,
                    key=lambda c: (c.precision.accuracy_rank, c.expected_latency_ms()),
                )
            # Budget unmeetable: degrade gracefully to the fastest engine
            # rather than failing the request.
            return min(eligible, key=lambda c: c.expected_latency_ms())

        return min(
            eligible, key=lambda c: (c.precision.accuracy_rank, c.expected_latency_ms())
        )


class FastestPolicy(RoutingPolicy):
    """Minimize expected latency, subject only to the accuracy floor."""

    def select(self, candidates, ctx):
        eligible = [c for c in candidates if self._accuracy_ok(c, ctx)]
        if not eligible:
            return None
        return min(eligible, key=lambda c: c.expected_latency_ms())


class AccuracyFirstPolicy(RoutingPolicy):
    """Always the most accurate available engine; latency budget ignored."""

    def select(self, candidates, ctx):
        eligible = [c for c in candidates if self._accuracy_ok(c, ctx)]
        if not eligible:
            return None
        return min(
            eligible, key=lambda c: (c.precision.accuracy_rank, c.expected_latency_ms())
        )


POLICIES: dict[str, type[RoutingPolicy]] = {
    "latency-budget": LatencyBudgetPolicy,
    "fastest": FastestPolicy,
    "accuracy-first": AccuracyFirstPolicy,
}
