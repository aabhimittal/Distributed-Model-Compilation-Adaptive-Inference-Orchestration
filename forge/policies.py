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


class ExploringPolicy(RoutingPolicy):
    """Wraps a base policy with deterministic cold-engine exploration.

    A purely exploitative router can starve engines forever: once one variant
    is warm and fits the budget, a cold variant's pessimistic prior means it
    never gets picked — so its true latency is never learned, so it stays
    cold. Every ``every_n``-th request, if an eligible engine has fewer than
    ``min_observations`` samples, route to the least-observed one instead.

    Deterministic (a counter, not a coin flip) so behavior is reproducible in
    tests and traffic replays. The accuracy floor still applies to explored
    picks — exploration never violates a request's correctness constraints.
    Requests with a latency budget may transiently exceed it during an
    exploration pick; that is the price of learning, bounded to 1/every_n of
    traffic.
    """

    def __init__(
        self,
        base: RoutingPolicy | None = None,
        every_n: int = 20,
        min_observations: int = 3,
    ):
        self.base = base or LatencyBudgetPolicy()
        self.every_n = max(2, every_n)
        self.min_observations = min_observations
        self._counter = 0

    def select(self, candidates, ctx):
        self._counter += 1
        if self._counter % self.every_n == 0:
            eligible = [c for c in candidates if self._accuracy_ok(c, ctx)]
            cold = [c for c in eligible if c.stats.observations < self.min_observations]
            if cold:
                return min(cold, key=lambda c: c.stats.observations)
        return self.base.select(candidates, ctx)


POLICIES: dict[str, type[RoutingPolicy]] = {
    "latency-budget": LatencyBudgetPolicy,
    "fastest": FastestPolicy,
    "accuracy-first": AccuracyFirstPolicy,
    "exploring": ExploringPolicy,
}
