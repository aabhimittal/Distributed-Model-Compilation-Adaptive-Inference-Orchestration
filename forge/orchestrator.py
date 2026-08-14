"""Forge: the top-level orchestrator.

Ties the pieces together: register an ONNX model, expand the build matrix,
subtract the cache, fan the remaining jobs out (Ray or local threads), and
hand back a router over everything that compiled.

    forge = Forge(cache_root="/mnt/forge-cache")
    model = forge.register("resnet50.onnx")
    report = forge.build(model.model_id, hardware=["t4", "a100"])
    router = forge.router(model.model_id)
    result = router.infer(feeds, latency_budget_ms=10)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .backends.base import resolve_backend
from .cache import EngineCache
from .config import CompilationTarget, Precision, TargetCatalog
from .executor import AsyncBuild, JobResult, LocalExecutor, RayExecutor
from .planner import CompilationPlan, plan
from .policies import POLICIES
from .registry import ModelRecord, ModelRegistry
from .router import AdaptiveRouter
from .validation import AccuracyValidator, Tolerance, ValidationReport


@dataclass
class BuildReport:
    plan: CompilationPlan
    results: list[JobResult] = field(default_factory=list)

    @property
    def succeeded(self) -> list[JobResult]:
        return [r for r in self.results if r.ok]

    @property
    def failed(self) -> list[JobResult]:
        return [r for r in self.results if not r.ok]

    @property
    def available_engines(self) -> int:
        return len(self.succeeded) + len(self.plan.cache_hits)

    def summary(self) -> str:
        lines = [self.plan.summary()]
        for r in self.results:
            status = "ok" if r.ok else "FAILED"
            lines.append(
                f"  {status:6s} {r.job.describe()}  {r.duration_s:.2f}s on {r.worker}"
            )
        for j in self.plan.cache_hits:
            lines.append(f"  cached {j.describe()}")
        for j in self.plan.quarantined:
            lines.append(f"  quarantined {j.describe()}")
        return "\n".join(lines)


@dataclass
class SpeculativeBuild:
    """A tiered build: some engines are already servable, the rest are
    compiling in the background. Serve through a router immediately and call
    ``router.refresh()`` (or wait on this handle) as engines land."""

    plan: CompilationPlan
    handle: AsyncBuild

    @property
    def ready_now(self) -> int:
        return len(self.plan.cache_hits)

    def wait(self, timeout: float | None = None) -> BuildReport:
        return BuildReport(plan=self.plan, results=self.handle.results(timeout))

    def progress(self) -> str:
        done = len(self.handle.poll())
        return f"{done}/{self.handle.total} compiled, {self.ready_now} pre-cached"


class Forge:
    def __init__(
        self,
        cache_root: str | Path = ".forge-cache",
        executor: str = "auto",
        catalog: TargetCatalog | None = None,
        strict_placement: bool = False,
        max_cache_bytes: int | None = None,
        max_failures: int = 3,
    ):
        """``executor``: "ray", "local", or "auto" (ray when importable).

        ``max_cache_bytes`` bounds the engine cache with LRU eviction.
        ``max_failures`` is the poison-job threshold: targets that failed this
        many times are quarantined by subsequent plans until forced.
        """
        self.cache = EngineCache(cache_root, max_bytes=max_cache_bytes)
        self.catalog = catalog or TargetCatalog()
        self.registry = ModelRegistry()
        self.max_failures = max_failures
        self._executor = self._make_executor(executor, strict_placement)

    @staticmethod
    def _make_executor(kind: str, strict_placement: bool):
        if kind == "auto":
            try:
                import ray  # noqa: F401

                kind = "ray"
            except ImportError:
                kind = "local"
        if kind == "ray":
            return RayExecutor(strict_placement=strict_placement)
        if kind == "local":
            return LocalExecutor()
        raise ValueError(f"unknown executor '{kind}' (expected ray|local|auto)")

    # -- model lifecycle ----------------------------------------------------

    def register(self, path: str | Path, model_id: str | None = None) -> ModelRecord:
        return self.registry.register(path, model_id=model_id)

    # -- compilation --------------------------------------------------------

    def plan(
        self,
        model_id: str,
        hardware: list[str] | None = None,
        precisions: list[Precision] | None = None,
        targets: list[CompilationTarget] | None = None,
        force: bool = False,
    ) -> CompilationPlan:
        model = self.registry.get(model_id)
        targets = targets or self.catalog.expand(hardware, precisions)
        # Backend version is part of the cache key; use each target's own
        # backend so TRT and ORT engines never collide.
        result = CompilationPlan()
        for t in targets:
            sub = plan(
                model, [t], self.cache, resolve_backend(t).version(),
                max_failures=self.max_failures, force=force,
            )
            result.jobs.extend(sub.jobs)
            result.cache_hits.extend(sub.cache_hits)
            result.skipped.extend(sub.skipped)
            result.quarantined.extend(sub.quarantined)
        return result

    def build(
        self,
        model_id: str,
        hardware: list[str] | None = None,
        precisions: list[Precision] | None = None,
        targets: list[CompilationTarget] | None = None,
        force: bool = False,
    ) -> BuildReport:
        """Compile the model for every requested target, in parallel."""
        build_plan = self.plan(model_id, hardware, precisions, targets, force=force)
        results = self._executor.run(build_plan.jobs, str(self.cache.root))
        return BuildReport(plan=build_plan, results=results)

    def build_async(
        self,
        model_id: str,
        hardware: list[str] | None = None,
        precisions: list[Precision] | None = None,
        targets: list[CompilationTarget] | None = None,
        force: bool = False,
    ) -> SpeculativeBuild:
        """Speculative (tiered) build: return immediately, compile in the
        background. Anything already cached is servable right away; routers
        pick up the rest via ``refresh()`` as jobs land. This is how you get
        first-token service in seconds while a full TRT matrix builds for
        minutes behind the traffic."""
        build_plan = self.plan(model_id, hardware, precisions, targets, force=force)
        handle = self._executor.run_async(build_plan.jobs, str(self.cache.root))
        return SpeculativeBuild(plan=build_plan, handle=handle)

    # -- validation ---------------------------------------------------------

    def validate(
        self,
        model_id: str,
        feeds: dict[str, np.ndarray] | None = None,
        tolerances: dict[Precision, Tolerance] | None = None,
    ) -> list[ValidationReport]:
        """Run the accuracy gate over every cached engine of the model.

        Failing engines are quarantined in the shared cache: every router
        drops them from rotation on its next ``refresh()``.
        """
        model = self.registry.get(model_id)
        validator = AccuracyValidator(
            self.cache, tolerances=tolerances, catalog=self.catalog
        )
        return validator.validate_model(model, feeds=feeds)

    # -- serving ------------------------------------------------------------

    def router(
        self,
        model_id: str,
        policy: str = "latency-budget",
        require_validation: bool = False,
    ) -> AdaptiveRouter:
        model = self.registry.get(model_id)
        return AdaptiveRouter(
            model_sha=model.sha256,
            cache=self.cache,
            policy=POLICIES[policy](),
            catalog=self.catalog,
            require_validation=require_validation,
        )
