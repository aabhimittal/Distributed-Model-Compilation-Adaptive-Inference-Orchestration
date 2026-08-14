"""Compilation planner.

Treats engine builds like a distributed build system treats compile actions:
expand the (model x hardware x precision) matrix into independent jobs,
subtract everything already in the content-addressed cache, and order what
remains so the most broadly useful engines materialize first.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .cache import EngineCache
from .config import CompilationTarget, Precision
from .registry import ModelRecord


@dataclass(frozen=True)
class CompilationJob:
    model_id: str
    model_sha: str
    model_path: str
    target: CompilationTarget
    token: str  # cache token this job will publish

    def describe(self) -> str:
        return f"{self.model_id} -> {self.target.describe()} [{self.token[:8]}]"


@dataclass
class CompilationPlan:
    jobs: list[CompilationJob] = field(default_factory=list)
    cache_hits: list[CompilationJob] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    quarantined: list[CompilationJob] = field(default_factory=list)

    @property
    def total_targets(self) -> int:
        return len(self.jobs) + len(self.cache_hits)

    def summary(self) -> str:
        parts = (
            f"{self.total_targets} targets: {len(self.jobs)} to compile, "
            f"{len(self.cache_hits)} cached, {len(self.skipped)} skipped"
        )
        if self.quarantined:
            parts += f", {len(self.quarantined)} quarantined (use force to retry)"
        return parts


# Serving-priority order: fp16 is the workhorse precision (good
# latency/accuracy tradeoff), so make it available first, then the fp32
# accuracy fallback, then int8.
_PRIORITY = {Precision.FP16: 0, Precision.FP32: 1, Precision.INT8: 2}


def plan(
    model: ModelRecord,
    targets: list[CompilationTarget],
    cache: EngineCache,
    backend_version: str,
    max_failures: int = 3,
    force: bool = False,
) -> CompilationPlan:
    """Expand targets into jobs, deduplicating against the cache and within
    the request itself (identical targets collapse to one job).

    Cache hits are integrity-verified: a corrupted artifact reads as a miss
    and is re-planned as a job. Targets that have already failed
    ``max_failures`` times are quarantined instead of retried — poison jobs
    (a model that crashes the builder) must not consume the cluster forever.
    ``force=True`` clears the failure memory and retries them.
    """
    result = CompilationPlan()
    seen: set[str] = set()

    for target in targets:
        token = target.cache_token(model.sha256, backend_version)
        job = CompilationJob(
            model_id=model.model_id,
            model_sha=model.sha256,
            model_path=str(model.path),
            target=target,
            token=token,
        )
        if token in seen:
            result.skipped.append(f"duplicate target {target.describe()}")
            continue
        seen.add(token)
        if cache.get(token, verify=True) is not None:
            result.cache_hits.append(job)
        elif not force and cache.failure_count(token) >= max_failures:
            result.quarantined.append(job)
        else:
            if force:
                cache.clear_failure(token)
            result.jobs.append(job)

    result.jobs.sort(key=lambda j: (_PRIORITY[j.target.precision], j.target.profile.name))
    return result
