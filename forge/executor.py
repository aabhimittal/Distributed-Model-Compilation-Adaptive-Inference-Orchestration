"""Execution backends for compilation plans.

``RayExecutor`` is the point of the project: every CompilationJob becomes a
Ray task, pinned via custom resource labels to nodes that carry the target
hardware (a TensorRT engine is only valid on the SM architecture it was built
on). ``LocalExecutor`` runs the same jobs in a thread pool for laptops and CI.

Both write through the shared content-addressed EngineCache, so results are
visible to every router the moment a job finishes — which is what makes
*speculative builds* work: ``run_async`` returns immediately and the serving
layer discovers engines as they land (see AdaptiveRouter.refresh).
"""

from __future__ import annotations

import abc
import socket
import time
import traceback
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

from .backends.base import resolve_backend
from .cache import EngineCache
from .planner import CompilationJob


@dataclass(frozen=True)
class JobResult:
    job: CompilationJob
    ok: bool
    duration_s: float
    worker: str
    error: str | None = None


def execute_job(job: CompilationJob, cache_root: str) -> JobResult:
    """Compile one job and publish the engine to the shared cache.

    Module-level and self-contained on purpose: Ray ships it to workers by
    reference, and the only state it needs is the job spec plus the cache
    mount point. Failures are recorded in the cache's failure memory so
    poison jobs get quarantined by subsequent plans.
    """
    started = time.time()
    worker = socket.gethostname()
    cache = EngineCache(cache_root)
    try:
        # Double-check the cache: another worker may have published this
        # token between planning and execution.
        if cache.get(job.token, verify=True) is None:
            onnx_bytes = Path(job.model_path).read_bytes()
            backend = resolve_backend(job.target)
            artifact = backend.compile(onnx_bytes, job.target)
            metadata = dict(artifact.metadata)
            metadata.update(
                model_id=job.model_id,
                model_sha=job.model_sha,
                compile_seconds=round(time.time() - started, 3),
                worker=worker,
            )
            cache.put(job.token, artifact.engine_bytes, metadata)
        return JobResult(
            job=job, ok=True, duration_s=time.time() - started, worker=worker
        )
    except Exception as exc:
        error = f"{exc}\n{traceback.format_exc(limit=3)}"
        try:
            cache.record_failure(job.token, error)
        except OSError:
            pass  # failure memory is best-effort; the JobResult still reports
        return JobResult(
            job=job, ok=False, duration_s=time.time() - started, worker=worker,
            error=error,
        )


class AsyncBuild(abc.ABC):
    """Handle over an in-flight fan-out build."""

    @abc.abstractmethod
    def poll(self) -> list[JobResult]:
        """Results completed so far; never blocks."""

    @abc.abstractmethod
    def results(self, timeout: float | None = None) -> list[JobResult]:
        """Block until every job finishes (or timeout) and return all results.

        On timeout, returns whatever has completed — check ``pending_count``.
        """

    @property
    @abc.abstractmethod
    def total(self) -> int: ...

    @property
    def pending_count(self) -> int:
        return self.total - len(self.poll())

    @property
    def done(self) -> bool:
        return self.pending_count == 0


class _CompletedBuild(AsyncBuild):
    """Degenerate handle for plans with nothing to compile."""

    def __init__(self, results: list[JobResult]):
        self._results = results

    def poll(self) -> list[JobResult]:
        return list(self._results)

    def results(self, timeout: float | None = None) -> list[JobResult]:
        return list(self._results)

    @property
    def total(self) -> int:
        return len(self._results)


class _FutureBuild(AsyncBuild):
    def __init__(self, futures: list[Future], presettled: list[JobResult]):
        self._futures = futures
        self._presettled = presettled

    def poll(self) -> list[JobResult]:
        return [f.result() for f in self._futures if f.done()] + self._presettled

    def results(self, timeout: float | None = None) -> list[JobResult]:
        done, _ = wait(self._futures, timeout=timeout)
        return [f.result() for f in done] + self._presettled

    @property
    def total(self) -> int:
        return len(self._futures) + len(self._presettled)


class _RayBuild(AsyncBuild):
    def __init__(self, refs: list, presettled: list[JobResult]):
        self._refs = refs
        self._presettled = presettled
        self._settled: dict[int, JobResult] = {}

    def _collect(self, timeout: float | None) -> None:
        import ray

        outstanding = [r for i, r in enumerate(self._refs) if i not in self._settled]
        if not outstanding:
            return
        ready, _ = ray.wait(
            outstanding,
            num_returns=len(outstanding),
            timeout=timeout if timeout is not None else None,
        )
        by_ref = {r: i for i, r in enumerate(self._refs)}
        for r in ready:
            self._settled[by_ref[r]] = ray.get(r)

    def poll(self) -> list[JobResult]:
        self._collect(timeout=0)
        return list(self._settled.values()) + self._presettled

    def results(self, timeout: float | None = None) -> list[JobResult]:
        self._collect(timeout=timeout)
        return list(self._settled.values()) + self._presettled

    @property
    def total(self) -> int:
        return len(self._refs) + len(self._presettled)


class LocalExecutor:
    """Thread-pool executor for development and CPU-only CI."""

    def __init__(self, max_workers: int = 4):
        self.max_workers = max_workers

    def run(self, jobs: list[CompilationJob], cache_root: str) -> list[JobResult]:
        return self.run_async(jobs, cache_root).results()

    def run_async(self, jobs: list[CompilationJob], cache_root: str) -> AsyncBuild:
        if not jobs:
            return _CompletedBuild([])
        pool = ThreadPoolExecutor(max_workers=self.max_workers)
        futures = [pool.submit(execute_job, j, cache_root) for j in jobs]
        pool.shutdown(wait=False)  # submitted jobs still run to completion
        return _FutureBuild(futures, [])


class RayExecutor:
    """Fans compilation jobs out across a Ray cluster.

    Hardware placement: a job targeting profile ``t4`` requires one unit of
    the custom resource ``forge_hw_t4`` (see HardwareProfile.resource_label).
    Nodes advertise these labels at startup, e.g.::

        ray start --resources='{"forge_hw_t4": 1}'

    With ``strict_placement=True``, jobs whose label no node advertises fail
    fast instead of pending forever. The default (False) runs them anywhere,
    which is what you want in single-node development.
    """

    def __init__(self, strict_placement: bool = False, num_cpus_per_job: int = 1):
        self.strict_placement = strict_placement
        self.num_cpus_per_job = num_cpus_per_job

    def run(self, jobs: list[CompilationJob], cache_root: str) -> list[JobResult]:
        return self.run_async(jobs, cache_root).results()

    def run_async(self, jobs: list[CompilationJob], cache_root: str) -> AsyncBuild:
        if not jobs:
            return _CompletedBuild([])
        import ray

        if not ray.is_initialized():
            ray.init(ignore_reinit_error=True)

        cluster = ray.cluster_resources()
        remote_fn = ray.remote(execute_job)

        refs, unplaceable = [], []
        for job in jobs:
            label = job.target.profile.resource_label()
            needs_gpu_node = job.target.profile.sm_arch.startswith("sm_")
            if needs_gpu_node and label in cluster:
                opts = {"num_cpus": self.num_cpus_per_job, "resources": {label: 1}}
            elif needs_gpu_node and self.strict_placement:
                unplaceable.append(
                    JobResult(
                        job=job,
                        ok=False,
                        duration_s=0.0,
                        worker="<scheduler>",
                        error=f"no node advertises resource '{label}'",
                    )
                )
                continue
            else:
                opts = {"num_cpus": self.num_cpus_per_job}
            refs.append(remote_fn.options(**opts).remote(job, cache_root))

        return _RayBuild(refs, unplaceable)
