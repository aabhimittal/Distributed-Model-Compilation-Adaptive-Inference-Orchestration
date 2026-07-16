"""Execution backends for compilation plans.

``RayExecutor`` is the point of the project: every CompilationJob becomes a
Ray task, pinned via custom resource labels to nodes that carry the target
hardware (a TensorRT engine is only valid on the SM architecture it was built
on). ``LocalExecutor`` runs the same jobs in a thread pool for laptops and CI.

Both write through the shared content-addressed EngineCache, so results are
visible to every router the moment a job finishes.
"""

from __future__ import annotations

import socket
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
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
    mount point.
    """
    started = time.time()
    worker = socket.gethostname()
    cache = EngineCache(cache_root)
    try:
        # Double-check the cache: another worker may have published this
        # token between planning and execution.
        if not cache.contains(job.token):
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
        return JobResult(
            job=job,
            ok=False,
            duration_s=time.time() - started,
            worker=worker,
            error=f"{exc}\n{traceback.format_exc(limit=3)}",
        )


class LocalExecutor:
    """Thread-pool executor for development and CPU-only CI."""

    def __init__(self, max_workers: int = 4):
        self.max_workers = max_workers

    def run(self, jobs: list[CompilationJob], cache_root: str) -> list[JobResult]:
        if not jobs:
            return []
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            return list(pool.map(lambda j: execute_job(j, cache_root), jobs))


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
        if not jobs:
            return []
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

        return list(ray.get(refs)) + unplaceable
