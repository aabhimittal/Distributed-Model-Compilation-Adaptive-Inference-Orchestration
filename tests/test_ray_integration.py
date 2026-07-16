"""Ray integration: the distributed path, on a local single-node cluster."""

import numpy as np
import pytest

ray = pytest.importorskip("ray")

from forge import Forge, Precision  # noqa: E402
from forge.router import as_ray_actor  # noqa: E402


@pytest.fixture(scope="module")
def ray_cluster():
    ray.init(
        num_cpus=2,
        include_dashboard=False,
        ignore_reinit_error=True,
        resources={"forge_hw_t4": 2},  # this "cluster" advertises T4 nodes
    )
    yield
    ray.shutdown()


def test_distributed_build_fans_out(ray_cluster, mlp_model_path, cache_root):
    forge = Forge(cache_root=cache_root, executor="ray")
    model = forge.register(mlp_model_path)

    report = forge.build(model.model_id, hardware=["cpu-generic", "t4"])
    # cpu-generic: fp32+int8; t4: fp32+fp16+int8
    assert not report.failed, report.summary()
    assert len(report.succeeded) == 5
    assert forge.cache.stats()["entries"] == 5


def test_strict_placement_fails_fast_for_missing_hardware(
    ray_cluster, mlp_model_path, cache_root
):
    forge = Forge(cache_root=cache_root, executor="ray", strict_placement=True)
    model = forge.register(mlp_model_path)

    report = forge.build(model.model_id, hardware=["h100"], precisions=[Precision.FP16])
    (res,) = report.results
    assert not res.ok
    assert "forge_hw_h100" in res.error


def test_router_as_ray_actor(ray_cluster, mlp_model_path, cache_root, sample_input):
    forge = Forge(cache_root=cache_root, executor="ray")
    model = forge.register(mlp_model_path)
    report = forge.build(model.model_id, hardware=["cpu-generic"])
    assert not report.failed, report.summary()

    RouterActor = as_ray_actor(num_cpus=1)
    router = RouterActor.remote(model.sha256, str(cache_root))

    result = ray.get(router.infer.remote(sample_input, latency_budget_ms=50.0))
    assert result["outputs"]["Y"].shape == (4, 8)
    assert result["precision"] in ("fp32", "int8")
    assert np.isfinite(result["outputs"]["Y"]).all()

    telemetry = ray.get(router.telemetry.remote())
    assert any(s["observations"] > 0 for s in telemetry.values())
