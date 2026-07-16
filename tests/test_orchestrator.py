import numpy as np

from forge import Forge, Precision


def test_end_to_end_local(mlp_model_path, cache_root, sample_input):
    forge = Forge(cache_root=cache_root, executor="local")
    model = forge.register(mlp_model_path)

    report = forge.build(model.model_id, hardware=["cpu-generic"])
    assert not report.failed
    assert len(report.succeeded) == 2  # fp32 + int8 on cpu-generic
    assert report.available_engines == 2

    router = forge.router(model.model_id)
    assert len(router.candidates()) == 2

    result = router.infer(sample_input)
    assert result.outputs["Y"].shape == (4, 8)
    assert result.latency_ms > 0


def test_rebuild_is_all_cache_hits(mlp_model_path, cache_root):
    forge = Forge(cache_root=cache_root, executor="local")
    model = forge.register(mlp_model_path)

    first = forge.build(model.model_id, hardware=["cpu-generic"])
    assert len(first.succeeded) == 2

    second = forge.build(model.model_id, hardware=["cpu-generic"])
    assert not second.plan.jobs
    assert len(second.plan.cache_hits) == 2
    assert second.available_engines == 2


def test_shared_cache_across_forge_instances(mlp_model_path, cache_root):
    """A second orchestrator pointed at the same cache reuses the engines."""
    f1 = Forge(cache_root=cache_root, executor="local")
    m = f1.register(mlp_model_path)
    f1.build(m.model_id, hardware=["cpu-generic"], precisions=[Precision.FP32])

    f2 = Forge(cache_root=cache_root, executor="local")
    m2 = f2.register(mlp_model_path)
    plan = f2.plan(m2.model_id, hardware=["cpu-generic"], precisions=[Precision.FP32])
    assert not plan.jobs
    assert len(plan.cache_hits) == 1


def test_gpu_profile_falls_back_to_portable_backend(mlp_model_path, cache_root, sample_input):
    """Without tensorrt installed, GPU targets compile via the ORT backend so
    the whole pipeline stays exercisable on dev machines."""
    forge = Forge(cache_root=cache_root, executor="local")
    model = forge.register(mlp_model_path)
    report = forge.build(model.model_id, hardware=["t4"], precisions=[Precision.FP16])
    assert not report.failed
    (res,) = report.succeeded
    assert res.job.target.profile.name == "t4"

    router = forge.router(model.model_id)
    out = router.infer(sample_input)
    assert out.hardware == "t4"
    assert out.precision is Precision.FP16
    assert np.isfinite(out.outputs["Y"]).all()
