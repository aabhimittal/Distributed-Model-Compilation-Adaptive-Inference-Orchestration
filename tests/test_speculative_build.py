"""Tiered/speculative builds: serve now, compile the rest behind traffic."""

import time

import numpy as np

from forge import Forge, Precision


def test_async_build_completes_and_serves(mlp_model_path, cache_root, sample_input):
    forge = Forge(cache_root=cache_root, executor="local")
    model = forge.register(mlp_model_path)

    spec = forge.build_async(model.model_id, hardware=["cpu-generic", "t4"])
    assert spec.handle.total == 5

    report = spec.wait()
    assert not report.failed
    assert spec.handle.done
    assert forge.cache.stats()["entries"] == 5

    router = forge.router(model.model_id)
    assert router.infer(sample_input).outputs["Y"].shape == (4, 8)


def test_tiered_serving_hot_swaps_engines(mlp_model_path, cache_root, sample_input):
    """The tier-0 engine serves immediately; the router discovers background
    engines via refresh() without dropping a request."""
    forge = Forge(cache_root=cache_root, executor="local")
    model = forge.register(mlp_model_path)

    # Tier 0: one fast-to-build engine, synchronously. Service can start.
    tier0 = forge.build(model.model_id, hardware=["cpu-generic"],
                        precisions=[Precision.FP32])
    assert len(tier0.succeeded) == 1
    router = forge.router(model.model_id)
    assert len(router.candidates()) == 1
    assert router.infer(sample_input).precision is Precision.FP32

    # Tier 1: the full matrix compiles behind live traffic.
    spec = forge.build_async(model.model_id, hardware=["cpu-generic", "t4"])
    assert spec.ready_now == 1  # tier-0 engine already cached

    deadline = time.time() + 30
    while not spec.handle.done and time.time() < deadline:
        router.infer(sample_input)  # serving continues during compilation
        time.sleep(0.01)
    assert spec.handle.done

    assert router.refresh() == 5
    report = spec.wait()
    assert not report.failed
    assert report.available_engines == 5


def test_async_progress_reporting(mlp_model_path, cache_root):
    forge = Forge(cache_root=cache_root, executor="local")
    model = forge.register(mlp_model_path)
    spec = forge.build_async(model.model_id, hardware=["t4"])
    progress = spec.progress()
    assert "compiled" in progress
    spec.wait()
    assert spec.progress().startswith("3/3")


def test_async_with_nothing_to_do(mlp_model_path, cache_root):
    forge = Forge(cache_root=cache_root, executor="local")
    model = forge.register(mlp_model_path)
    forge.build(model.model_id, hardware=["cpu-generic"])

    spec = forge.build_async(model.model_id, hardware=["cpu-generic"])
    assert spec.handle.total == 0
    assert spec.handle.done
    assert spec.ready_now == 2
    assert not spec.wait().results
