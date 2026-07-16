from forge.cache import EngineCache
from forge.config import Precision, TargetCatalog
from forge.planner import plan
from forge.registry import ModelRegistry


def _record(mlp_model_path):
    return ModelRegistry().register(mlp_model_path)


def test_catalog_expansion_respects_support():
    catalog = TargetCatalog()
    targets = catalog.expand(["cpu-generic"], None)
    # cpu-generic supports fp32 + int8 only
    assert {t.precision for t in targets} == {Precision.FP32, Precision.INT8}

    all_targets = catalog.expand(["t4", "a100"], [Precision.FP16])
    assert len(all_targets) == 2


def test_plan_dedups_against_cache(mlp_model_path, cache_root):
    model = _record(mlp_model_path)
    cache = EngineCache(cache_root)
    catalog = TargetCatalog()
    targets = catalog.expand(["cpu-generic"], None)

    p1 = plan(model, targets, cache, backend_version="v1")
    assert len(p1.jobs) == 2
    assert not p1.cache_hits

    # Simulate one job publishing its engine.
    done = p1.jobs[0]
    cache.put(done.token, b"engine", {})

    p2 = plan(model, targets, cache, backend_version="v1")
    assert len(p2.jobs) == 1
    assert len(p2.cache_hits) == 1
    assert p2.cache_hits[0].token == done.token


def test_backend_version_invalidates(mlp_model_path, cache_root):
    model = _record(mlp_model_path)
    cache = EngineCache(cache_root)
    targets = TargetCatalog().expand(["cpu-generic"], [Precision.FP32])

    token_v1 = plan(model, targets, cache, "v1").jobs[0].token
    token_v2 = plan(model, targets, cache, "v2").jobs[0].token
    assert token_v1 != token_v2


def test_duplicate_targets_collapse(mlp_model_path, cache_root):
    model = _record(mlp_model_path)
    cache = EngineCache(cache_root)
    targets = TargetCatalog().expand(["cpu-generic"], [Precision.FP32])

    p = plan(model, targets * 3, cache, "v1")
    assert len(p.jobs) == 1
    assert len(p.skipped) == 2


def test_priority_order_fp16_first(mlp_model_path, cache_root):
    model = _record(mlp_model_path)
    cache = EngineCache(cache_root)
    targets = TargetCatalog().expand(["t4"], None)

    p = plan(model, targets, cache, "v1")
    precisions = [j.target.precision for j in p.jobs]
    assert precisions == [Precision.FP16, Precision.FP32, Precision.INT8]
