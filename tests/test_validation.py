import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from forge import Forge, Precision
from forge.validation import Tolerance, make_golden_feeds


def _overflow_model(path):
    """Weights beyond fp16 range (max ~65504): casting them to fp16 produces
    inf, and the engine emits non-finite outputs — the classic silent fp16
    breakage this gate exists to catch."""
    w = numpy_helper.from_array(
        np.full((16, 8), 1e5, dtype=np.float32), "W"
    )
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["X", "W"], ["Y"])],
        "overflow",
        inputs=[helper.make_tensor_value_info("X", TensorProto.FLOAT, ["batch", 16])],
        outputs=[helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["batch", 8])],
        initializer=[w],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)],
                              ir_version=8)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def test_healthy_engines_pass(mlp_model_path, cache_root):
    forge = Forge(cache_root=cache_root, executor="local")
    model = forge.register(mlp_model_path)
    forge.build(model.model_id, hardware=["t4"])

    reports = forge.validate(model.model_id)
    assert len(reports) == 3
    assert all(r.passed for r in reports), [r.reason for r in reports]
    assert all(r.finite for r in reports)

    # Verdicts are persisted in the shared cache.
    for r in reports:
        verdict = forge.cache.read_validation(r.token)
        assert verdict["passed"] is True


def test_fp16_overflow_is_quarantined(tmp_path, cache_root):
    model_path = _overflow_model(tmp_path / "overflow.onnx")
    forge = Forge(cache_root=cache_root, executor="local")
    model = forge.register(model_path)
    forge.build(model.model_id, hardware=["t4"])  # fp32 + fp16 + int8

    reports = {r.precision: r for r in forge.validate(model.model_id)}

    assert reports[Precision.FP32].passed
    fp16 = reports[Precision.FP16]
    assert not fp16.passed
    assert not fp16.finite
    assert "non-finite" in fp16.reason


def test_router_drops_quarantined_engine(tmp_path, cache_root):
    """The full incident path: fp16 engine compiles fine, validation
    quarantines it, and traffic falls back to fp32 — no recompile."""
    model_path = _overflow_model(tmp_path / "overflow.onnx")
    forge = Forge(cache_root=cache_root, executor="local")
    model = forge.register(model_path)
    forge.build(model.model_id, hardware=["t4"], precisions=[Precision.FP32, Precision.FP16])

    router = forge.router(model.model_id)
    assert len(router.candidates()) == 2  # both routable before the gate runs

    forge.validate(model.model_id)
    router.refresh()
    candidates = router.candidates()
    assert len(candidates) == 1
    assert candidates[0].precision is Precision.FP32

    feeds = {"X": np.random.rand(4, 16).astype(np.float32)}
    result = router.infer(feeds, latency_budget_ms=1.0)  # tight budget anyway
    assert result.precision is Precision.FP32
    assert np.isfinite(result.outputs["Y"]).all()


def test_require_validation_serves_only_validated(mlp_model_path, cache_root):
    forge = Forge(cache_root=cache_root, executor="local")
    model = forge.register(mlp_model_path)
    forge.build(model.model_id, hardware=["cpu-generic"])

    strict = forge.router(model.model_id, require_validation=True)
    assert len(strict.candidates()) == 0  # nothing validated yet

    forge.validate(model.model_id)
    assert strict.refresh() == 2
    assert len(strict.candidates()) == 2


def test_custom_tolerances(mlp_model_path, cache_root):
    forge = Forge(cache_root=cache_root, executor="local")
    model = forge.register(mlp_model_path)
    forge.build(model.model_id, hardware=["cpu-generic"], precisions=[Precision.INT8])

    # An impossible tolerance quarantines even a healthy int8 engine.
    reports = forge.validate(
        model.model_id,
        tolerances={Precision.INT8: Tolerance(max_rel_err=1e-12, min_cosine=1.0)},
    )
    (r,) = reports
    assert not r.passed
    assert r.finite
    assert "rel_err" in r.reason


def test_golden_feeds_resolve_symbolic_dims(mlp_model_path):
    from forge import ModelRegistry

    model = ModelRegistry().register(mlp_model_path)
    feeds = make_golden_feeds(model, batch=7)
    assert feeds["X"].shape == (7, 16)
    assert feeds["X"].dtype == np.float32
    # Deterministic: same seed, same battery.
    again = make_golden_feeds(model, batch=7)
    np.testing.assert_array_equal(feeds["X"], again["X"])
