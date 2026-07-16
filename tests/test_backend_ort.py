import numpy as np
import pytest

from forge.backends.ort_backend import OnnxRuntimeBackend
from forge.config import CompilationTarget, Precision, TargetCatalog


@pytest.fixture()
def backend():
    return OnnxRuntimeBackend()


def _target(precision: Precision) -> CompilationTarget:
    return CompilationTarget(profile=TargetCatalog().get("cpu-generic"), precision=precision)


def _reference(onnx_bytes: bytes, feeds):
    import onnxruntime as ort

    session = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    return session.run(None, feeds)[0]


@pytest.mark.parametrize(
    "precision,atol",
    [(Precision.FP32, 1e-6), (Precision.FP16, 0.05), (Precision.INT8, 1.5)],
)
def test_compile_and_infer(mlp_model_path, sample_input, backend, precision, atol):
    onnx_bytes = mlp_model_path.read_bytes()
    artifact = backend.compile(onnx_bytes, _target(precision))

    assert artifact.metadata["precision"] == precision.value
    assert artifact.metadata["backend"] == "onnxruntime"
    assert len(artifact.engine_bytes) > 0

    engine = backend.load(artifact.engine_bytes, artifact.metadata)
    outputs = engine.infer(sample_input)
    assert set(outputs) == {"Y"}
    assert outputs["Y"].shape == (4, 8)

    reference = _reference(onnx_bytes, sample_input)
    np.testing.assert_allclose(outputs["Y"], reference, atol=atol, rtol=0.1)


def test_fp16_halves_weight_payload(mlp_model_path, backend):
    onnx_bytes = mlp_model_path.read_bytes()
    fp32 = backend.compile(onnx_bytes, _target(Precision.FP32))
    fp16 = backend.compile(onnx_bytes, _target(Precision.FP16))
    # Weights dominate this model, so the fp16 engine must be markedly smaller.
    assert len(fp16.engine_bytes) < len(fp32.engine_bytes) * 0.75


def test_engines_differ_by_precision(mlp_model_path, backend):
    onnx_bytes = mlp_model_path.read_bytes()
    engines = {
        p: backend.compile(onnx_bytes, _target(p)).engine_bytes
        for p in (Precision.FP32, Precision.FP16, Precision.INT8)
    }
    assert len({len(e) for e in engines.values()}) == 3  # all distinct artifacts
