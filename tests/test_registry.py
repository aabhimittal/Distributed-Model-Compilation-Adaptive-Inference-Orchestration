import shutil

import pytest

from forge.registry import ModelRegistry


def test_register_extracts_metadata(mlp_model_path):
    reg = ModelRegistry()
    record = reg.register(mlp_model_path)
    assert record.model_id == "mlp"
    assert record.opset == 17
    assert len(record.sha256) == 64

    (inp,) = record.inputs
    assert inp.name == "X"
    assert inp.shape == ("batch", 16)
    (out,) = record.outputs
    assert out.name == "Y"
    assert out.shape == ("batch", 8)


def test_same_content_dedupes(mlp_model_path, tmp_path):
    copy = tmp_path / "copy.onnx"
    shutil.copy(mlp_model_path, copy)

    reg = ModelRegistry()
    a = reg.register(mlp_model_path)
    b = reg.register(copy, model_id="other-name")
    assert a is b  # same sha -> same record
    assert len(reg.list()) == 1


def test_id_conflict_with_different_content_raises(mlp_model_path, tmp_path):
    import onnx

    model = onnx.load(str(mlp_model_path))
    model.graph.name = "mutated"
    other = tmp_path / "mlp.onnx"  # same stem -> same default model_id
    onnx.save(model, str(other))

    reg = ModelRegistry()
    reg.register(mlp_model_path)
    with pytest.raises(ValueError, match="already registered"):
        reg.register(other)


def test_get_unknown_model(mlp_model_path):
    reg = ModelRegistry()
    with pytest.raises(KeyError, match="not registered"):
        reg.get("nope")
