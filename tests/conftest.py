import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper


def _make_mlp(hidden: int = 32) -> onnx.ModelProto:
    """Tiny 2-layer MLP: X @ W1 + B1 -> Relu -> @ W2 + B2. Dynamic batch dim."""
    rng = np.random.default_rng(seed=7)
    w1 = numpy_helper.from_array(rng.standard_normal((16, hidden)).astype(np.float32), "W1")
    b1 = numpy_helper.from_array(rng.standard_normal(hidden).astype(np.float32), "B1")
    w2 = numpy_helper.from_array(rng.standard_normal((hidden, 8)).astype(np.float32), "W2")
    b2 = numpy_helper.from_array(rng.standard_normal(8).astype(np.float32), "B2")

    nodes = [
        helper.make_node("MatMul", ["X", "W1"], ["h0"]),
        helper.make_node("Add", ["h0", "B1"], ["h1"]),
        helper.make_node("Relu", ["h1"], ["h2"]),
        helper.make_node("MatMul", ["h2", "W2"], ["h3"]),
        helper.make_node("Add", ["h3", "B2"], ["Y"]),
    ]
    graph = helper.make_graph(
        nodes,
        "forge_test_mlp",
        inputs=[helper.make_tensor_value_info("X", TensorProto.FLOAT, ["batch", 16])],
        outputs=[helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["batch", 8])],
        initializer=[w1, b1, w2, b2],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8
    )
    onnx.checker.check_model(model)
    return model


@pytest.fixture(scope="session")
def mlp_model_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("models") / "mlp.onnx"
    onnx.save(_make_mlp(), str(path))
    return path


@pytest.fixture()
def cache_root(tmp_path):
    return tmp_path / "engine-cache"


@pytest.fixture(scope="session")
def sample_input():
    rng = np.random.default_rng(seed=11)
    return {"X": rng.standard_normal((4, 16)).astype(np.float32)}
