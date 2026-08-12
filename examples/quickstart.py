"""FORGE quickstart: build a model for a whole hardware/precision matrix in
parallel, then route inference requests against live latency budgets.

Run with: python examples/quickstart.py
Works on a laptop (no GPU needed): GPU targets compile through the portable
ONNX Runtime backend, and Ray runs as a local single-node cluster.
"""

import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from forge import Forge, Precision


def make_demo_model(path: Path) -> None:
    """A small MLP standing in for your real ONNX export."""
    rng = np.random.default_rng(seed=0)
    weights = [
        numpy_helper.from_array(rng.standard_normal((64, 128)).astype(np.float32), "W1"),
        numpy_helper.from_array(rng.standard_normal((128,)).astype(np.float32), "B1"),
        numpy_helper.from_array(rng.standard_normal((128, 10)).astype(np.float32), "W2"),
    ]
    nodes = [
        helper.make_node("MatMul", ["X", "W1"], ["h0"]),
        helper.make_node("Add", ["h0", "B1"], ["h1"]),
        helper.make_node("Relu", ["h1"], ["h2"]),
        helper.make_node("MatMul", ["h2", "W2"], ["Y"]),
    ]
    graph = helper.make_graph(
        nodes, "demo",
        inputs=[helper.make_tensor_value_info("X", TensorProto.FLOAT, ["batch", 64])],
        outputs=[helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["batch", 10])],
        initializer=weights,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)],
                              ir_version=8)
    onnx.save(model, str(path))


def main() -> None:
    workdir = Path(tempfile.mkdtemp(prefix="forge-demo-"))
    model_path = workdir / "demo.onnx"
    make_demo_model(model_path)

    # 1. One orchestrator, one shared engine cache.
    forge = Forge(cache_root=workdir / "engine-cache", executor="auto")
    model = forge.register(model_path)
    print(f"registered {model.model_id} ({model.short_sha})")

    # 2. Fan the build matrix out across the cluster. Every (hardware,
    #    precision) cell compiles in parallel and lands in the cache.
    report = forge.build(model.model_id, hardware=["cpu-generic", "t4"])
    print(report.summary())

    # 3. Rebuilding is free: everything is a content-addressed cache hit.
    again = forge.build(model.model_id, hardware=["cpu-generic", "t4"])
    print(f"\nrebuild: {again.plan.summary()}")

    # 4. Route requests. The precision/latency tradeoff is now a *runtime*
    #    knob per request — no recompiles, no redeploys.
    router = forge.router(model.model_id)
    feeds = {"X": np.random.rand(8, 64).astype(np.float32)}

    relaxed = router.infer(feeds, latency_budget_ms=100.0)
    print(f"\nbudget=100ms -> {relaxed.hardware}/{relaxed.precision.value} "
          f"({relaxed.latency_ms:.2f}ms)")

    strict = router.infer(feeds, latency_budget_ms=0.5)
    print(f"budget=0.5ms -> {strict.hardware}/{strict.precision.value} "
          f"({strict.latency_ms:.2f}ms)")

    accurate = router.infer(feeds, min_precision=Precision.FP32)
    print(f"min_precision=fp32 -> {accurate.hardware}/{accurate.precision.value} "
          f"({accurate.latency_ms:.2f}ms)")

    # 5. Accuracy-gate every engine against the fp32 reference. Engines with
    #    catastrophic precision loss (fp16 overflow, int8 collapse) get
    #    quarantined and drop out of routing on the next refresh().
    print("\nvalidating engines against fp32 reference:")
    for r in forge.validate(model.model_id):
        status = "pass" if r.passed else "QUARANTINED"
        print(f"  {status:11s} {r.hardware}/{r.precision.value} "
              f"rel_err={r.rel_err:.2e} cosine={r.cosine:.5f}")
    router.refresh()

    # 6. Speculative build: a new hardware profile starts compiling in the
    #    background while the routers above keep serving.
    spec = forge.build_async(model.model_id, hardware=["a100"])
    print(f"\nbackground build started: {spec.progress()}")
    spec.wait()
    print(f"background build finished: {spec.progress()}")
    print(f"router now sees {router.refresh()} engines after refresh")


if __name__ == "__main__":
    main()
