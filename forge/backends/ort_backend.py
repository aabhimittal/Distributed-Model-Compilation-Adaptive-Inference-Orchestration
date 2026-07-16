"""ONNX Runtime backend.

Portable compilation path used for CPU targets and for developing/testing the
orchestration layer without NVIDIA hardware. It is not a mock: each precision
performs a real graph transform —

* FP32: ORT offline graph optimization (constant folding, fusions), the
  optimized graph is the engine.
* FP16: initializer weights cast to float16 with cast nodes stitched around
  them, then optimized.
* INT8: ORT dynamic quantization (MatMul/Gemm weights quantized to int8).

The serialized "engine" is the transformed ONNX graph, executed via an ORT
InferenceSession at load time.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

import onnxruntime as ort

from ..config import CompilationTarget, Precision
from .base import CompilationError, CompiledArtifact, CompilerBackend, EngineHandle


class _OrtEngine(EngineHandle):
    def __init__(self, session: ort.InferenceSession):
        self._session = session
        self._input_types = {
            i.name: i.type for i in session.get_inputs()
        }  # e.g. "tensor(float16)"

    def infer(self, feeds: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        cast_feeds = {}
        for name, arr in feeds.items():
            if self._input_types.get(name) == "tensor(float16)":
                arr = arr.astype(np.float16)
            cast_feeds[name] = arr
        outputs = self._session.get_outputs()
        results = self._session.run(None, cast_feeds)
        return {o.name: r for o, r in zip(outputs, results)}


def _cast_weights_fp16(model: onnx.ModelProto) -> onnx.ModelProto:
    """Cast float32 initializers to fp16, inserting Cast nodes back to fp32 at
    each use site so the graph interface stays float32.

    This halves weight memory (the property fp16 engines are chosen for) while
    remaining numerically well-behaved for a portable backend.
    """
    graph = model.graph
    casted: dict[str, str] = {}
    new_inits = []
    for init in graph.initializer:
        if init.data_type == onnx.TensorProto.FLOAT:
            arr = numpy_helper.to_array(init).astype(np.float16)
            fp16_name = init.name + "_fp16"
            new_inits.append(numpy_helper.from_array(arr, fp16_name))
            casted[init.name] = fp16_name
        else:
            new_inits.append(init)
    if not casted:
        return model

    del graph.initializer[:]
    graph.initializer.extend(new_inits)

    cast_nodes = []
    for old, fp16_name in casted.items():
        cast_nodes.append(
            helper.make_node("Cast", [fp16_name], [old], to=onnx.TensorProto.FLOAT,
                             name=f"forge_cast_{old}")
        )
    # Cast nodes must precede uses; prepending preserves topological order.
    all_nodes = cast_nodes + list(graph.node)
    del graph.node[:]
    graph.node.extend(all_nodes)
    return model


class OnnxRuntimeBackend(CompilerBackend):
    name = "onnxruntime"

    def version(self) -> str:
        return f"ort-{ort.__version__}"

    def compile(self, onnx_bytes: bytes, target: CompilationTarget) -> CompiledArtifact:
        model = onnx.load_from_string(onnx_bytes)

        with tempfile.TemporaryDirectory(prefix="forge-ort-") as td:
            src = Path(td) / "model.onnx"
            out = Path(td) / "engine.onnx"

            if target.precision is Precision.FP16:
                # The fp16-cast graph *is* the engine. Running the offline
                # optimizer here would constant-fold the Cast nodes back into
                # fp32 initializers and undo the compression; graph fusions
                # still happen at session load.
                model = _cast_weights_fp16(model)
                out.write_bytes(model.SerializeToString())
            elif target.precision is Precision.INT8:
                src.write_bytes(model.SerializeToString())
                self._quantize_int8(src, out)
            elif target.precision is Precision.FP32:
                src.write_bytes(model.SerializeToString())
                self._optimize(src, out)
            else:  # pragma: no cover - enum is exhaustive
                raise CompilationError(f"unsupported precision {target.precision}")

            engine_bytes = out.read_bytes()

        return CompiledArtifact(
            engine_bytes=engine_bytes,
            metadata={
                "backend": self.name,
                "backend_version": self.version(),
                "target": target.describe(),
                "precision": target.precision.value,
                "hardware": target.profile.name,
            },
        )

    def _optimize(self, src: Path, out: Path) -> None:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        opts.optimized_model_filepath = str(out)
        ort.InferenceSession(str(src), opts, providers=["CPUExecutionProvider"])
        if not out.exists():  # nothing to optimize — engine is the input graph
            out.write_bytes(src.read_bytes())

    def _quantize_int8(self, src: Path, out: Path) -> None:
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            quantize_dynamic(str(src), str(out), weight_type=QuantType.QInt8)
        except Exception as exc:
            raise CompilationError(f"int8 quantization failed: {exc}") from exc

    def load(self, engine_bytes: bytes, metadata: dict) -> EngineHandle:
        session = ort.InferenceSession(
            engine_bytes, providers=["CPUExecutionProvider"]
        )
        return _OrtEngine(session)
