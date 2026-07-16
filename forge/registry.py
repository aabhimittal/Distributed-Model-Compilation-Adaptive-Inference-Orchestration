"""Model registry: content-addressed ONNX model store.

Models are identified by the SHA-256 of their serialized graph, so the same
model registered twice (or from two different paths) resolves to one record —
and downstream engine cache keys inherit that stability.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import onnx


@dataclass(frozen=True)
class TensorSpec:
    name: str
    dtype: str
    # Symbolic dims stay as strings ("batch"), concrete dims as ints.
    shape: tuple[object, ...]


@dataclass(frozen=True)
class ModelRecord:
    model_id: str
    sha256: str
    path: Path
    opset: int
    inputs: tuple[TensorSpec, ...] = field(default_factory=tuple)
    outputs: tuple[TensorSpec, ...] = field(default_factory=tuple)

    @property
    def short_sha(self) -> str:
        return self.sha256[:12]


def _tensor_specs(values) -> tuple[TensorSpec, ...]:
    specs = []
    for v in values:
        ttype = v.type.tensor_type
        dtype = onnx.TensorProto.DataType.Name(ttype.elem_type).lower()
        shape = tuple(
            d.dim_param if d.dim_param else d.dim_value for d in ttype.shape.dim
        )
        specs.append(TensorSpec(name=v.name, dtype=dtype, shape=shape))
    return tuple(specs)


class ModelRegistry:
    """Registers ONNX models and exposes them by id or content hash."""

    def __init__(self) -> None:
        self._by_id: dict[str, ModelRecord] = {}
        self._by_sha: dict[str, ModelRecord] = {}

    def register(self, path: str | Path, model_id: str | None = None) -> ModelRecord:
        path = Path(path)
        model = onnx.load(str(path))
        onnx.checker.check_model(model)
        raw = model.SerializeToString()
        sha = hashlib.sha256(raw).hexdigest()

        if sha in self._by_sha:
            return self._by_sha[sha]

        graph = model.graph
        initializers = {init.name for init in graph.initializer}
        record = ModelRecord(
            model_id=model_id or path.stem,
            sha256=sha,
            path=path,
            opset=max((op.version for op in model.opset_import), default=0),
            inputs=_tensor_specs(i for i in graph.input if i.name not in initializers),
            outputs=_tensor_specs(graph.output),
        )
        if record.model_id in self._by_id:
            existing = self._by_id[record.model_id]
            if existing.sha256 != sha:
                raise ValueError(
                    f"model id '{record.model_id}' already registered with different "
                    f"content ({existing.short_sha} != {record.short_sha}); "
                    "pass an explicit model_id"
                )
        self._by_id[record.model_id] = record
        self._by_sha[sha] = record
        return record

    def get(self, model_id: str) -> ModelRecord:
        try:
            return self._by_id[model_id]
        except KeyError:
            raise KeyError(f"model '{model_id}' is not registered") from None

    def list(self) -> list[ModelRecord]:
        return list(self._by_id.values())
