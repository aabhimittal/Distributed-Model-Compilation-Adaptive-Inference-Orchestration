"""Compiler backend abstraction.

A backend turns (onnx bytes, CompilationTarget) into an opaque serialized
engine plus metadata, and can later load that engine for execution. Two
implementations ship with FORGE:

* ``TensorRTBackend`` — real TRT builder; requires a GPU matching the target.
* ``OnnxRuntimeBackend`` — portable backend used for CPU targets, local
  development, and CI. It performs *real* precision transforms (fp16 weight
  cast, int8 dynamic quantization) and serializes an optimized graph, so the
  whole distributed pipeline is exercisable without any NVIDIA hardware.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field

import numpy as np

from ..config import CompilationTarget


class CompilationError(RuntimeError):
    pass


@dataclass(frozen=True)
class CompiledArtifact:
    """Serialized engine + provenance, ready for the cache."""

    engine_bytes: bytes
    metadata: dict = field(default_factory=dict)


class EngineHandle(abc.ABC):
    """A loaded, executable engine."""

    @abc.abstractmethod
    def infer(self, feeds: dict[str, np.ndarray]) -> dict[str, np.ndarray]: ...


class CompilerBackend(abc.ABC):
    name: str = "abstract"

    @abc.abstractmethod
    def version(self) -> str:
        """Backend/toolchain version — participates in engine cache keys."""

    @abc.abstractmethod
    def compile(self, onnx_bytes: bytes, target: CompilationTarget) -> CompiledArtifact: ...

    @abc.abstractmethod
    def load(self, engine_bytes: bytes, metadata: dict) -> EngineHandle: ...


def resolve_backend(target: CompilationTarget) -> "CompilerBackend":
    """Pick the backend for a target: TensorRT for GPU SM archs when
    available, ONNX Runtime otherwise."""
    if target.profile.sm_arch.startswith("sm_"):
        try:
            from .trt_backend import TensorRTBackend

            return TensorRTBackend()
        except ImportError:
            pass  # no tensorrt on this node — fall through to portable backend
    from .ort_backend import OnnxRuntimeBackend

    return OnnxRuntimeBackend()
