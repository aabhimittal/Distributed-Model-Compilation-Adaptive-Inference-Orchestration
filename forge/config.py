"""Core value types: precisions, hardware profiles, and compilation targets.

A *compilation target* is the cartesian atom of FORGE's build matrix: one
(hardware profile, precision) pair. The planner expands a model against a set
of targets, and every target compiles independently — which is exactly what
makes the build embarrassingly parallel across a Ray cluster.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import Enum


class Precision(str, Enum):
    """Numeric precision an engine is built for.

    Ordered from most to least accurate; ACCURACY_RANK captures that ordering
    for routing policies that trade accuracy for latency.
    """

    FP32 = "fp32"
    FP16 = "fp16"
    INT8 = "int8"

    @property
    def accuracy_rank(self) -> int:
        """Lower is more accurate."""
        return {Precision.FP32: 0, Precision.FP16: 1, Precision.INT8: 2}[self]

    @property
    def speed_rank(self) -> int:
        """Lower is typically faster on tensor-core hardware."""
        return {Precision.INT8: 0, Precision.FP16: 1, Precision.FP32: 2}[self]


@dataclass(frozen=True)
class HardwareProfile:
    """A device SKU an engine can be built for.

    ``ray_resource`` is the custom Ray resource label used to pin compilation
    jobs to nodes that actually have this hardware (TensorRT engines are only
    valid on the compute capability they were built on). ``sm_arch`` is the
    CUDA SM architecture string; "cpu" profiles compile with the ONNX Runtime
    backend instead of TensorRT.
    """

    name: str
    sm_arch: str
    memory_gb: int
    supports: tuple[Precision, ...] = (Precision.FP32, Precision.FP16, Precision.INT8)
    ray_resource: str | None = None

    def resource_label(self) -> str:
        return self.ray_resource or f"forge_hw_{self.name}"

    def fingerprint(self) -> str:
        return f"{self.name}:{self.sm_arch}"


# Built-in profiles. Users register their own via TargetCatalog.
CPU_GENERIC = HardwareProfile(
    name="cpu-generic", sm_arch="cpu", memory_gb=16,
    supports=(Precision.FP32, Precision.INT8),
)
T4 = HardwareProfile(name="t4", sm_arch="sm_75", memory_gb=16)
A100 = HardwareProfile(name="a100", sm_arch="sm_80", memory_gb=40)
H100 = HardwareProfile(name="h100", sm_arch="sm_90", memory_gb=80)

BUILTIN_PROFILES: dict[str, HardwareProfile] = {
    p.name: p for p in (CPU_GENERIC, T4, A100, H100)
}


@dataclass(frozen=True)
class CompilationTarget:
    """One cell of the build matrix: compile *this model* for *this hardware*
    at *this precision*."""

    profile: HardwareProfile
    precision: Precision
    # Free-form builder knobs (workspace size, optimization profiles, ...).
    # Anything here participates in the cache key, so changing a knob
    # invalidates only the engines it affects.
    options: tuple[tuple[str, str], ...] = field(default_factory=tuple)

    def fingerprint(self) -> str:
        opts = ",".join(f"{k}={v}" for k, v in sorted(self.options))
        return f"{self.profile.fingerprint()}|{self.precision.value}|{opts}"

    def cache_token(self, model_sha: str, backend_version: str) -> str:
        """Content-addressed identity of the engine this target produces."""
        raw = f"{model_sha}|{self.fingerprint()}|{backend_version}"
        return hashlib.sha256(raw.encode()).hexdigest()[:24]

    def describe(self) -> str:
        return f"{self.profile.name}/{self.precision.value}"


class TargetCatalog:
    """Registry of hardware profiles and helper to expand build matrices."""

    def __init__(self, profiles: dict[str, HardwareProfile] | None = None):
        self._profiles = dict(profiles or BUILTIN_PROFILES)

    def register(self, profile: HardwareProfile) -> None:
        self._profiles[profile.name] = profile

    def get(self, name: str) -> HardwareProfile:
        try:
            return self._profiles[name]
        except KeyError:
            known = ", ".join(sorted(self._profiles))
            raise KeyError(f"unknown hardware profile '{name}' (known: {known})") from None

    def profiles(self) -> list[HardwareProfile]:
        return list(self._profiles.values())

    def expand(
        self,
        hardware: list[str] | None = None,
        precisions: list[Precision] | None = None,
    ) -> list[CompilationTarget]:
        """Cartesian expansion of hardware x precision, filtered by support."""
        profs = [self.get(h) for h in hardware] if hardware else self.profiles()
        precs = precisions or list(Precision)
        return [
            CompilationTarget(profile=p, precision=q)
            for p in profs
            for q in precs
            if q in p.supports
        ]
