"""FORGE — Distributed Model Compilation & Adaptive Inference Orchestration.

Treats TensorRT/ONNX engine compilation as a distributed build graph on Ray:
fan the (model x hardware x precision) matrix out across the cluster, cache
every engine content-addressed, and route each inference request to the best
variant for its latency budget at query time.
"""

from .cache import EngineCache
from .config import (
    BUILTIN_PROFILES,
    CompilationTarget,
    HardwareProfile,
    Precision,
    TargetCatalog,
)
from .orchestrator import BuildReport, Forge, SpeculativeBuild
from .planner import CompilationJob, CompilationPlan, plan
from .policies import (
    POLICIES,
    AccuracyFirstPolicy,
    ExploringPolicy,
    FastestPolicy,
    LatencyBudgetPolicy,
    RequestContext,
)
from .registry import ModelRecord, ModelRegistry
from .router import AdaptiveRouter, RoutedResult
from .validation import AccuracyValidator, Tolerance, ValidationReport

__version__ = "0.2.0"

__all__ = [
    "AccuracyFirstPolicy",
    "AccuracyValidator",
    "AdaptiveRouter",
    "BUILTIN_PROFILES",
    "BuildReport",
    "CompilationJob",
    "CompilationPlan",
    "CompilationTarget",
    "EngineCache",
    "ExploringPolicy",
    "FastestPolicy",
    "Forge",
    "HardwareProfile",
    "LatencyBudgetPolicy",
    "ModelRecord",
    "ModelRegistry",
    "POLICIES",
    "Precision",
    "RequestContext",
    "RoutedResult",
    "SpeculativeBuild",
    "TargetCatalog",
    "Tolerance",
    "ValidationReport",
    "plan",
]
