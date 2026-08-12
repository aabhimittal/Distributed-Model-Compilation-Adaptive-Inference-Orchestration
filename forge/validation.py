"""Accuracy validation gates.

Compiling at reduced precision can silently break a model: fp16 overflows to
inf when activations or weights exceed ~65504 (the classic TensorRT fp16
failure), and int8 quantization can crater accuracy on outlier-heavy weight
distributions. Neither failure is visible at build time — the engine compiles
fine and returns garbage.

FORGE gates every engine behind a golden-input battery before it becomes
routable: run the original ONNX graph at fp32 as reference, run the engine on
the same inputs, and compare. Engines that fail their precision's tolerance
are *quarantined* — the verdict is written next to the artifact in the shared
cache, so every router in the fleet skips them and traffic falls back to the
most accurate healthy variant. No redeploys, no 2am pages about NaN logits.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import onnxruntime as ort

from .backends.base import resolve_backend
from .cache import EngineCache
from .config import Precision, TargetCatalog
from .registry import ModelRecord

# Default per-precision tolerances. ``max_rel_err`` is the max absolute error
# *normalized by the reference's max magnitude* — scale-invariant, so a model
# emitting logits around 1e5 is judged by the same standard as one emitting
# probabilities. Deliberately loose: the gate exists to catch catastrophic
# breakage (inf/NaN, sign flips), not to relitigate quantization.
DEFAULT_TOLERANCES: dict[Precision, "Tolerance"] = {}


@dataclass(frozen=True)
class Tolerance:
    max_rel_err: float
    min_cosine: float = 0.99


DEFAULT_TOLERANCES.update(
    {
        Precision.FP32: Tolerance(max_rel_err=1e-5),
        Precision.FP16: Tolerance(max_rel_err=0.05, min_cosine=0.995),
        Precision.INT8: Tolerance(max_rel_err=0.35, min_cosine=0.97),
    }
)


@dataclass(frozen=True)
class ValidationReport:
    token: str
    precision: Precision
    hardware: str
    passed: bool
    finite: bool
    max_abs_err: float
    rel_err: float
    cosine: float
    reason: str = ""

    def to_dict(self) -> dict:
        return {
            "token": self.token,
            "precision": self.precision.value,
            "hardware": self.hardware,
            "passed": self.passed,
            "finite": self.finite,
            "max_abs_err": self.max_abs_err,
            "rel_err": self.rel_err,
            "cosine": self.cosine,
            "reason": self.reason,
        }


def make_golden_feeds(
    model: ModelRecord, batch: int = 4, seed: int = 2024
) -> dict[str, np.ndarray]:
    """Deterministic golden inputs from the model's input signature.

    Symbolic dims resolve to ``batch``. Standard-normal data is the right
    default: it exercises the whole numeric range without depending on a
    calibration set being available at validation time.
    """
    rng = np.random.default_rng(seed=seed)
    feeds = {}
    for spec in model.inputs:
        shape = tuple(
            batch if isinstance(d, str) or d <= 0 else d for d in spec.shape
        )
        feeds[spec.name] = rng.standard_normal(shape).astype(np.float32)
    return feeds


def _flatten_outputs(outputs: dict[str, np.ndarray]) -> np.ndarray:
    return np.concatenate(
        [np.asarray(outputs[k], dtype=np.float64).ravel() for k in sorted(outputs)]
    )


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 1.0 if np.array_equal(a, b) else 0.0
    return float(np.dot(a, b) / denom)


class AccuracyValidator:
    """Validates every cached engine of a model against its fp32 reference."""

    def __init__(
        self,
        cache: EngineCache,
        tolerances: dict[Precision, Tolerance] | None = None,
        catalog: TargetCatalog | None = None,
    ):
        self.cache = cache
        self.tolerances = {**DEFAULT_TOLERANCES, **(tolerances or {})}
        self.catalog = catalog or TargetCatalog()

    def _reference(self, model: ModelRecord, feeds: dict[str, np.ndarray]) -> dict:
        session = ort.InferenceSession(
            str(model.path), providers=["CPUExecutionProvider"]
        )
        results = session.run(None, feeds)
        return {o.name: r for o, r in zip(session.get_outputs(), results)}

    def validate_model(
        self,
        model: ModelRecord,
        feeds: dict[str, np.ndarray] | None = None,
        write_verdicts: bool = True,
    ) -> list[ValidationReport]:
        """Run the golden battery over every cached engine of ``model``.

        With ``write_verdicts`` (default), each verdict is persisted as a
        sidecar in the shared cache — that is what quarantines a bad engine
        fleet-wide.
        """
        feeds = feeds or make_golden_feeds(model)
        ref = _flatten_outputs(self._reference(model, feeds))

        reports = []
        for token in self.cache.tokens():
            entry = self.cache.get(token)
            if entry is None or entry.metadata.get("model_sha") != model.sha256:
                continue
            precision = Precision(entry.metadata["precision"])
            hardware = entry.metadata["hardware"]
            report = self._validate_engine(
                token, precision, hardware, entry, feeds, ref
            )
            if write_verdicts:
                self.cache.write_validation(token, report.to_dict())
            reports.append(report)
        return reports

    def _validate_engine(
        self, token, precision, hardware, entry, feeds, ref
    ) -> ValidationReport:
        tol = self.tolerances[precision]
        try:
            target = next(iter(self.catalog.expand([hardware], [precision])))
            backend = resolve_backend(target)
            engine = backend.load(entry.read_bytes(), entry.metadata)
            out = _flatten_outputs(engine.infer(feeds))
        except Exception as exc:
            return ValidationReport(
                token=token, precision=precision, hardware=hardware,
                passed=False, finite=False, max_abs_err=float("inf"),
                rel_err=float("inf"), cosine=0.0,
                reason=f"engine execution failed: {exc}",
            )

        finite = bool(np.isfinite(out).all())
        if not finite:
            return ValidationReport(
                token=token, precision=precision, hardware=hardware,
                passed=False, finite=False, max_abs_err=float("inf"),
                rel_err=float("inf"), cosine=0.0,
                reason="non-finite outputs (fp16 overflow or NaN propagation)",
            )

        max_abs_err = float(np.max(np.abs(out - ref))) if ref.size else 0.0
        scale = float(np.max(np.abs(ref))) if ref.size else 0.0
        rel_err = max_abs_err / max(scale, 1e-12)
        cosine = _cosine(out, ref)
        passed = rel_err <= tol.max_rel_err and cosine >= tol.min_cosine
        reason = ""
        if not passed:
            reason = (
                f"rel_err={rel_err:.4g} (tol {tol.max_rel_err:.4g}), "
                f"cosine={cosine:.5f} (floor {tol.min_cosine})"
            )
        return ValidationReport(
            token=token, precision=precision, hardware=hardware,
            passed=passed, finite=True, max_abs_err=max_abs_err,
            rel_err=rel_err, cosine=cosine, reason=reason,
        )
