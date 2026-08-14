"""FORGE command-line interface.

    forge targets                          # list hardware profiles
    forge plan model.onnx --hardware t4    # dry-run the build matrix
    forge build model.onnx                 # compile all targets in parallel
    forge validate model.onnx              # accuracy-gate every cached engine
    forge bench model.onnx --budget-ms 5   # build, then route synthetic traffic
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from .config import Precision, TargetCatalog
from .orchestrator import Forge


def _parse_precisions(raw: str | None) -> list[Precision] | None:
    if not raw:
        return None
    return [Precision(p.strip()) for p in raw.split(",")]


def _make_forge(args) -> Forge:
    return Forge(cache_root=args.cache, executor=args.executor)


def cmd_targets(args) -> int:
    catalog = TargetCatalog()
    print(f"{'profile':<12} {'arch':<8} {'mem':>6}  precisions")
    for p in catalog.profiles():
        precs = ",".join(q.value for q in p.supports)
        print(f"{p.name:<12} {p.sm_arch:<8} {p.memory_gb:>4}GB  {precs}")
    return 0


def cmd_plan(args) -> int:
    forge = _make_forge(args)
    model = forge.register(args.model)
    build_plan = forge.plan(
        model.model_id, hardware=args.hardware, precisions=_parse_precisions(args.precisions)
    )
    print(f"model {model.model_id} ({model.short_sha}, opset {model.opset})")
    print(build_plan.summary())
    for job in build_plan.jobs:
        print(f"  compile {job.describe()}")
    for job in build_plan.cache_hits:
        print(f"  cached  {job.describe()}")
    return 0


def cmd_build(args) -> int:
    forge = _make_forge(args)
    model = forge.register(args.model)
    report = forge.build(
        model.model_id, hardware=args.hardware, precisions=_parse_precisions(args.precisions)
    )
    print(report.summary())
    return 1 if report.failed else 0


def cmd_validate(args) -> int:
    forge = _make_forge(args)
    model = forge.register(args.model)
    report = forge.build(
        model.model_id, hardware=args.hardware, precisions=_parse_precisions(args.precisions)
    )
    if report.failed:
        print(report.summary(), file=sys.stderr)

    reports = forge.validate(model.model_id)
    if not reports:
        print("no cached engines to validate", file=sys.stderr)
        return 1
    any_failed = False
    for r in sorted(reports, key=lambda r: (r.hardware, r.precision.value)):
        status = "PASS" if r.passed else "QUARANTINED"
        line = (f"  {status:11s} {r.hardware}/{r.precision.value} "
                f"[{r.token[:8]}] rel_err={r.rel_err:.4g} cos={r.cosine:.5f}")
        if r.reason:
            line += f"  ({r.reason})"
        print(line)
        any_failed |= not r.passed
    return 1 if any_failed else 0


def cmd_bench(args) -> int:
    forge = _make_forge(args)
    model = forge.register(args.model)
    report = forge.build(
        model.model_id, hardware=args.hardware, precisions=_parse_precisions(args.precisions)
    )
    if report.available_engines == 0:
        print("no engines available; build failed", file=sys.stderr)
        print(report.summary(), file=sys.stderr)
        return 1

    router = forge.router(model.model_id, policy=args.policy)
    feeds = {}
    for spec in model.inputs:
        shape = tuple(1 if isinstance(d, str) or d <= 0 else d for d in spec.shape)
        feeds[spec.name] = np.random.rand(*shape).astype(np.float32)

    print(f"\nrouting {args.requests} requests "
          f"(budget={args.budget_ms}ms, policy={args.policy})")
    routed: dict[str, int] = {}
    for _ in range(args.requests):
        result = router.infer(feeds, latency_budget_ms=args.budget_ms)
        key = f"{result.hardware}/{result.precision.value}"
        routed[key] = routed.get(key, 0) + 1
    for variant, count in sorted(routed.items(), key=lambda kv: -kv[1]):
        print(f"  {variant:<20} {count} requests")
    for token, stats in router.telemetry.snapshot().items():
        if stats["observations"]:
            lat = stats["ewma_latency_ms"]
            print(f"  {token[:8]}: ewma={lat:.2f}ms n={stats['observations']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="forge", description=__doc__)
    parser.add_argument("--cache", default=".forge-cache", help="engine cache directory")
    parser.add_argument(
        "--executor", default="auto", choices=["auto", "ray", "local"],
        help="compilation executor (default: ray when installed)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("targets", help="list hardware profiles")

    for name, fn, help_text in [
        ("plan", cmd_plan, "show the compilation plan without building"),
        ("build", cmd_build, "compile the model for all targets in parallel"),
        ("validate", cmd_validate, "accuracy-gate every cached engine of the model"),
        ("bench", cmd_bench, "build then route synthetic traffic"),
    ]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("model", help="path to ONNX model")
        p.add_argument("--hardware", nargs="*", default=None,
                       help="hardware profiles (default: all)")
        p.add_argument("--precisions", default=None,
                       help="comma-separated: fp32,fp16,int8 (default: all supported)")
        if name == "bench":
            p.add_argument("--requests", type=int, default=100)
            p.add_argument("--budget-ms", type=float, default=None)
            p.add_argument("--policy", default="latency-budget",
                           choices=["latency-budget", "fastest", "accuracy-first"])

    args = parser.parse_args(argv)
    handlers = {"targets": cmd_targets, "plan": cmd_plan, "build": cmd_build,
                "validate": cmd_validate, "bench": cmd_bench}
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
