import pytest

from forge import Forge, Precision, RequestContext
from forge.policies import (
    AccuracyFirstPolicy,
    EngineCandidate,
    FastestPolicy,
    LatencyBudgetPolicy,
)
from forge.telemetry import EngineStats


def _candidate(precision: Precision, latency_ms: float, hardware="t4") -> EngineCandidate:
    stats = EngineStats()
    stats.record(latency_ms)
    return EngineCandidate(
        token=f"tok-{hardware}-{precision.value}",
        precision=precision,
        hardware=hardware,
        stats=stats,
    )


@pytest.fixture()
def candidates():
    return [
        _candidate(Precision.FP32, 20.0),
        _candidate(Precision.FP16, 8.0),
        _candidate(Precision.INT8, 3.0),
    ]


class TestLatencyBudgetPolicy:
    def test_most_accurate_within_budget(self, candidates):
        policy = LatencyBudgetPolicy()
        assert policy.select(candidates, RequestContext(latency_budget_ms=25)).precision is Precision.FP32
        assert policy.select(candidates, RequestContext(latency_budget_ms=10)).precision is Precision.FP16
        assert policy.select(candidates, RequestContext(latency_budget_ms=5)).precision is Precision.INT8

    def test_unmeetable_budget_degrades_to_fastest(self, candidates):
        choice = LatencyBudgetPolicy().select(candidates, RequestContext(latency_budget_ms=1))
        assert choice.precision is Precision.INT8

    def test_no_budget_means_accuracy_first(self, candidates):
        choice = LatencyBudgetPolicy().select(candidates, RequestContext())
        assert choice.precision is Precision.FP32

    def test_accuracy_floor_filters_int8(self, candidates):
        ctx = RequestContext(latency_budget_ms=5, min_precision=Precision.FP16)
        choice = LatencyBudgetPolicy().select(candidates, ctx)
        # int8 excluded; fp16 is fastest eligible even though over budget
        assert choice.precision is Precision.FP16

    def test_empty_candidates(self):
        assert LatencyBudgetPolicy().select([], RequestContext()) is None


def test_fastest_policy(candidates):
    assert FastestPolicy().select(candidates, RequestContext()).precision is Precision.INT8


def test_accuracy_first_ignores_budget(candidates):
    ctx = RequestContext(latency_budget_ms=1)
    assert AccuracyFirstPolicy().select(candidates, ctx).precision is Precision.FP32


def test_load_shifts_selection():
    """In-flight requests inflate expected latency, steering traffic away
    from a loaded engine — adaptivity without recompilation."""
    fp32 = _candidate(Precision.FP32, 9.0)
    fp16 = _candidate(Precision.FP16, 8.0)
    policy = LatencyBudgetPolicy()
    ctx = RequestContext(latency_budget_ms=10)

    assert policy.select([fp32, fp16], ctx).precision is Precision.FP32
    fp32.stats.begin()  # one request now in flight on fp32 -> expected 18ms
    assert policy.select([fp32, fp16], ctx).precision is Precision.FP16


def test_router_telemetry_feedback(mlp_model_path, cache_root, sample_input):
    forge = Forge(cache_root=cache_root, executor="local")
    model = forge.register(mlp_model_path)
    forge.build(model.model_id, hardware=["cpu-generic"])

    router = forge.router(model.model_id)
    for _ in range(5):
        router.infer(sample_input)

    snapshot = router.telemetry.snapshot()
    warmed = [s for s in snapshot.values() if s["observations"] > 0]
    assert warmed
    assert all(s["ewma_latency_ms"] > 0 for s in warmed)
    assert all(s["inflight"] == 0 for s in snapshot.values())


def test_router_refresh_discovers_new_engines(mlp_model_path, cache_root):
    forge = Forge(cache_root=cache_root, executor="local")
    model = forge.register(mlp_model_path)
    forge.build(model.model_id, hardware=["cpu-generic"], precisions=[Precision.FP32])

    router = forge.router(model.model_id)
    assert len(router.candidates()) == 1

    # Cluster finishes another variant after the router started serving.
    forge.build(model.model_id, hardware=["cpu-generic"], precisions=[Precision.INT8])
    assert router.refresh() == 2
    assert len(router.candidates()) == 2


class TestExploringPolicy:
    def _mixed_candidates(self):
        warm = _candidate(Precision.FP16, 8.0)
        for _ in range(10):
            warm.stats.record(8.0)
        cold = _candidate(Precision.INT8, 3.0)  # zero observations
        cold.stats.ewma_latency_ms = None
        cold.stats.observations = 0
        return warm, cold

    def test_cold_engine_gets_probed(self):
        from forge.policies import ExploringPolicy

        warm, cold = self._mixed_candidates()
        policy = ExploringPolicy(every_n=10, min_observations=3)
        ctx = RequestContext(latency_budget_ms=10)

        picks = [policy.select([warm, cold], ctx) for _ in range(30)]
        cold_picks = [p for p in picks if p is cold]
        # Deterministic: exactly every 10th request explores the cold engine.
        assert len(cold_picks) == 3
        assert picks[9] is cold and picks[19] is cold

    def test_exploration_respects_accuracy_floor(self):
        from forge.policies import ExploringPolicy

        warm, cold = self._mixed_candidates()  # cold is int8
        policy = ExploringPolicy(every_n=5, min_observations=3)
        ctx = RequestContext(min_precision=Precision.FP16)

        picks = [policy.select([warm, cold], ctx) for _ in range(25)]
        assert all(p is warm for p in picks)  # int8 violates the floor; never probed

    def test_no_exploration_once_all_warm(self):
        from forge.policies import ExploringPolicy

        warm, cold = self._mixed_candidates()
        for _ in range(5):
            cold.stats.record(3.0)
        policy = ExploringPolicy(every_n=5, min_observations=3)
        ctx = RequestContext(latency_budget_ms=10)

        picks = [policy.select([warm, cold], ctx) for _ in range(20)]
        # Both warm: pure exploitation — most accurate in budget wins.
        assert all(p is warm for p in picks)

    def test_end_to_end_exploration_warms_all_engines(
        self, mlp_model_path, cache_root, sample_input
    ):
        forge = Forge(cache_root=cache_root, executor="local")
        model = forge.register(mlp_model_path)
        forge.build(model.model_id, hardware=["cpu-generic"])

        router = forge.router(model.model_id, policy="exploring")
        for _ in range(60):
            router.infer(sample_input, latency_budget_ms=50.0)

        observations = [
            s["observations"] for s in router.telemetry.snapshot().values()
        ]
        # Every engine variant has been exercised, not just the winner.
        assert len(observations) == 2
        assert all(n > 0 for n in observations)


def test_router_errors_when_no_engines(mlp_model_path, cache_root):
    forge = Forge(cache_root=cache_root, executor="local")
    model = forge.register(mlp_model_path)
    router = forge.router(model.model_id)
    with pytest.raises(RuntimeError, match="no engine satisfies"):
        router.infer({"X": None})
