"""Industrial edge cases: the failure modes that page people at 2am.

Each test reproduces a production scenario — torn writes on shared storage,
poison models that crash the builder, degenerate batches, NaN traffic,
concurrent orchestrators stampeding the same cache — and asserts FORGE
degrades the way an operator would want.
"""

import threading

import numpy as np
import pytest

from forge import Forge, Precision
from forge.cache import EngineCache


class TestPoisonJobs:
    """A model that persistently fails compilation must not eat the cluster."""

    def _poisoned_forge(self, mlp_model_path, tmp_path, cache_root):
        forge = Forge(cache_root=cache_root, executor="local", max_failures=2)
        # Register a valid model, then corrupt the file it points at —
        # the classic "worker can't parse what the planner promised" case
        # (bad export, truncated upload, path mounted differently on workers).
        poisoned = tmp_path / "poisoned.onnx"
        poisoned.write_bytes(mlp_model_path.read_bytes())
        model = forge.register(poisoned, model_id="poisoned")
        poisoned.write_bytes(b"this is not an onnx protobuf")
        return forge, model

    def test_failures_are_recorded_not_raised(self, mlp_model_path, tmp_path, cache_root):
        forge, model = self._poisoned_forge(mlp_model_path, tmp_path, cache_root)
        report = forge.build(model.model_id, hardware=["cpu-generic"],
                             precisions=[Precision.FP32])
        (res,) = report.results
        assert not res.ok
        assert res.error
        assert forge.cache.failure_count(res.job.token) == 1

    def test_quarantine_after_max_failures(self, mlp_model_path, tmp_path, cache_root):
        forge, model = self._poisoned_forge(mlp_model_path, tmp_path, cache_root)
        kwargs = dict(hardware=["cpu-generic"], precisions=[Precision.FP32])

        assert len(forge.build(model.model_id, **kwargs).failed) == 1  # attempt 1
        assert len(forge.build(model.model_id, **kwargs).failed) == 1  # attempt 2

        # Third plan quarantines instead of burning a third build.
        third = forge.plan(model.model_id, **kwargs)
        assert not third.jobs
        assert len(third.quarantined) == 1
        assert "quarantined" in third.summary()

    def test_force_retries_quarantined(self, mlp_model_path, tmp_path, cache_root):
        forge, model = self._poisoned_forge(mlp_model_path, tmp_path, cache_root)
        kwargs = dict(hardware=["cpu-generic"], precisions=[Precision.FP32])
        forge.build(model.model_id, **kwargs)
        forge.build(model.model_id, **kwargs)

        forced = forge.plan(model.model_id, force=True, **kwargs)
        assert len(forced.jobs) == 1
        assert not forced.quarantined

    def test_fixed_model_recovers_after_force(self, mlp_model_path, tmp_path, cache_root):
        forge, model = self._poisoned_forge(mlp_model_path, tmp_path, cache_root)
        kwargs = dict(hardware=["cpu-generic"], precisions=[Precision.FP32])
        forge.build(model.model_id, **kwargs)
        forge.build(model.model_id, **kwargs)

        # Ops re-uploads the good artifact; force clears the memory.
        (tmp_path / "poisoned.onnx").write_bytes(mlp_model_path.read_bytes())
        report = forge.build(model.model_id, force=True, **kwargs)
        assert len(report.succeeded) == 1
        assert forge.cache.failure_count(report.succeeded[0].job.token) == 0


class TestCorruptionRecovery:
    """Torn writes on NFS/object-store mounts must self-heal end to end."""

    def test_corrupt_engine_recompiles_on_next_build(self, mlp_model_path, cache_root):
        forge = Forge(cache_root=cache_root, executor="local")
        model = forge.register(mlp_model_path)
        first = forge.build(model.model_id, hardware=["cpu-generic"],
                            precisions=[Precision.FP32])
        token = first.succeeded[0].job.token

        # Simulate a torn write: truncate the artifact behind the cache's back.
        engine_path = forge.cache.root / token[:2] / token / "engine.bin"
        engine_path.write_bytes(engine_path.read_bytes()[:10])

        second = forge.build(model.model_id, hardware=["cpu-generic"],
                             precisions=[Precision.FP32])
        assert len(second.succeeded) == 1  # planned as a job again, not a hit
        assert forge.cache.stats()["healed"] == 1

        # And the recompiled engine actually serves.
        router = forge.router(model.model_id)
        feeds = {"X": np.random.rand(2, 16).astype(np.float32)}
        assert router.infer(feeds).outputs["Y"].shape == (2, 8)

    def test_router_refresh_drops_corrupted_engine(self, mlp_model_path, cache_root):
        forge = Forge(cache_root=cache_root, executor="local")
        model = forge.register(mlp_model_path)
        forge.build(model.model_id, hardware=["cpu-generic"])
        router = forge.router(model.model_id)
        assert len(router.candidates()) == 2

        victim = router.candidates()[0].token
        (forge.cache.root / victim[:2] / victim / "engine.bin").write_bytes(b"junk")

        assert router.refresh() == 1  # verified scan heals + drops it


class TestConcurrentOrchestrators:
    """Multiple orchestrators (CI + two deploys) racing on one shared cache."""

    def test_stampede_converges_without_corruption(self, mlp_model_path, cache_root):
        n_racers = 4
        reports, errors = [], []

        def racer():
            try:
                f = Forge(cache_root=cache_root, executor="local")
                m = f.register(mlp_model_path)
                reports.append(f.build(m.model_id, hardware=["cpu-generic", "t4"]))
            except Exception as exc:  # pragma: no cover - the assertion target
                errors.append(exc)

        threads = [threading.Thread(target=racer) for _ in range(n_racers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        assert all(not r.failed for r in reports)

        # Exactly the 5 expected engines, every one intact and loadable.
        cache = EngineCache(cache_root)
        assert cache.stats()["entries"] == 5
        for token in cache.tokens():
            assert cache.get(token, verify=True) is not None

    def test_concurrent_same_token_publishes(self, cache_root):
        cache = EngineCache(cache_root)
        token = "ab" * 12
        payload = b"engine-payload" * 100
        errors = []

        def publisher():
            try:
                for _ in range(20):
                    cache.put(token, payload, {"precision": "fp32"})
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=publisher) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        entry = cache.get(token, verify=True)
        assert entry is not None
        assert entry.read_bytes() == payload
        # No staging debris left behind.
        assert not [p for p in cache.root.iterdir() if p.name.startswith(".staging")]


class TestDegenerateTraffic:
    """Requests that don't look like the happy path must not crash serving."""

    @pytest.fixture()
    def serving(self, mlp_model_path, cache_root):
        forge = Forge(cache_root=cache_root, executor="local")
        model = forge.register(mlp_model_path)
        forge.build(model.model_id, hardware=["t4"])
        return forge.router(model.model_id)

    def test_empty_batch(self, serving):
        """batch=0 happens: an upstream filter drops every row of a request."""
        feeds = {"X": np.empty((0, 16), dtype=np.float32)}
        result = serving.infer(feeds)
        assert result.outputs["Y"].shape == (0, 8)

    def test_batch_of_one_and_large_batch(self, serving):
        for batch in (1, 512):
            feeds = {"X": np.random.rand(batch, 16).astype(np.float32)}
            assert serving.infer(feeds).outputs["Y"].shape == (batch, 8)

    def test_nan_inputs_dont_kill_the_router(self, serving):
        """Garbage in, garbage out — but the router must survive and keep
        serving the next request."""
        bad = {"X": np.full((2, 16), np.nan, dtype=np.float32)}
        serving.infer(bad)  # must not raise

        good = {"X": np.random.rand(2, 16).astype(np.float32)}
        result = serving.infer(good)
        assert np.isfinite(result.outputs["Y"]).all()

    def test_failed_inference_recorded_and_inflight_released(self, serving):
        """A malformed request errors out, but telemetry never leaks an
        in-flight slot — a leak would permanently inflate expected latency
        and starve the engine."""
        with pytest.raises(Exception):
            serving.infer({"X": np.random.rand(3, 99).astype(np.float32)})

        snapshot = serving.telemetry.snapshot()
        assert all(s["inflight"] == 0 for s in snapshot.values())
        assert any(s["failures"] >= 1 for s in snapshot.values())


class TestFailureIsolation:
    def test_one_bad_target_doesnt_sink_the_build(self, mlp_model_path, tmp_path, cache_root):
        """Mixed build where one model file is broken mid-flight: healthy
        targets still land; the bad one reports, not raises."""
        forge = Forge(cache_root=cache_root, executor="local")
        good = forge.register(mlp_model_path)

        # Distinct content (else content-addressing dedups it into `good`).
        import onnx

        variant = onnx.load(str(mlp_model_path))
        variant.graph.name = "broken-variant"
        broken_path = tmp_path / "broken.onnx"
        onnx.save(variant, str(broken_path))
        bad = forge.register(broken_path, model_id="broken")
        assert bad.model_id == "broken"
        broken_path.write_bytes(b"garbage")

        good_report = forge.build(good.model_id, hardware=["cpu-generic"])
        bad_report = forge.build(bad.model_id, hardware=["cpu-generic"])

        assert len(good_report.succeeded) == 2
        assert len(bad_report.failed) == 2
        assert all(r.error for r in bad_report.failed)

    def test_executor_failure_memory_shared_across_instances(
        self, mlp_model_path, tmp_path, cache_root
    ):
        """Failure counts live in the cache, not in process memory — a fresh
        orchestrator (new deploy, different node) sees prior failures."""
        path = tmp_path / "flaky.onnx"
        path.write_bytes(mlp_model_path.read_bytes())

        f1 = Forge(cache_root=cache_root, executor="local", max_failures=1)
        m1 = f1.register(path, model_id="flaky")
        path.write_bytes(b"garbage")
        f1.build(m1.model_id, hardware=["cpu-generic"], precisions=[Precision.FP32])

        # A fresh orchestrator over the same shared cache. It can't re-register
        # the now-corrupt file, so share the registry record — in production
        # the model registry is shared infrastructure anyway.
        f2 = Forge(cache_root=cache_root, executor="local", max_failures=1)
        f2.registry._by_id[m1.model_id] = m1
        f2.registry._by_sha[m1.sha256] = m1

        plan2 = f2.plan(m1.model_id, hardware=["cpu-generic"], precisions=[Precision.FP32])
        assert len(plan2.quarantined) == 1
        assert not plan2.jobs
