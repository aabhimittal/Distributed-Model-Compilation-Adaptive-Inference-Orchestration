import time

from forge.cache import EngineCache


def test_put_get_roundtrip(cache_root):
    cache = EngineCache(cache_root)
    token = "a" * 24
    assert not cache.contains(token)
    assert cache.get(token) is None

    entry = cache.put(token, b"engine-bytes", {"precision": "fp16"})
    assert cache.contains(token)
    assert entry.read_bytes() == b"engine-bytes"
    assert entry.metadata["precision"] == "fp16"
    assert entry.metadata["token"] == token
    assert "cached_at" in entry.metadata
    assert "engine_sha256" in entry.metadata


def test_duplicate_publish_is_idempotent(cache_root):
    cache = EngineCache(cache_root)
    token = "b" * 24
    cache.put(token, b"first", {})
    cache.put(token, b"second", {})  # racing publish must not raise
    assert cache.contains(token)
    assert cache.get(token).read_bytes() in (b"first", b"second")


def test_tokens_and_stats(cache_root):
    cache = EngineCache(cache_root)
    for i in range(3):
        cache.put(f"{i}" * 24, b"x" * 10, {})
    assert len(cache.tokens()) == 3
    stats = cache.stats()
    assert stats["entries"] == 3
    assert stats["bytes"] >= 30  # engine payload plus metadata footprint


def test_sharded_layout(cache_root):
    cache = EngineCache(cache_root)
    token = "cd" + "0" * 22
    cache.put(token, b"x", {})
    assert (cache.root / "cd" / token / "engine.bin").exists()


class TestIntegrity:
    def test_corrupted_engine_heals_to_miss(self, cache_root):
        """Torn write on shared storage: checksum catches it, entry evicts,
        planner sees a miss and recompiles."""
        cache = EngineCache(cache_root)
        token = "e" * 24
        cache.put(token, b"good engine bytes", {})

        (cache.root / token[:2] / token / "engine.bin").write_bytes(b"torn wri")

        assert cache.get(token) is None  # verified read heals
        assert not cache.contains(token)  # entry is gone entirely
        assert cache.stats()["healed"] == 1

    def test_corrupted_meta_heals_to_miss(self, cache_root):
        cache = EngineCache(cache_root)
        token = "f" * 24
        cache.put(token, b"engine", {})
        (cache.root / token[:2] / token / "meta.json").write_text("{not json")
        assert cache.get(token) is None
        assert cache.stats()["healed"] == 1

    def test_unverified_get_skips_checksum(self, cache_root):
        cache = EngineCache(cache_root)
        token = "d" * 24
        cache.put(token, b"engine", {})
        (cache.root / token[:2] / token / "engine.bin").write_bytes(b"tampered")
        assert cache.get(token, verify=False) is not None  # fast path, no check
        assert cache.get(token, verify=True) is None


class TestEviction:
    def test_lru_eviction_under_cap(self, cache_root):
        # Engine payloads dominate entry size (5KB each vs ~300B metadata),
        # so the 17.5KB cap fits three entries but not four.
        cache = EngineCache(cache_root, max_bytes=17_500)
        tokens = [f"{i:x}" * 24 for i in range(4)]
        for t in tokens[:3]:
            cache.put(t, b"x" * 5000, {})
            time.sleep(0.02)  # distinct access stamps

        cache.get(tokens[0])  # freshen the oldest entry
        time.sleep(0.02)
        cache.put(tokens[3], b"x" * 5000, {})  # pushes total over the cap

        survivors = set(cache.tokens())
        assert tokens[3] in survivors  # just-published is protected
        assert tokens[0] in survivors  # recently accessed survives
        assert tokens[1] not in survivors  # least-recently-accessed evicted
        assert cache.stats()["evicted"] >= 1
        assert cache.stats()["bytes"] <= 17_500

    def test_no_cap_means_no_eviction(self, cache_root):
        cache = EngineCache(cache_root)
        for i in range(5):
            cache.put(f"{i}" * 24, b"x" * 1000, {})
        assert len(cache.tokens()) == 5
        assert cache.stats()["evicted"] == 0


class TestFailureMemory:
    def test_record_and_clear(self, cache_root):
        cache = EngineCache(cache_root)
        token = "9" * 24
        assert cache.failure_count(token) == 0
        assert cache.record_failure(token, "builder crashed") == 1
        assert cache.record_failure(token, "builder crashed again") == 2
        assert cache.failure_count(token) == 2
        cache.clear_failure(token)
        assert cache.failure_count(token) == 0

    def test_successful_put_clears_failures(self, cache_root):
        cache = EngineCache(cache_root)
        token = "8" * 24
        cache.record_failure(token, "flaky infra")
        cache.put(token, b"engine", {})
        assert cache.failure_count(token) == 0

    def test_failure_dir_not_listed_as_entry(self, cache_root):
        cache = EngineCache(cache_root)
        cache.record_failure("7" * 24, "boom")
        assert cache.tokens() == []


class TestValidationSidecars:
    def test_write_read_roundtrip(self, cache_root):
        cache = EngineCache(cache_root)
        token = "6" * 24
        cache.put(token, b"engine", {})
        cache.write_validation(token, {"passed": False, "reason": "fp16 overflow"})
        verdict = cache.read_validation(token)
        assert verdict["passed"] is False
        assert "validated_at" in verdict

    def test_missing_sidecar_reads_none(self, cache_root):
        cache = EngineCache(cache_root)
        token = "5" * 24
        cache.put(token, b"engine", {})
        assert cache.read_validation(token) is None
