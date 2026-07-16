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
    assert stats["bytes"] == 30


def test_sharded_layout(cache_root):
    cache = EngineCache(cache_root)
    token = "cd" + "0" * 22
    cache.put(token, b"x", {})
    assert (cache.root / "cd" / token / "engine.bin").exists()
