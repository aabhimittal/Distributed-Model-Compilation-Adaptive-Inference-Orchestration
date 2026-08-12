"""Content-addressed engine cache.

The cache key is the target's ``cache_token`` — a hash over (model content,
hardware fingerprint, precision, builder options, backend version). That means:

* recompiling an unchanged model is a cache hit, cluster-wide;
* bumping TensorRT or changing a builder knob invalidates exactly the
  engines it affects and nothing else;
* the cache directory can be shared (NFS / object-store mount) so any node
  that has built an engine saves every other identical node the build.

Industrial hardening on top of the basic store:

* **Integrity**: every artifact carries its SHA-256; ``get`` verifies it and
  *self-heals* — a corrupted entry (torn NFS write, disk fault) is evicted
  and reported as a miss, so the planner simply recompiles it.
* **Bounded size**: with ``max_bytes`` set, publishing evicts the
  least-recently-accessed engines until the cache fits.
* **Failure memory**: persistently failing builds are recorded per token, so
  the planner can quarantine poison jobs instead of retrying them forever.
* **Validation verdicts**: accuracy-gate results are stored as sidecars next
  to the engine, so every router sharing the cache sees quarantines.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CachedEngine:
    token: str
    engine_path: Path
    metadata: dict

    def read_bytes(self) -> bytes:
        return self.engine_path.read_bytes()


class EngineCache:
    FAILURES_DIR = ".failures"

    def __init__(self, root: str | Path, max_bytes: int | None = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes
        self.healed = 0   # corrupt entries evicted by integrity checks
        self.evicted = 0  # entries evicted by the size cap

    def _dir(self, token: str) -> Path:
        # Two-level fanout keeps directory listings sane at scale.
        return self.root / token[:2] / token

    def contains(self, token: str) -> bool:
        """Cheap existence check — no integrity verification."""
        d = self._dir(token)
        return (d / "engine.bin").exists() and (d / "meta.json").exists()

    def get(self, token: str, verify: bool = True) -> CachedEngine | None:
        d = self._dir(token)
        if not self.contains(token):
            return None
        try:
            metadata = json.loads((d / "meta.json").read_text())
        except (json.JSONDecodeError, OSError):
            self._heal(token)
            return None

        if verify:
            expected = metadata.get("engine_sha256")
            actual = hashlib.sha256((d / "engine.bin").read_bytes()).hexdigest()
            if expected is not None and actual != expected:
                self._heal(token)
                return None

        self._touch_access(token)
        return CachedEngine(token=token, engine_path=d / "engine.bin", metadata=metadata)

    def _heal(self, token: str) -> None:
        """Evict a corrupt entry so it reads as a miss and gets recompiled."""
        shutil.rmtree(self._dir(token), ignore_errors=True)
        self.healed += 1

    def _touch_access(self, token: str) -> None:
        marker = self._dir(token) / "accessed"
        try:
            marker.touch()
            os.utime(marker)
        except OSError:
            pass  # read-only mounts still serve fine, just without LRU signal

    def _last_access(self, token: str) -> float:
        d = self._dir(token)
        for name in ("accessed", "meta.json"):
            try:
                return (d / name).stat().st_mtime
            except OSError:
                continue
        return 0.0

    def put(self, token: str, engine_bytes: bytes, metadata: dict) -> CachedEngine:
        """Atomic write: build in a temp dir, rename into place.

        Two workers racing to publish the same token both succeed — the
        artifact is content-addressed, so either copy is valid.
        """
        d = self._dir(token)
        d.parent.mkdir(parents=True, exist_ok=True)
        meta = dict(metadata)
        meta.setdefault("cached_at", time.time())
        meta["token"] = token
        meta["engine_sha256"] = hashlib.sha256(engine_bytes).hexdigest()

        tmp = Path(tempfile.mkdtemp(dir=self.root, prefix=".staging-"))
        try:
            (tmp / "engine.bin").write_bytes(engine_bytes)
            (tmp / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True))
            try:
                os.replace(tmp, d)
            except OSError:
                # Lost the publish race (or non-empty dir on this platform):
                # someone else's identical artifact is already there.
                if not self.contains(token):
                    raise
        finally:
            if tmp.exists():
                shutil.rmtree(tmp, ignore_errors=True)

        self.clear_failure(token)  # a successful build supersedes old failures
        if self.max_bytes is not None:
            self._evict_to_cap(protect={token})
        return self.get(token, verify=False)  # type: ignore[return-value]

    # -- size management ----------------------------------------------------

    def _entry_size(self, token: str) -> int:
        d = self._dir(token)
        return sum(f.stat().st_size for f in d.iterdir() if f.is_file())

    def _evict_to_cap(self, protect: set[str]) -> None:
        toks = self.tokens()
        total = sum(self._entry_size(t) for t in toks)
        if total <= self.max_bytes:
            return
        # Oldest access first; protected (just-published) entries last.
        toks.sort(key=lambda t: (t in protect, self._last_access(t)))
        for t in toks:
            if total <= self.max_bytes:
                break
            if t in protect:
                continue
            total -= self._entry_size(t)
            shutil.rmtree(self._dir(t), ignore_errors=True)
            self.evicted += 1

    # -- validation sidecars ------------------------------------------------

    def write_validation(self, token: str, report: dict) -> None:
        d = self._dir(token)
        if not d.exists():
            raise KeyError(f"no cache entry for token {token}")
        payload = dict(report)
        payload.setdefault("validated_at", time.time())
        (d / "validation.json").write_text(json.dumps(payload, indent=2, sort_keys=True))

    def read_validation(self, token: str) -> dict | None:
        path = self._dir(token) / "validation.json"
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            return None

    # -- failure memory (poison-job quarantine) -----------------------------

    def _failure_path(self, token: str) -> Path:
        return self.root / self.FAILURES_DIR / f"{token}.json"

    def record_failure(self, token: str, error: str) -> int:
        """Increment the persistent failure count for a token; returns it."""
        path = self._failure_path(token)
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {"attempts": 0}
        if path.exists():
            try:
                record = json.loads(path.read_text())
            except (json.JSONDecodeError, OSError):
                pass
        record["attempts"] = int(record.get("attempts", 0)) + 1
        record["last_error"] = error[-2000:]
        record["updated_at"] = time.time()
        tmp = path.with_suffix(f".tmp-{os.getpid()}")
        tmp.write_text(json.dumps(record, indent=2))
        os.replace(tmp, path)
        return record["attempts"]

    def failure_count(self, token: str) -> int:
        path = self._failure_path(token)
        if not path.exists():
            return 0
        try:
            return int(json.loads(path.read_text()).get("attempts", 0))
        except (json.JSONDecodeError, OSError, ValueError):
            return 0

    def clear_failure(self, token: str) -> None:
        try:
            self._failure_path(token).unlink()
        except FileNotFoundError:
            pass

    # -- introspection ------------------------------------------------------

    def tokens(self) -> list[str]:
        return sorted(
            child.name
            for shard in self.root.iterdir()
            if shard.is_dir() and not shard.name.startswith(".")
            for child in shard.iterdir()
            if child.is_dir()
        )

    def stats(self) -> dict:
        toks = self.tokens()
        size = sum(self._entry_size(t) for t in toks if self.contains(t))
        return {
            "entries": len(toks),
            "bytes": size,
            "healed": self.healed,
            "evicted": self.evicted,
        }
