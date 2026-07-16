"""Content-addressed engine cache.

The cache key is the target's ``cache_token`` — a hash over (model content,
hardware fingerprint, precision, builder options, backend version). That means:

* recompiling an unchanged model is a cache hit, cluster-wide;
* bumping TensorRT or changing a builder knob invalidates exactly the
  engines it affects and nothing else;
* the cache directory can be shared (NFS / object-store mount) so any node
  that has built an engine saves every other identical node the build.
"""

from __future__ import annotations

import json
import os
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
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _dir(self, token: str) -> Path:
        # Two-level fanout keeps directory listings sane at scale.
        return self.root / token[:2] / token

    def contains(self, token: str) -> bool:
        d = self._dir(token)
        return (d / "engine.bin").exists() and (d / "meta.json").exists()

    def get(self, token: str) -> CachedEngine | None:
        d = self._dir(token)
        if not self.contains(token):
            return None
        metadata = json.loads((d / "meta.json").read_text())
        return CachedEngine(token=token, engine_path=d / "engine.bin", metadata=metadata)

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
                for f in tmp.iterdir():
                    f.unlink()
                tmp.rmdir()
        return self.get(token)  # type: ignore[return-value]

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
        size = sum(
            (self._dir(t) / "engine.bin").stat().st_size for t in toks if self.contains(t)
        )
        return {"entries": len(toks), "bytes": size}
