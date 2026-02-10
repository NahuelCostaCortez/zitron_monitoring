"""Caching helpers that store intermediate artifacts between runs."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


class ArtifactNotFound(FileNotFoundError):
    """Raised when a requested artifact is not available in the cache."""


@dataclass(frozen=True)
class CacheKey:
    """Immutable cache key representation."""

    name: str
    params_hash: str
    extension: str = "pkl"

    def filename(self) -> str:
        return f"{self.name}-{self.params_hash}.{self.extension}"


class ArtifactCache:
    """Filesystem-backed cache for expensive intermediate computations."""

    def __init__(self, base_dir: str | Path):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _hash_params(self, params: dict[str, Any]) -> str:
        payload = json.dumps(params, sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha1(payload).hexdigest()[:12]

    def key(self, name: str, params: dict[str, Any], extension: str = "pkl") -> CacheKey:
        return CacheKey(name=name, params_hash=self._hash_params(params), extension=extension)

    def path_for(self, key: CacheKey, namespace: str | None = None) -> Path:
        if namespace:
            target_dir = self.base_dir / namespace
            target_dir.mkdir(parents=True, exist_ok=True)
        else:
            target_dir = self.base_dir
        return target_dir / key.filename()

    def has(self, name: str, params: dict[str, Any], namespace: str | None = None) -> bool:
        key = self.key(name, params)
        return self.path_for(key, namespace).exists()

    def load_dataframe(
        self,
        name: str,
        params: dict[str, Any],
        namespace: str | None = None,
        extension: str = "pkl",
    ) -> pd.DataFrame:
        key = self.key(name, params, extension=extension)
        path = self.path_for(key, namespace)
        if not path.exists():
            raise ArtifactNotFound(f"Artifact '{key.filename()}' is not available in cache.")
        if key.extension == "pkl":
            return pd.read_pickle(path)
        return pd.read_parquet(path)

    def save_dataframe(
        self,
        name: str,
        params: dict[str, Any],
        df: pd.DataFrame,
        namespace: str | None = None,
        extension: str = "pkl",
    ) -> Path:
        key = self.key(name, params, extension=extension)
        path = self.path_for(key, namespace)
        if key.extension == "pkl":
            df.to_pickle(path)
        else:
            df.to_parquet(path, index=False)
        return path
