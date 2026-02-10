"""Configuration helpers for Zitron monitoring campaigns."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class LoadOptions:
    """Describe how a dataset should be loaded from disk."""

    format: str = "auto"
    params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> "LoadOptions":
        if data is None:
            return cls()
        fmt = data.get("format", "auto")
        params = data.get("params", {})
        return cls(format=fmt, params=dict(params))


@dataclass(frozen=True)
class DatasetSpec:
    """Metadata that describes a concrete dataset used in a campaign."""

    name: str
    path: Path
    load: LoadOptions = field(default_factory=LoadOptions)
    description: str | None = None

    @classmethod
    def from_mapping(cls, name: str, data: Mapping[str, Any], base_path: Path) -> "DatasetSpec":
        rel_path = Path(data["path"])
        path = rel_path if rel_path.is_absolute() else (base_path / rel_path)
        load = LoadOptions.from_mapping(data.get("load"))
        description = data.get("description")
        return cls(name=name, path=path, load=load, description=description)


@dataclass
class CampaignConfig:
    """High level campaign description including datasets and metadata."""

    name: str
    root_path: Path
    datasets: dict[str, DatasetSpec] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def resolve_dataset(self, name: str) -> DatasetSpec:
        try:
            return self.datasets[name]
        except KeyError as exc:
            raise KeyError(f"No dataset named '{name}' has been configured.") from exc

    def dataset_path(self, name: str) -> Path:
        return self.resolve_dataset(name).path

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "root_path": str(self.root_path),
            "metadata": self.metadata,
            "datasets": {
                key: {
                    "path": str(spec.path),
                    "load": {"format": spec.load.format, "params": spec.load.params},
                    "description": spec.description,
                }
                for key, spec in self.datasets.items()
            },
        }

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any], base_path: Path | None = None) -> "CampaignConfig":
        name = data.get("name", "unnamed")
        root_raw = data.get("root_path", ".")
        base_path = Path(base_path) if base_path else Path(root_raw).parent
        root_path = Path(root_raw) if Path(root_raw).is_absolute() else (base_path / root_raw).resolve()
        dataset_specs = {}
        for ds_name, ds_data in data.get("datasets", {}).items():
            dataset_specs[ds_name] = DatasetSpec.from_mapping(ds_name, ds_data, root_path)
        metadata = data.get("metadata", {})
        return cls(name=name, root_path=root_path, datasets=dataset_specs, metadata=metadata)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "CampaignConfig":
        try:
            import yaml
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "PyYAML es requerido para cargar campañas. Instala las dependencias declaradas."
            ) from exc
        config_path = Path(path)
        with config_path.open("r", encoding="utf-8") as handler:
            parsed = yaml.safe_load(handler) or {}
        return cls.from_mapping(parsed, base_path=config_path.parent)
