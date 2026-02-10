"""Reusable vibration-analysis pipeline."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

from .. import io as z_io
from ..core import BasePipeline, PipelineArtifact, PipelineContext, PipelineStep
from ..core.caching import ArtifactNotFound
from ..reporting import ReportBuilder
from ..utils import CONDITION_MAP
from . import processing

DEFAULT_BAND_EDGES = [0.0, 100.0, 250.0, 500.0, 3000.0]


class VibrationPipeline(BasePipeline):
    """Pipeline that orchestrates vibration preprocessing and analysis."""

    def __init__(
        self,
        context: PipelineContext,
        *,
        dataset_name: str,
        resample_rule: str,
        sample_time: float,
        cache_namespace: str = "vibraciones",
        metadata: dict[str, Any] | None = None,
        legacy_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(context)
        self.dataset_name = dataset_name
        self.resample_rule = resample_rule
        self.sample_time = sample_time
        self.cache_namespace = cache_namespace
        self.metadata = metadata or {}
        self._frames: dict[str, pd.DataFrame] = {}
        campaign = getattr(context, "config", None)
        if campaign and dataset_name:
            self.dataset_available = dataset_name in campaign.datasets
        else:
            self.dataset_available = False
        self.legacy_config = legacy_config or getattr(context.config, "metadata", {})
        self._processed_dir: Path | None = None

    def steps(self) -> list[PipelineStep]:
        if not self.dataset_available:
            return []
        return [
            PipelineStep("load_raw", "raw", self._step_load_raw, "Load raw vibration timeseries"),
            PipelineStep("preprocess", "preprocessed", self._step_preprocess, "Resample and clean data"),
            PipelineStep("filter", "filtered", self._step_filter, "Remove bias from anemometers"),
        ]

    # Helpers -----------------------------------------------------------------
    def _spec(self):
        return self.context.config.resolve_dataset(self.dataset_name)

    def _infer_format(self, path: Path, declared: str) -> str:
        if declared and declared != "auto":
            return declared.lower()
        suffix = path.suffix.lstrip(".")
        return suffix.lower() if suffix else "csv"

    def _load_dataset(self) -> pd.DataFrame:
        spec = self._spec()
        fmt = self._infer_format(spec.path, spec.load.format)
        opts = spec.load.params or {}
        if fmt in {"xls", "xlsx", "xlsm", "excel"}:
            return pd.read_excel(spec.path, **opts)
        if fmt == "csv":
            return pd.read_csv(spec.path, **opts)
        if fmt in {"parquet", "pq"}:
            return pd.read_parquet(spec.path, **opts)
        raise ValueError(f"Formato de dataset no soportado: {fmt}")

    def _cache_params(self, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        params = {"dataset": self.dataset_name, "resample": self.resample_rule}
        params.update(self.metadata)
        if extra:
            params.update(extra)
        return params

    def _cache_load(self, name: str, params: dict[str, Any]) -> pd.DataFrame | None:
        try:
            return self.context.cache.load_dataframe(name, params, namespace=self.cache_namespace)
        except ArtifactNotFound:
            return None

    def _cache_save(self, name: str, params: dict[str, Any], df: pd.DataFrame) -> PipelineArtifact:
        path = self.context.cache.save_dataframe(name, params, df, namespace=self.cache_namespace)
        return PipelineArtifact(name=name, path=path, description=name)

    def _artifact_from_cache(self, name: str, params: dict[str, Any]) -> PipelineArtifact:
        key = self.context.cache.key(name, params)
        path = self.context.cache.path_for(key, self.cache_namespace)
        return PipelineArtifact(name=name, path=path, description=name)

    def _dataframe_to_markdown(self, df: pd.DataFrame) -> str:
        try:
            return df.to_markdown()
        except Exception:
            return df.to_string()

    def _config_block(self) -> dict[str, Any] | None:
        if isinstance(self.legacy_config, dict):
            return self.legacy_config.get("vibraciones")
        return None

    def _root_path(self) -> Path | None:
        if isinstance(self.legacy_config, dict) and "root_path" in self.legacy_config:
            return Path(self.legacy_config["root_path"])
        return getattr(self.context.config, "root_path", None)

    def _flatten_timestamps(self) -> dict[str, str]:
        cfg = self.legacy_config or {}
        timestamps = cfg.get("timestamps", {}) if isinstance(cfg, dict) else {}
        if not isinstance(timestamps, dict):
            return {}
        flattened: dict[str, str] = {}
        for key, value in timestamps.items():
            if isinstance(value, dict):
                flattened.update(value)
            else:
                flattened[key] = value
        return flattened

    def _band_edges(self, vib_cfg: dict[str, Any] | None) -> list[float]:
        if not vib_cfg:
            return DEFAULT_BAND_EDGES
        edges = vib_cfg.get("band_edges")
        if isinstance(edges, (list, tuple)) and len(edges) >= 2:
            return [float(edge) for edge in edges]
        return DEFAULT_BAND_EDGES

    def _vibration_path(self, vib_cfg: dict[str, Any], root_path: Path) -> Path | None:
        rel = vib_cfg.get("path")
        if not rel:
            return None
        return (root_path / rel).resolve()

    def _variador_path(self, vib_cfg: dict[str, Any], root_path: Path) -> Path | None:
        rel = vib_cfg.get("path_variador")
        if not rel:
            return None
        return (root_path / rel).resolve()

    def _band_columns(self, edges: list[float]) -> list[str]:
        labels: list[str] = []
        for low, high in zip(edges[:-1], edges[1:]):
            if low.is_integer():
                low_str = f"{int(low)}"
            else:
                low_str = f"{low}"
            if high.is_integer():
                high_str = f"{int(high)}"
            else:
                high_str = f"{high}"
            labels.append(f"{low_str}-{high_str}Hz")
        return labels

    def _build_energy_dataframe(
        self,
        files: list[str],
        *,
        file_prefix: str,
        freq_col: str,
        value_col: str,
        vibration_path: str,
        band_edges: list[float],
        timestamps: dict[str, str],
    ) -> pd.DataFrame:
        if not files:
            return pd.DataFrame()
        data_dict = z_io.load_vibration_files(files, file_prefix, freq_col, value_col, vibration_path)
        if not data_dict:
            return pd.DataFrame()
        velocities, energies = processing.process_vibration_data(
            data_dict,
            freq_col,
            value_col,
            band_edges,
            timestamps,
        )
        if energies.size == 0:
            return pd.DataFrame()
        columns = self._band_columns(band_edges)
        records: list[dict[str, Any]] = []
        for idx, condition in enumerate(velocities):
            code = int(condition)
            label = CONDITION_MAP.get(str(code), str(code))
            record = {
                "condition_code": code,
                "condition_label": label,
                "timestamp_range": timestamps.get(label, ""),
            }
            for col, value in zip(columns, energies[idx]):
                record[col] = float(value)
            records.append(record)
        return pd.DataFrame.from_records(records)

    def _ensure_processed_dir(self, force: bool) -> None:
        vib_cfg = self._config_block()
        root_path = self._root_path()
        if not vib_cfg or root_path is None:
            return
        vibration_path = self._vibration_path(vib_cfg, root_path)
        if vibration_path is None or not vibration_path.exists():
            return
        processed_rel = vib_cfg.get("processed_dir", "vibraciones")
        target_path = (root_path / processed_rel).resolve()
        target_path.mkdir(parents=True, exist_ok=True)

        inventory_path = target_path / "inventario.json"
        speed_output = target_path / "energias_velocidad.csv"
        accel_output = target_path / "energias_aceleracion.csv"
        variador_output = target_path / "variador_resumen.csv"

        existing = all(
            path.exists()
            for path in (inventory_path, speed_output, accel_output, variador_output)
        )
        if existing and not force:
            self._processed_dir = target_path
            return

        vibration_root = str(vibration_path)
        if not vibration_root.endswith(os.sep):
            vibration_root += os.sep
        file_names = [
            entry.name
            for entry in vibration_path.iterdir()
            if entry.is_file() and entry.suffix.lower() == ".csv"
        ]
        speed_files = sorted([name for name in file_names if "speed" in name.lower()])
        accel_files = sorted([name for name in file_names if "accel" in name.lower()])
        timestamps = self._flatten_timestamps()
        band_edges = self._band_edges(vib_cfg)

        speed_df = self._build_energy_dataframe(
            speed_files,
            file_prefix="speed",
            freq_col="freq",
            value_col="speed",
            vibration_path=vibration_root,
            band_edges=band_edges,
            timestamps=timestamps,
        )
        accel_df = self._build_energy_dataframe(
            accel_files,
            file_prefix="accel",
            freq_col="frec",
            value_col="amplitud",
            vibration_path=vibration_root,
            band_edges=band_edges,
            timestamps=timestamps,
        )
        if not speed_df.empty:
            speed_df.to_csv(speed_output, index=False)
        elif speed_output.exists():
            speed_output.unlink()
        if not accel_df.empty:
            accel_df.to_csv(accel_output, index=False)
        elif accel_output.exists():
            accel_output.unlink()

        variador_path = self._variador_path(vib_cfg, root_path)
        if variador_path and variador_path.exists():
            variador_root = str(variador_path)
            if not variador_root.endswith(os.sep):
                variador_root += os.sep
            (
                velocidades,
                tensiones,
                consumos,
                potencias,
                frecuencias,
                rpms,
            ) = z_io.load_variador_files(variador_root)
            if velocidades:
                variador_df = pd.DataFrame(
                    {
                        "velocidad_pct": velocidades,
                        "tension": tensiones,
                        "consumo": consumos,
                        "potencia": potencias,
                        "frecuencia": frecuencias,
                        "rpm": rpms,
                    }
                )
                variador_df.to_csv(variador_output, index=False)
        self._processed_dir = target_path
        inventory = {
            "speed_files": speed_files,
            "accel_files": accel_files,
            "band_edges": band_edges,
            "timestamps": timestamps,
        }
        with inventory_path.open("w", encoding="utf-8") as handler:
            json.dump(inventory, handler, ensure_ascii=False, indent=2)

    # Steps -------------------------------------------------------------------
    def _step_load_raw(self, _: BasePipeline, force: bool) -> PipelineArtifact:
        params = self._cache_params()
        cached = None if force else self._cache_load("raw", params)
        if cached is None:
            df = self._load_dataset()
            self._frames["raw"] = df
            return self._cache_save("raw", params, df)
        self._frames["raw"] = cached
        return self._artifact_from_cache("raw", params)

    def _step_preprocess(self, _: BasePipeline, force: bool) -> PipelineArtifact:
        params = self._cache_params({"step": "preprocess"})
        cached = None if force else self._cache_load("preprocessed", params)
        if cached is None:
            raw = self._frames.get("raw")
            if raw is None:
                raw = self._cache_load("raw", self._cache_params())
            if raw is None:
                raw = self._load_dataset()
            prepared = processing.prepare_timeseries(raw, self.resample_rule)
            self._frames["preprocessed"] = prepared
            return self._cache_save("preprocessed", params, prepared)
        self._frames["preprocessed"] = cached
        return self._artifact_from_cache("preprocessed", params)

    def _step_filter(self, _: BasePipeline, force: bool) -> PipelineArtifact:
        params = self._cache_params({"step": "filtered"})
        cached = None if force else self._cache_load("filtered", params)
        if cached is None:
            preprocessed = self._frames.get("preprocessed")
            if preprocessed is None:
                preprocessed = self._cache_load("preprocessed", self._cache_params({"step": "preprocess"}))
            if preprocessed is None:
                raise RuntimeError("No hay datos preprocesados disponibles; ejecuta el paso 'preprocess' primero.")
            filtered = processing.filter_anemometers(preprocessed, self.sample_time)
            self._frames["filtered"] = filtered
            return self._cache_save("filtered", params, filtered)
        self._frames["filtered"] = cached
        return self._artifact_from_cache("filtered", params)

    # Reporting ---------------------------------------------------------------
    def build_report(self, output_path: str | None = None) -> ReportBuilder:
        """Create a Markdown report summarizing the processed datasets."""
        if "filtered" not in self._frames:
            self.run()
        filtered = self._frames["filtered"]
        builder = ReportBuilder(
            title=f"Informe de vibraciones - {self.context.config.name}",
            author="VibrationPipeline",
        )
        builder.add_section("Resumen estadístico", self._dataframe_to_markdown(filtered.describe()))
        builder.add_section("Columnas disponibles", ", ".join(filtered.columns))
        if output_path:
            builder.write(output_path)
        return builder

    def run(self, force: bool = False) -> dict[str, PipelineArtifact]:
        self._ensure_processed_dir(force)
        if not self.dataset_available:
            return {}
        return super().run(force)

    def get_dataframe(self, stage: str = "filtered", copy: bool = True) -> pd.DataFrame:
        """Return a dataframe for the requested stage (raw, preprocessed, filtered)."""
        if stage not in self._frames:
            self.run()
        if stage not in self._frames:
            raise KeyError(f"No hay datos disponibles para la etapa '{stage}'.")
        frame = self._frames[stage]
        return frame.copy(deep=True) if copy else frame

    def processed_directory(self) -> Path | None:
        """Return the directory where gemelo vibration artifacts are stored."""
        return self._processed_dir
