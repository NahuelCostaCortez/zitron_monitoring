"""Acoustic analysis pipeline for sonic experiments."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import pandas as pd

from ..core import BasePipeline, PipelineArtifact, PipelineStep
from ..core.caching import ArtifactNotFound
from ..reporting import ReportBuilder
from . import processing as sonido_processing


class AcousticPipeline(BasePipeline):
    """Pipeline dedicado a normalizar y resumir mediciones acústicas."""

    def __init__(
        self,
        context,
        *,
        dataset_name: str | None = None,
        puntos_trabajo: dict[str, str] | None = None,
        cache_namespace: str = "sonido",
        metadata: dict[str, Any] | None = None,
        sound_config: dict[str, Any] | None = None,
        legacy_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(context)
        self.dataset_name = dataset_name
        self.puntos_trabajo = puntos_trabajo or {}
        self.cache_namespace = cache_namespace
        self.metadata = metadata or {}
        self._frames: dict[str, pd.DataFrame] = {}
        self.legacy_config = legacy_config
        self.sound_config = sound_config or (legacy_config.get("sonido") if legacy_config else None)
        self._processed_dir: Path | None = None
        campaign = getattr(context, "config", None)
        if campaign and dataset_name:
            self.dataset_available = dataset_name in campaign.datasets
        else:
            self.dataset_available = False

    def steps(self) -> list[PipelineStep]:
        if not self.dataset_available:
            return []
        return [
            PipelineStep("load_raw", "raw", self._step_load_raw),
            PipelineStep("reshape", "long_format", self._step_reshape),
            PipelineStep("summaries", "summaries", self._step_summaries),
        ]

    # Helpers -----------------------------------------------------------------
    def _spec(self):
        if not self.dataset_available or not self.dataset_name:
            raise KeyError("No hay dataset registrado para acústica en esta campaña.")
        return self.context.config.resolve_dataset(self.dataset_name)

    def _infer_format(self, path: Path, declared: str) -> str:
        if declared and declared != "auto":
            return declared.lower()
        suffix = path.suffix.lstrip(".")
        return suffix.lower() if suffix else "excel"

    def _load_dataset(self) -> pd.DataFrame:
        if not self.dataset_available:
            raise RuntimeError("No existe dataset acústico para cargar.")
        spec = self._spec()
        fmt = self._infer_format(spec.path, spec.load.format)
        opts = spec.load.params or {}
        if fmt in {"xls", "xlsx", "xlsm", "excel"}:
            return pd.read_excel(spec.path, **opts)
        if fmt == "csv":
            return pd.read_csv(spec.path, **opts)
        raise ValueError(f"Formato '{fmt}' no soportado para datos acústicos.")

    def _cache_params(self, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        params = {"dataset": self.dataset_name}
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

    def _ensure_processed_dir(self, force: bool) -> None:
        if not self.legacy_config or not self.sound_config:
            return

        root_path = Path(self.legacy_config["root_path"])
        base_rel = self.sound_config.get("path", "")
        base_path = root_path / base_rel
        target_rel = self.sound_config.get("processed_dir", "sonido")
        target_path = root_path / target_rel
        base_str = str(base_path)
        if not base_str.endswith(os.sep):
            base_str = base_str + os.sep
        sonido_processing.process_save_audio_data(
            self.legacy_config,
            base_str,
            str(target_path),
            force=force,
        )
        self._processed_dir = target_path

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

    def _step_reshape(self, _: BasePipeline, force: bool) -> PipelineArtifact:
        params = self._cache_params({"step": "reshape"})
        cached = None if force else self._cache_load("long_format", params)
        if cached is None:
            raw = self._frames.get("raw")
            if raw is None:
                raw = self._cache_load("raw", self._cache_params())
            if raw is None:
                raise RuntimeError("No se pudieron cargar los datos acústicos.")
            try:
                reshaped = sonido_processing.process_sonometer_dataframe(raw)
            except ValueError as exc:
                logging.warning("No se pudo procesar el sonómetro: %s", exc)
                reshaped = pd.DataFrame(columns=["Time", "Freq", "dB"])
            self._frames["long_format"] = reshaped
            return self._cache_save("long_format", params, reshaped)
        self._frames["long_format"] = cached
        return self._artifact_from_cache("long_format", params)

    def _step_summaries(self, _: BasePipeline, force: bool) -> PipelineArtifact:
        params = self._cache_params({"step": "summaries"})
        cached = None if force else self._cache_load("summaries", params)
        if cached is None:
            reshaped = self._frames.get("long_format")
            if reshaped is None:
                reshaped = self._cache_load("long_format", self._cache_params({"step": "reshape"}))
            if reshaped is None:
                raise RuntimeError("No existe el dataset en formato largo.")
            if reshaped.empty:
                summaries = pd.DataFrame(columns=["Freq", "dB_mean", "dB_max", "dB_min"])
            else:
                summaries = reshaped.groupby("Freq").agg({"dB": ["mean", "max", "min"]})
                summaries.columns = ["dB_mean", "dB_max", "dB_min"]
                summaries = summaries.reset_index()
            self._frames["summaries"] = summaries
            return self._cache_save("summaries", params, summaries)
        self._frames["summaries"] = cached
        return self._artifact_from_cache("summaries", params)

    # Reporting ---------------------------------------------------------------
    def build_report(self, output_path: str | None = None) -> ReportBuilder:
        if "summaries" not in self._frames:
            self.run()
        summaries = self._frames["summaries"]
        builder = ReportBuilder(
            title=f"Informe acústico - {self.context.config.name}",
            author="AcousticPipeline",
        )
        builder.add_section("Resumen de bandas", self._dataframe_to_markdown(summaries.head()))
        if output_path:
            builder.write(output_path)
        return builder

    def run(self, force: bool = False) -> dict[str, PipelineArtifact]:
        self._ensure_processed_dir(force)
        return super().run(force)

    def get_dataframe(self, stage: str = "long_format", copy: bool = True) -> pd.DataFrame:
        if stage not in self._frames:
            self.run()
        if stage not in self._frames:
            raise KeyError(f"No hay datos disponibles para la etapa '{stage}'.")
        df = self._frames[stage]
        return df.copy(deep=True) if copy else df

    def processed_directory(self) -> Path | None:
        return self._processed_dir
