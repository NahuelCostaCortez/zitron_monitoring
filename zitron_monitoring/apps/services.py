"""Public services that wrap pipelines for UI layers (dashboards, CLI, reports)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from ..core import ArtifactCache, CampaignConfig, PipelineContext
from ..constants import ACOUSTIC_SONOMETER_DATASET, VIBRATIONS_DATASET
from ..sonido.pipeline import AcousticPipeline
from ..vibraciones.pipeline import VibrationPipeline


class MonitoringService:
    """Factory that instantiates domain services using shared context."""

    def __init__(self, campaign: CampaignConfig, cache_dir: str | Path | None = None) -> None:
        self.campaign = campaign
        if cache_dir is None:
            cache_dir = campaign.root_path
        cache_path = Path(cache_dir)
        cache_path.mkdir(parents=True, exist_ok=True)
        cache = ArtifactCache(cache_path)
        logger = logging.getLogger("zitron.monitoring")
        logger.setLevel(logging.INFO)
        self.context = PipelineContext(config=campaign, cache=cache, logger=logger)

    def vibrations(
        self,
        *,
        dataset_name: str = VIBRATIONS_DATASET,
        resample_rule: str,
        sample_time: float,
        metadata: dict[str, Any] | None = None,
        legacy_config: dict[str, Any] | None = None,
    ) -> VibrationPipeline:
        return VibrationPipeline(
            self.context,
            dataset_name=dataset_name,
            resample_rule=resample_rule,
            sample_time=sample_time,
            metadata=metadata,
            legacy_config=legacy_config,
        )

    def acoustics(
        self,
        *,
        dataset_name: str = ACOUSTIC_SONOMETER_DATASET,
        puntos_trabajo: dict[str, str] | None = None,
        metadata: dict[str, Any] | None = None,
        sound_config: dict[str, Any] | None = None,
        legacy_config: dict[str, Any] | None = None,
    ) -> AcousticPipeline:
        return AcousticPipeline(
            self.context,
            dataset_name=dataset_name,
            puntos_trabajo=puntos_trabajo,
            metadata=metadata,
            sound_config=sound_config,
            legacy_config=legacy_config,
        )
