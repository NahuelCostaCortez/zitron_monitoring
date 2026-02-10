#!/usr/bin/env python3
"""Procesa y cachea los datos de una campaña (vibraciones, sonido o ambos)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from zitron_monitoring.apps import MonitoringService
from zitron_monitoring.constants import (
    ACOUSTIC_SONOMETER_DATASET,
    VIBRATIONS_DATASET,
)
from zitron_monitoring.io import (
    build_campaign_from_config,
    load_campaign_config,
)

DOMAINS = ("vibraciones", "sonido")
DOMAIN_ALIASES = {
    "vibraciones": "vibraciones",
    "vibrations": "vibraciones",
    "sonido": "sonido",
    "sound": "sonido",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generar artefactos procesados para una campaña.")
    parser.add_argument("--config", required=True, help="Ruta al archivo YAML de configuración.")
    parser.add_argument(
        "--domains",
        nargs="+",
        choices=(*DOMAIN_ALIASES.keys(), "all"),
        default=["all"],
        help="Dominios a procesar (por defecto todos).",
    )
    parser.add_argument(
        "--cache-dir",
        help="Directorio donde guardar la cache de artefactos (por defecto <root_path>).",
    )
    parser.add_argument("--force", action="store_true", help="Rehace los pasos aunque existan artefactos previos.")
    return parser.parse_args()


def _selected_domains(values: list[str]) -> set[str]:
    normalized: set[str] = set()
    for value in values:
        key = value.lower()
        if key == "all":
            return set(DOMAINS)
        if key not in DOMAIN_ALIASES:
            raise ValueError(f"Dominio desconocido: {value}")
        normalized.add(DOMAIN_ALIASES[key])
    return normalized


def _ensure_cache_dir(args_cache: str | None, root_path: Path) -> Path:
    if args_cache:
        cache_dir = Path(args_cache)
    else:
        cache_dir = root_path
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def process_vibrations(service: MonitoringService, config: dict, force: bool) -> None:
    vib_cfg = config.get("vibraciones")
    if not vib_cfg:
        print("⚠️  La configuración no contiene el bloque 'vibraciones'. Se omite este dominio.")
        return

    campaign = getattr(service, "campaign", None)
    if not campaign or VIBRATIONS_DATASET not in campaign.datasets:
        print("ℹ️  No hay dataset de series temporales registrado; se procesarán únicamente los artefactos de gemelo.")

    sample_time = float(vib_cfg.get("muestreo", 1.0))
    resample_seconds = int(vib_cfg.get("remuestreo", vib_cfg.get("muestreo", 1)))
    resample_rule = f"{resample_seconds}s"

    pipeline = service.vibrations(
        dataset_name=VIBRATIONS_DATASET,
        resample_rule=resample_rule,
        sample_time=sample_time,
        metadata={"config": vib_cfg.get("datos", "unknown")},
        legacy_config=config,
    )
    pipeline.run(force=force)
    cache_msg = "✅ Vibraciones procesadas y cacheadas."
    if not getattr(pipeline, "dataset_available", False):
        processed_dir = pipeline.processed_directory()
        extra = f" Artefactos gemelo disponibles en {processed_dir}." if processed_dir else ""
        cache_msg = f"✅ Artefactos de vibraciones generados.{extra}"
    print(cache_msg)


def process_sound(service: MonitoringService, config: dict, force: bool) -> None:
    sound_cfg = config.get("sonido")
    if not sound_cfg:
        print("⚠️  La configuración no contiene el bloque 'sonido'. Se omite este dominio.")
        return

    puntos = config.get("timestamps", {})
    pipeline = service.acoustics(
        dataset_name=ACOUSTIC_SONOMETER_DATASET,
        puntos_trabajo=puntos,
        metadata={"config": sound_cfg.get("path", "")},
        sound_config=sound_cfg,
        legacy_config=config,
    )
    pipeline.run(force=force)
    print("✅ Sonido procesado y cacheado.")


def main() -> None:
    args = parse_args()
    config_path = Path(args.config)
    legacy_config = load_campaign_config(config_path)
    campaign = build_campaign_from_config(legacy_config, source_path=config_path)
    cache_dir = _ensure_cache_dir(args.cache_dir, Path(campaign.root_path))
    service = MonitoringService(campaign, cache_dir=cache_dir)

    domains = _selected_domains(args.domains)
    force = bool(args.force)

    if "vibraciones" in domains:
        process_vibrations(service, legacy_config, force)
    if "sonido" in domains:
        process_sound(service, legacy_config, force)

    print("🎯 Proceso completado.")


if __name__ == "__main__":
    main()
