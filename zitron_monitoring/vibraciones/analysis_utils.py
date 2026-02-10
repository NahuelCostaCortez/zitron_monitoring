"""Utilidades compartidas para el análisis de datos de vibraciones."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd

import zitron_monitoring.vibraciones.models as z_models
import zitron_monitoring.vibraciones.processing as z_processing


@dataclass
class LaneContext:
    """Agrupa los elementos necesarios para representar un tramo de ventiladores."""

    subset: pd.DataFrame
    fechas: pd.Series
    model: dict[str, np.ndarray]
    ventiladores: list[str]
    anemometros: list[str]
    grupos: dict[str, list[str]]


def ensure_list(value: Any | None) -> list[Any]:
    """Normaliza cualquier entrada a lista."""

    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _normalize_fan_label(raw: str | None) -> str:
    if raw is None:
        return ""
    text = str(raw).strip()
    if not text:
        return ""
    text = text.replace("jet-", "JET-").replace("Jet-", "JET-").replace("Jet", "JET").upper()
    if text.startswith("JET-"):
        return text
    clean = text.replace("JET", "").replace("-", "")
    digits = ''.join(ch for ch in clean if ch.isdigit()) or "000"
    suffix = clean[len(digits):]
    digits = digits.zfill(3)
    return f"JET-{digits}{suffix}"


def build_two_lane_context(lane_cfg: dict[str, Any], datos_filtrados: pd.DataFrame, ranges: dict[str, Iterable[int]], sample_time: float) -> LaneContext | None:
    """Construye el contexto de un tramo de dos ventiladores."""

    if not lane_cfg:
        return None
    rango = lane_cfg.get("rango") or lane_cfg.get("range")
    if rango is None:
        raise ValueError("El tramo de dos ventiladores necesita 'rango'.")
    if rango not in ranges:
        raise KeyError(f"El rango '{rango}' no está definido en la configuración.")
    start, end = ranges[rango]
    subset = z_processing.slice_interval(datos_filtrados, start, end)
    vents = ensure_list(lane_cfg.get("ventiladores") or lane_cfg.get("fans"))
    anems = ensure_list(lane_cfg.get("anemometros") or lane_cfg.get("anemometers"))
    if len(vents) < 2 or len(anems) < 2:
        raise ValueError("Se requieren 2 ventiladores y 2 anemómetros.")
    model = z_models.fit_ane_2v(subset, vents[0], vents[1], anems[0], anems[1], sample_time)
    return LaneContext(
        subset=subset,
        fechas=subset["Fecha"],
        model=model,
        ventiladores=vents,
        anemometros=anems,
        grupos=z_processing.default_groups(vents, anems),
    )


def build_four_lane_context(lane_cfg: dict[str, Any], datos_filtrados: pd.DataFrame, ranges: dict[str, Iterable[int]], sample_time: float) -> LaneContext | None:
    """Construye el contexto de un tramo de cuatro ventiladores."""

    if not lane_cfg:
        return None
    rango = lane_cfg.get("rango") or lane_cfg.get("range")
    if rango is None:
        raise ValueError("El tramo de cuatro ventiladores necesita 'rango'.")
    if rango not in ranges:
        raise KeyError(f"El rango '{rango}' no está definido en la configuración.")
    start, end = ranges[rango]
    subset = z_processing.slice_interval(datos_filtrados, start, end)
    vents = ensure_list(lane_cfg.get("ventiladores") or lane_cfg.get("fans"))
    anems = ensure_list(lane_cfg.get("anemometros") or lane_cfg.get("anemometers"))
    if len(vents) < 4 or len(anems) < 2:
        raise ValueError("Se requieren 4 ventiladores y 2 anemómetros.")
    model = z_models.fit_ane_4v(
        subset,
        vents[0],
        vents[1],
        vents[2],
        vents[3],
        anems[0],
        anems[1],
        sample_time,
    )
    return LaneContext(
        subset=subset,
        fechas=subset["Fecha"],
        model=model,
        ventiladores=vents,
        anemometros=anems,
        grupos=z_processing.default_groups(vents, anems),
    )


def fan_type_lookup(two_cfgs: Iterable[dict[str, Any]] | dict[str, Any] | None, four_cfgs: Iterable[dict[str, Any]] | dict[str, Any] | None) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for lane in ensure_list(two_cfgs):
        for fan in ensure_list(lane.get("ventiladores") or lane.get("fans")):
            label = _normalize_fan_label(fan)
            if label:
                mapping[label] = "two"
    for lane in ensure_list(four_cfgs):
        for fan in ensure_list(lane.get("ventiladores") or lane.get("fans")):
            label = _normalize_fan_label(fan)
            if label:
                mapping[label] = "four"
    return mapping


def vibration_column_name(ventilator_id: str) -> str:
    return f"Velocidad\nJet-{ventilator_id}"


def extract_ventilator_id(sheet_name: str) -> str:
    return sheet_name.split('-', 1)[1] if '-' in sheet_name else sheet_name


def suggest_comparison_pair(sheet_names: list[str], fan_type_map: dict[str, str]) -> tuple[str | None, str | None]:
    if len(sheet_names) < 2:
        return (None, None)
    for idx, primary in enumerate(sheet_names):
        tag = fan_type_map.get(primary)
        if not tag:
            continue
        for candidate in sheet_names[idx + 1:]:
            if fan_type_map.get(candidate) == tag:
                return primary, candidate
    return (sheet_names[0], sheet_names[1])
