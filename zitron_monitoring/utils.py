"""Utility helpers used across the ZITRON monitoring pipeline."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# Mapa de condiciones de velocidad para procesamiento de vibraciones
CONDITION_MAP = {
    '-100': 'Inverso 100%', '-90': 'Inverso 90%', '-80': 'Inverso 80%', '-70': 'Inverso 70%',
    '-60': 'Inverso 60%', '-50': 'Inverso 50%', '-40': 'Inverso 40%', '-25': 'Inverso 25%',
    '25': 'Directo 25%', '40': 'Directo 40%', '50': 'Directo 50%', '60': 'Directo 60%',
    '70': 'Directo 70%', '80': 'Directo 80%', '90': 'Directo 90%', '100': 'Directo 100%'
}


def contains_substring(strings: Sequence[str], token: str) -> list[str]:
    """Return the elements from *strings* that contain *token*."""
    return [value for value in strings if token in value]

def find_first_activation(datos: pd.DataFrame, fan_id: str, start_index: int) -> int:
    """Return the first index where the jet speed for *fan_id* exceeds 5."""
    column = f"Velocidad\nJet-00{fan_id}"
    mask = datos.loc[start_index:, column] > 5
    return int(mask.idxmax()) if mask.any() else 0

def find_last_activation(datos: pd.DataFrame, fan_id: str, start_index: int) -> int:
    """Return the first index where the jet speed for *fan_id* drops below or equal to 5."""
    column = f"Velocidad\nJet-00{fan_id}"
    mask = datos.loc[start_index:, column] <= 5
    return int(mask.idxmax()) if mask.any() else len(datos)

def _resolve_factor(factors: dict[str, tuple[float, float]], column: str) -> tuple[float, float]:
    key = column[:-5]
    if key in factors:
        return factors[key]
    if column in factors:
        return factors[column]
    raise KeyError(f"No hay factores definidos para la columna '{column}'.")

def parse_time_to_datetime(range_str):
    # tomar sólo el inicio del rango "MM:SS-MM:SS"
    start = range_str.split('-')[0].strip()
    mins, secs = map(int, start.split(':'))
    base = datetime(2025, 1, 1)
    return base + timedelta(minutes=mins, seconds=secs)

def scale_columns_01(
    df: pd.DataFrame,
    columns: Iterable[str],
    factors: dict[str, tuple[float, float]],
    epsilon: float = 1e-4,
) -> None:
    """Scale selected *columns* to the range [0, 1] using *factors*."""
    for column in columns:
        low, high = _resolve_factor(factors, column)
        span = high - low
        df[column] = df[column] - low
        if abs(span) < epsilon:
            df[column] = 0.0
            continue
        df[column] /= span

def scale_columns_factor(df: pd.DataFrame, columns: Iterable[str], factors: dict[str, tuple[float, float]], epsilon: float = 1e-4) -> None:
    """Scale selected *columns* by the maximum absolute factor in *factors*."""
    for column in columns:
        low, high = _resolve_factor(factors, column)
        df[column] /= epsilon + max(abs(high), abs(low))

def drop_variables(strings: Sequence[str], patterns: Iterable[str]) -> list[str]:
    """Return strings that do not contain any of the *patterns*."""
    return [value for value in strings if not any(pattern in value for pattern in patterns)]

def select_variables(strings: Sequence[str], patterns: Iterable[str]) -> list[str]:
    """Return strings that contain at least one of the *patterns*."""
    return [value for value in strings if any(pattern in value for pattern in patterns)]

def contiene_cadena(lista_strings: Sequence[str], identificador: str) -> list[str]:
    """Alias en castellano de :func:`contains_substring`."""
    return contains_substring(lista_strings, identificador)

def busca_primero(datos: pd.DataFrame, identificador: str, inicio: int) -> int:
    """Alias en castellano de :func:`find_first_activation`."""
    return find_first_activation(datos, identificador, inicio)

def busca_ultimo(datos: pd.DataFrame, identificador: str, inicio: int) -> int:
    """Alias en castellano de :func:`find_last_activation`."""
    return find_last_activation(datos, identificador, inicio)

def elimina_variables(lista: Sequence[str], patrones: Iterable[str]) -> list[str]:
    """Alias en castellano de :func:`drop_variables`."""
    return drop_variables(lista, patrones)

def extrae_variables(lista: Sequence[str], patrones: Iterable[str]) -> list[str]:
    """Alias en castellano de :func:`select_variables`."""
    return select_variables(lista, patrones)

__all__ = [
    "CONDITION_MAP",
    "contains_substring",
    "drop_variables",
    "find_first_activation",
    "find_last_activation",
    "parse_time_to_datetime",
    "scale_columns_01",
    "scale_columns_factor",
    "select_variables",
    "contiene_cadena",
    "busca_primero",
    "busca_ultimo",
    "elimina_variables",
    "extrae_variables",
]
