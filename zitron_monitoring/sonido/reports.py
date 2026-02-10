"""Reporting helpers for interaction analysis."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from .interaction import (
    InteractionConfig,
    InteractionResult,
    compare_direct_vs_inverse,
    summarize_interaction,
)


def generate_interaction_report(
    interaction_results: Sequence[InteractionResult],
    tonal_df: pd.DataFrame | None,
    agg_global: pd.DataFrame | None,
    *,
    config: InteractionConfig | None = None,
    threshold: float | None = None,
) -> str:
    """Render a multiline textual summary similar to the exploratory notebook."""
    if threshold is None:
        threshold = config.delta_band_threshold if config else 2.0
    lines: list[str] = []
    lines.append("=" * 80)
    lines.append("RESUMEN DE INTERACCIÓN")
    lines.append("=" * 80)
    highlights = summarize_interaction(interaction_results, threshold)
    for result, highlight in zip(interaction_results, highlights):
        lines.append("")
        lines.append("─" * 80)
        lines.append(f"CONDICIÓN: {result.speed}% - {result.direction.upper()}")
        lines.append("─" * 80)
        lines.append("📊 ΔL GLOBAL:")
        lines.append(f"   • Pareja cercana (2vent vs 2×1vent): {result.delta_2vent_global:+.2f} dB")
        lines.append(f"   • Todas vs parejas (4vent vs 2vent+2ventalej): {result.delta_4vent_global:+.2f} dB")
        bands = highlight["significant_bands"]
        if bands:
            lines.append("🔊 Bandas con interacción significativa (|ΔL| > %.1f dB):" % threshold)
            for freq, delta in bands:
                lines.append(f"   • {freq:.0f} Hz: {delta:+.2f} dB")
        freqs = result.freqs
        low_mask = freqs < 250
        mid_mask = (freqs >= 250) & (freqs < 1000)
        high_mask = freqs >= 1000
        lines.append("📈 ΔL promedio por rango (4vent vs predicción):")
        if np.any(low_mask):
            lines.append(f"   • Bajas (<250 Hz): {np.mean(result.delta_4vent_bands[low_mask]):+.2f} dB")
        if np.any(mid_mask):
            lines.append(f"   • Medias (250-1k Hz): {np.mean(result.delta_4vent_bands[mid_mask]):+.2f} dB")
        if np.any(high_mask):
            lines.append(f"   • Altas (>1k Hz): {np.mean(result.delta_4vent_bands[high_mask]):+.2f} dB")
    lines.append("")
    lines.append("=" * 80)
    lines.append("COMPARACIÓN DIRECTO VS INVERSO")
    lines.append("=" * 80)
    for comp in compare_direct_vs_inverse(interaction_results):
        lines.append(f"{comp['speed']}% velocidad:")
        lines.append(f"  • ΔL 4vent directo: {comp['directo']:+.2f} dB")
        lines.append(f"  • ΔL 4vent inverso: {comp['inverso']:+.2f} dB")
        lines.append(f"  • Diferencia (Inv - Dir): {comp['diff_global']:+.2f} dB")
        if comp["max_band_freq"] is not None:
            lines.append(
                f"  • Mayor gap de banda: {comp['max_band_freq']:.0f} Hz ({comp['max_band_delta']:+.2f} dB)"
            )
    if tonal_df is not None and not tonal_df.empty:
        lines.append("")
        lines.append("=" * 80)
        lines.append("ANÁLISIS DE TONALES")
        lines.append("=" * 80)
        harmonics = sorted(tonal_df["expected_freq"].unique())
        for freq in harmonics:
            subset = tonal_df[tonal_df["expected_freq"] == freq]
            pivot = subset.groupby(["config", "speed"])["magnitude_db"].mean().unstack()
            lines.append(f"🎵 {freq:.0f} Hz ({len(subset)} detecciones)")
            lines.append(pivot.round(1).fillna("-").to_string())
            lines.append("")
    if agg_global is not None and not agg_global.empty:
        lines.append("=" * 80)
        lines.append("NIVELES GLOBALES POR CONFIGURACIÓN")
        lines.append("=" * 80)
        lines.append(agg_global.to_string())
    return "\n".join(lines).strip()


__all__ = ["generate_interaction_report"]
