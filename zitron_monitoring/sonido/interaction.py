"""Reusable analysis helpers for fan-pair acoustic interaction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence
import logging
import os
import re

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from . import processing as sonido_processing

LOGGER = logging.getLogger(__name__)

FILENAME_PATTERN = re.compile(r"^(\d?vent(?:alej)?)_(\d+)_(directo|inverso)_(\d+)\.csv$", re.IGNORECASE)


def energetic_average_db(db_values: np.ndarray | Sequence[float]) -> float:
    """Energy-average values in dB handling NaNs gracefully."""
    arr = np.asarray(db_values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return float("nan")
    linear_avg = np.mean(10 ** (arr / 10))
    return 10 * np.log10(linear_avg) if linear_avg > 0 else 0.0


def energetic_sum_db(*db_values: float) -> float:
    """Energy-sum multiple dB values (independent sources)."""
    linear_sum = sum(10 ** (db / 10) for db in db_values)
    return 10 * np.log10(linear_sum) if linear_sum > 0 else 0.0


@dataclass(frozen=True)
class InteractionConfig:
    """Configuration parameters for the interaction analysis."""

    rpm: float
    blades: int
    speeds: Sequence[int] = (50, 75, 100)
    directions: Sequence[str] = ("directo", "inverso")
    configs: Sequence[str] = ("1vent", "2vent", "2ventalej", "4vent")
    measurement_glob: str = "*.csv"
    ambient_filename: str = "ambiente.csv"
    harmonic_orders: int = 4
    tonal_tolerance_hz: float = 10.0
    tonal_prominence_db: float = 3.0
    tonal_distance_bins: int = 5
    delta_band_threshold: float = 2.0

    @property
    def rotation_frequency_hz(self) -> float:
        return self.rpm / 60.0

    @property
    def blade_pass_frequency(self) -> float:
        return self.rotation_frequency_hz * self.blades

    def harmonics(self) -> list[float]:
        base = self.blade_pass_frequency
        return [base * (order + 1) for order in range(self.harmonic_orders)]

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "InteractionConfig":
        speeds = data.get("speeds") or data.get("velocidades")
        directions = data.get("directions") or data.get("sentidos")
        configs = data.get("configs") or data.get("configuraciones")
        kwargs: dict[str, Any] = {
            "rpm": float(data["rpm"]),
            "blades": int(data["blades"]),
        }
        if speeds:
            kwargs["speeds"] = tuple(int(v) for v in speeds)
        if directions:
            kwargs["directions"] = tuple(str(v) for v in directions)
        if configs:
            kwargs["configs"] = tuple(str(v) for v in configs)
        for field_name in (
            "measurement_glob",
            "ambient_filename",
            "harmonic_orders",
            "tonal_tolerance_hz",
            "tonal_prominence_db",
            "tonal_distance_bins",
            "delta_band_threshold",
        ):
            if field_name in data:
                kwargs[field_name] = data[field_name]
        return cls(**kwargs)


@dataclass
class MeasurementRecord:
    config: str
    speed: int
    direction: str
    repetition: int
    filepath: Path
    data: pd.DataFrame


@dataclass
class InteractionResult:
    speed: int
    direction: str
    delta_2vent_global: float
    delta_4vent_global: float
    delta_2vent_bands: np.ndarray
    delta_4vent_bands: np.ndarray
    freqs: np.ndarray
    std_1vent: float
    std_2vent: float
    std_4vent: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "speed": self.speed,
            "direction": self.direction,
            "delta_2vent_global": self.delta_2vent_global,
            "delta_4vent_global": self.delta_4vent_global,
            "delta_2vent_bands": self.delta_2vent_bands,
            "delta_4vent_bands": self.delta_4vent_bands,
            "freqs": self.freqs,
            "std_1vent": self.std_1vent,
            "std_2vent": self.std_2vent,
            "std_4vent": self.std_4vent,
        }


class PairInteractionAnalyzer:
    """End-to-end orchestrator for interaction and tonal analyses."""

    def __init__(
        self,
        processed_dir: str | os.PathLike[str],
        config: InteractionConfig,
        *,
        raw_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        self.processed_dir = Path(processed_dir)
        self.raw_dir = Path(raw_dir) if raw_dir else None
        self.config = config
        self._records: list[MeasurementRecord] = []
        self._metrics: list[dict[str, Any]] = []
        self._agg_global: pd.DataFrame | None = None
        self._oct_spectra: dict[tuple[str, int, str], dict[str, Any]] = {}
        self._interaction_results: list[InteractionResult] = []
        self._tonal_df: pd.DataFrame | None = None

    @property
    def measurements(self) -> list[MeasurementRecord]:
        return self._records

    @property
    def metrics(self) -> list[dict[str, Any]]:
        return self._metrics

    @property
    def agg_global(self) -> pd.DataFrame | None:
        return self._agg_global

    @property
    def oct_spectra(self) -> dict[tuple[str, int, str], dict[str, Any]]:
        return self._oct_spectra

    @property
    def interaction_results(self) -> list[InteractionResult]:
        return self._interaction_results

    @property
    def tonal_dataframe(self) -> pd.DataFrame | None:
        return self._tonal_df

    def ensure_processed_files(self, force: bool = False) -> None:
        """Process raw ZMicro files if requested."""
        if not self.raw_dir:
            return
        target = self.processed_dir
        target.mkdir(parents=True, exist_ok=True)
        for filepath in Path(self.raw_dir).glob("*.csv"):
            dest = target / filepath.name
            if dest.exists() and not force:
                continue
            try:
                LOGGER.info("Procesando archivo ZMicro: %s", filepath.name)
                sonido_processing.process_and_save_zmicro_file(str(filepath), str(target))
            except Exception as exc:  # pragma: no cover - defensive
                LOGGER.warning("No se pudo procesar %s: %s", filepath.name, exc)

    def load_measurements(self) -> list[MeasurementRecord]:
        """Load processed CSV files into memory."""
        self.ensure_processed_files()
        records: list[MeasurementRecord] = []
        for filepath in sorted(self.processed_dir.glob(self.config.measurement_glob)):
            if filepath.name == self.config.ambient_filename:
                continue
            parsed = self._parse_filename(filepath.name)
            if not parsed:
                continue
            try:
                df = pd.read_csv(filepath)
            except Exception as exc:
                LOGGER.warning("No se pudo leer %s: %s", filepath, exc)
                continue
            records.append(
                MeasurementRecord(
                    config=parsed["config"],
                    speed=parsed["speed"],
                    direction=parsed["direction"],
                    repetition=parsed["repetition"],
                    filepath=filepath,
                    data=df,
                )
            )
        if not records:
            raise FileNotFoundError(f"No se encontraron mediciones en {self.processed_dir}")
        self._records = records
        return records

    def calculate_metrics(self) -> list[dict[str, Any]]:
        """Compute energetic metrics for every measurement."""
        if not self._records:
            self.load_measurements()
        metrics: list[dict[str, Any]] = []
        for record in self._records:
            df = record.data
            fft_db = df.get("FFT Magnitude (dB)")
            oct_freq = df.get("Third-Octave Frequency (Hz)")
            oct_db = df.get("Third-Octave Magnitude (dB)")
            if fft_db is None or oct_freq is None or oct_db is None:
                LOGGER.debug("Medición %s carece de columnas FFT/Octava esperadas", record.filepath.name)
                continue
            fft_clean = self._sanitize_series(fft_db)
            oct_freq_clean = self._sanitize_series(oct_freq)
            oct_db_clean = self._sanitize_series(oct_db)
            if (
                fft_clean.size == 0
                or oct_freq_clean.size == 0
                or oct_db_clean.size == 0
            ):
                continue
            min_len = min(oct_freq_clean.size, oct_db_clean.size)
            oct_freq_clean = oct_freq_clean[:min_len]
            oct_db_clean = oct_db_clean[:min_len]
            entry = {
                "config": record.config,
                "speed": record.speed,
                "direction": record.direction,
                "repetition": record.repetition,
                "db_global_fft": energetic_average_db(fft_clean),
                "db_global_oct": energetic_average_db(oct_db_clean),
                "oct_frequencies": oct_freq_clean,
                "oct_magnitudes": oct_db_clean,
            }
            metrics.append(entry)
        if not metrics:
            raise RuntimeError("No se pudieron calcular métricas energéticas")
        self._metrics = metrics
        return metrics

    def aggregate(self) -> tuple[pd.DataFrame, dict[tuple[str, int, str], dict[str, Any]]]:
        if not self._metrics:
            self.calculate_metrics()
        records = [
            {k: v for k, v in metric.items() if not isinstance(v, np.ndarray)}
            for metric in self._metrics
        ]
        metrics_df = pd.DataFrame(records)
        agg = (
            metrics_df.groupby(["config", "speed", "direction"])
            .agg({"db_global_oct": ["mean", "std", "count"]})
            .round(3)
        )
        agg.columns = ["db_mean", "db_std", "n_reps"]
        oct_spectra: dict[tuple[str, int, str], dict[str, Any]] = {}
        for metric in self._metrics:
            key = (metric["config"], metric["speed"], metric["direction"])
            oct_spectra.setdefault(key, {"freqs": metric["oct_frequencies"], "magnitudes": []})
            oct_spectra[key]["magnitudes"].append(metric["oct_magnitudes"])
        for key, payload in oct_spectra.items():
            mags = np.array(payload["magnitudes"])
            if mags.ndim != 2:
                continue
            linear_mean = np.mean(10 ** (mags / 10), axis=0)
            linear_mean = np.maximum(linear_mean, 1e-12)
            payload["mean_db"] = 10 * np.log10(linear_mean)
            with np.errstate(invalid="ignore"):
                payload["std_db"] = np.nanstd(mags, axis=0)
        self._agg_global = agg
        self._oct_spectra = oct_spectra
        return agg, oct_spectra

    def compute_interaction(self) -> list[InteractionResult]:
        if self._agg_global is None or not self._oct_spectra:
            self.aggregate()
        results: list[InteractionResult] = []
        for speed in self.config.speeds:
            for direction in self.config.directions:
                key_1 = ("1vent", speed, direction)
                key_2 = ("2vent", speed, direction)
                key_2far = ("2ventalej", speed, direction)
                key_4 = ("4vent", speed, direction)
                if not all(key in self._oct_spectra for key in (key_1, key_2, key_2far, key_4)):
                    continue
                try:
                    db_1 = self._agg_global.loc[key_1, "db_mean"]
                    db_2_measured = self._agg_global.loc[key_2, "db_mean"]
                    db_2_pred = energetic_sum_db(db_1, db_1)
                    delta_2 = float(db_2_measured - db_2_pred)
                    db_2_far = self._agg_global.loc[key_2far, "db_mean"]
                    db_4_measured = self._agg_global.loc[key_4, "db_mean"]
                    db_4_pred = energetic_sum_db(db_2_measured, db_2_far)
                    delta_4 = float(db_4_measured - db_4_pred)
                except KeyError:
                    continue
                spectra_1 = self._payload_series(key_1, "mean_db")
                spectra_2 = self._payload_series(key_2, "mean_db")
                spectra_2far = self._payload_series(key_2far, "mean_db")
                spectra_4 = self._payload_series(key_4, "mean_db")
                if any(s is None for s in (spectra_1, spectra_2, spectra_2far, spectra_4)):
                    continue

                common_idx = spectra_1.index.intersection(spectra_2.index)
                common_idx = common_idx.intersection(spectra_2far.index)
                common_idx = common_idx.intersection(spectra_4.index)
                if common_idx.empty:
                    continue
                oct_1 = spectra_1.loc[common_idx].values
                oct_2 = spectra_2.loc[common_idx].values
                oct_2_far = spectra_2far.loc[common_idx].values
                oct_4 = spectra_4.loc[common_idx].values
                oct_2_pred = 10 * np.log10(np.maximum(2 * 10 ** (oct_1 / 10), 1e-12))
                oct_4_pred = 10 * np.log10(
                    np.maximum(10 ** (oct_2 / 10) + 10 ** (oct_2_far / 10), 1e-12)
                )
                results.append(
                    InteractionResult(
                        speed=speed,
                        direction=direction,
                        delta_2vent_global=delta_2,
                        delta_4vent_global=delta_4,
                        delta_2vent_bands=oct_2 - oct_2_pred,
                        delta_4vent_bands=oct_4 - oct_4_pred,
                        freqs=common_idx.to_numpy(dtype=float),
                        std_1vent=float(self._agg_global.loc[key_1, "db_std"]),
                        std_2vent=float(self._agg_global.loc[key_2, "db_std"]),
                        std_4vent=float(self._agg_global.loc[key_4, "db_std"]),
                    )
                )
        self._interaction_results = results
        return results

    def detect_tonal_peaks(self) -> pd.DataFrame:
        if not self._records:
            self.load_measurements()
        expected_freqs = np.array(self.config.harmonics())
        tonal_entries: list[dict[str, Any]] = []
        for record in self._records:
            freqs = record.data.get("Frequency (Hz)")
            mags = record.data.get("FFT Magnitude (dB)")
            if freqs is None or mags is None:
                continue
            try:
                peaks, properties = find_peaks(
                    mags.values,
                    prominence=self.config.tonal_prominence_db,
                    distance=self.config.tonal_distance_bins,
                )
            except Exception as exc:
                LOGGER.debug("No se pudo detectar picos para %s: %s", record.filepath.name, exc)
                continue
            freq_values = freqs.values
            mag_values = mags.values
            for expected in expected_freqs:
                mask = np.abs(freq_values[peaks] - expected) < self.config.tonal_tolerance_hz
                if not np.any(mask):
                    continue
                idx = peaks[mask][np.argmax(mag_values[peaks][mask])]
                tonal_entries.append(
                    {
                        "config": record.config,
                        "speed": record.speed,
                        "direction": record.direction,
                        "repetition": record.repetition,
                        "expected_freq": expected,
                        "measured_freq": freq_values[idx],
                        "magnitude_db": mag_values[idx],
                        "prominence": properties["prominences"][np.where(peaks == idx)[0][0]],
                    }
                )
        self._tonal_df = pd.DataFrame(tonal_entries)
        return self._tonal_df

    def summarize(self) -> dict[str, Any]:
        agg, spectra = self.aggregate()
        interaction = self.compute_interaction()
        tonal = self.detect_tonal_peaks()
        return {
            "agg": agg,
            "spectra": spectra,
            "interaction": interaction,
            "tonal_df": tonal,
        }

    @staticmethod
    def _sanitize_series(series: pd.Series) -> np.ndarray:
        values = series.replace([np.inf, -np.inf], np.nan).dropna().values
        return values.astype(float, copy=False)

    def _payload_series(self, key: tuple[str, int, str], field: str) -> pd.Series | None:
        payload = self._oct_spectra.get(key)
        if not payload:
            return None
        freqs = payload.get("freqs")
        values = payload.get(field)
        if freqs is None or values is None:
            return None
        freqs = np.asarray(freqs, dtype=float)
        values = np.asarray(values, dtype=float)
        if freqs.size != values.size:
            return None
        index = pd.Index(np.round(freqs, 6))
        return pd.Series(values, index=index)

    @staticmethod
    def _parse_filename(filename: str) -> dict[str, Any] | None:
        match = FILENAME_PATTERN.match(filename)
        if not match:
            LOGGER.debug("Archivo ignorado (formato inesperado): %s", filename)
            return None
        config, speed, direction, repetition = match.groups()
        return {
            "config": config.lower(),
            "speed": int(speed),
            "direction": direction.lower(),
            "repetition": int(repetition),
        }


def compare_direct_vs_inverse(interaction_results: Sequence[InteractionResult]) -> list[dict[str, Any]]:
    """Return delta comparisons between direct and inverse flow."""
    comparisons: list[dict[str, Any]] = []
    for speed in sorted({r.speed for r in interaction_results}):
        directo = next((r for r in interaction_results if r.speed == speed and r.direction == "directo"), None)
        inverso = next((r for r in interaction_results if r.speed == speed and r.direction == "inverso"), None)
        if not (directo and inverso):
            continue
        diff_bands = inverso.delta_4vent_bands - directo.delta_4vent_bands
        max_idx = int(np.argmax(np.abs(diff_bands))) if diff_bands.size else -1
        comparisons.append(
            {
                "speed": speed,
                "directo": directo.delta_4vent_global,
                "inverso": inverso.delta_4vent_global,
                "diff_global": inverso.delta_4vent_global - directo.delta_4vent_global,
                "max_band_freq": directo.freqs[max_idx] if max_idx >= 0 else None,
                "max_band_delta": diff_bands[max_idx] if max_idx >= 0 else None,
            }
        )
    return comparisons


def summarize_interaction(interaction_results: Sequence[InteractionResult], threshold: float) -> list[dict[str, Any]]:
    """Identify per-result highlights for reporting."""
    highlights: list[dict[str, Any]] = []
    for result in interaction_results:
        idx = np.where(np.abs(result.delta_4vent_bands) > threshold)[0]
        highlights.append(
            {
                "speed": result.speed,
                "direction": result.direction,
                "delta_2vent_global": result.delta_2vent_global,
                "delta_4vent_global": result.delta_4vent_global,
                "significant_bands": [
                    (float(result.freqs[i]), float(result.delta_4vent_bands[i]))
                    for i in idx
                ],
            }
        )
    return highlights


__all__ = [
    "InteractionConfig",
    "MeasurementRecord",
    "InteractionResult",
    "PairInteractionAnalyzer",
    "compare_direct_vs_inverse",
    "energetic_average_db",
    "energetic_sum_db",
    "summarize_interaction",
]
