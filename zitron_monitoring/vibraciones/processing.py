"""Procesamiento y análisis de datos de vibraciones."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import UnivariateSpline
from scipy.signal import butter, sosfiltfilt
from zitron_monitoring.utils import parse_time_to_datetime, CONDITION_MAP

# Constantes del modelo
TAUFAST = 5.0
TAUSLOW = 60.0


def _extract_frequency_arrays(sheet: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extraer matrices de frecuencias de la hoja de análisis de frecuencias."""
    col0 = sheet.columns.get_loc("Frecuencias")
    frequencies, velocity, acceleration = [], [], []
    for hour in np.arange(24):
        offset = col0 + hour * 4
        frequencies.append(sheet.iloc[:, offset].to_numpy(dtype=float))
        acceleration.append(sheet.iloc[:, offset + 1].to_numpy(dtype=float))
        velocity.append(sheet.iloc[:, offset + 2].to_numpy(dtype=float))
    return np.vstack(frequencies), np.vstack(velocity), np.vstack(acceleration)


def bandpass_filter_vibrations(signal: np.ndarray, fs: float, lowcut: float = 0.001, highcut: float = 0.1) -> np.ndarray:
    """Aplicar un filtro de paso de banda a las señales de vibración."""
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    
    # Asegurar que las frecuencias normalizadas estén en el rango válido (0, 1)
    low = max(low, 1e-6)  # Evitar frecuencias demasiado bajas
    high = min(high, 0.99)  # Evitar frecuencias cercanas a Nyquist
    
    # Si las frecuencias están fuera de rango, usar filtro pasa-alto o pasa-bajo
    if low >= 1.0 or high <= 0:
        # Si las frecuencias están completamente fuera de rango, devolver señal original
        return signal * 0  # Retornar ceros (señal filtrada completamente)
    
    if low >= high:
        # Si lowcut >= highcut, usar solo pasa-alto con lowcut
        if low < 1.0:
            sos = butter(4, low, btype='high', output='sos')
        else:
            return signal * 0
    else:
        sos = butter(4, [low, high], btype='band', output='sos')
    
    return sosfiltfilt(sos, signal)


def bandpass_filter_general(data: np.ndarray, fs: float, lowcut: float = 0.005, highcut: float = 0.5, order: int = 4) -> np.ndarray:
    """Aplicar un filtro Butterworth de paso de banda (o pasa-bajo/pasa-alto) a *data*."""
    from scipy.signal import filtfilt
    
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist

    if low <= 0 and high < 1:
        b, a = butter(order, high, btype="low")
    elif low > 0 and high >= 1:
        b, a = butter(order, low, btype="high")
    else:
        b, a = butter(order, [low, high], btype="band")

    return filtfilt(b, a, data)


def smooth_spline_signal(data: np.ndarray, s: float | None = None, k: int = 3) -> np.ndarray:
    """Suavizar una señal 1D utilizando una spline ajustada a muestras observadas (no NaN)."""
    data = np.asarray(data, dtype=float)
    indices = np.arange(len(data))
    mask = ~np.isnan(data)
    x_obs = indices[mask]
    y_obs = data[mask]

    if len(x_obs) < (k + 1):
        raise ValueError(f"Se necesitan al menos {k + 1} puntos válidos para ajustar una spline de grado {k}.")

    if s is None:
        smoothing = len(x_obs) * np.var(y_obs)
    else:
        smoothing = len(x_obs) * np.var(y_obs) * s

    spline = UnivariateSpline(x_obs, y_obs, s=smoothing, k=k)
    return spline(indices)


def prepare_timeseries(data: pd.DataFrame, resample_rule: str) -> pd.DataFrame:
    """Resamplear a una frecuencia uniforme y preparar índices de tiempo y período."""
    df = data.copy()
    if "Fecha" not in df.columns:
        raise KeyError("El DataFrame debe contener una columna 'Fecha'.")

    df["timestamp"] = pd.to_datetime(df["Fecha"])  # ensure datetime
    df = df.set_index("timestamp").sort_index().ffill().dropna(axis="rows").drop_duplicates()

    resampled = df.resample(resample_rule).mean().ffill()
    resampled["Fecha"] = resampled.index
    resampled["Periodo"] = np.arange(len(resampled))
    resampled = resampled.set_index("Periodo")
    return resampled


def filter_anemometers(data: pd.DataFrame, sample_time: float) -> pd.DataFrame:
    """Aplicar un filtro de paso de banda para eliminar componentes de baja frecuencia de los anemómetros."""
    fs = 1.0 / sample_time
    df = data.copy()
    
    # Ajustar frecuencias de corte según la frecuencia de muestreo
    # Para fs muy bajas (< 1 Hz), usar frecuencias de corte más bajas
    if fs < 1.0:
        lowcut = fs * 0.01   # 1% de la frecuencia de muestreo
        highcut = fs * 0.4   # 40% de la frecuencia de muestreo  
    else:
        lowcut = 0.001       # Valores originales para fs altas
        highcut = 0.1
    
    for column in df.columns:
        if column.startswith("ANE-"):
            signal = df[column].values
            filtered = bandpass_filter_vibrations(signal, fs, lowcut, highcut)
            df[column] = signal - filtered
    return df


def default_groups(fans: list[str], anemometers: list[str]) -> dict[str, str]:
    """
    Crear patrones regex predeterminados para agrupar columnas de datos de vibración.

    Parametros:
    -----------
    fans : list[str]
        Lista de IDs de ventiladores
    anemometers : list[str]
        Lista de IDs de anemómetros
    
    Retorna:
    --------
    dict[str, str]
        Diccionario que mapea nombres de grupos a patrones regex
    """
    fan_pattern = "|".join(f"00{fan}" for fan in fans)
    ane_pattern = "|".join(f"00{ane}" for ane in anemometers)
    lane_suffixes = sorted({fan[-1] for fan in fans})
    temp_pattern = "|".join(f"{lane}" for lane in lane_suffixes)

    return {
        "Anemómetros": rf"^ANE\-(?:{ane_pattern})$",
        "Velocidades VSD": rf"(?s)^Velocidad.*VSD.*(?:{fan_pattern})$",
        "Velocidades Jet": rf"(?s)^Velocidad.*Jet.*(?:{fan_pattern})$",
        "Temperaturas": rf"(?s)^Temp.*(?:{temp_pattern})$",
    }


def slice_interval(df: pd.DataFrame, start: int, end: int) -> pd.DataFrame:
    """
    Cortar un DataFrame entre índices especificados.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame a cortar
    start : int
        Índice de inicio
    end : int
        Índice final

    Returns:
    --------
    pd.DataFrame
        Copia del DataFrame cortado
    """
    if end <= start:
        raise ValueError("El índice final debe ser mayor que el inicial.")
    return df.iloc[start:end].copy()


def parse_band_edges(text: str) -> list[float]:
    """
    Parsear una cadena de texto con números separados por comas en una lista de valores de frecuencia.
    
    Parameters:
    -----------
    text : str
        Números separados por comas
    
    Retorna:
    --------
    list[float]
        Lista de valores de frecuencia
    """
    values = []
    for chunk in text.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        values.append(float(chunk))
    if len(values) < 2:
        raise ValueError("Se necesitan al menos dos límites para definir bandas.")
    return values

def compute_band_energy(frequencies, spectrum, band_edges):
    """Calcular energía integrada en bandas de frecuencia"""
    energies = []
    for i in range(len(band_edges) - 1):
        low, high = band_edges[i], band_edges[i + 1]
        mask = (frequencies >= low) & (frequencies < high)
        if np.any(mask):
            energy = np.sum(spectrum[mask] ** 2)
        else:
            energy = 0.0
        energies.append(energy)
    return np.array(energies)

def process_vibration_data(data_dict, freq_col, value_col, band_edges, timestamps):
    """Procesar datos de vibración y calcular energías por banda"""
    times_list = []
    energies_list = []
    velocities = []
    conditions_sorted = []
    
    for condition in sorted(data_dict.keys(), key=lambda x: int(x)):
        if CONDITION_MAP[condition] in timestamps:
            dfs = data_dict[condition]
            if len(dfs) > 0:
                avg_spectrum = np.mean([df[value_col].values for df in dfs], axis=0)
                frequencies = dfs[0][freq_col].values
                
                # Calcular energías por banda
                energies = compute_band_energy(frequencies, avg_spectrum, band_edges)
                
                # Guardar datos
                time_dt = parse_time_to_datetime(timestamps[CONDITION_MAP[condition]])
                times_list.append(time_dt)
                energies_list.append(energies)
                velocities.append(int(condition))
                conditions_sorted.append(condition)
    
    return np.array(velocities), np.array(energies_list)
