"""Visualización de datos de audio y análisis acústico."""

from __future__ import annotations

import os
import re
import logging
from typing import Any, List, Optional, Sequence

import matplotlib.pyplot as plt
from matplotlib import ticker
import numpy as np
import pandas as pd

from .processing import calculate_dba, parse_timestamp_to_seconds


def plot_db_fq(experiment_1_data: pd.DataFrame, name: str) -> None:
    """
    Crear una figura para graficar la evolución de dB a través de las frecuencias
    Devuelve la figura y los ejes en lugar de mostrarlos.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    # Verificar si es datos de ZMicro (tiene OctFreq y OctdB)
    if 'OctFreq' in experiment_1_data.columns and 'OctdB' in experiment_1_data.columns:
        # Datos de ZMicro: graficar por cada Punto
        puntos_unicos = sorted(experiment_1_data['Punto'].unique())
        colors = plt.cm.tab10(np.linspace(0, 1, len(puntos_unicos)))
        
        for i, punto in enumerate(puntos_unicos):
            punto_data = experiment_1_data[experiment_1_data['Punto'] == punto]
            
            # Filtrar frecuencias > 50 Hz para visualización
            freq_mask = punto_data['Freq'] > 50
            oct_freq_mask = punto_data['OctFreq'] > 50
            
            # Graficar Freq vs dB
            ax.plot(punto_data.loc[freq_mask, 'Freq'], punto_data.loc[freq_mask, 'dB'], color=colors[i], linewidth=1.5, 
                   label=f'{punto} - FFT', alpha=0.8)
            
            # Graficar OctFreq vs OctdB con línea punteada
            ax.plot(punto_data.loc[oct_freq_mask, 'OctFreq'], punto_data.loc[oct_freq_mask, 'OctdB'], color=colors[i], 
                   linestyle='--', linewidth=1.5, label=f'{punto} - Octava', alpha=0.8)
        
        ax.set_title(f'{name}')
    else:
        # Datos de sonómetro
        for t in sorted(experiment_1_data['Time'].unique()):
            time_data = experiment_1_data[experiment_1_data['Time'] == t]
            # Filtrar frecuencias > 50 Hz para visualización
            freq_mask = time_data['Freq'] > 50
            ax.plot(time_data.loc[freq_mask, 'Freq'], time_data.loc[freq_mask, 'dB'], color=plt.cm.tab10.colors[-1], alpha=0.6, linewidth=0.5)

        # Calcular la media de cada frecuencia a través de los tiempos
        average = experiment_1_data.groupby('Freq')['dB'].mean()
        # Filtrar frecuencias > 50 Hz para visualización
        average_filtered = average[average.index > 50]
        ax.plot(average_filtered.index, average_filtered.values, color='red', linewidth=2, label='Promedio')

        ax.set_title(name)

    ax.set_xlabel('Frecuencia (Hz)')
    ax.set_ylabel('Amplitud (dB)')

    # Usar escala logarítmica y mostrar todos los ticks de frecuencia
    ax.set_xscale('log')
    if 'OctFreq' in experiment_1_data.columns and 'OctdB' in experiment_1_data.columns:
        # Para ZMicro, usar frecuencias de OctFreq para ticks
        freqs = np.sort(experiment_1_data['OctFreq'].dropna().unique())
    else:
        freqs = np.sort(experiment_1_data['Freq'].unique())
    
    # Filtrar ticks de frecuencia > 50 Hz
    freqs_filtered = freqs[freqs > 50]
    ax.set_xticks(freqs_filtered)

    # Formatear etiquetas de ticks como enteros y rotar para evitar solapamiento
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, pos: f"{int(x)}"))
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')

    ax.grid(True, which='both', linestyle='--', linewidth=0.5)
    ax.legend()
    plt.tight_layout()
    
    return fig, ax


def safe_minutes(x) -> Optional[int]:
    """Convertir cadena de tiempo a minutos."""
    parts = str(x).split(":")
    if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
        return int(parts[0]) * 60 + int(parts[1])
    return None


def _extract_frequency_from_column(col: str) -> Optional[float]:
    """Extraer frecuencia en Hz del nombre de columna LZeq."""
    if not col.startswith("LZeq"):
        return None
    
    s = col[len("LZeq"):].strip()
    # Buscar número y posible sufijo 'k' (ej. "1k" o "1 k")
    m = re.search(r'(?P<num>\d+(?:\.\d+)?)(?:\s*(?P<k>[kK]))?', s)
    if not m:
        # fallback: cualquier número en el nombre
        m2 = re.search(r'(\d+(?:\.\d+)?)', s)
        if not m2:
            return None
        num = float(m2.group(1))
        k = 'k' in s.lower()
    else:
        num = float(m.group('num'))
        k = bool(m.group('k'))
    
    freq = num * 1000 if k else num
    return freq


def _filter_sonometer_bands(df: pd.DataFrame, min_freq: float = 50.0, max_freq: float = 10000.0) -> list[str]:
    """Filtrar bandas del sonómetro para incluir solo frecuencias entre min_freq y max_freq (Hz)."""
    band_freqs = []
    for col in df.columns:
        freq = _extract_frequency_from_column(col)
        if freq is not None and min_freq <= freq <= max_freq:
            band_freqs.append((freq, col))
    
    # Ordenar por frecuencia y extraer nombres de columna
    band_freqs.sort(key=lambda x: x[0])
    return [col for _, col in band_freqs]


def _filter_and_plot_sonometer_data(df: pd.DataFrame, time_minutes: pd.Series, start: int, end: int, bands: list[str], ax: plt.Axes, title: str) -> None:
    """Función auxiliar para filtrar y graficar datos del sonómetro."""
    mask = (time_minutes >= start) & (time_minutes < end)
    df_point = df.loc[mask, bands]

    if df_point.empty:
        ax.set_title(f"Advertencia: No hay datos para {title}")
        return

    for idx in df_point.index:
        ax.plot(range(len(bands)), df_point.loc[idx, bands], color='gray', alpha=0.3, linewidth=1)

    avg_values = df_point[bands].mean()
    ax.plot(range(len(bands)), avg_values, color='red', linewidth=2, label='Promedio')
    ax.set_xticks(range(len(bands)))
    ax.set_xticklabels(bands, rotation=45)
    ax.set_ylabel('dB SPL')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)


def plot_experiment(df: pd.DataFrame, time_points: list[str], experiment_name: str) -> None:
    """Actualizado para usar la función auxiliar para graficar."""
    start_minutes = [int(p.split(":")[0]) * 60 + int(p.split(":")[1]) for p in time_points]
    end_minutes = [start_minutes[i + 1] if i + 1 < len(start_minutes) else start_minutes[i] + 60 for i in range(len(start_minutes))]

    bands = _filter_sonometer_bands(df, min_freq=50.0, max_freq=10000.0)
    time_column = df['Unnamed: 40']
    time_minutes = time_column.apply(safe_minutes)

    _, axes = plt.subplots(3, 3, figsize=(18, 12))
    axes = axes.flatten()

    for i, ax in enumerate(axes):
        if i < len(time_points):
            _filter_and_plot_sonometer_data(df, time_minutes, start_minutes[i], end_minutes[i], bands, ax, f"{experiment_name} - Punto {i + 1}")
        else:
            ax.axis('off')

    plt.tight_layout()
    plt.show()


def plot_zmicro_combined_spectrum(
    base_path: str,
    filenames: List[str],
    title: str = "FFT de los datos leídos (en dB SPL)",
    fs: int = 24000,
    point_name: str = "Punto 1 plataforma",
    sonometer_data: Optional[np.ndarray] = None
) -> None:
    """
    Graficar FFT y espectros de tercios de octava para múltiples archivos ZMicro en una sola figura.
    Similar a la imagen adjunta mostrando múltiples trazas FFT y espectros de tercios de octava.
    
    Parámetros:
    -----------
    base_path : str
        Ruta base a los archivos de datos
    filenames : List[str]
        Lista de nombres de archivo a procesar (ej. archivos para punto 1)
    title : str
        Título para la gráfica
    fs : int
        Frecuencia de muestreo en Hz
    point_name : str
        Nombre del punto de medición
    sonometer_data : Optional[np.ndarray]
        Datos opcionales del sonómetro para superponer
    """
    from .processing import read_zmicro_data, calculate_fft, third_octave_filter
    
    # Crear figura
    plt.figure(figsize=(12, 8))
    
    # Colores para diferentes archivos
    colors = ['blue', 'purple', 'brown', 'orange', 'pink', 'gray', 'olive']
    
    # Almacenar datos para cálculo de tercios de octava
    all_fft_data = []
    all_third_octave_data = []
    
    # Procesar cada archivo
    for i, filename in enumerate(filenames):
        filepath = os.path.join(base_path, filename)
        
        try:
            # Leer y procesar datos
            data = read_zmicro_data(filepath)
            if data is None:
                print(f"No se pudieron leer datos de {filename}")
                continue
                
            # Calcular FFT
            frequencies, magnitudes = calculate_fft(data, fs)
            if frequencies is None or magnitudes is None:
                print(f"No se pudo calcular FFT para {filename}")
                continue
            
            # Graficar FFT (espectro crudo)
            color = colors[i % len(colors)]
            plt.semilogx(frequencies, magnitudes, color=color, alpha=0.7, linewidth=1, 
                        label=f'FFT (dB SPL) {i+1}')
            
            all_fft_data.append((frequencies, magnitudes))
            
            # Calcular bandas de tercios de octava
            freq_centers, band_values = third_octave_filter(frequencies, magnitudes)
            if freq_centers is not None and band_values is not None:
                # Filtrar valores NaN
                valid_mask = ~np.isnan(band_values)
                freq_centers_valid = freq_centers[valid_mask]
                band_values_valid = np.array(band_values)[valid_mask]
                
                if len(band_values_valid) > 0:
                    plt.semilogx(freq_centers_valid, band_values_valid, 'o-', 
                               color=color, linewidth=2, markersize=4,
                               label=f'Espectro tercios de octava {i+1}')
                    
                    all_third_octave_data.append((freq_centers_valid, band_values_valid))
            
        except Exception as e:
            print(f"Error procesando {filename}: {e}")
            continue
    
    # Agregar datos del sonómetro si se proporcionan
    if sonometer_data is not None:
        # Asumir que sonometer_data está en formato [frecuencias, magnitudes]
        plt.semilogx(sonometer_data[0], sonometer_data[1], 'red', linewidth=2,
                    label='Datos sonómetro')
    
    # Personalizar gráfica
    plt.xlabel('Frecuencia (Hz)')
    plt.ylabel('Amplitud (dB SPL)')
    plt.title(f'{title}\n{point_name}')
    plt.grid(True, alpha=0.3)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Establecer límites de eje similares a la imagen adjunta
    plt.xlim(10, 20000)
    plt.ylim(-10, 110)
    
    # Ajustar diseño para evitar corte de leyenda
    plt.tight_layout()
    plt.show()
    
    # Imprimir resumen
    print(f"✅ Procesados {len(all_fft_data)} espectros FFT y {len(all_third_octave_data)} espectros de tercios de octava")
    print(f"   Archivos procesados: {len(filenames)}")

def plot_sonometer_time_evolution(
    df: pd.DataFrame,
    time_points: dict[str, str] | list[str],
    title: str = "Evolución temporal de decibelios",
    min_freq: float = 50.0,
    max_freq: float = 10000.0
) -> tuple[plt.Figure, plt.Axes]:
    """
    Graficar la evolución temporal de decibelios de datos del sonómetro con marcadores de puntos de funcionamiento.
    Calcula el nivel dB general promediando todas las bandas de frecuencia (promedio energético).
    
    Parámetros:
    -----------
    df : pd.DataFrame
        DataFrame procesado con columnas 'Time', 'Freq', 'dB'.
    time_points : dict[str, str] | list[str]
        Diccionario que mapea nombres de puntos a timestamps en formato "MM:SS-MM:SS", 
        o lista de timestamps (para compatibilidad con versiones anteriores).
    title : str
        Título para la gráfica.
    min_freq : float
        Frecuencia mínima a incluir en el promedio (Hz).
    max_freq : float
        Frecuencia máxima a incluir en el promedio (Hz).
    
    Devuelve:
    --------
    tuple[plt.Figure, plt.Axes]
        Los objetos figura y ejes.
    """
    
    # Convertir a diccionario si es una lista (compatibilidad)
    if isinstance(time_points, list):
        time_points_dict = {f"Punto {i+1}": tp for i, tp in enumerate(time_points)}
        time_points_list = time_points
    else:
        time_points_dict = time_points
        time_points_list = list(time_points.values())
    
    # Filtrar frecuencias dentro del rango especificado
    df_filtered = df[(df['Freq'] >= min_freq) & (df['Freq'] <= max_freq)].copy()
    
    if df_filtered.empty:
        print("⚠️ No se encontraron datos en el rango de frecuencias especificado")
        fig, ax = plt.subplots(figsize=(14, 6))
        ax.text(0.5, 0.5, 'No hay datos disponibles en el rango de frecuencias', 
               ha='center', va='center', transform=ax.transAxes)
        ax.set_title(title)
        return fig, ax
    
    # Obtener tiempos únicos
    unique_times = df_filtered['Time'].unique()
    
    # Calcular promedio energético para cada punto de tiempo
    db_avg = []
    dba_avg = []
    
    for time in unique_times:
        # Obtener todos los valores dB para este tiempo
        time_data = df_filtered[df_filtered['Time'] == time]
        db_values = time_data['dB'].values
        freq_values = time_data['Freq'].values
        
        # Filtrar valores válidos
        valid_mask = ~np.isnan(db_values)
        valid_db = db_values[valid_mask]
        valid_freq = freq_values[valid_mask]
        
        if len(valid_db) > 0:
            # Promedio energético: convertir a escala lineal, promediar y volver a dB
            linear_avg = np.mean(10**(valid_db/10))
            db_value = 10 * np.log10(linear_avg) if linear_avg > 0 else 0
            db_avg.append(db_value)
            
            # Calcular dBA usando la función calculate_dba
            dba_value = calculate_dba(valid_db.tolist(), valid_freq.tolist())
            dba_avg.append(dba_value)
        else:
            db_avg.append(np.nan)
            dba_avg.append(np.nan)
    
    # Crear figura
    fig, ax = plt.subplots(figsize=(14, 6))
    
    # Graficar promedio dB a lo largo del tiempo
    ax.plot(range(len(unique_times)), db_avg, 
           color='orange', linewidth=1.5, label='dB (promedio energético)', alpha=0.8)
    
    # Graficar promedio dBA a lo largo del tiempo
    ax.plot(range(len(unique_times)), dba_avg, 
           color='blue', linewidth=1.5, label='dBA (ponderado A)', alpha=0.8)
    
    # Convertir puntos de tiempo a segundos usando la función de utilidad
    start_seconds = []
    for p in time_points_list:
        try:
            start_sec, _ = parse_timestamp_to_seconds(p)
            start_seconds.append(start_sec)
        except ValueError as e:
            logging.warning(f"Error parseando timestamp '{p}': {e}")
            continue
    
    # Obtener nombres de los puntos
    point_names = list(time_points_dict.keys())
    
    # Encontrar índices correspondientes a puntos de tiempo
    point_indices = []
    for start_sec in start_seconds:
        # Encontrar el índice más cercano a este tiempo
        closest_idx = None
        min_diff = float('inf')
        for i, t in enumerate(unique_times):
            diff = abs(t - start_sec)
            if diff < min_diff:
                min_diff = diff
                closest_idx = i
        if closest_idx is not None:
            point_indices.append(closest_idx)
    
    # Agregar líneas verticales y regiones sombreadas para puntos de funcionamiento
    for i, idx in enumerate(point_indices):
        # Agregar línea vertical al inicio de cada punto de funcionamiento
        ax.axvline(x=idx, color='gray', linestyle='--', linewidth=1, alpha=0.7)
        
        # Determinar el índice final para la región sombreada
        if i < len(point_indices) - 1:
            next_idx = point_indices[i + 1]
        else:
            next_idx = len(unique_times) - 1
        
        # Agregar región sombreada para puntos de funcionamiento alternos
        if i % 2 == 0:
            ax.axvspan(idx, next_idx, alpha=0.1, color='gray', 
                      label='Punto de medida' if i == 0 else '')
        
        # Agregar etiqueta del punto
        mid_point = (idx + next_idx) / 2
        y_max = max([v for v in db_avg if not np.isnan(v)]) if any(not np.isnan(v) for v in db_avg) else 100
        point_label = point_names[i] if i < len(point_names) else f'Punto {i+1}'
        ax.text(mid_point, y_max * 0.98, point_label, 
               ha='center', va='top', fontsize=9, 
               bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))
    
    # Configurar gráfica
    ax.set_xlabel('Tiempo (s)')
    ax.set_ylabel('dB SPL')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper left')
    
    # Configurar etiquetas del eje x (mostrar solo puntos clave con timestamps de inicio)
    if len(point_indices) > 0:
        tick_positions = point_indices + [len(unique_times) - 1]
        # Extraer solo la parte de inicio de cada timestamp para las etiquetas
        tick_labels = []
        for p in time_points_list:
            if "-" in p:
                tick_labels.append(p.split("-")[0])  # Solo la parte de inicio
            else:
                tick_labels.append(p)
        tick_labels.append(f"{int(unique_times[-1]//60)}:{int(unique_times[-1]%60):02d}")
        ax.set_xticks(tick_positions)
        ax.set_xticklabels(tick_labels, rotation=45, ha='right')
    
    plt.tight_layout()
    
    return fig, ax


def plot_zmicro_time_evolution(
    df_zmicro: pd.DataFrame,
    puntos: list[str],
    title: str = "Evolución temporal de decibelios - ZMicro"
) -> tuple[plt.Figure, plt.Axes]:
    """
    Graficar la evolución temporal de decibelios de datos ZMicro con marcadores de puntos de funcionamiento.
    Asume progresión temporal basada en el orden de mediciones para cada punto experimental.

    Parámetros:
    -----------
    df_zmicro : pd.DataFrame
        DataFrame con los datos procesados de ZMicro. Debe contener columnas 'Punto' y 'OctdB'.
    title : str
        Título para la gráfica.

    Devuelve:
    --------
    tuple[plt.Figure, plt.Axes]
        Los objetos figura y ejes.
    """
    
    # Inicializar listas para tiempo y valores dB
    time_points = []
    db_values = []
    point_markers = []
    
    # Procesar cada punto experimental
    for punto in puntos:
        point_start_index = len(db_values)  # Índice de inicio para este punto
        
        # Filtrar datos para este punto
        punto_data = df_zmicro[df_zmicro['Punto'] == punto]
        
        # Calcular promedio energético de las bandas de tercio de octava
        oct_db_values = punto_data['OctdB'].values
        valid_oct_db = oct_db_values[~np.isnan(oct_db_values)]
        
        if len(valid_oct_db) > 0:
            # Promedio energético: convertir a escala lineal, promediar y volver a dB
            linear_avg = np.mean(10**(valid_oct_db/10))
            db_value = 10 * np.log10(linear_avg) if linear_avg > 0 else 0
            db_values.append(db_value)
            
            # Limpiar el nombre del punto para la etiqueta
            punto_limpio = punto.split(' - ')[0] if ' - ' in punto else punto
            time_points.append(punto)
            
        # Agregar marcador para el punto (solo una vez por nombre de punto base)
        punto_base = punto.split(' - ')[0] if ' - ' in punto else punto
        if not point_markers or point_markers[-1][1] != punto_base:
            point_markers.append((point_start_index, punto_base))
    
    if not db_values:
        # Si no hay datos, crear una figura vacía con mensaje
        fig, ax = plt.subplots(figsize=(14, 6))
        ax.text(0.5, 0.5, 'No hay datos disponibles para visualizar', 
               ha='center', va='center', transform=ax.transAxes)
        ax.set_title(title)
        return fig, ax
    
    # Crear figura
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Graficar valores dB a lo largo del tiempo
    ax.plot(range(len(time_points)), db_values, 
           color='orange', linewidth=1.5, label='dB (promedio energético - ZMicro)', alpha=0.8, marker='o')
    
    # Agregar líneas verticales y regiones sombreadas para puntos experimentales
    for i, (start_idx, punto_nombre) in enumerate(point_markers):
        ax.axvline(x=start_idx, color='gray', linestyle='--', linewidth=1, alpha=0.7)
        
        # Determinar el índice final para la región sombreada
        if i < len(point_markers) - 1:
            end_idx = point_markers[i + 1][0]
        else:
            end_idx = len(db_values)
        
        # Agregar región sombreada para puntos experimentales alternos
        if i % 2 == 0:
            ax.axvspan(start_idx, end_idx, alpha=0.1, color='gray', 
                      label='Punto de medida' if i == 0 else '')
    
    # Configurar gráfica
    ax.set_xlabel('Mediciones secuenciales')
    ax.set_ylabel('dB SPL')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper left')
    
    # Configurar etiquetas del eje x (mostrar solo algunas para evitar saturación)
    num_ticks = min(10, len(time_points))
    tick_indices = np.linspace(0, len(time_points)-1, num_ticks, dtype=int)
    ax.set_xticks(tick_indices)
    ax.set_xticklabels([time_points[i] for i in tick_indices], rotation=45, ha='right')
    
    plt.tight_layout()
    
    return fig, ax


def plot_sonometer_3d_spectrum(
    df: pd.DataFrame,
    time_points: list[str],
    title: str = "Evolución de espectro",
    min_freq: float = 50.0,
    max_freq: float = 10000.0
):
    """
    Crear una gráfica de superficie 3D de evolución del espectro de frecuencia a lo largo del tiempo usando Plotly.
    
    Parámetros:
    -----------
    df : pd.DataFrame
        DataFrame procesado con columnas 'Time', 'Freq', 'dB'.
    time_points : list[str]
        Lista de puntos de tiempo en formato "MM:SS" marcando cambios de puntos de funcionamiento.
    title : str
        Título para la gráfica.
    min_freq : float
        Frecuencia mínima a incluir (Hz).
    max_freq : float
        Frecuencia máxima a incluir (Hz).
    
    Devuelve:
    --------
    plotly.graph_objs.Figure
        El objeto figura de Plotly.
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("⚠️ Plotly no está instalado. Por favor instala con: pip install plotly")
        return None
    
    # Filtrar frecuencias dentro del rango especificado
    df_filtered = df[(df['Freq'] >= min_freq) & (df['Freq'] <= max_freq)].copy()
    
    if df_filtered.empty:
        print("⚠️ No se encontraron datos en el rango de frecuencias especificado")
        return None
    
    # Obtener tiempos y frecuencias únicas
    unique_times = sorted(df_filtered['Time'].unique())
    unique_freqs = sorted(df_filtered['Freq'].unique())
    
    if len(unique_times) == 0 or len(unique_freqs) == 0:
        print("⚠️ No hay suficientes datos para crear la visualización 3D")
        return None
    
    # Crear matriz Z (valores de magnitud) - organizar datos en formato de grid
    Z = np.zeros((len(unique_times), len(unique_freqs)))
    
    for i, time in enumerate(unique_times):
        for j, freq in enumerate(unique_freqs):
            # Buscar el valor dB para este tiempo y frecuencia
            value = df_filtered[(df_filtered['Time'] == time) & (df_filtered['Freq'] == freq)]['dB']
            if not value.empty:
                Z[i, j] = value.iloc[0]
            else:
                Z[i, j] = np.nan
    
    # Crear meshgrid
    X, Y = np.meshgrid(unique_freqs, unique_times)
    
    # Crear gráfica de superficie 3D
    fig = go.Figure(data=[go.Surface(
        x=X,
        y=Y,
        z=Z,
        colorscale='Viridis',
        colorbar=dict(title="dB SPL")
    )])
    
    # Convertir puntos de tiempo a segundos usando la función de utilidad
    time_markers = []
    for p in time_points:
        try:
            start_sec, _ = parse_timestamp_to_seconds(p)
            time_markers.append(start_sec)
        except ValueError as e:
            logging.warning(f"Error parseando timestamp '{p}' en plot_sonometer_3d_spectrum: {e}")
            continue
    
    # Actualizar diseño
    fig.update_layout(
        title=title,
        scene=dict(
            xaxis=dict(title='Frecuencia (Hz)', type='log'),
            yaxis=dict(
                title='Tiempo (s)',
                tickmode='array',
                tickvals=time_markers,
                ticktext=time_points
            ),
            zaxis=dict(title='dB SPL'),
        ),
        width=900,
        height=700,
    )
    
    return fig


def plot_zmicro_3d_spectrum(
    df_zmicro: pd.DataFrame,
    title: str = "Evolución de espectro - ZMicro"
):
    """
    Crear una gráfica de superficie 3D de evolución del espectro de frecuencia ZMicro a través de puntos experimentales.
    
    Parámetros:
    -----------
    df_zmicro : pd.DataFrame
        DataFrame con los datos procesados de ZMicro. Debe contener columnas 'Punto', 'OctFreq', 'OctdB'.
    title : str
        Título para la gráfica.
    
    Devuelve:
    --------
    plotly.graph_objs.Figure
        El objeto figura de Plotly.
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("⚠️ Plotly no está instalado. Por favor instala con: pip install plotly")
        return None
    
    # Obtener puntos únicos manteniendo el orden
    unique_puntos = df_zmicro['Punto'].unique()
    
    # Obtener frecuencias únicas de bandas de tercio de octava
    unique_freqs = sorted(df_zmicro['OctFreq'].dropna().unique())
    
    if len(unique_puntos) == 0 or len(unique_freqs) == 0:
        print("⚠️ No hay suficientes datos para crear la visualización 3D")
        return None
    
    # Crear matriz Z (valores de magnitud)
    Z = np.zeros((len(unique_puntos), len(unique_freqs)))
    measurement_labels = []
    
    for i, punto in enumerate(unique_puntos):
        # Filtrar datos para este punto
        punto_data = df_zmicro[df_zmicro['Punto'] == punto]
        
        for j, freq in enumerate(unique_freqs):
            # Buscar el valor OctdB para esta frecuencia
            value = punto_data[punto_data['OctFreq'] == freq]['OctdB']
            if not value.empty:
                # Si hay múltiples valores (mediciones repetidas), tomar el promedio
                Z[i, j] = value.mean()
            else:
                Z[i, j] = np.nan
        
        # Limpiar el nombre del punto para la etiqueta
        punto_limpio = punto.split(' - ')[0] if ' - ' in punto else punto
        measurement_labels.append(punto_limpio)
    
    # Crear arreglo de índices para el eje Y (mediciones)
    measurement_indices = np.arange(len(unique_puntos))
    
    # Crear meshgrid
    X, Y = np.meshgrid(unique_freqs, measurement_indices)
    
    # Crear gráfica de superficie 3D
    fig = go.Figure(data=[go.Surface(
        x=X,
        y=Y,
        z=Z,
        colorscale='Viridis',
        colorbar=dict(title="dB SPL")
    )])
    
    # Configurar etiquetas del eje Y (mostrar solo algunas para evitar saturación)
    num_ticks = min(10, len(measurement_labels))
    tick_indices = np.linspace(0, len(measurement_labels)-1, num_ticks, dtype=int)
    
    # Actualizar diseño
    fig.update_layout(
        title=title,
        scene=dict(
            xaxis=dict(title='Frecuencia (Hz)', type='log'),
            yaxis=dict(
                title='Mediciones secuenciales',
                tickmode='array',
                tickvals=tick_indices.tolist(),
                ticktext=[measurement_labels[i] for i in tick_indices]
            ),
            zaxis=dict(title='dB SPL'),
        ),
        width=900,
        height=700,
    )
    
    return fig


def plot_interaction_spectra(
    oct_spectra: dict[tuple[str, int, str], dict[str, np.ndarray]],
    speed: int,
    direction: str,
    *,
    configs: Sequence[str] | None = None,
    colors: Sequence[str] | None = None,
    harmonics: Sequence[float] | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """Visualizar comparación de espectros y diferencias energéticas."""
    if configs is None:
        configs = ("1vent", "2vent", "2ventalej", "4vent")
    if colors is None:
        colors = ("#1f77b4", "#2ca02c", "#ff7f0e", "#d62728")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax_main, ax_diff = axes

    for config, color in zip(configs, colors):
        key = (config, speed, direction)
        payload = oct_spectra.get(key)
        if not payload:
            continue
        freqs = payload.get("freqs")
        mean_db = payload.get("mean_db")
        std_db = payload.get("std_db")
        if freqs is None or mean_db is None:
            continue
        ax_main.plot(freqs, mean_db, "o-", color=color, linewidth=2, label=config)
        if std_db is not None:
            ax_main.fill_between(freqs, mean_db - std_db, mean_db + std_db, color=color, alpha=0.2)

    ax_main.set_xscale("log")
    ax_main.set_xlabel("Frecuencia (Hz)")
    ax_main.set_ylabel("Nivel (dB)")
    ax_main.set_title(f"Espectro tercio de octava - {speed}% {direction}")
    ax_main.grid(True, which="both", alpha=0.3)
    ax_main.legend()
    if harmonics:
        for freq in harmonics:
            ax_main.axvline(freq, linestyle="--", color="gray", alpha=0.4)

    key_2vent = ("2vent", speed, direction)
    key_2ventalej = ("2ventalej", speed, direction)
    key_4vent = ("4vent", speed, direction)
    payloads = [oct_spectra.get(k) for k in (key_2vent, key_2ventalej, key_4vent)]
    if all(payloads) and payloads[0].get("freqs") is not None:
        freqs = payloads[0]["freqs"]
        diff_4_2 = payloads[2]["mean_db"] - payloads[0]["mean_db"]
        diff_4_2alej = payloads[2]["mean_db"] - payloads[1]["mean_db"]
        idx = np.arange(len(freqs))
        ax_diff.bar(idx - 0.2, diff_4_2, width=0.4, label="4vent - 2vent cercana", color="#2ca02c")
        ax_diff.bar(idx + 0.2, diff_4_2alej, width=0.4, label="4vent - 2vent lejana", color="#ff7f0e")
        ax_diff.set_xticks(idx[::3])
        ax_diff.set_xticklabels([f"{f:.0f}" for f in freqs[::3]], rotation=45)
        ax_diff.set_xlabel("Frecuencia (Hz)")
        ax_diff.set_ylabel("ΔdB")
        ax_diff.set_title(f"Diferencias al añadir ventiladores - {speed}% {direction}")
        ax_diff.axhline(0, color="black", linewidth=0.5)
        ax_diff.axhline(3, color="red", linestyle="--", alpha=0.4, label="+3 dB (2× fuente)")
        ax_diff.grid(True, alpha=0.3)
        ax_diff.legend()
    else:
        ax_diff.set_visible(False)
    plt.tight_layout()
    return fig, axes


def plot_interaction_heatmaps(
    interaction_results: Sequence[Any],
    *,
    band_attributes: Sequence[tuple[str, str]] | None = None,
    vmin: float = -5.0,
    vmax: float = 5.0,
) -> plt.Figure:
    """Generar heatmaps para ΔL por banda usando InteractionResult."""
    if band_attributes is None:
        band_attributes = (
            ("delta_2vent_bands", "2vent vs 2×1vent"),
            ("delta_4vent_bands", "4vent vs (2vent + 2ventalej)"),
        )
    results = list(interaction_results)
    if not results:
        raise ValueError("interaction_results está vacío; no hay datos para visualizar.")
    fig, axes = plt.subplots(len(band_attributes), 1, figsize=(14, 5 * len(band_attributes)))
    if len(band_attributes) == 1:
        axes = [axes]
    for ax, (attr, title) in zip(axes, band_attributes):
        matrix = [getattr(r, attr) for r in results]
        freqs = results[0].freqs
        im = ax.imshow(matrix, aspect="auto", cmap="RdBu_r", vmin=vmin, vmax=vmax)
        labels = [f"{r.speed}% {r.direction}" for r in results]
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels)
        step = max(1, len(freqs) // 12) if len(freqs) > 0 else 1
        tick_idx = range(0, len(freqs), step)
        ax.set_xticks(tick_idx)
        ax.set_xticklabels([f"{freqs[i]:.0f}" for i in tick_idx], rotation=45)
        ax.set_xlabel("Frecuencia (Hz)")
        ax.set_title(f"ΔL por banda - {title}")
        fig.colorbar(im, ax=ax, label="ΔL (dB)")
    plt.tight_layout()
    return fig
