"""Visualización de datos de vibraciones."""

from __future__ import annotations

import math
import re
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator
from plotly.subplots import make_subplots
import plotly.graph_objects as go
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from zitron_monitoring.io import load_frequency_sheets
from zitron_monitoring.utils import parse_time_to_datetime, CONDITION_MAP
from zitron_monitoring.general import radial_basis_grid
from .processing import _extract_frequency_arrays


def plot_variador(velocidades, tensiones, consumos, potencias, frecuencias, rpms, title="Datos Variador"):
    """Dibuja un grid 2x3 con scatter plots usando Plotly.
    
    - Para la serie 'velocidades' se usa como eje X la propia velocidad (%).
    - Para la serie '%Velocidad (serie)' (último subplot) se usa el índice como X.
    """
    # asegurarse de listas/arrays
    x_vel = list(velocidades)
    y_list = [
        (tensiones, "Tensión (V)"),
        (consumos, "Consumo (A)"),
        (potencias, "Potencia"),
        (frecuencias, "Frecuencia (Hz)"),
        (rpms, "RPM"),
        (velocidades, "%Velocidad (serie)"),
    ]
    
    fig = make_subplots(rows=2, cols=3, subplot_titles=[
        "Tensión", "Consumo", "Potencia", "Frecuencia", "RPM", "%Velocidad (serie)"
    ])
    
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    
    # Añadir trazas
    for idx, (y, label) in enumerate(y_list):
        row = idx // 3 + 1
        col = idx % 3 + 1
        if label == "%Velocidad (serie)":
            x = list(range(len(y)))
            x_title = "Índice"
        else:
            x = x_vel
            x_title = "%Velocidad"
        fig.add_trace(
            go.Scatter(x=x, y=list(y), mode="markers",
                       name=label, marker=dict(color=colors[idx]),
                       hovertemplate=f"{label}: %{{y}}<br>X: %{{x}}<extra></extra>"),
            row=row, col=col
        )
        # configurar ejes individuales si se desea (aquí solo etiquetas generales)
        fig.update_xaxes(title_text=x_title, row=row, col=col)
        fig.update_yaxes(title_text=label, row=row, col=col)
    
    fig.update_layout(height=700, width=1100, title_text=title, showlegend=False,
                      margin=dict(t=60, l=50, r=20, b=50))
    return fig

def plot_velocidad(speed_files, timestamps, title="Velocidades Jet"):
    """
    Función que dibuja el timeline de velocidades con Plotly.
    - speed_files: lista de nombres de ficheros.
    - timestamps: diccionario label -> "MM:SS-MM:SS".
    """

    plot_data = []
    for sf in speed_files:
        # extraer velocidad del nombre
        token = sf.replace('speed_', '').split(' ')[0].split('.')[0]
        if token in CONDITION_MAP:
            # obtener etiqueta a partir de la velocidad
            label = CONDITION_MAP[token]
            # obtener timestamp para esta velocidad
            print("Label:", label, "token:", token, "timestamps:", timestamps)
            if label in timestamps:
                time_dt = parse_time_to_datetime(timestamps[label])
                try:
                    vel = int(token)
                except ValueError:
                    # por si hay formatos raros
                    continue
                plot_data.append({'time': time_dt, 'velocity_pct': vel, 'label': label})

    if not plot_data:
        raise ValueError("No se han encontrado entradas válidas en `speed_files` con el map/timestamps proporcionados.")

    df_plot = pd.DataFrame(plot_data).drop_duplicates(subset=['velocity_pct']).sort_values('time')

    df_directo = df_plot[df_plot['velocity_pct'] > 0]
    df_inverso = df_plot[df_plot['velocity_pct'] < 0]

    # crear figura plotly
    fig = go.Figure()

    if not df_directo.empty:
        fig.add_trace(go.Scatter(
            x=df_directo['time'], y=df_directo['velocity_pct'],
            mode='lines+markers', name='Directo',
            line=dict(width=1), marker=dict(symbol='circle', size=8)
        ))
    if not df_inverso.empty:
        fig.add_trace(go.Scatter(
            x=df_inverso['time'], y=df_inverso['velocity_pct'],
            mode='lines+markers', name='Inverso',
            line=dict(width=1), marker=dict(symbol='square', size=8, color='orange')
        ))

    # anotaciones por punto
    annotations = []
    for _, r in df_plot.iterrows():
        annotations.append(dict(
            x=r['time'], y=r['velocity_pct'],
            text=f"{abs(int(r['velocity_pct']))}%",
            showarrow=False, xanchor="left", yanchor="bottom",
            font=dict(size=10), opacity=0.8, xshift=6, yshift=2
        ))

    # línea horizontal y formato ejes
    fig.update_layout(
        title=title,
        xaxis=dict(title="Hora", type="date", tickformat="%M:%S"),
        yaxis=dict(title="Velocidad Jet (%)", zeroline=False),
        annotations=annotations,
        shapes=[dict(type="line", xref="paper", x0=0, x1=1, yref="y", y0=0, y1=0,
                     line=dict(color="gray", width=1, dash="dash"))],
        height=400, width=900,
        margin=dict(t=50, l=60, r=20, b=50),
        showlegend=True
    )

    fig.update_yaxes(zeroline=True, zerolinecolor="lightgray", gridcolor="rgba(0,0,0,0.05)")
    return fig

def plot_vibration_map(
    f_fun: float,
    freqs: np.ndarray,
    variable: np.ndarray,
    u: np.ndarray,
    tu: np.ndarray,
    title: str,
    *,
    sigma_freq: float = 0.0,
    sigma_time: float = 0.0,
    col_width: float = 0.8,
    cmap: str = "viridis",
) -> None:
    """Plot a time-frequency vibration diagram with optional smoothing."""
    mask = freqs > 0
    freqs = freqs[mask]
    z_raw = variable[:, mask].T
    hours = np.arange(z_raw.shape[1])
    grid_t, grid_f = np.meshgrid(hours, freqs)

    z_smooth = gaussian_filter(z_raw, sigma=(sigma_freq, sigma_time), mode="nearest")

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(12, 6),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05},
        constrained_layout=True,
    )

    mesh = ax1.pcolormesh(grid_t, grid_f, z_smooth, shading="auto", cmap=cmap)
    ax1.set_yscale("log")
    f_min, f_max = float(freqs.min()), float(freqs.max())
    if math.isclose(f_min, f_max):
        f_max = f_min * 1.001
    ax1.set_ylim(f_min, f_max)
    ax1.yaxis.set_major_locator(LogLocator(base=f_fun, subs=np.arange(1, 10), numticks=100))
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{int(v)}"))
    ax1.set_ylabel("Frecuencia [Hz]")
    ax1.set_title(title)

    for hour in hours:
        norm = (z_smooth[:, hour] - z_smooth[:, hour].min())
        denom = z_smooth[:, hour].max() - z_smooth[:, hour].min()
        if denom > 0:
            norm /= denom
        else:
            norm = np.zeros_like(z_smooth[:, hour])
        x_off = (norm - 0.5) * col_width
        x = hour + x_off
        ax1.plot(x, freqs, color="w", lw=1.0, alpha=0.6)

    fig.colorbar(mesh, ax=ax1, label="log(amplitud)")

    if np.issubdtype(tu.dtype, np.datetime64):
        dt_mid = tu.astype("datetime64[D]")
        secs = (tu - dt_mid).astype("timedelta64[s]").astype(float)
        tu_hours = secs / 3600.0
    else:
        tu_hours = np.asarray(tu, dtype=float)

    ax2.plot(tu_hours, u, "-o")
    ax2.set_xlabel("Hora del día")
    ax2.set_ylabel("u")
    ax2.grid(True)
    ax2.set_xlim(0, 23)
    ax2.xaxis.set_major_locator(plt.MultipleLocator(1))
    ax2.xaxis.set_minor_locator(plt.MultipleLocator(0.5))
    ax2.xaxis.set_major_formatter(plt.FuncFormatter(lambda h, pos: f"{int(h):02d}:00"))

    plt.xticks(rotation=90)
    plt.show()


def compute_band_energy(frequencies: np.ndarray, spectrum: np.ndarray, band_edges: Iterable[float]) -> np.ndarray:
    """Integrate spectral energy over the specified frequency bands."""
    frequencies = np.asarray(frequencies)
    spectrum = np.asarray(spectrum)
    freq = frequencies[0]
    df = np.diff(freq).mean()
    band_edges = list(band_edges)
    energies = np.zeros((spectrum.shape[0], len(band_edges) - 1))
    for idx in range(len(band_edges) - 1):
        low, high = band_edges[idx], band_edges[idx + 1]
        mask = (freq >= low) & (freq < high)
        energies[:, idx] = np.sum(spectrum[:, mask] ** 2, axis=1) * df
    return energies


def plot_frequency_difference_map(
    f_fun: float,
    z_raw_a: np.ndarray,
    z_raw_b: np.ndarray,
    f_log: np.ndarray,
    id_a: str,
    id_b: str,
    datos,
    *,
    min_freq: float = 20,
    figsize: tuple[int, int] = (10, 10),
    sigma_freq: float = 0.0,
    sigma_time: float = 0.0,
) -> None:
    """Plot squared differences between the spectra of two ventilators."""
    mask = f_log > min_freq
    f_log_filt = f_log[mask]
    z_a = z_raw_a[mask, :]
    z_b = z_raw_b[mask, :]
    hours = np.arange(z_a.shape[1])
    grid_t, grid_f = np.meshgrid(hours, f_log_filt)

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=figsize,
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05},
        constrained_layout=True,
    )

    z_a = gaussian_filter(z_a, sigma=(sigma_freq, sigma_time), mode="nearest")
    z_b = gaussian_filter(z_b, sigma=(sigma_freq, sigma_time), mode="nearest")
    err = (np.abs(z_a - z_b)) ** 2
    mesh = ax1.pcolormesh(grid_t, grid_f, err, shading="auto")

    ax1.set_yscale("log")
    f_min, f_max = float(f_log_filt.min()), float(f_log_filt.max())
    if math.isclose(f_min, f_max):
        f_max = f_min * 1.001
    ax1.set_ylim(f_min, f_max)
    ax1.yaxis.set_major_locator(LogLocator(base=f_fun, subs=np.arange(1, 10), numticks=100))
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{int(v)}"))
    ax1.set_ylabel("Frecuencia [Hz]")
    ax1.set_title(f"Diferencias entre {id_a} y {id_b}")
    fig.colorbar(mesh, ax=ax1, label="(log(ID1)-log(ID2))**2")

    for ident, alpha in [(id_a, 1.0), (id_b, 0.5)]:
        u = datos[f"Velocidad\nJet-{ident}"].values
        tu = datos["Fecha"].values
        dt_mid = tu.astype("datetime64[D]")
        secs = (tu - dt_mid).astype("timedelta64[s]").astype(float)
        tu_hours = secs / 3600.0
        ax2.plot(tu_hours, u, alpha=alpha, label=ident)

    ax2.set_xlabel("Hora del día")
    ax2.set_ylabel("u")
    ax2.grid(True)
    ax2.set_xlim(0, 23)
    ax2.legend()
    plt.show()


def regrid_log_spectrum(spectrum: np.ndarray, freqs: np.ndarray, eps: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    """Resample a spectrum to logarithmic frequencies and return log amplitudes."""
    freqs = np.asarray(freqs, dtype=float)
    spectrum = np.asarray(spectrum, dtype=float)
    if spectrum.shape[0] != freqs.shape[0]:
        raise ValueError("Las dimensiones del espectro y de las frecuencias no coinciden.")

    positive_mask = freqs > 0
    valid_freqs = freqs[positive_mask]
    valid_spectrum = spectrum[positive_mask, :]

    if len(valid_freqs) == 0:
        raise ValueError("Se necesita al menos una frecuencia positiva para representar el espectro.")

    if len(valid_freqs) == 1:
        min_freq = float(valid_freqs[0])
        valid_freqs = np.array([min_freq, min_freq * 1.001], dtype=float)
        valid_spectrum = np.vstack([valid_spectrum, valid_spectrum])

    min_freq = float(valid_freqs.min())
    max_freq = float(valid_freqs.max())
    grid_size = len(valid_freqs)

    if min_freq <= 0 or max_freq <= 0:
        raise ValueError("Las frecuencias mínimas y máximas deben ser positivas.")

    if math.isclose(min_freq, max_freq):
        max_freq = min_freq * 1.001

    log_freqs = np.logspace(np.log10(min_freq), np.log10(max_freq), grid_size)
    z = np.empty((len(log_freqs), valid_spectrum.shape[1]))
    for idx in range(valid_spectrum.shape[1]):
        column = valid_spectrum[:, idx]
        z[:, idx] = np.interp(log_freqs, valid_freqs, np.log(column + eps))
    return z, log_freqs


def prepare_frequency_plots(config, datos_filtrados):
    """Prepare and display frequency analysis plots for vibrations data."""
    spectra_path = config.get("espectros", config.get("frequency_spectra"))
    if not spectra_path:
        return

    key_espectros = "espectros" if "espectros" in config else "frequency_spectra"
    sheets = load_frequency_sheets(config, key=key_espectros)
    band_edges = [0, 100, 250, 500, 3000]
    fundamental = config.get("fundamental_frequency", 1465 / 60)

    for sheet_name, sheet in sheets.items():
        ventilator_id = sheet_name.split("-")[1]
        frequencies, velocity, acceleration = _extract_frequency_arrays(sheet)

        vel_energy = compute_band_energy(frequencies, velocity, band_edges)
        acc_energy = compute_band_energy(frequencies, acceleration, band_edges)

        u = datos_filtrados[f"Velocidad\nJet-{ventilator_id}"].values
        tu = datos_filtrados["Fecha"].values

        times = np.arange(24)
        plot_energy_bands(times, vel_energy, band_edges, f"Energía Vibración (Velocidad) {sheet_name}", u, tu)
        plot_energy_bands(times, acc_energy, band_edges, f"Energía Vibración (Aceleración) {sheet_name}", u, tu)

        plot_vibration_map(fundamental, frequencies[0, :], velocity, u, tu, "Diagrama Tiempo-Frecuencia: Velocidad (log escala)")

    if {"JET-001D", "JET-002D"}.issubset(sheets.keys()):
        freq_1, vel_1, _ = _extract_frequency_arrays(sheets["JET-001D"])
        freq_2, vel_2, _ = _extract_frequency_arrays(sheets["JET-002D"])
        z1, f_log = regrid_log_spectrum(vel_1.T, freq_1[0])
        z2, _ = regrid_log_spectrum(vel_2.T, freq_2[0])
        plot_frequency_difference_map(fundamental, z1, z2, f_log, "001D", "002D", datos_filtrados)

def plot_energy_bands(velocities_array, energies_array, band_edges, title):
    """Crear gráfico de energía por bandas con Plotly"""
    # Ordenar por velocidad
    sort_indices = np.argsort(velocities_array)
    velocities_sorted = velocities_array[sort_indices]
    energies_sorted = energies_array[sort_indices]
    
    # Crear figura con subplots
    fig = make_subplots(
        rows=2, cols=1,
        row_heights=[0.67, 0.33],
        subplot_titles=(title, 'Velocidad Jet'),
        vertical_spacing=0.12
    )
    
    # Plot 1: Energía por bandas (log scale)
    log_energies = np.log(energies_sorted + 1e-12)
    band_labels = [f"{band_edges[i]}-{band_edges[i+1]} Hz" for i in range(len(band_edges) - 1)]
    
    for idx, label in enumerate(band_labels):
        fig.add_trace(
            go.Scatter(
                x=velocities_sorted,
                y=log_energies[:, idx],
                mode='lines+markers',
                name=label,
                line=dict(width=2),
                marker=dict(size=6),
                opacity=0.7
            ),
            row=1, col=1
        )
    
    # Plot 2: Velocidad Jet
    fig.add_trace(
        go.Scatter(
            x=velocities_sorted,
            y=velocities_sorted,
            mode='lines',
            name='Velocidad',
            line=dict(width=2),
            opacity=0.7,
            showlegend=False
        ),
        row=2, col=1
    )
    
    # Actualizar ejes
    fig.update_xaxes(title_text="Velocidad (%)", row=2, col=1, tickmode='array', 
                     tickvals=velocities_sorted, ticktext=[f'{int(v)}' for v in velocities_sorted])
    fig.update_yaxes(title_text="log Energía", row=1, col=1)
    fig.update_yaxes(title_text="Velocidad", row=2, col=1)
    
    # Layout general
    fig.update_layout(
        height=600,
        showlegend=True,
        legend=dict(x=1.02, y=1, xanchor='left', yanchor='top'),
        hovermode='x unified'
    )
    
    return fig


def plot_vibration_map(file_list, file_prefix, freq_col, value_col, title, path):
    """Crear mapa de vibración tiempo-frecuencia con Plotly"""
    
    # Cargar datos y organizar por condición
    data_dict = {}
    for file_name in file_list:
        condition = file_name.replace(f'{file_prefix}_', '').split(' ')[0].split('.')[0]
        if condition in CONDITION_MAP:
            try:
                file_path = f"{path}{file_name}"
                df = pd.read_csv(file_path, sep=';')
                df[freq_col] = pd.to_numeric(df[freq_col], errors='coerce')
                df[value_col] = pd.to_numeric(df[value_col], errors='coerce')
                df = df.dropna()
                
                if condition not in data_dict:
                    data_dict[condition] = []
                data_dict[condition].append(df)
            except Exception as e:
                print(f"Error loading {file_name}: {e}")
                continue
    
    # Procesar y ordenar por velocidad
    conditions_sorted = sorted(data_dict.keys(), key=lambda x: int(x))
    velocities = [int(c) for c in conditions_sorted]
    
    # Crear matriz de espectros (frecuencia x condiciones)
    first_condition = conditions_sorted[0]
    dfs = data_dict[first_condition]
    frequencies = dfs[0][freq_col].values
    
    # Filtrar frecuencias positivas
    mask = frequencies > 0
    freqs_filtered = frequencies[mask]
    
    # Matriz de amplitudes
    z_matrix = []
    for condition in conditions_sorted:
        dfs = data_dict[condition]
        avg_spectrum = np.mean([df[value_col].values for df in dfs], axis=0)
        z_matrix.append(avg_spectrum[mask])
    
    z_matrix = np.array(z_matrix).T  # Transponer: (n_freqs, n_conditions)
    
    # Calcular log10
    log_z = np.log10(z_matrix + 1e-12)
    
    # Crear figura con subplots
    fig = make_subplots(
        rows=2, cols=1,
        row_heights=[0.7, 0.3],
        subplot_titles=(title, 'Velocidad Jet'),
        vertical_spacing=0.12
    )
    
    # Plot 1: Heatmap
    heatmap = go.Heatmap(
        x=velocities,
        y=freqs_filtered,
        z=log_z,
        colorscale='Viridis',
        colorbar=dict(
            title='log10(amplitud)',
            len=0.7,
            y=0.85
        )
    )
    fig.add_trace(heatmap, row=1, col=1)
    
    # Plot 2: Velocidad
    velocities_array = np.array(velocities)
    line = go.Scatter(
        x=velocities_array,
        y=velocities_array,
        mode='lines+markers',
        name='Velocidad',
        line=dict(width=2),
        marker=dict(size=8)
    )
    fig.add_trace(line, row=2, col=1)
    
    # Configurar ejes
    fig.update_xaxes(title_text='Velocidad (%)', row=2, col=1)
    fig.update_yaxes(title_text='Frecuencia [Hz]', type='log', row=1, col=1)
    fig.update_yaxes(title_text='Velocidad', row=2, col=1)
    
    # Layout general
    fig.update_layout(
        height=800,
        showlegend=True,
        hovermode='closest'
    )
    
    return fig


def figure_render_grid_plot(
    df: pd.DataFrame,
    group_dict: dict[str, str],
    ncols: int = 2,
) -> go.Figure:
    """Return a Plotly figure mirroring ``render_grid_plot``."""

    if not group_dict:
        raise ValueError("group_dict no puede estar vacío.")

    groups = list(group_dict.items())
    nplots = len(groups)
    ncols = max(1, ncols)
    nrows = max(1, math.ceil(nplots / ncols))

    subplot_titles = [title for title, _ in groups]
    fig = make_subplots(rows=nrows, cols=ncols, shared_xaxes=True, subplot_titles=subplot_titles)

    if "Fecha" in df.columns:
        x_values = pd.to_datetime(df["Fecha"])
        xaxis_title = "Hora"
        xaxis_type = "date"
    else:
        x_values = df.index
        xaxis_title = "Periodo"
        xaxis_type = None

    for idx, (title, pattern) in enumerate(groups):
        regex = re.compile(pattern)
        columns = [col for col in df.columns if regex.search(col)]
        row = idx // ncols + 1
        col = idx % ncols + 1

        if not columns:
            axis_index = idx + 1
            xref = "x domain" if axis_index == 1 else f"x{axis_index} domain"
            yref = "y domain" if axis_index == 1 else f"y{axis_index} domain"
            fig.add_annotation(
                text=f"Sin datos para '{pattern}'",
                x=0.5,
                y=0.5,
                xref=xref,
                yref=yref,
                showarrow=False,
                font=dict(color="gray"),
            )
            continue

        for column in columns:
            if column.startswith("Temp") or "Temperatura" in column:
                suffix = " (°C)"
            else:
                suffix = " (m/s)"
            fig.add_trace(
                go.Scatter(
                    x=x_values,
                    y=df[column],
                    mode="lines",
                    name=f"{column}{suffix}",
                ),
                row=row,
                col=col,
            )

        unit_label = "m/s"
        if any(col.startswith("Temp") or "Temperatura" in col for col in columns):
            unit_label = "°C"

        fig.update_xaxes(title_text=xaxis_title, row=row, col=col)
        if xaxis_type:
            fig.update_xaxes(type=xaxis_type, row=row, col=col)
        fig.update_yaxes(title_text=unit_label, row=row, col=col)

    fig.update_layout(
        height=max(400, 260 * nrows),
        legend=dict(orientation="h", x=0.5, xanchor="center", y=1.15, yanchor="bottom"),
        margin=dict(t=140, b=60, l=40, r=30),
    )
    return fig


def figure_two_fan_simulation(
    fechas: Sequence,
    u1: np.ndarray,
    u2: np.ndarray,
    y_measured: np.ndarray,
    y_model: np.ndarray,
    fan1_id: str,
    fan2_id: str,
    ane_id: str,
    *,
    speed_scale: float = 100.0,
) -> go.Figure:
    """Return the two-fan simulation as a Plotly line chart."""

    fechas = pd.to_datetime(fechas)
    fig = go.Figure()

    if speed_scale:
        fig.add_trace(
            go.Scatter(
                x=fechas,
                y=np.asarray(u1) / speed_scale,
                name=f"Velocidad Jet-00{fan1_id} / {speed_scale}",
                mode="lines",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=fechas,
                y=np.asarray(u2) / speed_scale,
                name=f"Velocidad Jet-00{fan2_id} / {speed_scale}",
                mode="lines",
            )
        )
    else:
        fig.add_trace(
            go.Scatter(x=fechas, y=u1, name=f"Velocidad Jet-00{fan1_id}", mode="lines")
        )
        fig.add_trace(
            go.Scatter(x=fechas, y=u2, name=f"Velocidad Jet-00{fan2_id}", mode="lines")
        )

    fig.add_trace(
        go.Scatter(
            x=fechas,
            y=y_measured,
            name=f"ANE-00{ane_id}",
            mode="lines",
            line=dict(color="rgba(99,99,99,0.6)", dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(x=fechas, y=y_model, name="Modelo", mode="lines", line=dict(width=3))
    )

    fig.update_layout(
        title=f"Simulación ANE-00{ane_id}",
        xaxis_title="Hora",
        xaxis=dict(type="date"),
        yaxis_title="Respuesta (u relativa)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(t=60, b=40, l=40, r=20),
        height=360,
    )
    return fig


def figure_four_fan_simulation(
    fechas: Sequence,
    u1: np.ndarray,
    u2: np.ndarray,
    u3: np.ndarray,
    u4: np.ndarray,
    y_measured: np.ndarray,
    y_model: np.ndarray,
    fan_ids: Sequence[str],
    ane_id: str,
    *,
    speed_scale: float = 100.0,
) -> go.Figure:
    """Return the four-fan simulation as a Plotly line chart."""

    if len(fan_ids) != 4:
        raise ValueError("Se requieren exactamente cuatro identificadores de ventilador.")

    fechas = pd.to_datetime(fechas)
    fig = go.Figure()
    speeds = (u1, u2, u3, u4)
    dash_styles = ("solid", "dash", "solid", "dash")

    for speed, fan_id, dash in zip(speeds, fan_ids, dash_styles):
        scaled = np.asarray(speed) / speed_scale if speed_scale else np.asarray(speed)
        label = f"Velocidad Jet-00{fan_id}"
        if speed_scale:
            label += f" / {speed_scale}"
        fig.add_trace(
            go.Scatter(
                x=fechas,
                y=scaled,
                name=label,
                mode="lines",
                line=dict(dash=dash),
            )
        )

    fig.add_trace(
        go.Scatter(
            x=fechas,
            y=y_measured,
            name=f"ANE-00{ane_id}",
            mode="lines",
            line=dict(color="rgba(99,99,99,0.6)", dash="dot"),
        )
    )
    fig.add_trace(go.Scatter(x=fechas, y=y_model, name="Modelo", mode="lines", line=dict(width=3)))

    fig.update_layout(
        title=f"Simulación ANE-00{ane_id}",
        xaxis_title="Hora",
        xaxis=dict(type="date"),
        yaxis_title="Respuesta (u relativa)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(t=60, b=40, l=40, r=20),
        height=380,
    )
    return fig


def figure_contour_lines(
    u1: np.ndarray,
    u2: np.ndarray,
    y1: np.ndarray,
    y2: np.ndarray,
    label_u1: str,
    label_u2: str,
    label_y1: str,
    label_y2: str,
    *,
    grid_res: int = 100,
    levels: int = 20,
) -> go.Figure:
    """Return contour surfaces relating jets to anemometer responses."""

    u1 = np.asarray(u1)
    u2 = np.asarray(u2)
    y1 = np.asarray(y1)
    y2 = np.asarray(y2)

    u1_lin = np.linspace(u1.min(), u1.max(), grid_res)
    u2_lin = np.linspace(u2.min(), u2.max(), grid_res)
    grid_u1, grid_u2 = np.meshgrid(u1_lin, u2_lin)

    z1 = radial_basis_grid(u1, u2, y1, grid_u1, grid_u2)
    z2 = radial_basis_grid(u1, u2, y2, grid_u1, grid_u2)

    fig = make_subplots(rows=1, cols=2, subplot_titles=[label_y1, label_y2], shared_yaxes=True)

    contour_kwargs = dict(colorscale="Viridis", contours=dict(showlabels=True))

    fig.add_trace(
        go.Contour(
            x=u1_lin,
            y=u2_lin,
            z=z1,
            ncontours=levels,
            showscale=True,
            colorbar=dict(
                title=dict(text=label_y1, font=dict(size=12), side="top"),
                x=-0.12,
                xanchor="right",
                len=0.8,
            ),
            **contour_kwargs,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=u1,
            y=u2,
            mode="markers",
            name="Muestras",
            marker=dict(color="black", size=4),
            legendgroup="samples",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Contour(
            x=u1_lin,
            y=u2_lin,
            z=z2,
            ncontours=levels,
            showscale=True,
            colorbar=dict(
                title=dict(text=label_y2, font=dict(size=12), side="top"),
                x=1.02,
                xanchor="left",
                len=0.8,
            ),
            **contour_kwargs,
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=u1,
            y=u2,
            mode="markers",
            name="Muestras",
            marker=dict(color="black", size=4),
            showlegend=False,
            legendgroup="samples",
        ),
        row=1,
        col=2,
    )

    fig.update_xaxes(title_text=label_u1, row=1, col=1)
    fig.update_xaxes(title_text=label_u1, row=1, col=2)
    fig.update_yaxes(title_text=label_u2, row=1, col=1)
    fig.update_layout(height=480, margin=dict(t=60, b=40, l=140, r=140))
    return fig


def _to_hours(timestamps: Sequence) -> np.ndarray:
    """Convert timestamps or numeric arrays to hours."""

    values = np.asarray(timestamps)
    if np.issubdtype(values.dtype, np.datetime64):
        midnight = values.astype("datetime64[D]")
        seconds = (values - midnight).astype("timedelta64[s]").astype(float)
        return seconds / 3600.0
    return values.astype(float)


def figure_energy_bands(
    times: np.ndarray,
    energies: np.ndarray,
    band_edges: Iterable[float],
    title: str,
    u: np.ndarray,
    tu: Sequence,
) -> go.Figure:
    """Return the spectral energy evolution figure."""

    log_energy = np.log(np.asarray(energies) + 1e-12)
    times = np.asarray(times)
    tu_hours = _to_hours(tu)

    band_edges = list(band_edges)
    labels = [f"{band_edges[i]}–{band_edges[i + 1]} Hz" for i in range(len(band_edges) - 1)]

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.7, 0.3],
        subplot_titles=[title, "Velocidad Jet"],
    )

    for idx, label in enumerate(labels):
        fig.add_trace(
            go.Scatter(x=times, y=log_energy[:, idx], mode="lines", name=label),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(x=tu_hours, y=u, mode="lines", name="Velocidad", line=dict(width=3)),
        row=2,
        col=1,
    )

    fig.update_yaxes(title_text="log Energía", row=1, col=1)
    fig.update_yaxes(title_text="Velocidad", row=2, col=1)
    fig.update_xaxes(title_text="Hora del día", row=2, col=1)
    fig.update_layout(
        height=600,
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="center", x=0.5),
        margin=dict(t=80, b=60, l=50, r=30),
    )
    return fig


def figure_vibration_map(
    f_fun: float,
    freqs: np.ndarray,
    variable: np.ndarray,
    u: np.ndarray,
    tu: Sequence,
    title: str,
    *,
    sigma_freq: float = 0.0,
    sigma_time: float = 0.0,
    col_width: float = 0.8,
) -> go.Figure:
    """Return the time-frequency vibration map as a Plotly figure."""

    freqs = np.asarray(freqs)
    mask = freqs > 0
    freqs = freqs[mask]
    z_raw = np.asarray(variable)[:, mask].T

    hours = np.arange(z_raw.shape[1])
    z_smooth = gaussian_filter(z_raw, sigma=(sigma_freq, sigma_time), mode="nearest")

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.7, 0.3],
        subplot_titles=[title, "Velocidad Jet"],
    )

    heatmap = go.Heatmap(
        x=hours,
        y=freqs,
        z=z_smooth,
        colorscale="Viridis",
        colorbar=dict(title="log(amplitud)", x=1.08, xanchor="left", len=0.75),
    )
    fig.add_trace(heatmap, row=1, col=1)

    for hour in hours:
        column = z_smooth[:, hour]
        span = column.max() - column.min()
        if span > 0:
            norm = (column - column.min()) / span
        else:
            norm = np.zeros_like(column)
        x_offset = hour + (norm - 0.5) * col_width
        fig.add_trace(
            go.Scatter(
                x=x_offset,
                y=freqs,
                mode="lines",
                line=dict(color="white", width=1),
                opacity=0.6,
                hoverinfo="skip",
                showlegend=False,
            ),
            row=1,
            col=1,
        )

    fig.update_yaxes(type="log", row=1, col=1)
    fig.update_yaxes(title_text="Frecuencia [Hz]", row=1, col=1)

    tu_hours = _to_hours(tu)
    fig.add_trace(go.Scatter(x=tu_hours, y=u, mode="lines+markers", name="Velocidad", line=dict(width=3)), row=2, col=1)
    fig.update_yaxes(title_text="u", row=2, col=1)
    fig.update_xaxes(title_text="Hora del día", row=2, col=1)

    fig.update_layout(height=640, margin=dict(t=80, b=60, l=60, r=140))
    return fig


def figure_frequency_difference_map(
    f_fun: float,
    z_raw_a: np.ndarray,
    z_raw_b: np.ndarray,
    f_log: np.ndarray,
    id_a: str,
    id_b: str,
    datos: pd.DataFrame,
    *,
    min_freq: float = 20.0,
    sigma_freq: float = 0.0,
    sigma_time: float = 0.0,
) -> go.Figure:
    """Return the squared differences between two spectra as a Plotly figure."""

    mask = f_log > min_freq
    f_log_filt = f_log[mask]
    z_a = np.asarray(z_raw_a)[mask, :]
    z_b = np.asarray(z_raw_b)[mask, :]

    z_a = gaussian_filter(z_a, sigma=(sigma_freq, sigma_time), mode="nearest")
    z_b = gaussian_filter(z_b, sigma=(sigma_freq, sigma_time), mode="nearest")
    err = np.square(np.abs(z_a - z_b))

    hours = np.arange(err.shape[1])

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.7, 0.3],
        subplot_titles=[f"Diferencias entre {id_a} y {id_b}", "Velocidades"],
    )

    heatmap = go.Heatmap(
        x=hours,
        y=f_log_filt,
        z=err,
        colorscale="Viridis",
        colorbar=dict(title="(log A - log B)^2", x=1.08, xanchor="left", len=0.7),
    )
    fig.add_trace(heatmap, row=1, col=1)
    fig.update_yaxes(type="log", title_text="Frecuencia [Hz]", row=1, col=1)

    for ident, alpha in ((id_a, 1.0), (id_b, 0.5)):
        column = f"Velocidad\nJet-{ident}"
        if column not in datos.columns:
            continue
        tu = datos["Fecha"].values
        tu_hours = _to_hours(tu)
        fig.add_trace(
            go.Scatter(
                x=tu_hours,
                y=datos[column].values,
                mode="lines",
                name=ident,
                opacity=alpha,
            ),
            row=2,
            col=1,
        )

    fig.update_yaxes(title_text="u", row=2, col=1)
    fig.update_xaxes(title_text="Hora del día", row=2, col=1)
    fig.update_layout(height=620, margin=dict(t=80, b=60, l=60, r=140))
    return fig