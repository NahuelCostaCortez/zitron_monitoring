"""General purpose utilities for visualization and simulation plotting."""

from __future__ import annotations

import math
import re
from typing import Sequence

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator


def render_grid_plot(df, group_dict, ncols: int = 2, figsize_per_plot: tuple[int, int] = (6, 4)) -> None:
    """Draw a grid of subplots filtering DataFrame columns by regex patterns."""
    nplots = len(group_dict)
    nrows = math.ceil(nplots / ncols)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(figsize_per_plot[0] * ncols, figsize_per_plot[1] * nrows),
        sharex=True,
        sharey=False,
    )
    axes = axes.flatten() if nplots > 1 else [axes]

    used_datetime_axis = False

    for ax, (title, pattern) in zip(axes, group_dict.items()):
        regex = re.compile(pattern)
        columns = [col for col in df.columns if regex.search(col)]
        is_datetime_axis = False
        if not columns:
            ax.text(
                0.5,
                0.5,
                f'No hay columnas que coincidan con\n"{pattern}"',
                ha="center",
                va="center",
                fontsize=10,
                color="gray",
            )
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            if "Fecha" in df.columns:
                x_values = pd.to_datetime(df["Fecha"])
                used_datetime_axis = True
                is_datetime_axis = True
            else:
                x_values = df.index
            for column in columns:
                ax.plot(x_values, df[column], label=column, lw=1.0, alpha=0.7)
            ax.legend(fontsize=6, loc="upper right", ncol=1)
        ax.set_xlabel("Hora" if is_datetime_axis else "Periodo")
        ax.set_title(title, fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.4)

    for ax in axes[nplots:]:
        fig.delaxes(ax)

    if used_datetime_axis:
        for ax in axes[:nplots]:
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        fig.autofmt_xdate()

    plt.tight_layout()
    plt.show()


def plot_two_fan_simulation(
    fechas,
    u1: np.ndarray,
    u2: np.ndarray,
    y_measured: np.ndarray,
    y_model: np.ndarray,
    fan1_id: str,
    fan2_id: str,
    ane_id: str,
    *,
    speed_scale: float = 100.0,
    figsize: tuple[int, int] = (12, 3),
) -> None:
    """Plot measured vs modelled anemometer response with driving jet speeds."""
    fechas = pd.to_datetime(fechas)

    _, ax = plt.subplots(figsize=figsize)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M:%S"))
    if speed_scale:
        ax.plot(fechas, u1 / speed_scale, label=f"Velocidad\\nJet-00{fan1_id}")
        ax.plot(fechas, u2 / speed_scale, label=f"Velocidad\\nJet-00{fan2_id}")
    else:
        ax.plot(fechas, u1, label=f"Velocidad\\nJet-00{fan1_id}")
        ax.plot(fechas, u2, label=f"Velocidad\\nJet-00{fan2_id}")
    ax.plot(fechas, y_measured, alpha=0.2, label=f"ANE-00{ane_id}")
    ax.plot(fechas, y_model, label="Modelo")
    ax.set_xlabel("Hora")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.set_title(f"Simulación ANE-00{ane_id}")
    ax.legend(fontsize=6, loc="upper right", ncol=1)
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.show()


def plot_four_fan_simulation(
    fechas,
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
    figsize: tuple[int, int] = (12, 3),
) -> None:
    """Plot four fan speeds against measured and modelled anemometer responses."""
    if len(fan_ids) != 4:
        raise ValueError("Se requieren exactamente cuatro identificadores de ventilador.")

    fechas = pd.to_datetime(fechas)
    _, ax = plt.subplots(figsize=figsize)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M:%S"))

    speeds = (u1, u2, u3, u4)
    alphas = (0.3, 0.3, 1.0, 1.0)
    for speed, fan_id, alpha in zip(speeds, fan_ids, alphas):
        trace = speed / speed_scale if speed_scale else speed
        ax.plot(fechas, trace, label=f"Velocidad\\nJet-00{fan_id}", alpha=alpha)

    ax.plot(fechas, y_measured, alpha=0.2, label=f"ANE-00{ane_id}")
    ax.plot(fechas, y_model, label="Modelo")
    ax.set_xlabel("Hora")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.set_title(f"Simulación ANE-00{ane_id}")
    ax.legend(fontsize=6, loc="upper right", ncol=1)
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.show()


def radial_basis_grid(
    u1: np.ndarray,
    u2: np.ndarray,
    y: np.ndarray,
    grid_u1: np.ndarray,
    grid_u2: np.ndarray,
    *,
    kernel: str = "linear",
    smoothing: float = 1.0,
    epsilon: float | None = None,
    neighbors: int | None = None,
) -> np.ndarray:
    """Interpolate scattered points onto a grid using an RBF interpolator."""
    points = np.vstack([u1, u2]).T
    scale_invariant = {"linear", "cubic", "quintic", "thin_plate_spline"}
    if kernel not in scale_invariant and epsilon is None:
        from scipy.spatial.distance import pdist

        epsilon = np.median(pdist(points))

    interpolator = RBFInterpolator(
        points,
        y,
        kernel=kernel,
        smoothing=smoothing,
        epsilon=epsilon,
        neighbors=neighbors,
    )
    pts_pred = np.column_stack([grid_u1.ravel(), grid_u2.ravel()])
    z_flat = interpolator(pts_pred)
    return z_flat.reshape(grid_u1.shape)


def plot_contour_lines(
    u1: np.ndarray,
    u2: np.ndarray,
    y1: np.ndarray,
    y2: np.ndarray,
    label_u1: str,
    label_u2: str,
    label_y1: str,
    label_y2: str,
    grid_res: int = 100,
    levels: int = 10,
) -> None:
    """Draw contour plots relating two actuator signals with two responses."""
    u1 = np.asarray(u1)
    u2 = np.asarray(u2)
    y1 = np.asarray(y1)
    y2 = np.asarray(y2)

    u1_lin = np.linspace(u1.min(), u1.max(), grid_res)
    u2_lin = np.linspace(u2.min(), u2.max(), grid_res)
    grid_u1, grid_u2 = np.meshgrid(u1_lin, u2_lin)

    z1 = radial_basis_grid(u1, u2, y1, grid_u1, grid_u2)
    z2 = radial_basis_grid(u1, u2, y2, grid_u1, grid_u2)

    plt.figure(figsize=(6, 5))
    cs1 = plt.contourf(grid_u1, grid_u2, z1, levels=levels, alpha=0.1)
    cs1e = plt.contour(grid_u1, grid_u2, z1, levels=levels, colors="k", linewidths=1.2)
    plt.clabel(cs1, inline=True, fontsize=8, fmt="%.2f")
    plt.scatter(u1, u2, c="k", s=8, alpha=0.5)
    plt.clabel(cs1e, inline=True, fontsize=8, fmt="%.2f", colors="k")
    plt.xlabel(label_u1)
    plt.ylabel(label_u2)
    plt.title(f"Curvas de nivel: ({label_u1}, {label_u2}) → {label_y1}")
    colorbar = plt.colorbar(cs1)
    colorbar.set_label(label_y1)
    plt.grid(False)
    plt.tight_layout()

    plt.figure(figsize=(6, 5))
    cs2 = plt.contourf(grid_u1, grid_u2, z2, levels=levels, alpha=0.1)
    cs2e = plt.contour(grid_u1, grid_u2, z2, levels=levels, colors="k", linewidths=1.2)
    plt.clabel(cs2, inline=True, fontsize=8, fmt="%.2f")
    plt.scatter(u1, u2, c="k", s=8, alpha=0.5)
    plt.clabel(cs2e, inline=True, fontsize=8, fmt="%.2f", colors="k")
    plt.xlabel(label_u1)
    plt.ylabel(label_u2)
    plt.title(f"Curvas de nivel: ({label_u1}, {label_u2}) → {label_y2}")
    colorbar = plt.colorbar(cs2)
    colorbar.set_label(label_y2)
    plt.grid(False)
    plt.tight_layout()
    plt.show()


__all__ = [
    "render_grid_plot",
    "plot_two_fan_simulation",
    "plot_four_fan_simulation",
    "radial_basis_grid",
    "plot_contour_lines",
]
