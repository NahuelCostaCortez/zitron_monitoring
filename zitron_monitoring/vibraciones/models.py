"""Model fitting utilities for the ZITRON monitoring workflows."""

from __future__ import annotations

from typing import Sequence

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .processing import bandpass_filter_general as bandpass_filter
from .simulation import (
    calculate_yclean_2v,
    calculate_yclean_4v,
    compute_bias,
    simulate_temperature,
    simulate_tunnel_2v,
    simulate_tunnel_4v,
)

TAUFAST = 0.0
TAUSLOW = 1.0


def estimate_complete_model_2v(
    t: np.ndarray,
    u1: np.ndarray,
    u2: np.ndarray,
    y1: np.ndarray,
    y2: np.ndarray,
    sample_time: float,
    *,
    y0: float = 0.0,
) -> tuple[float, float, float, float, float, float, np.ndarray, np.ndarray]:
    """Estimate the gains and bias for the two-fan tunnel model."""
    tau_1 = TAUFAST
    tau_2 = TAUSLOW

    fan_active = (u1 + u2) > 0
    y1_bias = compute_bias(np.asarray(y1, dtype=float), fan_active)
    y2_bias = compute_bias(np.asarray(y2, dtype=float), fan_active)

    def objective(params: Sequence[float]) -> float:
        k11, k12, k21, k22 = params
        y1_clean, y2_clean = calculate_yclean_2v(u1, u2, tau_1, tau_2, k11, k12, k21, k22, t, y0=y0)
        y1_pred = y1_clean + y1_bias
        y2_pred = y2_clean + y2_bias
        error1 = np.mean(((y1 - y1_pred)[fan_active]) ** 2)
        error2 = np.mean(((y2 - y2_pred)[fan_active]) ** 2)
        return float(error1 + error2)

    initial = np.full(4, 0.01)
    bounds = [(0.0, 0.1)] * 4
    result = minimize(objective, initial, bounds=bounds, method="L-BFGS-B")
    k11, k12, k21, k22 = result.x
    return tau_1, tau_2, k11, k12, k21, k22, y1_bias, y2_bias


def estimate_complete_model_4v(
    t: np.ndarray,
    u1: np.ndarray,
    u2: np.ndarray,
    u3: np.ndarray,
    u4: np.ndarray,
    y1: np.ndarray,
    y2: np.ndarray,
    sample_time: float,
    *,
    y0: float = 0.0,
) -> tuple[float, float, float, float, float, float, float, float, float, float, float, float, np.ndarray, np.ndarray]:
    """Estimate the gains and bias for the four-fan tunnel model."""
    tau_1 = TAUFAST
    tau_2 = TAUSLOW

    fan_active = (u1 + u2 + u3 + u4) > 0
    y1_bias = compute_bias(np.asarray(y1, dtype=float), fan_active)
    y2_bias = compute_bias(np.asarray(y2, dtype=float), fan_active)

    def objective(params: Sequence[float]) -> float:
        k11, k12, k13, k14, k21, k22, k23, k24 = params
        y1_clean, y2_clean = calculate_yclean_4v(
            u1,
            u2,
            u3,
            u4,
            tau_1,
            tau_2,
            k11,
            k12,
            k13,
            k14,
            k21,
            k22,
            k23,
            k24,
            t,
            y0=y0,
        )
        y1_pred = y1_clean + y1_bias
        y2_pred = y2_clean + y2_bias
        error1 = np.mean(((y1 - y1_pred)[fan_active]) ** 2)
        error2 = np.mean(((y2 - y2_pred)[fan_active]) ** 2)
        return float(error1 + error2)

    initial = np.full(8, 0.01)
    bounds = [(0.0, 0.1)] * 8
    result = minimize(objective, initial, bounds=bounds, method="L-BFGS-B")
    return (*([tau_1, tau_2] + list(result.x)), y1_bias, y2_bias)


def fit_ane_2v(
    data: pd.DataFrame,
    idv1: str,
    idv2: str,
    ida1: str,
    ida2: str,
    sample_time: float,
) -> dict[str, np.ndarray | float]:
    """Fit the two-fan model and return simulation artefacts."""
    u1 = data[f"Velocidad\nJet-00{idv1}"].values
    u2 = data[f"Velocidad\nJet-00{idv2}"].values
    y1 = data[f"ANE-00{ida1}"].values
    y2 = data[f"ANE-00{ida2}"].values
    t = np.arange(len(u1)) * sample_time

    tau_1, tau_2, k11, k12, k21, k22, y1_bias, y2_bias = estimate_complete_model_2v(t, u1, u2, y1, y2, sample_time)
    y1_clean, y2_clean = calculate_yclean_2v(u1, u2, tau_1, tau_2, k11, k12, k21, k22, t)
    y1_sim, y2_sim = simulate_tunnel_2v(t, u1, u2, tau_1, tau_2, k11, k12, k21, k22, y1_bias, y2_bias)

    return {
        "tau_1": tau_1,
        "tau_2": tau_2,
        "k11": k11,
        "k12": k12,
        "k21": k21,
        "k22": k22,
        "y1_bias": y1_bias,
        "y2_bias": y2_bias,
        "y1_clean": y1_clean,
        "y2_clean": y2_clean,
        "u1": u1,
        "u2": u2,
        "y1": y1,
        "y2": y2,
        "y1_sim": y1_sim,
        "y2_sim": y2_sim,
    }


def fit_ane_4v(
    data: pd.DataFrame,
    idv1: str,
    idv2: str,
    idv3: str,
    idv4: str,
    ida1: str,
    ida2: str,
    sample_time: float,
) -> dict[str, np.ndarray | float]:
    """Fit the four-fan model and return simulation artefacts."""
    u1 = data[f"Velocidad\nJet-00{idv1}"].values
    u2 = data[f"Velocidad\nJet-00{idv2}"].values
    u3 = data[f"Velocidad\nJet-00{idv3}"].values
    u4 = data[f"Velocidad\nJet-00{idv4}"].values
    y1 = data[f"ANE-00{ida1}"].values
    y2 = data[f"ANE-00{ida2}"].values
    t = np.arange(len(u1)) * sample_time

    (
        tau_1,
        tau_2,
        k11,
        k12,
        k13,
        k14,
        k21,
        k22,
        k23,
        k24,
        y1_bias,
        y2_bias,
    ) = estimate_complete_model_4v(t, u1, u2, u3, u4, y1, y2, sample_time)

    y1_clean, y2_clean = calculate_yclean_4v(
        u1,
        u2,
        u3,
        u4,
        tau_1,
        tau_2,
        k11,
        k12,
        k13,
        k14,
        k21,
        k22,
        k23,
        k24,
        t,
    )
    y1_sim, y2_sim = simulate_tunnel_4v(
        t,
        u1,
        u2,
        u3,
        u4,
        tau_1,
        tau_2,
        k11,
        k12,
        k13,
        k14,
        k21,
        k22,
        k23,
        k24,
        y1_bias,
        y2_bias,
    )

    return {
        "tau_1": tau_1,
        "tau_2": tau_2,
        "k11": k11,
        "k12": k12,
        "k13": k13,
        "k14": k14,
        "k21": k21,
        "k22": k22,
        "k23": k23,
        "k24": k24,
        "y1_bias": y1_bias,
        "y2_bias": y2_bias,
        "y1_clean": y1_clean,
        "y2_clean": y2_clean,
        "y1_sim": y1_sim,
        "y2_sim": y2_sim,
        "u1": u1,
        "u2": u2,
        "u3": u3,
        "u4": u4,
        "y1": y1,
        "y2": y2,
    }

def fit_polynomial_x3(x: Sequence[float], y: Sequence[float]):
    """Fit y = a * x^3 via least squares."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    coeff = np.sum((x ** 3) * y) / np.sum(x ** 6)
    return lambda value: coeff * (value ** 3), coeff


def fit_polynomial(x: Sequence[float], y: Sequence[float], degree: int):
    coeffs = np.polyfit(x, y, degree)
    return np.poly1d(coeffs), coeffs


def fit_increasing_polynomial(x: Sequence[float], y: Sequence[float], degree: int):
    initial_coeffs = np.polyfit(x, y, degree)
    x_grid = np.linspace(np.min(x), np.max(x), 100)

    def objective(coeffs):
        y_pred = np.polyval(coeffs, x)
        return np.sum((y - y_pred) ** 2)

    def growth_constraint(coeffs):
        poly = np.poly1d(coeffs)
        first = np.polyder(poly, 1)
        second = np.polyder(poly, 2)
        return float(min(np.min(first(x_grid)), np.min(second(x_grid))))

    result = minimize(objective, initial_coeffs, constraints={"type": "ineq", "fun": growth_constraint}, method="SLSQP")
    if not result.success:
        raise RuntimeError(f"Optimización polinómica fallida: {result.message}")
    coeffs = result.x
    return np.poly1d(coeffs), coeffs


def fit_convex_polynomial(x: Sequence[float], y: Sequence[float], degree: int):
    initial_coeffs = np.polyfit(x, y, degree)
    x_grid = np.linspace(np.min(x), np.max(x), 100)

    def objective(coeffs):
        y_pred = np.polyval(coeffs, x)
        return np.sum((y - y_pred) ** 2)

    def convexity_constraint(coeffs):
        poly = np.poly1d(coeffs)
        second = np.polyder(poly, 2)
        return float(np.min(second(x_grid)))

    result = minimize(objective, initial_coeffs, constraints={"type": "ineq", "fun": convexity_constraint}, method="SLSQP")
    if not result.success:
        raise RuntimeError(f"Optimización polinómica fallida: {result.message}")
    coeffs = result.x
    return np.poly1d(coeffs), coeffs


def plot_v(list_x: Sequence[np.ndarray], list_y: Sequence[np.ndarray], labels: Sequence[str], title: str):
    """Plot polynomial fits for multiple signals."""
    plt.figure(figsize=(6, 6))
    coefficients = []
    for x, y, label in zip(list_x, list_y, labels):
        poly, coeffs = fit_increasing_polynomial(x, y, 3)
        coefficients.append(coeffs)
        support = np.linspace(min(x), max(x), 100)
        plt.scatter(x, y, label=label)
        plt.plot(support, poly(support), label=label)
    plt.legend()
    plt.title(title)
    plt.show()
    return coefficients


def calculate_temperature_error(params, u, y, dt, t_amb):
    a_n, a_f, b, u_th, u_lo, exponent = params
    if a_f <= a_n:
        return 1e12 + abs(a_f - a_n) * 1e6
    t_sim, _ = simulate_temperature(u, y[0], dt, a_n, a_f, b, t_amb, u_th, u_lo, exponent)
    return float(np.sum((y - t_sim) ** 2))


def adjust_inverter_temperature(u, t_measured, dt):
    t_amb = 20.0
    initial = np.array([0.0010, 0.0117, 0.1636, 41.0, 39.0, 0.335])
    result = minimize(lambda params: calculate_temperature_error(params, u, t_measured, dt, t_amb), initial, method="Nelder-Mead")
    params = result.x
    t_sim, onoff = simulate_temperature(u, t_measured[0], dt, *params[:3], t_amb, params[3], params[4], params[5])

    time_axis = np.arange(len(u)) * dt / 3600.0
    plt.figure(figsize=(10, 6))
    plt.plot(time_axis, t_measured, "b.", label="Temperatura medida")
    plt.plot(time_axis, t_sim, "r-", linewidth=2, label="Modelo ajustado")
    plt.plot(time_axis, u, "k--", label="Punto de funcionamiento")
    plt.plot(time_axis, onoff * 10, "g-", label="ON/OFF")
    plt.xlabel("Tiempo (horas)")
    plt.ylabel("Temperatura [°C]")
    plt.title("Ajuste del Modelo de Primer Orden con Regímenes Diferentes")
    plt.legend()
    plt.grid(True)
    plt.show()

    return params, t_sim





__all__ = [
    "TAUFAST",
    "TAUSLOW",
    "fit_ane_2v",
    "fit_ane_4v",
    "fit_polynomial",
    "fit_convex_polynomial",
    "fit_increasing_polynomial",
    "fit_polynomial_x3",
    "adjust_inverter_temperature",
    "estimate_complete_model_2v",
    "estimate_complete_model_4v",
    "filter_anemometers",
    "plot_v",
]
