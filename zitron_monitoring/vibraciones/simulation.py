"""Simulation utilities for tunnel ventilation models."""

from __future__ import annotations

import numpy as np

from .processing import smooth_spline_signal


def first_order_exact_response(tau: float, u: np.ndarray, t: np.ndarray, y0: float = 0.0) -> np.ndarray:
    """Simulate a first-order SISO system with time constant *tau* and input *u*."""
    u = np.asarray(u, dtype=float)
    t = np.asarray(t, dtype=float)
    y = np.zeros_like(u)
    y[0] = y0
    for i in range(1, len(t)):
        dt = t[i] - t[i - 1]
        if tau == 0:
            y[i] = u[i]
        else:
            decay = np.exp(-dt / tau)
            y[i] = y[i - 1] * decay + (1 - decay) * u[i]
    return y


def simulate_tunnel_2v(
    t: np.ndarray,
    u1: np.ndarray,
    u2: np.ndarray,
    tau_1: float,
    tau_2: float,
    k11: float,
    k12: float,
    k21: float,
    k22: float,
    y1_bias: np.ndarray,
    y2_bias: np.ndarray,
    y0: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate two anemometers driven by two fans."""
    y11 = first_order_exact_response(tau_1, k11 * np.asarray(u1), t, y0=y0)
    y12 = first_order_exact_response(tau_2, k12 * np.asarray(u2), t, y0=y0)
    y21 = first_order_exact_response(tau_2, k21 * np.asarray(u1), t, y0=y0)
    y22 = first_order_exact_response(tau_1, k22 * np.asarray(u2), t, y0=y0)

    y1 = y11 + y12 + np.asarray(y1_bias, dtype=float)
    y2 = y21 + y22 + np.asarray(y2_bias, dtype=float)
    return y1, y2


def simulate_tunnel_4v(
    t: np.ndarray,
    u1: np.ndarray,
    u2: np.ndarray,
    u3: np.ndarray,
    u4: np.ndarray,
    tau_1: float,
    tau_2: float,
    k11: float,
    k12: float,
    k13: float,
    k14: float,
    k21: float,
    k22: float,
    k23: float,
    k24: float,
    y1_bias: np.ndarray,
    y2_bias: np.ndarray,
    y0: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate two anemometers driven by four fans."""
    y11 = first_order_exact_response(tau_1, k11 * np.asarray(u1), t, y0=y0)
    y12 = first_order_exact_response(tau_1, k12 * np.asarray(u2), t, y0=y0)
    y13 = first_order_exact_response(tau_2, k13 * np.asarray(u3), t, y0=y0)
    y14 = first_order_exact_response(tau_2, k14 * np.asarray(u4), t, y0=y0)
    y21 = first_order_exact_response(tau_2, k21 * np.asarray(u1), t, y0=y0)
    y22 = first_order_exact_response(tau_2, k22 * np.asarray(u2), t, y0=y0)
    y23 = first_order_exact_response(tau_1, k23 * np.asarray(u3), t, y0=y0)
    y24 = first_order_exact_response(tau_1, k24 * np.asarray(u4), t, y0=y0)

    y1 = y11 + y12 + y13 + y14 + np.asarray(y1_bias, dtype=float)
    y2 = y21 + y22 + y23 + y24 + np.asarray(y2_bias, dtype=float)
    return y1, y2


def calculate_yclean_2v(
    u1: np.ndarray,
    u2: np.ndarray,
    tau_1: float,
    tau_2: float,
    k11: float,
    k12: float,
    k21: float,
    k22: float,
    t: np.ndarray,
    y0: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the noise-free response of the two-anemometer model."""
    y11 = first_order_exact_response(tau_1, k11 * np.asarray(u1), t, y0=y0)
    y12 = first_order_exact_response(tau_2, k12 * np.asarray(u2), t, y0=y0)
    y21 = first_order_exact_response(tau_2, k21 * np.asarray(u1), t, y0=y0)
    y22 = first_order_exact_response(tau_1, k22 * np.asarray(u2), t, y0=y0)
    return y11 + y12, y21 + y22


def calculate_yclean_4v(
    u1: np.ndarray,
    u2: np.ndarray,
    u3: np.ndarray,
    u4: np.ndarray,
    tau_1: float,
    tau_2: float,
    k11: float,
    k12: float,
    k13: float,
    k14: float,
    k21: float,
    k22: float,
    k23: float,
    k24: float,
    t: np.ndarray,
    y0: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the noise-free response of the four-fan model."""
    y11 = first_order_exact_response(tau_1, k11 * np.asarray(u1), t, y0=y0)
    y12 = first_order_exact_response(tau_1, k12 * np.asarray(u2), t, y0=y0)
    y13 = first_order_exact_response(tau_2, k13 * np.asarray(u3), t, y0=y0)
    y14 = first_order_exact_response(tau_2, k14 * np.asarray(u4), t, y0=y0)
    y21 = first_order_exact_response(tau_2, k21 * np.asarray(u1), t, y0=y0)
    y22 = first_order_exact_response(tau_2, k22 * np.asarray(u2), t, y0=y0)
    y23 = first_order_exact_response(tau_1, k23 * np.asarray(u3), t, y0=y0)
    y24 = first_order_exact_response(tau_1, k24 * np.asarray(u4), t, y0=y0)
    return y11 + y12 + y13 + y14, y21 + y22 + y23 + y24


def compute_bias(signal: np.ndarray, active_mask: np.ndarray, smooth: bool = True, smooth_factor: float = 0.4) -> np.ndarray:
    """Estimate the bias of a signal by smoothing the samples where the system is inactive."""
    bias = signal.copy()
    bias[active_mask] = np.nan
    if smooth:
        bias = smooth_spline_signal(bias, s=smooth_factor)
    return bias


def simulate_temperature(
    u: np.ndarray,
    t0: float,
    dt: float,
    a_n: float,
    a_f: float,
    b: float,
    t_amb: float,
    u_th: float,
    u_lo: float,
    exponent: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate inverter temperature with different dissipation regimes."""
    n_samples = len(u)
    t_sim = np.zeros(n_samples)
    onoff = np.zeros(n_samples)
    t_sim[0] = t0
    active = False
    for idx in range(n_samples - 1):
        if active:
            if t_sim[idx] < u_lo:
                active = False
        else:
            if t_sim[idx] >= u_th:
                active = True

        onoff[idx] = active
        dissipation = a_f if active else a_n
        heat = b * u[idx] ** exponent
        t_sim[idx + 1] = (t_sim[idx] + dt * (dissipation * t_amb + heat)) / (1 + dt * dissipation)

    return t_sim, onoff


__all__ = [
    "calculate_yclean_2v",
    "calculate_yclean_4v",
    "compute_bias",
    "first_order_exact_response",
    "simulate_temperature",
    "simulate_tunnel_2v",
    "simulate_tunnel_4v",
]
