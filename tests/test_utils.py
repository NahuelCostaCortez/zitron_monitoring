from __future__ import annotations

import numpy as np
import pandas as pd

from zitron_monitoring import utils
from zitron_monitoring.vibraciones import processing, simulation


def test_contains_substring():
    values = ["ANE-001", "ANE-002", "VEL-001"]
    matches = utils.contains_substring(values, "ANE")
    assert matches == ["ANE-001", "ANE-002"]
    assert utils.contiene_cadena(values, "ANE") == matches


def test_scale_columns_01():
    df = pd.DataFrame({"sensorA": [0.0, 0.5, 1.0]})
    utils.scale_columns_01(df, ["sensorA"], {"sensorA": (0.0, 1.0)})
    assert np.isclose(df["sensorA"].iloc[1], 0.5, atol=1e-6)


def test_prepare_timeseries_regularizes_index():
    data = pd.DataFrame(
        {
            "Fecha": pd.date_range("2024-01-01", periods=3, freq="10S"),
            "ANE-001": [1.0, 2.0, np.nan],
        }
    )
    prepared = processing.prepare_timeseries(data, "10s")
    assert "Fecha" in prepared.columns
    assert prepared.index.is_monotonic_increasing


def test_compute_bias_masks_active_samples():
    signal = np.array([0.0, 0.0, 1.0, 1.0])
    mask = np.array([False, False, True, True])
    bias = simulation.compute_bias(signal, mask, smooth=False)
    assert np.isnan(bias[2])
    assert bias[0] == 0.0
