from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

pytestmark = pytest.mark.level_3

MODEL = Path(__file__).resolve().parents[2] / "benchmark_scripts" / "groundwater_heat.py"
model = run_path(str(MODEL))
solve = model["solve"]


def test_uniform_groundwater_heat_matches_the_one_dimensional_solution():
    profile = solve(10, uniform=True)
    np.testing.assert_allclose(profile[:, 2], profile[:, 3], atol=2e-4, rtol=0)
    np.testing.assert_allclose(profile[:, 4], profile[:, 5], rtol=0.005, atol=0)


def test_two_materials_preserve_darcy_flux_and_separate_thermal_regimes():
    profile = solve(20)
    np.testing.assert_allclose(profile[:, 4], profile[:, 5], rtol=0.01, atol=0)

    # The low-permeability column is nearly conductive far from its interface.
    # The high-permeability column stays warm below the thin outlet layer.
    high, low = profile[profile[:, 0] == 0.5], profile[profile[:, 0] == 3.5]
    near_mid_depth = (high[:, 1] > -0.6) & (high[:, 1] < -0.4)
    assert np.min(high[near_mid_depth, 2]) > 0.99
    np.testing.assert_allclose(low[:, 2], low[:, 3], atol=0.001, rtol=0)
