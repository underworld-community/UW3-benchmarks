from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

pytestmark = pytest.mark.level_3

MODEL = Path(__file__).resolve().parents[2] / "benchmark_scripts" / "hot_pipe.py"
model = run_path(str(MODEL))
solve = model["solve"]


def test_advected_temperature_profile_matches_finite_interval_solution():
    # A larger velocity and smaller diffusivity than in the historical case
    # make this check sensitive to advection as well as diffusion.
    y, numerical, exact = solve(
        resolution=24, velocity=1.0, diffusivity=0.05, time=0.12, max_dt=0.015,
    )
    np.testing.assert_allclose(numerical, exact, rtol=0, atol=0.035)
    assert y[np.argmax(numerical)] > 0.57
