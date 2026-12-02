"""Check the linear initialization for the rounded-notch benchmark."""

from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

pytestmark = pytest.mark.level_3


MODEL = Path(__file__).resolve().parents[2] / "benchmark_scripts" / "notch_model.py"
solve_notch = run_path(str(MODEL))["solve_notch"]


def test_notch_linear_materials_and_boundary_flux(tmp_path):
    (metrics, profile), = solve_notch(tmp_path, level=1)

    # The nominal lower and upper viscosities apply away from the interface.
    assert metrics["lower_viscosity_pa_s"] == pytest.approx(1e21, rel=1e-6)
    assert metrics["upper_viscosity_pa_s"] == pytest.approx(1e24, rel=1e-6)
    # Each unit-height side supplies one unit of inflow. The bottom has zero
    # normal speed, leaving the top to carry the full outflow.
    assert metrics["top_flux_nondimensional"] == pytest.approx(2.0, abs=1e-6)
    assert np.isfinite(profile).all()
