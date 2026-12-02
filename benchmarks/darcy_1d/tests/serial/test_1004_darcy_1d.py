from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

pytestmark = pytest.mark.level_3


MODEL = Path(__file__).resolve().parents[2] / "benchmark_scripts" / "darcy_1d.py"
solve = run_path(str(MODEL))["solve"]


def test_two_layer_darcy_pressure_matches_analytical_solution():
    data = solve()
    np.testing.assert_allclose(data[:, 1], data[:, 2], rtol=0, atol=1e-2)


def test_two_layer_darcy_flux_matches_analytical_solution():
    data = solve(20, mesh_type="quad")
    # The interface is aligned with this mesh. Evaluate away from the walls
    # and the interface to isolate the projected flow in each layer.
    interior = ((data[:, 0] > -0.85) & (data[:, 0] < -0.45)) | (
        (data[:, 0] > -0.17) & (data[:, 0] < -0.07)
    )
    np.testing.assert_allclose(data[interior, 3], data[interior, 4], rtol=0.01, atol=0)
