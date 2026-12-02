from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

pytestmark = pytest.mark.level_3

MODEL = Path(__file__).resolve().parents[2] / "benchmark_scripts" / "blankenbach_model.py"
solve = run_path(str(MODEL))["solve"]


def test_blankenbach_conductive_equilibrium():
    # With zero perturbation the exact (unstable) equilibrium is T = 1-y,
    # zero velocity, and a Nusselt number of one at both horizontal walls.
    series = solve(6, steps=2, perturbation=0)
    np.testing.assert_allclose(series[:, 1:3], 1.0, atol=3e-3, rtol=0)
    np.testing.assert_allclose(series[:, 3], 0.0, atol=1e-3, rtol=0)
