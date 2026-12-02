"""Check the compression model against continuity of incompressible flow."""

from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

pytestmark = pytest.mark.level_3


MODEL = Path(__file__).resolve().parents[2] / "benchmark_scripts" / "brick_model.py"
solve_brick = run_path(str(MODEL))["solve_brick"]


def test_initial_brick_model_balances_boundary_flux():
    (metrics, profile), = solve_brick(resolution=16, linear_only=True)

    # The bottom has no normal flow, and each side supplies one unit of flux.
    # Allow 0.1% for coarse-grid flux imbalance in this high-contrast problem.
    assert metrics["top_flux_nondimensional"] == pytest.approx(2.0, rel=1e-3)
    assert np.isfinite(profile).all()
