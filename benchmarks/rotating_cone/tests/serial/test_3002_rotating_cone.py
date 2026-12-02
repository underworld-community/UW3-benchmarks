from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

pytestmark = pytest.mark.level_3

MODEL = Path(__file__).resolve().parents[2] / "benchmark_scripts" / "rotating_cone.py"
model = run_path(str(MODEL))
solve = model["solve"]


def test_hill_rotates_and_retains_its_shape():
    # Quarter-turn checks phase as well as shape on a cheaper run than one orbit.
    points, numerical, reference = solve(resolution=24, turns=0.25, max_dt=0.08)
    l2_error = np.linalg.norm(numerical - reference) / np.linalg.norm(reference)
    assert l2_error < 0.15, f"Relative L2 error {l2_error:.4g} exceeds 0.15"

    mass_ratio = numerical.sum() / reference.sum()
    np.testing.assert_allclose(mass_ratio, 1.0, rtol=0, atol=0.07)
    numerical_center = (points * numerical[:, None]).sum(axis=0) / numerical.sum()
    reference_center = (points * reference[:, None]).sum(axis=0) / reference.sum()
    np.testing.assert_allclose(numerical_center, reference_center, rtol=0, atol=0.01)
