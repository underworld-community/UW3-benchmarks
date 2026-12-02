"""Verify ice-flow observables against a developed two-layer Stokes flow."""

from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

pytestmark = pytest.mark.level_3

MODEL = Path(__file__).resolve().parents[2] / "benchmark_scripts" / "ismip_hom_b_model.py"
solve = run_path(str(MODEL))["solve"]


def test_flat_ice_surface_velocity_and_basal_shear(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = solve("flat-newtonian", 5, (8, 8), "rectangular", sample_count=5)

    np.testing.assert_allclose(
        result["surface_velocity_m_per_year"],
        result["surface_reference_m_per_year"],
        rtol=5.0e-4,
    )
    np.testing.assert_allclose(
        result["basal_shear_pa"], result["basal_reference_pa"], rtol=1.0e-3,
    )
