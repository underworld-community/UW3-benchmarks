"""Verify conductive equilibrium for the TALA and EBA formulations."""

from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

pytestmark = pytest.mark.level_3

MODEL = Path(__file__).resolve().parents[2] / "benchmark_scripts" / "king_convection.py"
solve = run_path(str(MODEL))["solve"]


@pytest.mark.parametrize("formulation", ["tala", "eba"])
def test_king_conductive_solution_has_unit_heat_flux_and_zero_flow(formulation, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # The analytical unperturbed equilibrium has T=1-y. At rest the heating
    # terms vanish, including in the stratified case.
    series = solve(formulation, resolution=6, steps=2, perturbation=0)
    np.testing.assert_allclose(series[:, 1:3], 1.0, atol=0.005, rtol=0)
    np.testing.assert_allclose(series[:, 3], 0.0, atol=0.001, rtol=0)
