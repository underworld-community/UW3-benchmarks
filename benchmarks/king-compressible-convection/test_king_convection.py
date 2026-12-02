import numpy as np
import pytest

from king_convection import solve


@pytest.mark.parametrize("formulation", ["tala", "eba"])
def test_king_conductive_solution_has_unit_heat_flux_and_zero_flow(formulation):
    # The analytical unperturbed equilibrium has T=1-y. At rest the heating
    # terms vanish, including in the stratified case.
    series = solve(formulation, resolution=6, steps=2, perturbation=0)
    np.testing.assert_allclose(series[:, 1:3], 1.0, atol=0.005, rtol=0)
    np.testing.assert_allclose(series[:, 3], 0.0, atol=0.001, rtol=0)
