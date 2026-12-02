import numpy as np

from hot_pipe import solve


def test_advected_temperature_profile_matches_finite_interval_solution():
    # A larger velocity and smaller diffusivity than in the historical case
    # make this check sensitive to advection as well as diffusion.
    y, numerical, exact = solve(
        resolution=24, velocity=1.0, diffusivity=0.05, time=0.12, max_dt=0.015,
    )
    np.testing.assert_allclose(numerical, exact, rtol=0, atol=0.035)
    assert y[np.argmax(numerical)] > 0.57
