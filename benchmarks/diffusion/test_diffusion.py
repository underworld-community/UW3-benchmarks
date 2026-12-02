import numpy as np

from diffusion_model import solve


def test_transient_diffusion_matches_bounded_heat_equation():
    profile = solve(resolution=20, final_time=0.005, steps=20)
    np.testing.assert_allclose(profile[:, 1], profile[:, 2], atol=0.005, rtol=0)
