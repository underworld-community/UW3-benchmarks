from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

pytestmark = pytest.mark.level_3

MODEL = Path(__file__).resolve().parents[2] / "benchmark_scripts" / "diffusion_model.py"
model = run_path(str(MODEL))
solve = model["solve"]


def test_transient_diffusion_matches_bounded_heat_equation():
    profile = solve(resolution=20, final_time=0.005, steps=20)
    np.testing.assert_allclose(profile[:, 1], profile[:, 2], atol=0.005, rtol=0)
