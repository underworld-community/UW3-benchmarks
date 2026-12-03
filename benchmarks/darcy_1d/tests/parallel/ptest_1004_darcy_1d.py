"""Run explicitly with pytest to compare one- and two-rank results."""

from pathlib import Path
from runpy import run_path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[4]
run_model = run_path(str(ROOT / "tests" / "parallel" / "_mpi_runner.py"))["run_model"]


@pytest.mark.level_3
@pytest.mark.parametrize("mesh", ["simplex", "quad"])
def test_darcy_profile_on_two_ranks(mesh, tmp_path):
    script = "benchmark_scripts/darcy_1d.py"
    args = ["--figure", str(tmp_path / "darcy.svg")]
    if mesh == "quad":
        args.extend(["--mesh", "quad"])
    serial = run_model("darcy_1d", script, args, tmp_path, ranks=1)
    parallel = run_model("darcy_1d", script, args, tmp_path, ranks=2)
    np.testing.assert_allclose(parallel["pressure"], parallel["exact_pressure"], atol=1e-2, rtol=0)
    np.testing.assert_allclose(parallel["pressure"], serial["pressure"], atol=1e-4, rtol=0)
    if mesh == "quad":
        y = parallel["y"]
        interior = ((y > -0.85) & (y < -0.45)) | ((y > -0.17) & (y < -0.07))
        np.testing.assert_allclose(
            parallel["vertical_flux"][interior], parallel["exact_vertical_flux"][interior],
            atol=0, rtol=0.01,
        )
        np.testing.assert_allclose(
            parallel["vertical_flux"][interior], serial["vertical_flux"][interior],
            atol=0, rtol=0.01,
        )
