"""Run explicitly with pytest to compare one- and two-rank results."""

from pathlib import Path
from runpy import run_path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[4]
run_model = run_path(str(ROOT / "tests" / "parallel" / "_mpi_runner.py"))["run_model"]


@pytest.mark.level_2
def test_solcx_errors_converge_on_two_ranks(tmp_path):
    script = "benchmark_scripts/solcx_model.py"
    args = ["--resolution", "8", "16", "--iterative", "--figure", str(tmp_path / "refinement.png")]
    serial = run_model("solcx", script, args, tmp_path, ranks=1)
    parallel = run_model("solcx", script, args, tmp_path, ranks=2)
    for field, limit in (("velocity_relative_l2", 0.002), ("pressure_relative_l2", 0.10)):
        coarse, fine = parallel[field]
        assert fine < min(coarse, limit), (field, coarse, fine)
        np.testing.assert_allclose(parallel[field], serial[field], atol=0, rtol=0.02)
