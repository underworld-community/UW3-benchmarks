"""Regression checks for the SolCx velocity and pressure fields."""

from pathlib import Path
from runpy import run_path

import pytest

pytestmark = pytest.mark.level_2


ROOT = Path(__file__).resolve().parents[4]
run_model = run_path(str(ROOT / "tests" / "parallel" / "_mpi_runner.py"))["run_model"]


def test_solcx_velocity_and_pressure_converge(tmp_path):
    figure = tmp_path / "refinement.png"
    args = ["-uw_resolutions", "8,16", "--figure", str(figure)]
    data = run_model("solcx", "benchmark_scripts/solcx_model.py", args, tmp_path, ranks=1)

    assert data["resolution"].tolist() == [8, 16]
    for field, limit in (("velocity_relative_l2", 0.002), ("pressure_relative_l2", 0.10)):
        coarse, fine = data[field]
        assert fine < min(coarse, limit), (field, coarse, fine, limit)
    assert figure.is_file()
