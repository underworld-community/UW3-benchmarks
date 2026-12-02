"""Run explicitly with pytest to compare the benchmark CLIs on one and two ranks."""

from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]


def run_model(case, script, args, tmp_path, ranks):
    output = tmp_path / "results.csv"
    workdir = tmp_path / f"ranks-{ranks}"
    workdir.mkdir()
    command = [
        sys.executable,
        "-c",
        "import runpy, sys; from mpi4py import MPI; "
        "size = int(sys.argv.pop(1)); assert MPI.COMM_WORLD.Get_size() == size; "
        "sys.argv.pop(0); runpy.run_path(sys.argv[0], run_name='__main__')",
        str(ranks),
        str(ROOT / "benchmarks" / case / script),
        *args,
        "--output",
        str(output),
    ]
    if ranks > 1:
        launcher = shutil.which("mpiexec")
        if launcher is None:
            pytest.fail("mpiexec is missing from the active Underworld3 environment")
        command = [launcher, "-n", str(ranks), *command]
    subprocess.run(command, cwd=workdir, check=True, timeout=180)
    data = np.genfromtxt(output, delimiter=",", names=True, ndmin=1)
    output.unlink()
    return data


@pytest.mark.parametrize("mesh", ["simplex", "quad"])
def test_darcy_profile_on_two_ranks(mesh, tmp_path):
    args = ["--mesh", mesh]
    serial = run_model("darcy-1d", "darcy_1d.py", args, tmp_path, ranks=1)
    parallel = run_model("darcy-1d", "darcy_1d.py", args, tmp_path, ranks=2)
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


def test_solcx_errors_converge_on_two_ranks(tmp_path):
    args = ["--resolution", "8", "16", "--iterative"]
    serial = run_model("solcx", "solcx_model.py", args, tmp_path, ranks=1)
    parallel = run_model("solcx", "solcx_model.py", args, tmp_path, ranks=2)
    for field, limit in (("velocity_relative_l2", 0.002), ("pressure_relative_l2", 0.10)):
        coarse, fine = parallel[field]
        assert fine < min(coarse, limit), (field, coarse, fine)
        np.testing.assert_allclose(parallel[field], serial[field], atol=0, rtol=0.02)
