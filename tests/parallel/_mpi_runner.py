"""Launch the benchmark CLI under an explicitly checked MPI rank count."""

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
