"""Opt-in check for headless figure generation on two MPI ranks."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


DEMO = Path(__file__).resolve().parents[2]


@pytest.mark.level_2
def test_demo_writes_one_figure_on_two_ranks(tmp_path):
    launcher = shutil.which("mpiexec")
    if launcher is None:
        pytest.fail("mpiexec is missing from the active Underworld3 environment")

    figure = tmp_path / "figures" / "darcy.svg"
    subprocess.run(
        [
            launcher, "-n", "2", sys.executable, "-c",
            "import runpy, sys; from mpi4py import MPI; "
            "assert MPI.COMM_WORLD.Get_size() == 2; "
            "sys.argv.pop(0); runpy.run_path(sys.argv[0], run_name='__main__')",
            str(DEMO / "benchmark_scripts" / "run_darcy.py"),
            "--inputs", str(DEMO / "model_inputs" / "darcy.toml"),
            "--output", str(figure),
        ],
        cwd=tmp_path,
        env={**os.environ, "MPLBACKEND": "Agg"},
        check=True,
        timeout=180,
    )

    assert "<svg" in figure.read_text()
    assert sorted(figure.parent.iterdir()) == [figure]
    assert not list(tmp_path.rglob("*.csv"))
