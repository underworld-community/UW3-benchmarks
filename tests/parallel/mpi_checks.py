"""Compatibility entry point for running both case-level MPI checks."""

from pathlib import Path
from runpy import run_path


BENCHMARKS = Path(__file__).resolve().parents[2] / "benchmarks"

test_darcy_profile_on_two_ranks = run_path(
    str(BENCHMARKS / "darcy-1d" / "tests" / "parallel" / "darcy_mpi_checks.py")
)["test_darcy_profile_on_two_ranks"]
test_solcx_errors_converge_on_two_ranks = run_path(
    str(BENCHMARKS / "solcx" / "tests" / "parallel" / "solcx_mpi_checks.py")
)["test_solcx_errors_converge_on_two_ranks"]
