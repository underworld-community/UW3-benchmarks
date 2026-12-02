"""Run the experimental fixed-boundary annulus from its original script path."""

from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    run_path(str(root / "benchmarks" / "annulus_free_slip" / "benchmark_scripts" / "annulus_free_slip.py"), run_name="__main__")
