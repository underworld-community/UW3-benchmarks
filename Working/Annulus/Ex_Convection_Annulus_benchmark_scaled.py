"""Run the Bunge-inspired annulus benchmark from its original script path."""

from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    run_path(str(root / "benchmarks" / "bunge_annulus_convection" / "benchmark_scripts" / "bunge_annulus.py"), run_name="__main__")
