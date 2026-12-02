"""Run the King TALA case from its original script path."""

from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    model = root / "benchmarks" / "king_compressible_convection" / "benchmark_scripts" / "king_convection.py"
    run_path(str(model))["main"](default_formulation="tala")
