"""Run the two-layer Darcy benchmark from its original script path."""

from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    model = root / "benchmarks" / "darcy_1d" / "benchmark_scripts" / "darcy_1d.py"
    run_path(str(model), init_globals={"legacy": True}, run_name="__main__")
