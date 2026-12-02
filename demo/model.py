"""Run the two-layer Darcy benchmark from the demo directory."""

from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    case = Path(__file__).resolve().parents[1] / "benchmarks" / "darcy-1d"
    run_path(str(case / "darcy_1d.py"), run_name="__main__")
