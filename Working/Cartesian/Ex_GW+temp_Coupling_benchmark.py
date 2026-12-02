"""Run the groundwater and heat benchmark from its original script path."""

from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    run_path(str(root / "benchmarks" / "groundwater_heat" / "benchmark_scripts" / "groundwater_heat.py"), run_name="__main__")
