"""Run the migrated viscoplastic-brick benchmark from its legacy entry point."""

from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    script = root / "benchmarks" / "viscoplastic_brick" / "benchmark_scripts" / "brick_model.py"
    run_path(str(script), run_name="__main__")
