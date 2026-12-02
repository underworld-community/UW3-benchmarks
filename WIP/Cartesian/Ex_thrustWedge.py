"""Open the archived thrust wedge model at its original entry point."""

from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    script = root / "benchmarks" / "thrust_wedge" / "benchmark_scripts" / "thrust_wedge.py"
    run_path(str(script), run_name="__main__")
